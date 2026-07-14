"""
AnimeGANv2 — single-pass full-frame cartoon (no crop paste, no mouth refine).

Crop/paste/refine caused horizontal seams and ghost mouths on landscape video.
Use whitebox backend for podcast clips with face blending; animegan2 (default) for clean full-frame cartoon.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import time

import cv2
import numpy as np
import torch

from config.settings import (
    ANIMEGAN_BATCH_SIZE,
    ANIMEGAN_FACE_HEAVY_FRAC,
    ANIMEGAN_MAX_SIDE,
    ANIMEGAN_MODE,
    ANIMEGAN_PRETRAINED,
    ANIMEGAN_SCENE_INTERVAL,
    ANIMEGAN_SCENE_MAX_SIDE_FACE,
    BASE_DIR,
    REUSE_CARTOON_MODELS,
)
from utils.torch_device import describe_torch_device, get_torch_device, torch_has_accelerator
from workers.cartoon_common import extract_audio, finalize_video, open_video_writer, round_to_multiple
from workers.face_mask import reset_face_tracker

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model import Generator  # noqa: E402

_WEIGHTS_BASE = "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights"
KNOWN_WEIGHTS = {
    "celeba_distill": f"{_WEIGHTS_BASE}/celeba_distill.pt",
    "face_paint_512_v1": f"{_WEIGHTS_BASE}/face_paint_512_v1.pt",
    "face_paint_512_v2": f"{_WEIGHTS_BASE}/face_paint_512_v2.pt",
    "paprika": f"{_WEIGHTS_BASE}/paprika.pt",
}

_model_cache: dict[str, Generator] = {}

# Set once if the GPU device ever fails mid-run (OOM, driver reset, another
# DirectML consumer — e.g. the White-box ONNX session — corrupting the
# shared device, etc.). Once tripped, every subsequent call runs on CPU
# instead of retrying a GPU that has already proven unreliable this
# process — a single bad frame should degrade to "slower" for the rest of
# the video, never crash a multi-hour render outright.
_gpu_broken = False


def get_device() -> torch.device:
    if _gpu_broken:
        return torch.device("cpu")
    return get_torch_device()


def _run_model(model: Generator, device: torch.device, t: torch.Tensor) -> torch.Tensor:
    global _gpu_broken
    if _gpu_broken:
        model.to("cpu")
        with torch.no_grad():
            return model(t.to("cpu"), align_corners=True)
    try:
        with torch.no_grad():
            return model(t, align_corners=True)
    except RuntimeError as exc:
        print(
            f"  [WARN] AnimeGAN GPU inference failed ({str(exc)[:150]}); "
            f"switching to CPU for the rest of this run."
        )
        _gpu_broken = True
        model.to("cpu")
        with torch.no_grad():
            return model(t.to("cpu"), align_corners=True)


def load_generator(pretrained: str | None = None) -> Generator:
    name = pretrained or ANIMEGAN_PRETRAINED
    if name in _model_cache:
        return _model_cache[name]

    if name not in KNOWN_WEIGHTS:
        raise ValueError(f"Unknown style '{name}'. Choose: {list(KNOWN_WEIGHTS)}")

    device = get_device()
    model  = Generator().to(device).eval()
    print(f"  Loading AnimeGANv2: {name} ({describe_torch_device()})...")
    # Load on CPU first — DirectML breaks when map_location is a device object.
    state = torch.hub.load_state_dict_from_url(
        KNOWN_WEIGHTS[name], map_location="cpu", progress=True
    )
    model.load_state_dict(state)
    _model_cache[name] = model
    return model


def _bgr_to_tensor(bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t   = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float()
    return (t / 127.5 - 1.0).to(device)


def _tensor_to_bgr(tensor: torch.Tensor, out_w: int, out_h: int) -> np.ndarray:
    global _gpu_broken
    try:
        img = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    except RuntimeError as exc:
        # GPU device-lost can surface here (after _run_model returns a
        # tensor that can't be moved to CPU) — treat it the same way.
        print(f"  [WARN] GPU tensor readback failed ({str(exc)[:120]}); "
              f"switching to CPU for the rest of this run.")
        _gpu_broken = True
        # Return a neutral grey frame so the pipeline can keep going.
        return np.full((out_h, out_w, 3), 128, dtype=np.uint8)
    img = np.clip((img * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if bgr.shape[1] != out_w or bgr.shape[0] != out_h:
        bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    return bgr


def _prepare_frame_for_animegan_scene(
    bgr: np.ndarray, *, clahe_clip: float = 2.2
) -> np.ndarray:
    """
    Flatten harsh studio lighting before full-frame paprika.

    Directional key light blows one cheek to L≈200 and drops the shadow cheek
    to L≈50; paprika turns that into charcoal mud on faces.  A gentle global
    CLAHE evens the source so the scene pass and face_paint share similar tone.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _primary_face_area_frac(
    faces: list[dict[int, tuple[int, int]]], h: int, w: int
) -> float:
    if not faces:
        return 0.0
    lm = faces[0]
    xs = [p[0] for p in lm.values()]
    ys = [p[1] for p in lm.values()]
    if not xs:
        return 0.0
    return float(max(xs) - min(xs)) * float(max(ys) - min(ys)) / float(h * w)


def _scene_max_side_for_frame(
    bgr: np.ndarray,
    faces: list[dict[int, tuple[int, int]]],
    *,
    apply_face_enhance: bool,
    harsh_lighting: bool = False,
) -> int:
    """Use a higher paprika resolution on talking-head frames with large faces."""
    base = ANIMEGAN_MAX_SIDE
    if not apply_face_enhance:
        return base
    h, w = bgr.shape[:2]
    if harsh_lighting or _primary_face_area_frac(faces, h, w) >= ANIMEGAN_FACE_HEAVY_FRAC:
        return max(base, ANIMEGAN_SCENE_MAX_SIDE_FACE)
    return base


def _restore_source_faces_on_canvas(canvas: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Deprecated — restoring the real photo face killed the cartoon look."""
    return canvas


def stylize_full_frame(
    bgr: np.ndarray,
    model: Generator,
    device: torch.device,
    max_side: int | None = None,
) -> np.ndarray:
    """One model, whole frame — no seams."""
    if _gpu_broken:
        device = torch.device("cpu")
    max_side = max_side or ANIMEGAN_MAX_SIDE
    h, w     = bgr.shape[:2]
    scale    = max_side / max(h, w)
    nw       = round_to_multiple(int(w * scale))
    nh       = round_to_multiple(int(h * scale))
    small    = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    t   = _bgr_to_tensor(small, device)
    out = _run_model(model, device, t)

    return _tensor_to_bgr(out, w, h)


# --------------------------------------------------------------------------
# Motion-aware frame cache for full-frame stylization
# --------------------------------------------------------------------------
# A full AnimeGAN GPU forward pass costs ~460 ms on an integrated APU.
# For talking-head podcast footage at 25 fps, consecutive frames are
# near-identical — reusing the last stylized result when motion is low
# gives a direct ANIMEGAN_SCENE_INTERVAL× speedup (e.g. 3× = ~150 ms/frame
# effective) without any perceptible quality change, because the difference
# between cartoon frame N and N+1 is invisible at that cadence.
# Motion is detected from a tiny 64×36 downsampled grayscale diff — fast
# enough to be negligible, sensitive enough to catch actual camera moves
# and hard cuts immediately.

_frame_cache_result: np.ndarray | None = None
_frame_cache_small: np.ndarray | None = None
_frame_cache_tick: int = 0
_FRAME_MOTION_THRESHOLD = 7.0  # mean absolute diff in [0,255] grayscale


def reset_animegan_frame_cache() -> None:
    """Call once before processing each clip so cached frames from the
    previous clip never bleed into the next one."""
    global _frame_cache_result, _frame_cache_small, _frame_cache_tick
    _frame_cache_result = None
    _frame_cache_small = None
    _frame_cache_tick = 0


def stylize_full_frame_cached(
    bgr: np.ndarray,
    model: Generator,
    device: torch.device,
    max_side: int | None = None,
) -> np.ndarray:
    """Motion-aware cached version of stylize_full_frame.

    Returns the cached result when the scene is static enough; forces a
    fresh GPU call when real motion or a cut is detected or when
    ANIMEGAN_SCENE_INTERVAL frames have passed since the last render.
    Face enhancement is NOT applied here — the caller is responsible for
    running enhance_cartoon_face on top so the face always gets the latest
    source frame even when the background is cached."""
    global _frame_cache_result, _frame_cache_small, _frame_cache_tick
    _frame_cache_tick += 1

    small = cv2.resize(
        cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 36)
    ).astype(np.float32)

    moved = (
        _frame_cache_small is None
        or _frame_cache_small.shape != small.shape
        or float(np.mean(np.abs(small - _frame_cache_small))) > _FRAME_MOTION_THRESHOLD
    )
    stale_shape = _frame_cache_result is None or _frame_cache_result.shape[:2] != bgr.shape[:2]
    due = moved or stale_shape or (_frame_cache_tick % max(1, ANIMEGAN_SCENE_INTERVAL) == 0)

    if not due:
        return _frame_cache_result

    result = stylize_full_frame(bgr, model, device, max_side)
    _frame_cache_result = result
    _frame_cache_small = small
    return result


def _prepare_batch_tensors(
    frames: list[np.ndarray],
    model: Generator,
    device: torch.device,
    max_side: int,
) -> tuple[list[tuple[int, int]], torch.Tensor]:
    """Resize frames and stack into one batch tensor."""
    if _gpu_broken:
        device = torch.device("cpu")
    sizes: list[tuple[int, int]] = []
    tensors: list[torch.Tensor] = []

    for bgr in frames:
        h, w = bgr.shape[:2]
        sizes.append((w, h))
        scale = max_side / max(h, w)
        nw = round_to_multiple(int(w * scale))
        nh = round_to_multiple(int(h * scale))
        small = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        tensors.append(_bgr_to_tensor(small, device).squeeze(0))

    return sizes, torch.stack(tensors, dim=0)


def stylize_full_frame_batch(
    frames: list[np.ndarray],
    model: Generator,
    device: torch.device,
    max_side: int | None = None,
) -> list[np.ndarray]:
    """Batch full-frame stylize — faster on GPU when batch_size > 1."""
    if not frames:
        return []
    if len(frames) == 1:
        return [stylize_full_frame(frames[0], model, device, max_side)]

    max_side = max_side or ANIMEGAN_MAX_SIDE
    if _gpu_broken:
        device = torch.device("cpu")
    sizes, batch = _prepare_batch_tensors(frames, model, device, max_side)
    outs = _run_model(model, device, batch)

    return [
        _tensor_to_bgr(outs[i : i + 1], sizes[i][0], sizes[i][1])
        for i in range(len(frames))
    ]


def stylize_center_square(
    bgr: np.ndarray,
    model: Generator,
    device: torch.device,
    infer_size: int = 512,
) -> np.ndarray:
    """Official face_paint path: centre square only, then resize back to frame."""
    h, w   = bgr.shape[:2]
    side   = min(h, w)
    x1     = (w - side) // 2
    y1     = (h - side) // 2
    crop   = bgr[y1 : y1 + side, x1 : x1 + side]
    styled = stylize_patch(crop, model, device, infer_size)
    result = bgr.copy()
    result[y1 : y1 + side, x1 : x1 + side] = styled
    return result


def stylize_patch(
    bgr: np.ndarray,
    model: Generator,
    device: torch.device,
    infer_size: int = 512,
) -> np.ndarray:
    """Run AnimeGAN on a face/head crop only — much faster than full-frame."""
    if _gpu_broken:
        device = torch.device("cpu")
    out_h, out_w = bgr.shape[:2]
    patch = cv2.resize(bgr, (infer_size, infer_size), interpolation=cv2.INTER_LANCZOS4)

    t   = _bgr_to_tensor(patch, device)
    out = _run_model(model, device, t)

    styled = _tensor_to_bgr(out, infer_size, infer_size)
    if out_w != infer_size or out_h != infer_size:
        styled = cv2.resize(styled, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    return styled


def _polish_animegan_scene(
    bgr: np.ndarray, faces: list[dict[int, tuple[int, int]]]
) -> np.ndarray:
    """Flatten jacket/background wrinkles while keeping the cel face untouched."""
    if not faces:
        return bgr
    from workers.cartoon_clarity import apply_clean_cartoon_finish
    from workers.face_enhance import build_face_protect_mask

    h, w = bgr.shape[:2]
    protect = build_face_protect_mask(faces, h, w, expand=1.16)
    return apply_clean_cartoon_finish(
        bgr,
        protect,
        flat_strength=0.28,
        edge_strength=0.11,
        sat_boost=1.07,
        face_sharp=1.35,
        body_sharp=1.48,
    )


class AnimeganStylizer:
    def __init__(self, pretrained: str | None = None) -> None:
        self.device = get_device()
        self.mode   = (ANIMEGAN_MODE or "full_frame").strip().lower()
        self.model  = load_generator(pretrained)
        print(f"  AnimeGAN mode={self.mode} weights={pretrained or ANIMEGAN_PRETRAINED}")

    def stylize(self, bgr: np.ndarray, *, apply_face_enhance: bool = True) -> np.ndarray:
        from workers.face_cartoon_overlay import begin_frame, end_frame

        faces = begin_frame(bgr)
        try:
            scene_src = _prepare_frame_for_animegan_scene(bgr)
            harsh_lighting = False
            if apply_face_enhance and faces:
                from workers.face_cartoon_overlay import _face_oval_mask
                from workers.face_enhance import _face_has_harsh_lighting

                _, face_hard = _face_oval_mask(bgr.shape[0], bgr.shape[1], faces[0], expand=1.08)
                harsh_lighting = _face_has_harsh_lighting(scene_src, face_hard)
            scene_max_side = _scene_max_side_for_frame(
                bgr, faces, apply_face_enhance=apply_face_enhance, harsh_lighting=harsh_lighting
            )
            if self.mode == "center_square":
                out = stylize_center_square(scene_src, self.model, self.device)
            elif apply_face_enhance:
                # Cached scene frames drift from current landmarks while the
                # face still moves (mouth/head micro-motion), producing mud
                # patches when enhance_cartoon_face runs on a stale canvas.
                out = stylize_full_frame(
                    scene_src, self.model, self.device, max_side=scene_max_side
                )
            else:
                out = stylize_full_frame_cached(scene_src, self.model, self.device)
            if not apply_face_enhance:
                return out
            from workers.face_enhance import enhance_cartoon_face

            out = enhance_cartoon_face(
                out, scene_src, "animegan2", source_is_scene_prep=True
            )
            return _polish_animegan_scene(out, faces)
        finally:
            end_frame()

    def stylize_batch(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        if self.mode == "center_square":
            return [self.stylize(f) for f in frames]
        # For batch mode, use cached per-frame calls — batching and caching
        # are mutually exclusive (you can't batch-skip), and for this hardware
        # the cache savings (whole GPU call avoided) beat batch dispatch gains.
        from workers.face_cartoon_overlay import begin_frame, end_frame
        from workers.face_enhance import enhance_cartoon_face
        results = []
        for src in frames:
            faces = begin_frame(src)
            try:
                scene_src = _prepare_frame_for_animegan_scene(src)
                harsh_lighting = False
                if faces:
                    from workers.face_cartoon_overlay import _face_oval_mask
                    from workers.face_enhance import _face_has_harsh_lighting

                    _, face_hard = _face_oval_mask(src.shape[0], src.shape[1], faces[0], expand=1.08)
                    harsh_lighting = _face_has_harsh_lighting(scene_src, face_hard)
                scene_max_side = _scene_max_side_for_frame(
                    src, faces, apply_face_enhance=True, harsh_lighting=harsh_lighting
                )
                out = stylize_full_frame(
                    scene_src, self.model, self.device, max_side=scene_max_side
                )
                results.append(
                    _polish_animegan_scene(
                        enhance_cartoon_face(
                            out, scene_src, "animegan2", source_is_scene_prep=True
                        ),
                        faces,
                    )
                )
            finally:
                end_frame()
        return results


_stylizer: AnimeganStylizer | None = None


def _get_stylizer(pretrained: str | None = None) -> AnimeganStylizer:
    global _stylizer
    if _stylizer is None:
        _stylizer = AnimeganStylizer(pretrained)
    return _stylizer


def stylize_frame(bgr: np.ndarray, *args, **kwargs) -> np.ndarray:
    return _get_stylizer().stylize(bgr)


def stylize_batch(frames: list[np.ndarray], *args, **kwargs) -> list[np.ndarray]:
    return _get_stylizer().stylize_batch(frames)


def release_animegan_stylizer() -> None:
    global _stylizer
    _stylizer = None


def cartoonify_video_animegan(
    input_video: str,
    output_video: str,
    pretrained: str | None = None,
) -> str | None:
    reset_face_tracker()
    reset_animegan_frame_cache()

    if not REUSE_CARTOON_MODELS:
        release_animegan_stylizer()

    try:
        sty = _get_stylizer(pretrained)
    except Exception as exc:
        print(f"[ERROR] AnimeGANv2 load failed: {exc}")
        return None

    base        = os.path.splitext(output_video)[0]
    silent_path = base + "_silent.mp4"
    audio_path  = base + "_audio.aac"

    print("Extracting audio...")
    has_audio = extract_audio(input_video, audio_path)

    try:
        cap, writer, fps, width, height, total, _ = open_video_writer(
            input_video, silent_path
        )
    except OSError as exc:
        print(f"[ERROR] {exc}")
        return None

    print(f"Video {width}x{height} @ {fps:.1f} fps | {total} frames")

    frame_count  = 0
    batch_frames: list[np.ndarray] = []
    batch_size   = max(1, ANIMEGAN_BATCH_SIZE)
    if batch_size == 1 and torch_has_accelerator():
        batch_size = 2
    _t_start = time.time()

    def flush_batch() -> None:
        nonlocal frame_count
        if not batch_frames:
            return
        try:
            styled = sty.stylize_batch(batch_frames)
        except Exception as exc:
            print(f"  [WARN] Batch stylize failed ({str(exc)[:120]}); "
                  f"writing source frames unmodified for this batch.")
            styled = list(batch_frames)
        for f in styled:
            writer.write(f)
            frame_count += 1
            if frame_count % 30 == 0:
                pct = (frame_count / total * 100) if total > 0 else 0.0
                elapsed = time.time() - _t_start
                fps_real = frame_count / elapsed if elapsed > 0 else 0.0
                remaining = (total - frame_count) / fps_real if fps_real > 0 else 0.0
                eta_m, eta_s = divmod(int(remaining), 60)
                print(f"  Frame {frame_count}/{total}  ({pct:.1f}%)  "
                      f"{elapsed:.0f}s elapsed  ~{eta_m}m{eta_s:02d}s remaining  "
                      f"({fps_real:.2f} fps)")
        batch_frames.clear()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        batch_frames.append(frame)
        if len(batch_frames) >= batch_size:
            flush_batch()

    flush_batch()
    cap.release()
    writer.release()
    print(f"Processed {frame_count} frames")

    finalize_video(input_video, silent_path, audio_path, output_video, has_audio)
    print(f"Done -> {output_video}")
    return output_video
