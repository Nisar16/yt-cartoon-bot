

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
    ANIMEGAN_MAX_SIDE,
    ANIMEGAN_MODE,
    ANIMEGAN_PRETRAINED,
    ANIMEGAN_SCENE_INTERVAL,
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
# DirectML consumer â€” e.g. the White-box ONNX session â€” corrupting the
# shared device, etc.). Once tripped, every subsequent call runs on CPU
# instead of retrying a GPU that has already proven unreliable this
# process â€” a single bad frame should degrade to "slower" for the rest of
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
    # Load on CPU first â€” DirectML breaks when map_location is a device object.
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
        # tensor that can't be moved to CPU) â€” treat it the same way.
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


_scene_clahe_clip: float | None = None
_scene_clahe: cv2.CLAHE | None = None


def _prepare_frame_for_animegan_scene(
    bgr: np.ndarray,
    *,
    clahe_clip: float | None = None,
    gamma: float | None = None,
) -> np.ndarray:
    """Mild global lighting + optional face-region shadow lift before paprika.

    Heavy full-frame CLAHE washes walls while cheek shadows stay harsh.
    Prefer FACE_REGION_PRELIFT for faces; keep scene CLAHE low.
    """
    try:
        from config.settings import ANIMEGAN_SCENE_CLAHE, ANIMEGAN_SCENE_GAMMA

        if clahe_clip is None:
            clahe_clip = float(ANIMEGAN_SCENE_CLAHE)
        if gamma is None:
            gamma = float(ANIMEGAN_SCENE_GAMMA)
    except Exception:
        if clahe_clip is None:
            clahe_clip = 0.9
        if gamma is None:
            gamma = 1.05

    out = bgr
    if clahe_clip is not None and float(clahe_clip) > 0:
        global _scene_clahe_clip, _scene_clahe
        clip = float(clahe_clip)
        if _scene_clahe is None or _scene_clahe_clip != clip:
            _scene_clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
            _scene_clahe_clip = clip
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = _scene_clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    g = float(gamma or 1.0)
    if abs(g - 1.0) > 0.02:
        inv = 1.0 / max(0.05, g)
        table = np.array(
            [((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8
        )
        out = cv2.LUT(out, table)

    try:
        from config.settings import FACE_REGION_PRELIFT

        if FACE_REGION_PRELIFT:
            out = _prelift_face_regions(out)
    except Exception:
        pass
    return out


def _prelift_face_regions(bgr: np.ndarray) -> np.ndarray:
    """Apply fix_face_lighting inside soft face ovals on the full frame."""
    try:
        from workers.face_cartoon_overlay import _face_oval_mask, detect_all_faces
        from workers.face_restore import fix_face_lighting
    except Exception:
        return bgr

    faces = detect_all_faces(bgr)
    if not faces:
        return bgr

    h, w = bgr.shape[:2]
    out = bgr.copy()
    for lm in faces:
        soft, hard = _face_oval_mask(h, w, lm, expand=1.12)
        if hard.max() == 0:
            continue
        ys, xs = np.where(hard > 0)
        if len(xs) < 40:
            continue
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        pad_x = int((x2 - x1) * 0.12)
        pad_y = int((y2 - y1) * 0.15)
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = out[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        lifted = fix_face_lighting(crop)
        mask = soft[y1:y2, x1:x2].astype(np.float32) / 255.0
        if mask.shape[:2] != lifted.shape[:2]:
            continue
        a3 = mask[..., None]
        blended = (
            crop.astype(np.float32) * (1.0 - a3)
            + lifted.astype(np.float32) * a3
        )
        out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out




def _estimate_face_yaw_deg(lm: dict) -> float:
    """Rough yaw from nose/ears (with profile fallbacks) — geometry only."""
    import math

    nose = lm.get(1) or lm.get(4)
    l_ear, r_ear = lm.get(234), lm.get(454)
    xs = [p[0] for p in lm.values()] if lm else []
    ys = [p[1] for p in lm.values()] if lm else []
    face_w = float(max(xs) - min(xs)) if xs else 0.0
    face_h = float(max(ys) - min(ys)) if ys else 0.0

    # Stacked ears (same x, large dy) = classic side-profile landmark failure mode.
    if l_ear and r_ear and face_h > 1.0:
        ear_dx = abs(float(r_ear[0]) - float(l_ear[0]))
        ear_dy = abs(float(r_ear[1]) - float(l_ear[1]))
        if ear_dx < max(6.0, face_w * 0.08) and ear_dy > max(20.0, face_h * 0.25):
            if nose is not None and face_w > 1.0:
                mid_x = (max(xs) + min(xs)) / 2.0
                return -40.0 if float(nose[0]) < mid_x else 40.0
            return 40.0

    if nose and l_ear and r_ear:
        ear_w = abs(float(r_ear[0]) - float(l_ear[0]))
        if ear_w >= 1.0:
            mid_x = (float(l_ear[0]) + float(r_ear[0])) / 2.0
            ratio = (float(nose[0]) - mid_x) / (ear_w / 2.0)
            yaw = math.degrees(math.asin(max(-1.0, min(1.0, ratio))))
            left_d = abs(float(nose[0]) - float(l_ear[0]))
            right_d = abs(float(nose[0]) - float(r_ear[0]))
            asym = max(left_d, right_d) / max(min(left_d, right_d), 1e-6)
            if asym > 2.2 and abs(yaw) < 28.0:
                yaw = 40.0 if left_d > right_d else -40.0
            return yaw

    if nose is None or face_w < 1.0:
        return 0.0
    mid_x = (max(xs) + min(xs)) / 2.0
    ratio = (float(nose[0]) - mid_x) / (face_w / 2.0)
    return math.degrees(math.asin(max(-1.0, min(1.0, ratio)))) * 1.35


def _side_fullframe_fix_enabled() -> tuple[bool, float, float]:
    """No-paste side fix knobs. Separate from the old crop-paste side path."""
    try:
        from config.settings import (
            FACE_SIDE_FULLFRAME_FIX,
            FACE_SIDE_MAX_YAW,
            FACE_SIDE_MIN_YAW,
        )

        return (
            bool(FACE_SIDE_FULLFRAME_FIX),
            float(FACE_SIDE_MIN_YAW),
            float(FACE_SIDE_MAX_YAW),
        )
    except Exception:
        return True, 28.0, 56.0


def deflate_fullframe_face_chalk(styled: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Tone-correct chalk + side-profile mud in full-frame paprika (no paste).

    Same cartoon pixels only — never pastes a second face layer. On angled
    heads (yaw band) uses a stronger chalk/mud pull inside a profile-aware oval.
    """
    if styled is None or styled.size == 0:
        return styled
    try:
        from workers.face_cartoon_overlay import (
            _face_oval_mask,
            begin_frame,
            detect_all_faces,
        )
    except Exception:
        return styled
    try:
        begin_frame(source)
        faces = detect_all_faces(source)
    except Exception:
        faces = []
    if not faces:
        return styled

    side_on, yaw_min, yaw_max = _side_fullframe_fix_enabled()
    out = styled
    h, w = out.shape[:2]
    for lm in faces:
        yaw = abs(_estimate_face_yaw_deg(lm))
        is_side = side_on and (yaw >= max(18.0, yaw_min - 6.0))
        expand = 1.16 if is_side else 1.10
        try:
            from workers.face_prelift import profile_aware_oval_mask

            soft, hard = profile_aware_oval_mask(h, w, lm, expand=expand)
        except Exception:
            soft, hard = _face_oval_mask(h, w, lm, expand=expand)
        sel = hard > 127
        if int(sel.sum()) < 60:
            continue

        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[:, :, 0]
        a = lab[:, :, 1]
        b = lab[:, :, 2]
        face_L = L[sel]
        med = float(np.percentile(face_L, 55))
        p25 = float(np.percentile(face_L, 25))
        p90 = float(np.percentile(face_L, 90))
        chroma = np.hypot(a - 128.0, b - 128.0)
        face_chroma = float(np.median(chroma[sel]))
        alpha = soft.astype(np.float32) / 255.0

        # --- chalk / white polygon pull (stronger on side profiles) ---
        chalk_thr = max(148.0 if is_side else 155.0, med + (16.0 if is_side else 22.0))
        chalk = sel & (L > chalk_thr) & (chroma < max(20.0, face_chroma * 0.90))
        if not chalk.any() and p90 > (160.0 if is_side else 170.0):
            chalk = sel & (L > max(158.0, p90 - 10.0))
        chalk_amt = 0.92 if is_side else 0.85
        if chalk.any():
            pull = np.clip((L - (med + 10.0)) / 36.0, 0.0, 1.0) * alpha
            pull = pull * chalk.astype(np.float32)
            target = float(np.clip(med + (6.0 if is_side else 8.0), 108.0, 148.0))
            L = L * (1.0 - pull * chalk_amt) + target * (pull * chalk_amt)
            a = a + (134.0 - a) * pull * (0.45 if is_side else 0.35)
            b = b + (138.0 - b) * pull * (0.45 if is_side else 0.35)

        # --- charcoal / muddy cheek lift (side profiles mainly) ---
        if is_side or p25 < 95.0:
            mud_thr = 108.0 if is_side else 95.0
            mud = sel & (L < mud_thr)
            if mud.any():
                mud_target = float(np.clip(med + (4.0 if is_side else 2.0), 112.0, 142.0))
                depth = np.clip((mud_thr - L) / 50.0, 0.0, 1.0) * alpha
                depth = depth * mud.astype(np.float32)
                depth = cv2.GaussianBlur(depth, (0, 0), 5.0 if is_side else 3.5)
                amt = 0.78 if is_side else 0.55
                L = L * (1.0 - depth * amt) + mud_target * (depth * amt)
                # keep a bit of warm chroma so lifted mud doesn't go grey
                a = a + (132.0 - a) * depth * 0.25
                b = b + (136.0 - b) * depth * 0.28

        # --- mild edge halo kill on side silhouettes (white fringe) ---
        if is_side:
            edge = cv2.morphologyEx(hard, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
            fringe = (edge > 0) & (L > 170.0) & (chroma < 22.0)
            if fringe.any():
                ring = alpha * fringe.astype(np.float32) * 0.65
                L = L * (1.0 - ring) + med * ring

        lab[:, :, 0] = np.clip(L, 0, 255)
        lab[:, :, 1] = np.clip(a, 0, 255)
        lab[:, :, 2] = np.clip(b, 0, 255)
        out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out



def repair_fullframe_faces(styled: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Global post-paprika face clarity by shot type — never pastes a face.

    Editor rules (any video):
      - Keep one full-frame cartoon (no oval sticker).
      - Side / three-quarter: lift charcoal mud + chalk + fringe.
      - Far / group: gentle midtone lift + light unsharp inside ovals only.
      - Close frontal: chalk + mild mud only.
    """
    try:
        from config.settings import FACE_FULLFRAME_CLARITY
        if not FACE_FULLFRAME_CLARITY:
            return deflate_fullframe_face_chalk(styled, source)
    except Exception:
        pass

    if styled is None or styled.size == 0:
        return styled
    try:
        from workers.face_cartoon_overlay import (
            _face_oval_mask,
            begin_frame,
            detect_all_faces,
        )
    except Exception:
        return styled
    try:
        begin_frame(source)
        faces = detect_all_faces(source)
    except Exception:
        faces = []
    if not faces:
        return styled

    # Shot classification from geometry only.
    scales = []
    yaws = []
    for lm in faces:
        xs = [p[0] for p in lm.values()]
        ys = [p[1] for p in lm.values()]
        if not xs:
            continue
        side = float(max(max(xs) - min(xs), max(ys) - min(ys)))
        scales.append(side / float(min(styled.shape[0], styled.shape[1])))
        yaws.append(abs(_estimate_face_yaw_deg(lm)))
    if not scales:
        return deflate_fullframe_face_chalk(styled, source)

    n = len(scales)
    max_scale = max(scales)
    group = n >= 3 or (n >= 2 and max_scale < 0.30)
    far_shot = max_scale < 0.18 or group
    side_shot = any(y >= 22.0 for y in yaws)

    # Always run chalk path first (also does side mud when yaw in band).
    # Temporarily widen side band by treating extreme yaw as side via estimator.
    out = deflate_fullframe_face_chalk(styled, source)

    h, w = out.shape[:2]
    for i, lm in enumerate(faces):
        yaw = yaws[i] if i < len(yaws) else 0.0
        scale = scales[i] if i < len(scales) else 0.0
        is_side = yaw >= 22.0
        is_far = scale < 0.18 or (group and scale < 0.28)
        expand = 1.14 if is_side else (1.08 if is_far else 1.10)
        try:
            from workers.face_prelift import profile_aware_oval_mask

            soft, hard = profile_aware_oval_mask(h, w, lm, expand=expand)
        except Exception:
            soft, hard = _face_oval_mask(h, w, lm, expand=expand)
        sel = hard > 127
        if int(sel.sum()) < 40:
            continue
        alpha = soft.astype(np.float32) / 255.0
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[:, :, 0]
        a = lab[:, :, 1]
        b = lab[:, :, 2]
        face_L = L[sel]
        med = float(np.percentile(face_L, 55))
        p30 = float(np.percentile(face_L, 30))

        # Universal mud lift — audit showed ~all faces muddy after paprika.
        mud_thr = 115.0 if (is_side or is_far) else 105.0
        mud = sel & (L < mud_thr)
        if mud.any():
            target = float(np.clip(med + (8.0 if is_far else 5.0), 118.0, 148.0))
            depth = np.clip((mud_thr - L) / 55.0, 0.0, 1.0) * alpha
            depth = depth * mud.astype(np.float32)
            depth = cv2.GaussianBlur(depth, (0, 0), 6.0 if is_side else 4.0)
            amt = 0.88 if is_side else (0.80 if is_far else 0.70)
            L = L * (1.0 - depth * amt) + target * (depth * amt)
            a = a + (133.0 - a) * depth * 0.30
            b = b + (137.0 - b) * depth * 0.32

        # Far/group: tiny unsharp inside oval so features don't vanish.
        if is_far or group:
            lab[:, :, 0] = np.clip(L, 0, 255)
            lab[:, :, 1] = np.clip(a, 0, 255)
            lab[:, :, 2] = np.clip(b, 0, 255)
            tmp = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
            blur = cv2.GaussianBlur(tmp, (0, 0), 1.2)
            sharp = cv2.addWeighted(tmp, 1.35, blur, -0.35, 0)
            a3 = alpha[..., None]
            out = np.clip(
                out.astype(np.float32) * (1.0 - a3) + sharp.astype(np.float32) * a3,
                0,
                255,
            ).astype(np.uint8)
            continue

        # Side close: extra midtone open if still crushed.
        if is_side and p30 < 100.0:
            lift = np.clip((105.0 - L) / 40.0, 0.0, 1.0) * alpha * 0.45
            L = np.clip(L + lift * 18.0, 0, 255)

        lab[:, :, 0] = np.clip(L, 0, 255)
        lab[:, :, 1] = np.clip(a, 0, 255)
        lab[:, :, 2] = np.clip(b, 0, 255)
        out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    return out


def _scene_max_side_for_frame(
    bgr: np.ndarray,
    faces: list | None = None,
    *,
    apply_face_enhance: bool = False,
) -> int:
    """Pick scene resolution from shot type (global, any video).

    Close/solo faces → higher side. Wide group / many small faces → even
    higher so far faces keep a little structure without any crop-paste.
    """
    base = int(ANIMEGAN_MAX_SIDE)
    try:
        from config.settings import (
            ANIMEGAN_FACE_HEAVY_FRAC,
            ANIMEGAN_SCENE_MAX_SIDE_FACE,
            ANIMEGAN_SCENE_MAX_SIDE_GROUP,
        )
        hi = int(ANIMEGAN_SCENE_MAX_SIDE_FACE)
        group_hi = int(ANIMEGAN_SCENE_MAX_SIDE_GROUP)
    except Exception:
        return base

    if not faces:
        return base
    h, w = bgr.shape[:2]
    area = float(max(h * w, 1))
    scales = []
    for lm in faces:
        xs = [p[0] for p in lm.values()]
        ys = [p[1] for p in lm.values()]
        if not xs:
            continue
        side = float(max(max(xs) - min(xs), max(ys) - min(ys)))
        scales.append(side / float(min(h, w)))
        frac = (max(xs) - min(xs)) * (max(ys) - min(ys)) / area
        if frac >= float(ANIMEGAN_FACE_HEAVY_FRAC):
            hi = max(hi, int(ANIMEGAN_SCENE_MAX_SIDE_FACE))
    if not scales:
        return base
    # Group / far: bump resolution so paprika has more pixels per face.
    if len(scales) >= 3 or (len(scales) >= 2 and max(scales) < 0.28):
        return max(base, group_hi, hi)
    if max(scales) >= 0.17 or any(
        (max(p[0] for p in lm.values()) - min(p[0] for p in lm.values()))
        * (max(p[1] for p in lm.values()) - min(p[1] for p in lm.values()))
        / area
        >= float(ANIMEGAN_FACE_HEAVY_FRAC)
        for lm in faces
        if lm
    ):
        return max(base, hi)
    if max(scales) < 0.17:
        return max(base, group_hi)
    return base


def stylize_full_frame(
    bgr: np.ndarray,
    model: Generator,
    device: torch.device,
    max_side: int | None = None,
) -> np.ndarray:
    """One model, whole frame â€” no seams."""
    if _gpu_broken:
        device = torch.device("cpu")
    # Normalize lighting before paprika so dark podcast frames don't charcoal.
    bgr = _prepare_frame_for_animegan_scene(bgr)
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
# near-identical â€” reusing the last stylized result when motion is low
# gives a direct ANIMEGAN_SCENE_INTERVALÃ— speedup (e.g. 3Ã— = ~150 ms/frame
# effective) without any perceptible quality change, because the difference
# between cartoon frame N and N+1 is invisible at that cadence.
# Motion is detected from a tiny 64Ã—36 downsampled grayscale diff â€” fast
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
    Face enhancement is NOT applied here â€” the caller is responsible for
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
    """Batch full-frame stylize â€” faster on GPU when batch_size > 1."""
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
    """Run AnimeGAN on a face/head crop only â€” much faster than full-frame."""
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


class AnimeganStylizer:
    def __init__(self, pretrained: str | None = None) -> None:
        self.device = get_device()
        self.mode   = (ANIMEGAN_MODE or "full_frame").strip().lower()
        self.model  = load_generator(pretrained)
        print(f"  AnimeGAN mode={self.mode} weights={pretrained or ANIMEGAN_PRETRAINED}")

    def stylize(self, bgr: np.ndarray, *, apply_face_enhance: bool = True) -> np.ndarray:
        if self.mode == "center_square":
            out = stylize_center_square(bgr, self.model, self.device)
        else:
            # Use cached version â€” saves GPU call on static/talking-head frames.
            # Face enhance always runs on top with the current source frame so
            # faces are never stale even when the background is cached.
            try:
                from workers.face_cartoon_overlay import begin_frame, detect_all_faces

                begin_frame(bgr)
                faces = detect_all_faces(bgr)
            except Exception:
                faces = []
            max_side = _scene_max_side_for_frame(bgr, faces)
            out = stylize_full_frame_cached(bgr, self.model, self.device, max_side=max_side)
            out = repair_fullframe_faces(out, bgr)
        if not apply_face_enhance:
            return out
        from workers.face_cartoon_overlay import begin_frame, end_frame
        from workers.face_enhance import enhance_cartoon_face

        faces = begin_frame(bgr)
        try:
            enhanced = enhance_cartoon_face(out, bgr, "animegan2")
            return _maybe_style_harmonize(enhanced, faces)
        finally:
            end_frame()

    def stylize_batch(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        if self.mode == "center_square":
            return [self.stylize(f) for f in frames]
        # For batch mode, use cached per-frame calls â€” batching and caching
        # are mutually exclusive (you can't batch-skip), and for this hardware
        # the cache savings (whole GPU call avoided) beat batch dispatch gains.
        from workers.face_cartoon_overlay import begin_frame, end_frame
        from workers.face_enhance import enhance_cartoon_face
        results = []
        for src in frames:
            out = stylize_full_frame_cached(src, self.model, self.device)
            faces = begin_frame(src)
            try:
                enhanced = enhance_cartoon_face(out, src, "animegan2")
                results.append(_maybe_style_harmonize(enhanced, faces))
            finally:
                end_frame()
        return results


def _maybe_style_harmonize(bgr, faces):
    """Optional post-face polish. Off by default — full harmonizer can mush faces."""
    try:
        from config.settings import STYLE_HARMONIZER_ENABLED
    except Exception:
        return bgr
    if not STYLE_HARMONIZER_ENABLED or not faces:
        return bgr
    try:
        from workers.style_harmonizer import harmonize_animegan_frame

        return harmonize_animegan_frame(bgr, faces)
    except Exception as exc:
        print(f"  [WARN] style_harmonizer skipped ({str(exc)[:120]})")
        return bgr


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
    audio_path  = base + "_audio.wav"

    print("Extracting audio...")
    has_audio = extract_audio(input_video, audio_path)
    if os.path.exists(audio_path):
        print("Audio size:", os.path.getsize(audio_path))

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
