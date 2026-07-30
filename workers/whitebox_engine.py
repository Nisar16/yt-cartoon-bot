"""
White-box Cartoonization (TensorFlow SavedModel).

Model: https://huggingface.co/sayakpaul/whitebox-cartoonizer
Requires: pip install tensorflow huggingface_hub

GPU inference: TensorFlow itself has no GPU backend on native Windows for
TF >= 2.11 (no CUDA, and the old tensorflow-directml-plugin is a
discontinued, Python-3.10-only project â€” not usable on modern
environments). Microsoft's actively maintained replacement for DirectML
acceleration is ONNX Runtime, so the SavedModel is converted to ONNX once
(cached on disk next to the model) and then executed via
onnxruntime-directml on the GPU. If either `tf2onnx`/`onnxruntime` isn't
installed, or conversion/session-creation fails for any reason, this
transparently falls back to the CPU TensorFlow path â€” same model, same
output, just slower.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import cv2
import numpy as np

from config.settings import (
    WHITEBOX_GPU_MAX_SIDE,
    WHITEBOX_MAX_SIDE,
    WHITEBOX_MODEL_DIR,
    WHITEBOX_ONNX_GPU_ENABLED,
    WHITEBOX_SCENE_INTERVAL,
)
from utils.ml_bootstrap import import_tensorflow
from workers.cartoon_common import (
    extract_audio,
    finalize_video,
    open_video_writer,
    round_to_multiple,
)

_model = None
_infer = None
_tf = None

_onnx_session = None
_onnx_input_name: str | None = None
_onnx_output_name: str | None = None
_onnx_unavailable = False
_ONNX_FILENAME = "whitebox_dml.onnx"

# See WHITEBOX_SCENE_INTERVAL in config/settings.py for the rationale â€”
# this cache lets pro/whitebox/hybrid skip the expensive CPU-only TF
# forward pass on most frames of static/talking-head footage.
_scene_cache_body: np.ndarray | None = None
_scene_cache_small: np.ndarray | None = None
_scene_cache_tick = 0
_SCENE_MOTION_THRESHOLD = 9.0

_HF_REPO = "sayakpaul/whitebox-cartoonizer"


def _ensure_tensorflow():
    global _tf
    if _tf is None:
        _tf = import_tensorflow()
    return _tf


def _download_model() -> str:
    os.makedirs(WHITEBOX_MODEL_DIR, exist_ok=True)
    marker = os.path.join(WHITEBOX_MODEL_DIR, ".ready")
    if os.path.isfile(os.path.join(WHITEBOX_MODEL_DIR, "saved_model.pb")):
        return WHITEBOX_MODEL_DIR

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Install huggingface_hub to auto-download White-box weights:\n"
            "  pip install huggingface_hub"
        ) from exc

    print(f"  Downloading White-box model -> {WHITEBOX_MODEL_DIR}...")
    path = snapshot_download(
        repo_id=_HF_REPO,
        local_dir=WHITEBOX_MODEL_DIR,
        local_dir_use_symlinks=False,
    )
    with open(marker, "w", encoding="utf-8") as f:
        f.write(path)
    return path


def load_whitebox():
    global _model, _infer
    if _infer is not None:
        return _infer

    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            tf = _ensure_tensorflow()
            for gpu in tf.config.list_physical_devices("GPU"):
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError:
                    pass

            model_dir = _download_model()
            print(f"  Loading White-box SavedModel from {model_dir}...")
            _model = tf.saved_model.load(model_dir)
            _infer = _model.signatures["serving_default"]
            print("  White-box Cartoonization ready")
            _try_enable_onnx_gpu(model_dir)
            return _infer
        except Exception as exc:
            last_exc = exc
            _model = None
            _infer = None
            if attempt < 3:
                print(
                    f"  White-box load attempt {attempt}/3 failed "
                    f"({str(exc)[:140]}), retrying..."
                )
                time.sleep(2.0 * attempt)

    raise RuntimeError("White-box model failed to load.") from last_exc


def _convert_to_onnx(model_dir: str) -> str | None:
    onnx_path = os.path.join(WHITEBOX_MODEL_DIR, _ONNX_FILENAME)
    if os.path.isfile(onnx_path) and os.path.getsize(onnx_path) > 4096:
        return onnx_path

    try:
        import tf2onnx  # noqa: F401 â€” presence check; invoked via CLI below for API stability
    except ImportError:
        return None

    print("  Converting White-box model to ONNX for GPU inference (one-time)...")
    try:
        result = subprocess.run(
            [
                sys.executable, "-m", "tf2onnx.convert",
                "--saved-model", model_dir,
                "--output", onnx_path,
                "--opset", "13",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.stdout:
            print(f"  {result.stdout.strip()[-300:]}")
        return onnx_path
    except Exception as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        print(f"  [WARN] White-box -> ONNX conversion failed ({str(detail)[:300]}); "
              f"staying on CPU TensorFlow.")
        if os.path.isfile(onnx_path):
            try:
                os.remove(onnx_path)
            except OSError:
                pass
        return None


def _try_enable_onnx_gpu(model_dir: str) -> None:
    """
    Best-effort: get White-box running on the GPU via ONNX Runtime's
    DirectML execution provider instead of CPU TensorFlow. Any failure
    anywhere in this path (missing packages, conversion error, DirectML
    unavailable) just leaves `_onnx_session` as None, and
    stylize_frame_whitebox keeps using the already-working TF path â€” this
    function is purely additive, never load-bearing.
    """
    global _onnx_session, _onnx_input_name, _onnx_output_name, _onnx_unavailable
    if _onnx_unavailable or _onnx_session is not None:
        return
    if not WHITEBOX_ONNX_GPU_ENABLED:
        print("  [INFO] WHITEBOX_ONNX_GPU_ENABLED=false; White-box stays on CPU TensorFlow.")
        _onnx_unavailable = True
        return

    try:
        import onnxruntime as ort
    except ImportError:
        print("  [INFO] onnxruntime-directml not installed; White-box stays on CPU. "
              "For GPU acceleration: pip install tf2onnx onnxruntime-directml")
        _onnx_unavailable = True
        return

    onnx_path = _convert_to_onnx(model_dir)
    if onnx_path is None:
        _onnx_unavailable = True
        return

    available = ort.get_available_providers()
    providers = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in available]
    if "DmlExecutionProvider" not in providers:
        print("  [INFO] onnxruntime DirectML provider not available; White-box stays on CPU TensorFlow.")
        _onnx_unavailable = True
        return

    try:
        # AnimeGAN (PyTorch-DirectML) already holds its own GPU memory pool
        # for the whole run; ONNX Runtime's default arena strategy
        # over-allocates (rounds up to the next power of two) and keeps
        # that reserved for the process lifetime. On shared/limited VRAM
        # (integrated AMD/Intel GPUs) the two pools together can exceed
        # what's available, corrupting the DirectML device for *both*
        # runtimes. Requesting only what's actually needed keeps the
        # combined footprint much smaller at a negligible speed cost.
        sess_opts = ort.SessionOptions()
        sess_opts.enable_mem_pattern = False
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.add_session_config_entry("session.arena_extend_strategy", "kSameAsRequested")
        session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
        # Cheap warmup call at a realistic (multiple-of-8) size â€” surfaces
        # any op-support/shape problems now, at load time, rather than on
        # the first real video frame. A genuine runtime failure on real
        # frames is still caught and falls back per-call (see
        # stylize_frame_whitebox), this is just an early, cheap sanity check.
        dummy = np.zeros((1, 256, 256, 3), dtype=np.float32)
        in_name = session.get_inputs()[0].name
        out_name = session.get_outputs()[0].name
        session.run([out_name], {in_name: dummy})
    except Exception as exc:
        print(f"  [WARN] ONNX Runtime DirectML session failed ({str(exc)[:200]}); "
              f"staying on CPU TensorFlow.")
        _onnx_unavailable = True
        return

    active = session.get_providers()[0] if session.get_providers() else "unknown"
    print(f"  White-box accelerated via ONNX Runtime ({active})")
    _onnx_input_name = in_name
    _onnx_output_name = out_name
    _onnx_session = session


def _resize_crop(bgr: np.ndarray, short_edge: int) -> tuple[np.ndarray, int, int]:
    h, w = bgr.shape[:2]
    if h < w:
        nh = short_edge
        nw = int(w * short_edge / h)
    else:
        nw = short_edge
        nh = int(h * short_edge / w)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    nh8 = resized.shape[0] - resized.shape[0] % 8
    nw8 = resized.shape[1] - resized.shape[1] % 8
    cropped = resized[:nh8, :nw8]
    return cropped, w, h


def _run_onnx(inp: np.ndarray) -> np.ndarray | None:
    """Returns the raw [-1, 1]-range network output via ONNX Runtime
    DirectML, or None if it's unavailable/fails (caller falls back to TF).
    A runtime failure here (as opposed to the load-time warmup check)
    permanently disables the ONNX path for the rest of the process â€” no
    point retrying a broken session on every subsequent frame."""
    global _onnx_session, _onnx_unavailable
    if _onnx_session is None:
        return None
    try:
        return _onnx_session.run([_onnx_output_name], {_onnx_input_name: inp})[0][0]
    except Exception as exc:
        print(f"  [WARN] ONNX Runtime inference failed mid-video ({str(exc)[:200]}); "
              f"falling back to CPU TensorFlow for the rest of this run.")
        _onnx_session = None
        _onnx_unavailable = True
        return None


def stylize_frame_whitebox(
    bgr: np.ndarray,
    infer_fn,
    max_side: int | None = None,
    *,
    apply_face_enhance: bool = True,
) -> np.ndarray:
    max_side = max_side or WHITEBOX_MAX_SIDE
    # The GPU (ONNX/DirectML) path uses a smaller working resolution than
    # the CPU path â€” see WHITEBOX_GPU_MAX_SIDE in config/settings.py for
    # why. Decided up front so we resize once, at whichever resolution the
    # path we're about to take actually needs.
    if _onnx_session is not None:
        max_side = min(max_side, WHITEBOX_GPU_MAX_SIDE)
    short    = min(max_side, round_to_multiple(min(bgr.shape[:2]), 8))
    cropped, orig_w, orig_h = _resize_crop(bgr, short)

    inp = cropped.astype(np.float32) / 127.5 - 1.0
    inp = np.expand_dims(inp, axis=0)

    raw = _run_onnx(inp)
    if raw is None:
        tf = _ensure_tensorflow()
        raw = infer_fn(tf.constant(inp))["final_output:0"][0].numpy()

    out = (raw + 1.0) * 127.5
    out = np.clip(out, 0, 255).astype(np.uint8)

    if out.shape[1] != orig_w or out.shape[0] != orig_h:
        out = cv2.resize(out, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
        blur = cv2.GaussianBlur(out, (0, 0), 0.9)
        out = np.clip(cv2.addWeighted(out, 1.35, blur, -0.35, 0), 0, 255).astype(np.uint8)

    if apply_face_enhance:
        from workers.face_enhance import enhance_cartoon_face

        return enhance_cartoon_face(out, bgr, "whitebox")
    return out


def reset_whitebox_scene_cache() -> None:
    """Call once per clip before a fresh render loop starts, so a cached
    scene frame from a previous clip can never bleed into the next one."""
    global _scene_cache_body, _scene_cache_small, _scene_cache_tick
    _scene_cache_body = None
    _scene_cache_small = None
    _scene_cache_tick = 0


def stylize_frame_whitebox_cached(
    bgr: np.ndarray, infer_fn, max_side: int | None = None
) -> np.ndarray:
    """
    Same scene output as stylize_frame_whitebox(..., apply_face_enhance=False),
    but reuses the last stylized frame for up to WHITEBOX_SCENE_INTERVAL - 1
    frames instead of rerunning the full (CPU-only, GPU-less on native
    Windows) network every frame. See WHITEBOX_SCENE_INTERVAL in
    config/settings.py for the full rationale. A cheap downsampled
    grayscale-diff motion check forces an immediate fresh pass on real
    camera motion or a hard cut, so this only ever skips work on frames
    that are genuinely near-identical to the last stylized one.
    """
    global _scene_cache_body, _scene_cache_small, _scene_cache_tick
    _scene_cache_tick += 1

    small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
    moved = (
        _scene_cache_small is None
        or _scene_cache_small.shape != small.shape
        or float(np.mean(np.abs(small - _scene_cache_small))) > _SCENE_MOTION_THRESHOLD
    )
    stale_size = _scene_cache_body is None or _scene_cache_body.shape[:2] != bgr.shape[:2]
    due = (
        moved
        or stale_size
        or _scene_cache_tick % max(1, WHITEBOX_SCENE_INTERVAL) == 0
    )
    if not due:
        return _scene_cache_body

    body = stylize_frame_whitebox(bgr, infer_fn, max_side, apply_face_enhance=False)
    _scene_cache_body = body
    _scene_cache_small = small
    return body


def cartoonify_video_whitebox(input_video: str, output_video: str) -> str | None:
    try:
        infer_fn = load_whitebox()
    except Exception as exc:
        print(f"[ERROR] White-box load failed: {exc}")
        return None

    reset_whitebox_scene_cache()

    base        = os.path.splitext(output_video)[0]
    silent_path = base + "_silent.mp4"
    audio_path  = base + "_audio.wav"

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
    print("White-box Cartoonization...")

    from workers.face_enhance import enhance_cartoon_face

    frame_count = 0
    _t_start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        scene = stylize_frame_whitebox_cached(frame, infer_fn)
        writer.write(enhance_cartoon_face(scene, frame, "whitebox"))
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

    cap.release()
    writer.release()
    print(f"Processed {frame_count} frames")

    finalize_video(input_video, silent_path, audio_path, output_video, has_audio)
    print(f"Done -> {output_video}")
    return output_video
