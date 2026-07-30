"""
Blind face restoration before cartoon stylize.

Preferred path on this machine: ONNX via onnxruntime-directml
(no basicsr/gfpgan pip stack).

Methods:
  - off / false  — identity (lighting fix may still run)
  - opencv       — mild unsharp (safe, limited)
  - codeformer   — CodeFormer ONNX (better side-profile structure)
  - gfpgan       — GFPGANv1.4 ONNX (DirectML/CPU)
  - realesrgan   — Real-ESRGAN x2/x4 ONNX on the face crop
  - auto         — codeformer → gfpgan → opencv
"""

from __future__ import annotations

import os
from typing import Any, Optional

import cv2
import numpy as np

from config.settings import STORAGE_DIR

_GFPGAN_DIR = os.path.join(STORAGE_DIR, "models", "gfpgan")
_GFPGAN_ONNX = os.path.join(_GFPGAN_DIR, "GFPGANv1.4.fp16.onnx")
_GFPGAN_REPO = "netrunner-exe/Face-Upscalers-onnx"
_GFPGAN_FILE = "GFPGANv1.4.fp16.onnx"

_CODEFORMER_DIR = os.path.join(STORAGE_DIR, "models", "codeformer")
_CODEFORMER_ONNX = os.path.join(_CODEFORMER_DIR, "codeformer.onnx")
# Public ONNX mirrors (first hit wins). Place a file manually if downloads fail.
_CODEFORMER_HF = (
    ("Oil3/faster_codeformer_onnx", "codeformer.onnx"),
    ("Oil3/faster_codeformer_onnx", "codeformer_fp16.onnx"),
)

_ESRGAN_DIR = os.path.join(STORAGE_DIR, "models", "realesrgan")
_ESRGAN_ONNX = os.path.join(_ESRGAN_DIR, "RealESRGAN_x2plus.onnx")
# Lightweight publicly mirrored x2 model (falls back gracefully if missing)
_ESRGAN_URLS = (
    # Hugging Face mirror used by many face-upscale toolkits
    "https://huggingface.co/qualcomm/Real-ESRGAN-x4plus/resolve/main/RealESRGAN_x4plus.onnx",
)

_gfpgan_session = None
_gfpgan_failed = False
_gfpgan_meta: dict[str, Any] = {}
_codeformer_session = None
_codeformer_failed = False
_codeformer_meta: dict[str, Any] = {}
_esrgan_session = None
_esrgan_failed = False
_esrgan_meta: dict[str, Any] = {}
_announced = False


def _announce(method: str) -> None:
    global _announced
    if _announced:
        return
    print(f"  Face restore: {method}")
    _announced = True


def reset_face_restore() -> None:
    global _gfpgan_session, _gfpgan_failed, _gfpgan_meta
    global _codeformer_session, _codeformer_failed, _codeformer_meta
    global _esrgan_session, _esrgan_failed, _esrgan_meta, _announced
    _gfpgan_session = None
    _gfpgan_failed = False
    _gfpgan_meta = {}
    _codeformer_session = None
    _codeformer_failed = False
    _codeformer_meta = {}
    _esrgan_session = None
    _esrgan_failed = False
    _esrgan_meta = {}
    _announced = False


def fix_face_lighting(
    face_crop: np.ndarray,
    *,
    clahe_clip: float | None = None,
    gamma: float | None = None,
) -> np.ndarray:
    """
    Lift one-sided studio shadows on a face crop before restore/stylize.

    AnimeGAN reads deep cheek shadows as black paint — CLAHE on L + mild
    gamma keeps side-profile structure without bleaching the lit side.
    """
    if face_crop is None or face_crop.size == 0:
        return face_crop
    try:
        from config.settings import FACE_LIGHTING_CLAHE, FACE_LIGHTING_GAMMA

        if clahe_clip is None:
            clahe_clip = float(FACE_LIGHTING_CLAHE)
        if gamma is None:
            gamma = float(FACE_LIGHTING_GAMMA)
    except Exception:
        if clahe_clip is None:
            clahe_clip = 2.0
        if gamma is None:
            gamma = 1.2

    out = face_crop
    if clahe_clip and float(clahe_clip) > 0:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip), tileGridSize=(8, 8)
        )
        limg = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
        out = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    g = float(gamma or 1.0)
    if abs(g - 1.0) > 0.02:
        inv = 1.0 / max(0.05, g)
        table = np.array(
            [((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8
        )
        out = cv2.LUT(out, table)
    return out


def _ort_session(model_path: str):
    import onnxruntime as ort

    providers = []
    avail = ort.get_available_providers()
    if "DmlExecutionProvider" in avail:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)


def _ensure_gfpgan_onnx() -> Optional[str]:
    if os.path.isfile(_GFPGAN_ONNX) and os.path.getsize(_GFPGAN_ONNX) > 1_000_000:
        return _GFPGAN_ONNX
    os.makedirs(_GFPGAN_DIR, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        print(f"  Downloading GFPGAN ONNX ({_GFPGAN_FILE}) — one-time...")
        path = hf_hub_download(
            repo_id=_GFPGAN_REPO,
            filename=_GFPGAN_FILE,
            local_dir=_GFPGAN_DIR,
            local_dir_use_symlinks=False,
        )
        # hf may nest; normalize to expected path
        if os.path.abspath(path) != os.path.abspath(_GFPGAN_ONNX):
            import shutil

            shutil.copy2(path, _GFPGAN_ONNX)
        return _GFPGAN_ONNX if os.path.isfile(_GFPGAN_ONNX) else path
    except Exception as exc:
        print(f"  [WARN] GFPGAN ONNX download failed: {exc}")
        return None


def _get_gfpgan_session():
    global _gfpgan_session, _gfpgan_failed, _gfpgan_meta
    if _gfpgan_failed:
        return None
    if _gfpgan_session is not None:
        return _gfpgan_session
    path = _ensure_gfpgan_onnx()
    if not path:
        _gfpgan_failed = True
        return None
    try:
        sess = _ort_session(path)
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]
        shape = list(inp.shape)
        # Expect NCHW with spatial 512
        side = 512
        for dim in shape:
            if isinstance(dim, int) and dim >= 64:
                side = dim
        _gfpgan_meta = {
            "input_name": inp.name,
            "output_name": out.name,
            "side": int(side) if isinstance(side, int) else 512,
        }
        _gfpgan_session = sess
        return sess
    except Exception as exc:
        print(f"  [WARN] GFPGAN ONNX load failed: {exc}")
        _gfpgan_failed = True
        return None


def _gfpgan_restore(bgr: np.ndarray, strength: float) -> Optional[np.ndarray]:
    sess = _get_gfpgan_session()
    if sess is None:
        return None
    side = int(_gfpgan_meta.get("side") or 512)
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_CUBIC)
    # Inspect expected dtype (fp16 export needs float16 tensors)
    try:
        expected = str(sess.get_inputs()[0].type)  # e.g. tensor(float16)
    except Exception:
        expected = "tensor(float)"
    use_fp16 = "float16" in expected.lower()
    dtype = np.float16 if use_fp16 else np.float32

    # Common GFPGAN ONNX convention: RGB NCHW in [-1, 1]
    x = resized.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.transpose(x, (2, 0, 1))[None, ...].astype(dtype)
    try:
        y = sess.run(
            [_gfpgan_meta["output_name"]],
            {_gfpgan_meta["input_name"]: x},
        )[0]
    except Exception as exc:
        # Some exports expect [0,1]
        try:
            x01 = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            x01 = x01.astype(dtype)
            y = sess.run(
                [_gfpgan_meta["output_name"]],
                {_gfpgan_meta["input_name"]: x01},
            )[0]
        except Exception:
            print(f"  [WARN] GFPGAN infer failed: {exc}")
            return None

    out = np.asarray(y, dtype=np.float32)
    if out.ndim == 4:
        out = out[0]
    if out.shape[0] in (1, 3):  # CHW
        out = np.transpose(out, (1, 2, 0))
    # Normalize either [-1,1] or [0,1] outputs
    if float(np.min(out)) < -0.05:
        out = (np.clip(out, -1.0, 1.0) + 1.0) * 0.5
    else:
        out = np.clip(out, 0.0, 1.0)
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    if out.shape[2] == 1:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_AREA)
    # Kill GFPGAN yellow/green casts by matching LAB stats to the source crop
    out_bgr = _match_lab_stats(out_bgr, bgr)
    # Blend with source so we don't over-smooth identity
    wgt = float(np.clip(strength, 0.0, 1.0))
    blended = cv2.addWeighted(out_bgr, wgt, bgr, 1.0 - wgt, 0)
    return blended


def _match_lab_stats(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Transfer mean/std in LAB so restore keeps source skin tone."""
    if img.shape[:2] != ref.shape[:2]:
        ref = cv2.resize(ref, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    a = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        src = a[:, :, c]
        dst = b[:, :, c]
        s_mean, s_std = float(src.mean()), float(src.std()) + 1e-3
        d_mean, d_std = float(dst.mean()), float(dst.std()) + 1e-3
        a[:, :, c] = (src - s_mean) * (d_std / s_std) + d_mean
    return cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _ensure_codeformer_onnx() -> Optional[str]:
    if os.path.isfile(_CODEFORMER_ONNX) and os.path.getsize(_CODEFORMER_ONNX) > 1_000_000:
        return _CODEFORMER_ONNX
    for name in ("codeformer.onnx", "codeformer_fp16.onnx", "CodeFormer.onnx"):
        path = os.path.join(_CODEFORMER_DIR, name)
        if os.path.isfile(path) and os.path.getsize(path) > 1_000_000:
            return path
    os.makedirs(_CODEFORMER_DIR, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except Exception as exc:
        print(f"  [WARN] CodeFormer: huggingface_hub missing ({exc})")
        return None

    # Discover filename if repo layout differs
    tried: list[tuple[str, str]] = list(_CODEFORMER_HF)
    try:
        files = list_repo_files("Oil3/faster_codeformer_onnx")
        for f in files:
            if f.lower().endswith(".onnx"):
                tried.append(("Oil3/faster_codeformer_onnx", f))
    except Exception:
        pass

    seen = set()
    for repo, filename in tried:
        key = (repo, filename)
        if key in seen:
            continue
        seen.add(key)
        try:
            print(f"  Downloading CodeFormer ONNX ({repo}/{filename}) — one-time...")
            path = hf_hub_download(
                repo_id=repo,
                filename=filename,
                local_dir=_CODEFORMER_DIR,
                local_dir_use_symlinks=False,
            )
            if os.path.isfile(path) and os.path.getsize(path) > 1_000_000:
                if os.path.abspath(path) != os.path.abspath(_CODEFORMER_ONNX):
                    import shutil

                    shutil.copy2(path, _CODEFORMER_ONNX)
                return _CODEFORMER_ONNX if os.path.isfile(_CODEFORMER_ONNX) else path
        except Exception as exc:
            print(f"  [WARN] CodeFormer mirror failed ({repo}/{filename}): {exc}")
    return None


def _get_codeformer_session():
    global _codeformer_session, _codeformer_failed, _codeformer_meta
    if _codeformer_failed:
        return None
    if _codeformer_session is not None:
        return _codeformer_session
    path = _ensure_codeformer_onnx()
    if not path:
        _codeformer_failed = True
        return None
    try:
        sess = _ort_session(path)
        inputs = sess.get_inputs()
        outs = sess.get_outputs()
        _codeformer_meta = {
            "input_names": [i.name for i in inputs],
            "output_name": outs[0].name,
            "side": 512,
        }
        # Infer spatial size from first image-like input
        for inp in inputs:
            shape = list(inp.shape)
            for dim in shape:
                if isinstance(dim, int) and dim >= 256:
                    _codeformer_meta["side"] = dim
                    break
        _codeformer_session = sess
        return sess
    except Exception as exc:
        print(f"  [WARN] CodeFormer ONNX load failed: {exc}")
        _codeformer_failed = True
        return None


def _codeformer_restore(bgr: np.ndarray, strength: float) -> Optional[np.ndarray]:
    """CodeFormer ONNX — fidelity weight `w` ≈ strength (higher = more restore)."""
    sess = _get_codeformer_session()
    if sess is None:
        return None
    side = int(_codeformer_meta.get("side") or 512)
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_CUBIC)

    names = _codeformer_meta.get("input_names") or [i.name for i in sess.get_inputs()]
    # Most exports: image in [-1,1] NCHW + scalar fidelity w
    x = resized.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.transpose(x, (2, 0, 1))[None, ...]
    w_val = float(np.clip(strength, 0.0, 1.0))

    feeds: dict[str, np.ndarray] = {}
    img_name = names[0]
    feeds[img_name] = x.astype(np.float32)
    if len(names) >= 2:
        # w as float32 scalar / length-1
        feeds[names[1]] = np.array([w_val], dtype=np.float32)
    try:
        y = sess.run([_codeformer_meta["output_name"]], feeds)[0]
    except Exception:
        # Retry image as float16 if session expects it
        try:
            feeds[img_name] = x.astype(np.float16)
            if len(names) >= 2:
                feeds[names[1]] = np.array([w_val], dtype=np.float32)
            y = sess.run([_codeformer_meta["output_name"]], feeds)[0]
        except Exception as exc:
            print(f"  [WARN] CodeFormer infer failed: {exc}")
            return None

    out = np.asarray(y, dtype=np.float32)
    if out.ndim == 4:
        out = out[0]
    if out.shape[0] in (1, 3):
        out = np.transpose(out, (1, 2, 0))
    if float(np.min(out)) < -0.05:
        out = (np.clip(out, -1.0, 1.0) + 1.0) * 0.5
    else:
        out = np.clip(out, 0.0, 1.0)
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    if out.ndim == 2 or out.shape[2] == 1:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_AREA)
    out_bgr = _match_lab_stats(out_bgr, bgr)
    wgt = float(np.clip(strength, 0.0, 1.0))
    return cv2.addWeighted(out_bgr, wgt, bgr, 1.0 - wgt, 0)


def _ensure_esrgan_onnx() -> Optional[str]:
    candidates = [
        _ESRGAN_ONNX,
        os.path.join(_ESRGAN_DIR, "RealESRGAN_x4plus.onnx"),
        os.path.join(_ESRGAN_DIR, "realesrgan-x4.onnx"),
    ]
    for path in candidates:
        if os.path.isfile(path) and os.path.getsize(path) > 500_000:
            return path
    os.makedirs(_ESRGAN_DIR, exist_ok=True)
    # Try a few known HF mirrors; skip quietly if unavailable
    mirrors = [
        ("onnxmodelzoo/realesrgan", "realesrgan-x4.onnx"),
        ("Neus/RealESRGAN_x4plus", "RealESRGAN_x4plus.onnx"),
    ]
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        print(f"  [WARN] Real-ESRGAN: huggingface_hub missing ({exc})")
        return None
    for repo, filename in mirrors:
        try:
            print(f"  Downloading Real-ESRGAN ONNX ({repo}/{filename})...")
            path = hf_hub_download(
                repo_id=repo,
                filename=filename,
                local_dir=_ESRGAN_DIR,
            )
            if os.path.isfile(path) and os.path.getsize(path) > 500_000:
                return path
        except Exception as exc:
            print(f"  [WARN] Real-ESRGAN mirror failed ({repo}): {exc}")
    return None


def _get_esrgan_session():
    global _esrgan_session, _esrgan_failed, _esrgan_meta
    if _esrgan_failed:
        return None
    if _esrgan_session is not None:
        return _esrgan_session
    path = _ensure_esrgan_onnx()
    if not path:
        _esrgan_failed = True
        return None
    try:
        sess = _ort_session(path)
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]
        _esrgan_meta = {"input_name": inp.name, "output_name": out.name, "path": path}
        _esrgan_session = sess
        return sess
    except Exception as exc:
        print(f"  [WARN] Real-ESRGAN ONNX load failed: {exc}")
        _esrgan_failed = True
        return None


def _esrgan_restore(bgr: np.ndarray, strength: float) -> Optional[np.ndarray]:
    """Upscale face crop then resize back — sharpens before face_paint."""
    sess = _get_esrgan_session()
    if sess is None:
        return None
    h, w = bgr.shape[:2]
    # Cap input to keep DML memory sane
    max_in = 256
    scale = min(1.0, max_in / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(
            bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = bgr
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
    try:
        y = sess.run(
            [_esrgan_meta["output_name"]],
            {_esrgan_meta["input_name"]: x},
        )[0]
    except Exception as exc:
        print(f"  [WARN] Real-ESRGAN infer failed: {exc}")
        return None
    out = np.asarray(y)
    if out.ndim == 4:
        out = out[0]
    if out.shape[0] in (1, 3):
        out = np.transpose(out, (1, 2, 0))
    out = np.clip(out, 0.0, 1.0)
    out = (out * 255.0).astype(np.uint8)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_AREA)
    wgt = float(np.clip(strength, 0.0, 1.0))
    return cv2.addWeighted(out_bgr, wgt, bgr, 1.0 - wgt, 0)


def _lanczos2x_restore(bgr: np.ndarray, strength: float) -> np.ndarray:
    """Cheap sharpness lift: 2x Lanczos then back — no extra model files."""
    h, w = bgr.shape[:2]
    up = cv2.resize(bgr, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
    soft = cv2.bilateralFilter(up, 5, 20, 20)
    down = cv2.resize(soft, (w, h), interpolation=cv2.INTER_AREA)
    wgt = float(np.clip(strength, 0.0, 1.0))
    return cv2.addWeighted(down, wgt, bgr, 1.0 - wgt, 0)


def _opencv_restore(bgr: np.ndarray, target_side: int, strength: float) -> np.ndarray:
    h, w = bgr.shape[:2]
    max_side = max(h, w)
    if max_side < 160:
        scale = min(float(target_side), 256.0) / float(max_side)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        up = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    else:
        up = bgr
    soft = cv2.bilateralFilter(up, 5, 28, 28)
    blur = cv2.GaussianBlur(soft, (0, 0), 0.8)
    amount = 1.0 + 0.35 * float(np.clip(strength, 0.0, 1.0))
    sharp = cv2.addWeighted(soft, amount, blur, 1.0 - amount, 0)
    out = np.clip(sharp, 0, 255).astype(np.uint8)
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
    return out


def restore_face_crop(
    bgr: np.ndarray,
    *,
    method: str | None = None,
    strength: float | None = None,
    target_side: int | None = None,
) -> np.ndarray:
    if bgr is None or bgr.size == 0:
        return bgr

    try:
        from config.settings import (
            FACE_RESTORE_ENABLED,
            FACE_RESTORE_METHOD,
            FACE_RESTORE_STRENGTH,
            FACE_RESTORE_SIZE,
            FACE_LIGHTING_FIX,
        )
    except Exception:
        FACE_RESTORE_ENABLED = False
        FACE_RESTORE_METHOD = "codeformer"
        FACE_RESTORE_STRENGTH = 0.65
        FACE_RESTORE_SIZE = 512
        FACE_LIGHTING_FIX = True

    # Always available: lift dark side-lit cheeks before any restore/stylize.
    if FACE_LIGHTING_FIX:
        bgr = fix_face_lighting(bgr)

    if not FACE_RESTORE_ENABLED and method is None:
        return bgr

    method = (method or FACE_RESTORE_METHOD or "codeformer").strip().lower()
    if method in ("off", "none", "false", "0"):
        return bgr

    strength = float(FACE_RESTORE_STRENGTH if strength is None else strength)
    target_side = int(FACE_RESTORE_SIZE if target_side is None else target_side)

    if method in ("codeformer", "auto"):
        restored = _codeformer_restore(bgr, strength)
        if restored is not None:
            _announce("codeformer-onnx")
            return restored
        if method == "codeformer":
            # Fall through to GFPGAN then opencv
            method = "gfpgan"

    if method in ("gfpgan", "auto"):
        restored = _gfpgan_restore(bgr, strength)
        if restored is not None:
            _announce("gfpgan-onnx")
            return restored
        if method == "gfpgan":
            _announce("opencv (gfpgan fallback)")
            return _opencv_restore(bgr, target_side, strength)

    if method in ("realesrgan", "esrgan"):
        restored = _esrgan_restore(bgr, strength)
        if restored is not None:
            _announce("realesrgan-onnx")
            return restored
        _announce("lanczos2x (esrgan fallback)")
        return _lanczos2x_restore(bgr, strength)

    if method in ("lanczos2x", "x2"):
        _announce("lanczos2x")
        return _lanczos2x_restore(bgr, strength)

    if method == "opencv":
        _announce("opencv")
        return _opencv_restore(bgr, target_side, strength)

    _announce("opencv")
    return _opencv_restore(bgr, target_side, strength)
