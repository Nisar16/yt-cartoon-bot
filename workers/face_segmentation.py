"""
Pixel-accurate face/hair segmentation — MediaPipe's multiclass selfie
segmenter (background / hair / body-skin / face-skin / clothes / other).

Why: every mask used elsewhere in the face pipeline (`_face_oval_mask`) is
an ellipse fitted to a handful of landmark points — a reasonable guess at
where the hairline/jaw is, but only a guess. That's the root of several
artifacts chased across many iterations: a fixed-expand oval either cuts
into real hair (making it look shaved/capped) or reaches past the real
silhouette into the background (creating a halo/glow at the mask edge no
amount of color-based cleanup can fully fix, since the mask shape itself
is wrong, not just the colors inside it).

A real segmentation model instead answers "is this pixel actually hair /
face skin" directly from image content, per pixel — so the composite edge
follows the person's actual silhouette. This module is intentionally
narrow: it only produces the raw per-class mask; face_enhance.py decides
how to combine it with the (still useful, more stable) landmark oval.
"""

from __future__ import annotations

import os
import urllib.request

import cv2
import numpy as np

_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "storage",
    "models",
)
_MODEL_NAME = "selfie_multiclass_256x256.tflite"
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)

# Class indices per MediaPipe's multiclass selfie segmentation model card.
_CLASS_HAIR = 1
_CLASS_FACE_SKIN = 3

_segmenter = None
_segmenter_failed = False


def _ensure_model() -> str:
    os.makedirs(_MODEL_DIR, exist_ok=True)
    path = os.path.join(_MODEL_DIR, _MODEL_NAME)
    if os.path.isfile(path) and os.path.getsize(path) > 1024:
        return path
    print(f"  Downloading {_MODEL_NAME} ...")
    urllib.request.urlretrieve(_MODEL_URL, path)
    return path


def _get_segmenter():
    global _segmenter, _segmenter_failed
    if _segmenter_failed:
        return None
    if _segmenter is not None:
        return _segmenter
    try:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core import base_options as base_opts

        model_path = _ensure_model()
        opts = vision.ImageSegmenterOptions(
            base_options=base_opts.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=True,
        )
        _segmenter = vision.ImageSegmenter.create_from_options(opts)
        return _segmenter
    except Exception as exc:  # pragma: no cover - defensive, e.g. no network on first run
        print(f"  [WARN] face_segmentation: ImageSegmenter unavailable ({exc}); "
              f"falling back to landmark-oval face masks only.")
        _segmenter_failed = True
        return None


def head_region_mask(bgr: np.ndarray) -> np.ndarray | None:
    """
    Float32 0..1 mask, same size as `bgr`, of pixels classified as
    face-skin or hair (i.e. "this is part of a person's head"). Returns
    None if the segmenter is unavailable/fails for any reason — callers
    must fall back to the landmark-oval mask in that case, not treat this
    as authoritative on its own.
    """
    seg = _get_segmenter()
    if seg is None:
        return None
    try:
        import mediapipe as mp

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = seg.segment(mp_img)
        cat = result.category_mask.numpy_view()
        if cat.ndim == 3:
            cat = cat[..., 0]
        return np.isin(cat, (_CLASS_HAIR, _CLASS_FACE_SKIN)).astype(np.float32)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"  [WARN] face_segmentation: segment() failed ({exc}); "
              f"falling back to landmark-oval face masks only.")
        return None
