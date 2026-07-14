"""Crisp cartoon polish — flat cel fills, ink outlines, no soft blur."""

from __future__ import annotations

import cv2
import numpy as np


def apply_cartoon_finish(
    bgr: np.ndarray,
    face_protect: np.ndarray | None = None,
    *,
    flat_strength: float = 0.42,
    edge_strength: float = 0.16,
    sat_boost: float = 1.20,
    sharp_amount: float = 1.72,
) -> np.ndarray:
    """
    Post-ML pass for a real cartoon look:
    - mild color flattening (cel shading)
    - crisp ink outlines on luminance edges
    - saturation lift
    - edge-aware unsharp (no glow blur)
    """
    img = bgr.astype(np.float32)

    div = 32.0
    flat = ((img / div).astype(np.int32) * div + div / 2).astype(np.float32)
    if face_protect is not None and face_protect.max() > 0.01:
        protect = np.clip(face_protect, 0.0, 1.0)
        mix = flat_strength * (1.0 - protect * 0.85)
        mix3 = np.stack([mix, mix, mix], axis=-1)
    else:
        mix3 = flat_strength
    img = img * (1.0 - mix3) + flat * mix3

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 65, 135)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), 1)
    ink = (255 - edges).astype(np.float32) / 255.0

    if face_protect is not None and face_protect.max() > 0.01:
        protect = np.clip(face_protect, 0.0, 1.0)
        # Smooth fade instead of a hard threshold — a binary on/off cutoff
        # traces a crisp ellipse contour around the head that reads as a
        # visible halo/ring once the surrounding scene gets edge-inked and
        # the protected zone doesn't.
        edge_strength_map = (edge_strength * (1.0 - protect)).astype(np.float32)
    else:
        edge_strength_map = np.full(gray.shape, edge_strength, dtype=np.float32)

    ink3 = np.stack([ink, ink, ink], axis=-1)
    es3 = np.stack([edge_strength_map, edge_strength_map, edge_strength_map], axis=-1)
    img = img * (1.0 - es3 + es3 * ink3)

    out = np.clip(img, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_boost, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    blur = cv2.GaussianBlur(out, (0, 0), 0.85)
    sharp = cv2.addWeighted(out, sharp_amount, blur, 1.0 - sharp_amount, 0)
    if face_protect is not None and face_protect.max() > 0.01:
        protect = np.clip(face_protect, 0.0, 1.0)
        # Weight given to the *sharpened* image — protected zone still gets
        # a lighter touch of sharpening (0.55) rather than none, but this
        # must stay a proper convex blend (weights summing to 1). The
        # previous `out*p3 + sharp*(1-p3*0.55)` did not: at p3=1 that's
        # `out*1.0 + sharp*0.45`, i.e. summing two full-brightness images
        # instead of blending them — a genuine over-brightening bug that
        # scaled with the protect mask, so it was brightest exactly at the
        # head and faded outward. That's a textbook halo, and it had
        # nothing to do with face compositing at all.
        sharp_w = 1.0 - protect * 0.45
        w3 = np.stack([sharp_w, sharp_w, sharp_w], axis=-1)
        out = np.clip(
            out.astype(np.float32) * (1.0 - w3) + sharp.astype(np.float32) * w3,
            0, 255,
        ).astype(np.uint8)
    else:
        out = np.clip(sharp, 0, 255).astype(np.uint8)
    return out
