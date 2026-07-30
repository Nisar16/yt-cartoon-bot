"""Pre/post processing for crisp podcast-style cartoon output."""

from __future__ import annotations

import cv2
import numpy as np

_prev_polish: np.ndarray | None = None


def reset_cartoon_polish_temporal() -> None:
    global _prev_polish
    _prev_polish = None


def quantize_lab_cel(
    bgr: np.ndarray,
    *,
    l_levels: int = 4,
    ab_levels: int = 5,
    mix: float = 0.75,
) -> np.ndarray:
    """Soft LAB posterize for cel-style flattening."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for ch, levels in ((0, l_levels), (1, ab_levels), (2, ab_levels)):
        lv = max(2, int(levels))
        step = 255.0 / lv
        q = np.floor(lab[:, :, ch] / step) * step + step * 0.5
        lab[:, :, ch] = lab[:, :, ch] * (1.0 - mix) + q * mix
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def confident_structural_edges(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (binary edges, soft confidence map in 0..1)."""
    edges = cv2.Canny(gray, 70, 150)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), 1)
    conf = cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (0, 0), 1.2)
    return edges, conf


def _hair_mass_mask(h: int, w: int, protect: np.ndarray) -> np.ndarray:
    """Approximate hair band above / around a face protect mask."""
    p = np.clip(protect.astype(np.float32), 0.0, 1.0)
    if p.max() < 0.05:
        return np.zeros((h, w), dtype=np.float32)
    ys, xs = np.where(p > 0.25)
    if len(ys) == 0:
        return np.zeros((h, w), dtype=np.float32)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    band = np.zeros((h, w), dtype=np.float32)
    top = max(0, y0 - int(0.35 * (y1 - y0 + 1)))
    band[top:y0, x0:x1] = 1.0
    band = cv2.GaussianBlur(band, (0, 0), 8.0)
    band *= np.clip(1.0 - p * 0.85, 0.0, 1.0)
    return band


def _low_detail_background_mask(bgr: np.ndarray, protect: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    var = cv2.GaussianBlur(lap * lap, (0, 0), 3.0)
    flat = (var < 40.0).astype(np.float32)
    flat *= np.clip(1.0 - protect, 0.0, 1.0)
    return cv2.GaussianBlur(flat, (0, 0), 6.0)


def _neck_shadow_mask(h: int, w: int, protect: np.ndarray) -> np.ndarray:
    p = np.clip(protect.astype(np.float32), 0.0, 1.0)
    if p.max() < 0.05:
        return np.zeros((h, w), dtype=np.float32)
    ys, xs = np.where(p > 0.25)
    if len(ys) == 0:
        return np.zeros((h, w), dtype=np.float32)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    neck = np.zeros((h, w), dtype=np.float32)
    bottom = min(h, y1 + int(0.28 * (y1 - y0 + 1)))
    neck[y1:bottom, x0:x1] = 1.0
    neck = cv2.GaussianBlur(neck, (0, 0), 7.0)
    neck *= np.clip(1.0 - p * 0.7, 0.0, 1.0)
    return neck


def preprocess_for_cartoon(bgr: np.ndarray) -> np.ndarray:
    """
    Denoise, lift local contrast, and sharpen before ML.
    Reduces muddy GAN output from compression noise and blown-out backgrounds.
    """
    smooth = cv2.bilateralFilter(bgr, 7, 55, 55)

    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    blur = cv2.GaussianBlur(enhanced, (0, 0), 0.9)
    return np.clip(cv2.addWeighted(enhanced, 1.12, blur, -0.12, 0), 0, 255).astype(np.uint8)


def render_cel_face(
    bgr: np.ndarray,
    *,
    color_levels: int = 8,
    edge_strength: float = 0.24,
    sat_boost: float = 1.14,
) -> np.ndarray:
    """
    Non-ML cel-shaded face — flat fills + crisp ink lines.
    Much clearer than AnimeGAN on male podcast / talking-head footage.
    """
    smooth = cv2.bilateralFilter(bgr, 7, 62, 62)
    div = 255.0 / max(color_levels, 4)
    flat = (smooth.astype(np.float32) / div).astype(np.int32) * div + div / 2
    flat = np.clip(flat, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 68, 138)
    edges = cv2.medianBlur(edges, 3)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), 1)
    ink = (255 - edges).astype(np.float32) / 255.0
    ink3 = np.stack([ink, ink, ink], axis=-1)
    es3 = edge_strength
    out = flat.astype(np.float32) * (1.0 - es3 + es3 * ink3)

    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_boost, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    blur = cv2.GaussianBlur(out, (0, 0), 0.65)
    return np.clip(cv2.addWeighted(out, 1.48, blur, -0.48, 0), 0, 255).astype(np.uint8)


def polish_whitebox_scene(bgr: np.ndarray) -> np.ndarray:
    """Tame white-box noise on flat walls and props while keeping ink edges."""
    out = clean_highkey_background(bgr, threshold=220)
    out = suppress_color_spikes(out)
    blur = cv2.bilateralFilter(out, 5, 35, 35)
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 75, 150)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), 1)
    edge3 = np.stack([edges, edges, edges], axis=-1) > 0
    return np.where(edge3, out, blur)


def clean_highkey_background(
    bgr: np.ndarray,
    threshold: int = 228,
    face_protect: np.ndarray | None = None,
) -> np.ndarray:
    """Remove vertical streaks and noise from bright studio walls."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bright = gray >= threshold
    if not np.any(bright):
        return bgr

    cleaned = cv2.medianBlur(bgr, 3)
    cleaned = cv2.bilateralFilter(cleaned, 5, 28, 28)
    mask = np.stack([bright, bright, bright], axis=-1)
    if face_protect is not None and face_protect.max() > 0.01:
        protect = np.stack([face_protect, face_protect, face_protect], axis=-1)
        mask = mask & (protect < 0.12)
    return np.where(mask, cleaned, bgr)


def suppress_color_spikes(bgr: np.ndarray, face_protect: np.ndarray | None = None) -> np.ndarray:
    """Tame isolated red/orange GAN artifacts (ears, skin blotches)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hot = (((h < 12) | (h > 168)) & (s > 70) & (v > 45)) | ((h < 22) & (s > 95))
    if face_protect is not None and face_protect.max() > 0.01:
        hot = hot & (face_protect < 0.35)
    hsv[:, :, 1] = np.where(hot, s * 0.55, s)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def apply_clean_cartoon_finish(
    bgr: np.ndarray,
    face_protect: np.ndarray | None = None,
    *,
    flat_strength: float = 0.18,
    edge_strength: float = 0.10,
    sat_boost: float = 1.10,
    face_sharp: float = 1.95,
    body_sharp: float = 1.55,
    faces=None,  # accepted for API compat with style_harmonizer; unused
) -> np.ndarray:
    """
    Light cel polish tuned for talking-head clips — clarity over heavy stylization.
    """
    img = bgr.astype(np.float32)

    div = 24.0
    flat = ((img / div).astype(np.int32) * div + div / 2).astype(np.float32)
    if face_protect is not None and face_protect.max() > 0.01:
        protect = np.clip(face_protect, 0.0, 1.0)
        mix = flat_strength * (1.0 - protect)
        mix3 = np.stack([mix, mix, mix], axis=-1)
    else:
        mix3 = flat_strength
    img = img * (1.0 - mix3) + flat * mix3

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 72, 148)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), 1)
    ink = (255 - edges).astype(np.float32) / 255.0

    if face_protect is not None and face_protect.max() > 0.01:
        protect = np.clip(face_protect, 0.0, 1.0)
        edge_map = np.where(protect > 0.28, 0.0, edge_strength).astype(np.float32)
    else:
        edge_map = np.full(gray.shape, edge_strength, dtype=np.float32)

    ink3 = np.stack([ink, ink, ink], axis=-1)
    es3 = np.stack([edge_map, edge_map, edge_map], axis=-1)
    img = img * (1.0 - es3 + es3 * ink3)

    out = np.clip(img, 0, 255).astype(np.uint8)
    out = suppress_color_spikes(out, face_protect)
    out = clean_highkey_background(out, face_protect=face_protect)

    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_boost, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    blur = cv2.GaussianBlur(out, (0, 0), 0.75)
    if face_protect is not None and face_protect.max() > 0.01:
        protect = np.clip(face_protect, 0.0, 1.0)
        sharp_face = cv2.addWeighted(out, face_sharp, blur, 1.0 - face_sharp, 0)
        sharp_body = cv2.addWeighted(out, body_sharp, blur, 1.0 - body_sharp, 0)
        p3 = np.stack([protect, protect, protect], axis=-1)
        out = np.clip(
            sharp_face.astype(np.float32) * p3
            + sharp_body.astype(np.float32) * (1.0 - p3),
            0,
            255,
        ).astype(np.uint8)
    else:
        out = np.clip(cv2.addWeighted(out, body_sharp, blur, 1.0 - body_sharp, 0), 0, 255).astype(
            np.uint8
        )

    return out
