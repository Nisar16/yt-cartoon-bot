"""
Classic cel cartoon — flat LAB color quantization + independent black line art.

No edge-based darkening of color cels (that causes blotchy faces).
Tom & Jerry / Looney Tunes style: paint smooth -> flat color regions -> thin ink on top.
"""

from __future__ import annotations

import cv2
import numpy as np

from workers.face_enhance import enhance_cartoon_face, reset_face_enhance_tracker


def _resize_work(bgr: np.ndarray, max_side: int) -> tuple[np.ndarray, int, int, float]:
    oh, ow = bgr.shape[:2]
    scale = min(1.0, max_side / max(oh, ow))
    if scale >= 1.0:
        return bgr, ow, oh, 1.0
    nw, nh = int(ow * scale), int(oh * scale)
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), ow, oh, scale


def _resize_back(bgr: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
    if bgr.shape[1] == orig_w and bgr.shape[0] == orig_h:
        return bgr
    return cv2.resize(bgr, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)


def smooth_texture(bgr: np.ndarray) -> np.ndarray:
    """Three light bilateral passes — kill stubble/pores/compression before quantization."""
    out = cv2.bilateralFilter(bgr, 5, 48, 48)
    out = cv2.bilateralFilter(out, 5, 42, 42)
    return cv2.bilateralFilter(out, 5, 38, 38)


def compute_lab_centers(
    bgr: np.ndarray,
    k: int,
    seed_centers: np.ndarray | None = None,
) -> np.ndarray:
    """Run K-means in LAB on downsampled pixels; return k center vectors (float32)."""
    k = max(4, min(k, 24))
    h, w = bgr.shape[:2]
    sample_max = 360
    sc = min(1.0, sample_max / max(h, w))
    sample = (
        cv2.resize(bgr, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        if sc < 1.0
        else bgr
    )
    lab = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 14, 0.5)

    if seed_centers is not None and seed_centers.shape[0] == k:
        dist = np.sum((pixels[:, None, :] - seed_centers[None, :, :]) ** 2, axis=2)
        labels_init = np.argmin(dist, axis=1).astype(np.int32)
        _ret, _labels, centers = cv2.kmeans(
            pixels,
            k,
            labels_init,
            criteria,
            1,
            cv2.KMEANS_USE_INITIAL_LABELS,
        )
    else:
        _ret, _labels, centers = cv2.kmeans(
            pixels, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS
        )
    return centers.astype(np.float32)


def assign_lab_centers(bgr: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Map every pixel to nearest LAB cluster -> flat cel fill."""
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    flat = lab.reshape(-1, 3)
    dist = np.sum((flat[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dist, axis=1)
    out_lab = centers[labels].reshape(h, w, 3).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def extract_line_art(
    gray: np.ndarray,
    *,
    median_ksize: int = 9,
    canny_low: int = 88,
    canny_high: int = 168,
) -> np.ndarray:
    """
    Thin black linework from median-blurred luminance only.
    Never touches the color-quantization pass.
    """
    med = cv2.medianBlur(gray, median_ksize | 1)
    edges = cv2.Canny(med, canny_low, canny_high)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grad = cv2.morphologyEx(med, cv2.MORPH_GRADIENT, kernel)
    _, grad_bin = cv2.threshold(grad, 14, 255, cv2.THRESH_BINARY)

    lines = cv2.bitwise_or(edges, grad_bin)
    lines = cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return cv2.dilate(lines, np.ones((2, 2), np.uint8), 1)


def overlay_line_art(cels: np.ndarray, line_mask: np.ndarray) -> np.ndarray:
    """Pure black ink on top of flat cels — no multiply-darkening of skin."""
    out = cels.copy()
    ink = line_mask > 0
    out[ink] = (0, 0, 0)
    return out


def cartoon_pop(bgr: np.ndarray, sat_boost: float, val_boost: float) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_boost, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * val_boost, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


class CelCartoonRenderer:
    """
    Stateful renderer for video: seeded K-means + temporal output blend.
    """

    def __init__(
        self,
        *,
        n_colors: int = 10,
        max_side: int = 896,
        sat_boost: float = 1.30,
        val_boost: float = 1.12,
        temporal_alpha: float = 0.55,
        kmeans_interval: int = 8,
        canny_low: int = 88,
        canny_high: int = 168,
    ) -> None:
        self.n_colors = n_colors
        self.max_side = max_side
        self.sat_boost = sat_boost
        self.val_boost = val_boost
        self.temporal_alpha = temporal_alpha
        self.kmeans_interval = max(1, kmeans_interval)
        self.canny_low = canny_low
        self.canny_high = canny_high
        self._centers: np.ndarray | None = None
        self._prev_out: np.ndarray | None = None
        self._frame_idx = 0

    def reset(self) -> None:
        self._centers = None
        self._prev_out = None
        self._frame_idx = 0
        reset_face_enhance_tracker()

    def render(self, bgr: np.ndarray, *, temporal: bool = True) -> np.ndarray:
        orig_h, orig_w = bgr.shape[:2]
        work, ow, oh, _scale = _resize_work(bgr, self.max_side)

        painted = smooth_texture(work)
        gray = cv2.cvtColor(painted, cv2.COLOR_BGR2GRAY)

        recompute = (
            self._centers is None
            or self._frame_idx % self.kmeans_interval == 0
        )
        if recompute:
            self._centers = compute_lab_centers(
                painted, self.n_colors, self._centers
            )

        cels = assign_lab_centers(painted, self._centers)
        lines = extract_line_art(
            gray, canny_low=self.canny_low, canny_high=self.canny_high
        )
        from workers.face_detect import build_face_mask, detect_face_bbox

        bbox = detect_face_bbox(bgr, force=(self._frame_idx == 0))
        if bbox is not None:
            wh, ww = work.shape[:2]
            sx = ww / max(bgr.shape[1], 1)
            sy = wh / max(bgr.shape[0], 1)
            sb = (
                int(bbox[0] * sx),
                int(bbox[1] * sy),
                int(bbox[2] * sx),
                int(bbox[3] * sy),
            )
            face_ink_mask = build_face_mask(sb, wh, ww, sigma=6, expand=1.15)
            lines = (lines.astype(np.float32) * (1.0 - face_ink_mask)).astype(np.uint8)
        inked = overlay_line_art(cels, lines)
        out = cartoon_pop(inked, self.sat_boost, self.val_boost)
        out = _resize_back(out, ow, oh)

        if temporal and self._prev_out is not None and self._prev_out.shape == out.shape:
            a = self.temporal_alpha
            out = np.clip(
                out.astype(np.float32) * a + self._prev_out.astype(np.float32) * (1.0 - a),
                0,
                255,
            ).astype(np.uint8)

        out = enhance_cartoon_face(
            out, bgr, "toon", force=(self._frame_idx == 0)
        )

        if temporal:
            self._prev_out = out.copy()
            self._frame_idx += 1

        return out


def render_full_toon(
    bgr: np.ndarray,
    *,
    n_colors: int = 10,
    max_side: int = 896,
    sat_boost: float = 1.30,
    val_boost: float = 1.12,
    renderer: CelCartoonRenderer | None = None,
    temporal: bool = False,
    **kwargs,
) -> np.ndarray:
    """Single-frame or shared-renderer entry point."""
    if kwargs:
        pass  # ignore legacy kwargs (body_colors, ink_strength, etc.)
    if renderer is None:
        r = CelCartoonRenderer(
            n_colors=n_colors,
            max_side=max_side,
            sat_boost=sat_boost,
            val_boost=val_boost,
        )
        return r.render(bgr, temporal=False)
    return renderer.render(bgr, temporal=temporal)
