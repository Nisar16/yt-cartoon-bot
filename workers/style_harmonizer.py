"""
Style Harmonizer — deterministic illustrated finish after ML + face enhance.

OpenCV-only: palette lock, cel flattening, tiered ink, temporal stability.
Does not run inference or modify face detection / blending.
"""

from __future__ import annotations

import cv2
import numpy as np

from workers.cartoon_clarity import (
    _hair_mass_mask,
    _low_detail_background_mask,
    _neck_shadow_mask,
    apply_clean_cartoon_finish,
    clean_highkey_background,
    confident_structural_edges,
    quantize_lab_cel,
    suppress_color_spikes,
)
from workers.cartoon_finish import apply_cartoon_finish

_LEFT_EYE = (33, 160, 158, 133, 153, 144)
_RIGHT_EYE = (362, 385, 387, 263, 373, 380)
_UPPER_LIP = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267)
_LOWER_LIP = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
_JAW_LINE = (378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93)

_prev_frame: np.ndarray | None = None
_prev_edge_conf: np.ndarray | None = None
_palette_centers: np.ndarray | None = None
_palette_tick: int = 0


def reset_style_harmonizer() -> None:
    global _prev_frame, _prev_edge_conf, _palette_centers, _palette_tick
    _prev_frame = None
    _prev_edge_conf = None
    _palette_centers = None
    _palette_tick = 0
    from workers.cartoon_clarity import reset_cartoon_polish_temporal

    reset_cartoon_polish_temporal()


def _blend_region(
    base: np.ndarray, overlay: np.ndarray, mask_f: np.ndarray, amount: float
) -> np.ndarray:
    m3 = np.clip(mask_f[..., None] * float(amount), 0.0, 1.0)
    return np.clip(
        base.astype(np.float32) * (1.0 - m3) + overlay.astype(np.float32) * m3,
        0,
        255,
    ).astype(np.uint8)


def _three_tone_lab(
    bgr: np.ndarray,
    mask_f: np.ndarray,
    *,
    mix: float,
    shadow_floor: float = 86.0,
) -> np.ndarray:
    """Highlight / base / shadow — skip deep shadow pixels to avoid charcoal regression."""
    sel = mask_f > 0.18
    if not sel.any():
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    lv = L[sel]
    hi = float(np.percentile(lv, 76))
    mid = float(np.percentile(lv, 50))
    lo = float(np.percentile(lv, 24))
    lo = max(lo, shadow_floor)
    hi = max(hi, lo + 14.0)
    mid = float(np.clip(mid, lo + 8.0, hi - 8.0))
    t_lo = lo + (mid - lo) * 0.5
    t_hi = mid + (hi - mid) * 0.5
    safe = L >= shadow_floor - 4.0
    L_q = np.where(
        safe,
        np.where(L < t_lo, lo, np.where(L < t_hi, mid, hi)),
        L,
    )
    m = float(np.clip(mix, 0.0, 1.0))
    lab[:, :, 0] = np.clip(L * (1.0 - m) + L_q * m, 0, 255)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return _blend_region(bgr, out, mask_f, 1.0)


def _clothing_mask(bgr: np.ndarray, protect: np.ndarray, bg_m: np.ndarray) -> np.ndarray:
    """Jacket / torso — not face, not flat wall."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    body = (sat > 18.0) & (val < 200.0)
    mask = body.astype(np.float32)
    mask *= np.clip(1.0 - protect, 0.0, 1.0)
    mask *= np.clip(1.0 - bg_m, 0.0, 1.0)
    return cv2.GaussianBlur(mask, (0, 0), 5.0)


def _painted_hair(bgr: np.ndarray, hair_m: np.ndarray) -> np.ndarray:
    if hair_m.max() < 0.05:
        return bgr
    smooth = cv2.bilateralFilter(bgr, 11, 72, 72)
    base = quantize_lab_cel(smooth, l_levels=3, ab_levels=4, mix=0.94)
    # One soft highlight band on the lit side of the hair mass
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hm = hair_m > 0.15
    if hm.any():
        hi = float(np.percentile(gray[hm], 82))
        highlight = (gray >= hi - 6.0) & hm
        hl = base.copy()
        hl[highlight] = np.clip(hl[highlight].astype(np.float32) * 1.08 + 8.0, 0, 255).astype(
            np.uint8
        )
        return _blend_region(base, hl, hair_m * highlight.astype(np.float32), 0.55)
    return _blend_region(bgr, base, hair_m, 0.78)


def _eye_region_masks(
    h: int, w: int, lm: dict[int, tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    left = np.zeros((h, w), dtype=np.float32)
    right = np.zeros((h, w), dtype=np.float32)
    for eye_ids, acc in ((_LEFT_EYE, left), (_RIGHT_EYE, right)):
        pts = np.array([[lm[i][0], lm[i][1]] for i in eye_ids if i in lm], dtype=np.int32)
        if len(pts) >= 4:
            m = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(m, pts, 255)
            acc[:] = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), 1.0)
    return left, right


def _mouth_band_mask(h: int, w: int, lm: dict[int, tuple[int, int]]) -> np.ndarray:
    ou = np.array([[lm[i][0], lm[i][1]] for i in _UPPER_LIP if i in lm], dtype=np.int32)
    ol = np.array([[lm[i][0], lm[i][1]] for i in _LOWER_LIP if i in lm], dtype=np.int32)
    if len(ou) < 4 or len(ol) < 4:
        return np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [ou], 255)
    cv2.fillPoly(mask, [ol], 255)
    return cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.4)


def _micro_feature_clarity(
    bgr: np.ndarray,
    lm: dict[int, tuple[int, int]],
    *,
    eye_amt: float = 0.15,
    mouth_amt: float = 0.10,
) -> np.ndarray:
    """Local contrast in eyes and lips only — geometry unchanged, shadow eyes skipped."""
    h, w = bgr.shape[:2]
    out = bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    for eye_ids, amt in ((_LEFT_EYE, eye_amt), (_RIGHT_EYE, eye_amt)):
        pts = np.array([[lm[i][0], lm[i][1]] for i in eye_ids if i in lm], dtype=np.int32)
        if len(pts) < 4:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, pts, 255)
        zone = mask > 0
        if zone.sum() < 20 or float(np.median(gray[zone])) < 56.0:
            continue
        lo = float(np.percentile(gray[zone], 14))
        hi = float(np.percentile(gray[zone], 86))
        if hi - lo < 9.0:
            continue
        stretched = np.clip((gray - lo) / (hi - lo) * 154.0 + 56.0, 0, 255)
        m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.1)[..., None]
        out = np.clip(
            out.astype(np.float32) * (1.0 - m * amt)
            + cv2.cvtColor(stretched.astype(np.uint8), cv2.COLOR_GRAY2BGR).astype(np.float32)
            * m
            * amt,
            0,
            255,
        ).astype(np.uint8)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)

    mouth_m = _mouth_band_mask(h, w, lm)
    if mouth_m.max() > 0.05:
        zone = mouth_m > 0.2
        if zone.any() and float(np.median(gray[zone])) > 48.0:
            smooth = cv2.bilateralFilter(out, 5, 40, 40)
            out = _blend_region(out, smooth, mouth_m, mouth_amt)
    return out


def _compute_palette_centers(bgr: np.ndarray, protect: np.ndarray, k: int = 14) -> np.ndarray:
    h, w = bgr.shape[:2]
    sample_mask = protect < 0.22
    if sample_mask.sum() < 400:
        sample_mask = np.ones((h, w), dtype=bool)
    sc = min(1.0, 320.0 / max(h, w))
    small = cv2.resize(bgr, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    sm_mask = cv2.resize(
        sample_mask.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST
    ) > 0
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    px = lab[sm_mask].reshape(-1, 3).astype(np.float32)
    if len(px) < k * 8:
        px = lab.reshape(-1, 3).astype(np.float32)
    k = max(8, min(k, 18))
    _ret, _labels, centers = cv2.kmeans(
        px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 0.6), 1, cv2.KMEANS_PP_CENTERS
    )
    return centers.astype(np.float32)


def _stabilize_palette(
    bgr: np.ndarray, protect: np.ndarray, *, body_mix: float = 0.58, face_mix: float = 0.20
) -> np.ndarray:
    global _palette_centers, _palette_tick
    if _palette_centers is None or _palette_tick % 6 == 0:
        new_c = _compute_palette_centers(bgr, protect)
        if _palette_centers is None or _palette_centers.shape[0] != new_c.shape[0]:
            _palette_centers = new_c
        else:
            _palette_centers = _palette_centers * 0.55 + new_c * 0.45
    _palette_tick += 1

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    flat = lab.reshape(-1, 3)
    dist = np.sum((flat[:, None, :] - _palette_centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dist, axis=1)
    mapped = _palette_centers[labels].reshape(lab.shape)
    mix_map = face_mix * np.clip(protect, 0.0, 1.0) + body_mix * (1.0 - np.clip(protect, 0.0, 1.0))
    mix3 = mix_map[..., None]
    # Lock luminance only — keeps stable value clusters without hue drift on walls.
    lab[:, :, 0] = lab[:, :, 0] * (1.0 - mix3[..., 0]) + mapped[:, :, 0] * mix3[..., 0]
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _tiered_ink_pass(
    bgr: np.ndarray,
    protect: np.ndarray,
    edge_conf: np.ndarray,
    faces: list[dict[int, tuple[int, int]]] | None,
) -> np.ndarray:
    """Adaptive outline weights — eyes strongest, hair medium, background lightest."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink = 1.0 - edge_conf

    strength = np.full((h, w), 0.062, dtype=np.float32) * (0.40 + edge_conf * 0.80)
    outside = np.clip(1.0 - protect, 0.0, 1.0) ** 1.35
    strength *= outside

    bg_m = _low_detail_background_mask(bgr, protect)
    strength = strength * (1.0 - bg_m * 0.62) + 0.028 * bg_m

    hair_m = _hair_mass_mask(h, w, protect)
    strength = np.maximum(strength, hair_m * 0.082)

    if faces:
        for lm in faces:
            le, re = _eye_region_masks(h, w, lm)
            strength = np.maximum(strength, le * 0.11)
            strength = np.maximum(strength, re * 0.11)
            pts = np.array([[lm[i][0], lm[i][1]] for i in _JAW_LINE if i in lm], dtype=np.int32)
            if len(pts) >= 4:
                jaw_m = np.zeros((h, w), np.uint8)
                cv2.polylines(jaw_m, [pts], False, 255, 2, cv2.LINE_AA)
                jaw_f = cv2.GaussianBlur(jaw_m.astype(np.float32) / 255.0, (0, 0), 0.9)
                strength = np.maximum(strength, jaw_f * 0.085)

    strength = np.clip(strength, 0.0, 0.11)
    img = bgr.astype(np.float32)
    ink3 = np.stack([ink, ink, ink], axis=-1)
    es3 = np.stack([strength, strength, strength], axis=-1)
    return np.clip(img * (1.0 - es3 + es3 * ink3), 0, 255).astype(np.uint8)


def _temporal_stabilize(
    bgr: np.ndarray, protect: np.ndarray, edge_conf: np.ndarray
) -> np.ndarray:
    global _prev_frame, _prev_edge_conf
    if _prev_frame is None or _prev_frame.shape != bgr.shape:
        _prev_frame = bgr.copy()
        _prev_edge_conf = edge_conf.copy()
        return bgr

    p = np.clip(protect, 0.0, 1.0)[..., None]
    body_a, face_a = 0.46, 0.70
    alpha = face_a * p + body_a * (1.0 - p)
    out = np.clip(
        bgr.astype(np.float32) * alpha + _prev_frame.astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)

    edge_conf = edge_conf * 0.58 + _prev_edge_conf * 0.42
    _prev_frame = out.copy()
    _prev_edge_conf = edge_conf.copy()
    return out


def harmonize_animegan_frame(
    bgr: np.ndarray,
    faces: list[dict[int, tuple[int, int]]] | None,
) -> np.ndarray:
    """
    Full illustrated finish: cartoon finish → cel flatten → palette lock → tiered ink → temporal.
    Face interior is protected; no inference, no mask/landmark changes.
    """
    if not faces:
        return bgr

    from workers.face_enhance import build_face_protect_mask

    h, w = bgr.shape[:2]
    protect = build_face_protect_mask(faces, h, w, expand=1.16)

    # Stage 1 — cartoon finish (light)
    out = apply_clean_cartoon_finish(
        bgr,
        protect,
        faces=faces,
        flat_strength=0.28,
        edge_strength=0.05,
        sat_boost=1.02,
        face_sharp=1.18,
        body_sharp=1.32,
    )

    # Stage 2 — illustrated flattening (region-specific)
    ring = ((protect > 0.22) & (protect < 0.82)).astype(np.float32) * protect
    out = _three_tone_lab(out, ring, mix=0.22, shadow_floor=92.0)

    hair_m = _hair_mass_mask(h, w, protect)
    out = _painted_hair(out, hair_m)

    bg_m = _low_detail_background_mask(out, protect)
    if bg_m.max() > 0.05:
        bg_smooth = cv2.bilateralFilter(out, 13, 52, 52)
        out = _blend_region(out, bg_smooth, bg_m, 0.58)

    cloth_m = _clothing_mask(out, protect, bg_m)
    if cloth_m.max() > 0.05:
        cloth_cel = quantize_lab_cel(
            cv2.bilateralFilter(out, 9, 55, 55), l_levels=4, ab_levels=5, mix=0.72
        )
        out = _blend_region(out, cloth_cel, cloth_m, 0.62)

    neck_m = _neck_shadow_mask(h, w, protect)
    if neck_m.max() > 0.05:
        neck_cel = quantize_lab_cel(out, l_levels=2, ab_levels=5, mix=0.84)
        out = _blend_region(out, neck_cel, neck_m, 0.50)

    out = suppress_color_spikes(out, protect)
    out = clean_highkey_background(out, threshold=208, face_protect=protect)

    # Stage 3 — global palette stabilization
    out = _stabilize_palette(out, protect, body_mix=0.24, face_mix=0.10)

    # Stage 4 — tiered ink + temporal edge/outline stability
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    _eb, edge_conf = confident_structural_edges(gray)
    global _prev_edge_conf
    if _prev_edge_conf is not None and _prev_edge_conf.shape == edge_conf.shape:
        edge_conf = edge_conf * 0.52 + _prev_edge_conf * 0.48
    out = _tiered_ink_pass(out, protect, edge_conf, faces)
    out = _temporal_stabilize(out, protect, edge_conf)

    # Stage 5 — micro clarity (eyes / mouth) on top
    for lm in faces:
        out = _micro_feature_clarity(out, lm, eye_amt=0.14, mouth_amt=0.09)

    return out


def harmonize_frame(
    bgr: np.ndarray,
    *,
    backend: str = "animegan2",
    faces: list[dict[int, tuple[int, int]]] | None = None,
) -> np.ndarray:
    """Backend-agnostic entry — animegan2 uses the full illustrated pipeline."""
    if backend == "animegan2" and faces:
        return harmonize_animegan_frame(bgr, faces)
    protect = None
    if faces:
        from workers.face_enhance import build_face_protect_mask

        h, w = bgr.shape[:2]
        protect = build_face_protect_mask(faces, h, w, expand=1.14)
    return apply_cartoon_finish(bgr, protect, flat_strength=0.36, edge_strength=0.12, sat_boost=1.08)
