"""
Face-region lighting prep + side-profile oval helpers.

Global cartoon fixture: lift side-lit faces inside landmark ovals without
washing the whole scene. Geometry-based (yaw / ear asymmetry) — not tied to
any single video or content type.
"""

from __future__ import annotations

import cv2
import numpy as np


def prelift_face_regions(bgr: np.ndarray) -> np.ndarray:
    """Apply fix_face_lighting inside soft face ovals on the full frame."""
    if bgr is None or bgr.size == 0:
        return bgr
    try:
        from config.settings import FACE_REGION_PRELIFT, FACE_LIGHTING_FIX
    except Exception:
        FACE_REGION_PRELIFT = True
        FACE_LIGHTING_FIX = True
    if not FACE_REGION_PRELIFT or not FACE_LIGHTING_FIX:
        return bgr

    try:
        from workers.face_cartoon_overlay import detect_all_faces
        from workers.face_restore import fix_face_lighting
    except Exception:
        return bgr

    faces = detect_all_faces(bgr)
    if not faces:
        return bgr

    h, w = bgr.shape[:2]
    out = bgr.copy()
    for lm in faces:
        soft, hard = profile_aware_oval_mask(h, w, lm, expand=1.12)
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


def profile_aware_oval_mask(
    h: int,
    w: int,
    lm: dict[int, tuple[int, int]],
    expand: float = 1.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Landmark oval biased toward the back of the head on side profiles."""
    from workers.face_cartoon_overlay import _face_oval_points

    oval = _face_oval_points(lm)
    hard = np.zeros((h, w), dtype=np.uint8)
    soft = np.zeros((h, w), dtype=np.uint8)
    if oval is None:
        return soft, hard

    cx = float(oval[:, 0].mean())
    cy = float(oval[:, 1].mean())
    try:
        from config.settings import FACE_PROFILE_EXPAND

        profile_expand = float(FACE_PROFILE_EXPAND)
    except Exception:
        profile_expand = 0.22

    nose = lm.get(4) or lm.get(1)
    l_ear, r_ear = lm.get(234), lm.get(454)
    if nose and l_ear and r_ear and profile_expand > 0:
        left_dist = abs(float(nose[0]) - float(l_ear[0]))
        right_dist = abs(float(nose[0]) - float(r_ear[0]))
        face_w = max(float(oval[:, 0].max() - oval[:, 0].min()), 1.0)
        if left_dist / (right_dist + 1e-6) > 2.2:
            cx -= face_w * profile_expand * 0.55
            expand = float(expand) + profile_expand * 0.35
        elif right_dist / (left_dist + 1e-6) > 2.2:
            cx += face_w * profile_expand * 0.55
            expand = float(expand) + profile_expand * 0.35

    scaled = oval.copy().astype(np.float32)
    scaled[:, 0] = cx + (scaled[:, 0] - cx) * expand
    scaled[:, 1] = cy + (scaled[:, 1] - cy) * expand
    face_h = float(oval[:, 1].max() - oval[:, 1].min())
    scaled[:, 1] = np.where(
        scaled[:, 1] < cy,
        scaled[:, 1] - face_h * 0.08,
        scaled[:, 1] + face_h * 0.04,
    )
    pts = np.clip(scaled, [0, 0], [w - 1, h - 1]).astype(np.int32)
    cv2.fillConvexPoly(hard, pts, 255)
    soft = cv2.GaussianBlur(hard, (0, 0), 4.0)
    return soft, hard


def install_pipeline_hooks() -> None:
    """
    Wire prelift into AnimeGAN scene prep + profile oval into overlay masks.
    Safe to call multiple times.
    """
    try:
        import workers.animegan_engine as ae

        if getattr(ae, "_face_prelift_hooked", False):
            return
        orig = ae._prepare_frame_for_animegan_scene

        def _prepare_with_prelift(bgr, *, clahe_clip=None, gamma=None):
            out = orig(bgr, clahe_clip=clahe_clip, gamma=gamma)
            # Avoid double-prelift if animegan later gains a native call.
            if getattr(ae, "_prelift_face_regions", None) is not None:
                return out
            return prelift_face_regions(out)

        ae._prepare_frame_for_animegan_scene = _prepare_with_prelift
        ae._face_prelift_hooked = True
    except Exception as exc:
        print(f"  [WARN] face prelift hook skipped ({str(exc)[:100]})")

    try:
        import workers.face_cartoon_overlay as fco
        import workers.face_enhance as fe

        fco._face_oval_mask = profile_aware_oval_mask
        if hasattr(fe, "_face_oval_mask"):
            fe._face_oval_mask = profile_aware_oval_mask
    except Exception as exc:
        print(f"  [WARN] profile oval hook skipped ({str(exc)[:100]})")
