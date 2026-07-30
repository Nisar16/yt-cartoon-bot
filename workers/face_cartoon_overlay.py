"""
Cartoon face pass — hard-paste clean cel face from source + crisp cartoon features.

Fixes muddy/blurry faces: strip ink inside face oval, replace with flat cel colors
from the original frame, then draw explicit eyes/brows/nose/mouth.
"""

from __future__ import annotations

import cv2
import numpy as np

from config.settings import (
    FACE_CEL_COLORS,
    FACE_CEL_SAT_BOOST,
    FACE_CEL_VAL_BOOST,
    FACE_DETECT_INTERVAL,
    FACE_OVERLAY_ENABLED,
    FACE_SEGMENTATION_ENABLED,
)
from workers.mediapipe_face import (
    _FACE_OVAL,
    _LEFT_BROW,
    _LEFT_EYE,
    _LOWER_LIP,
    _RIGHT_BROW,
    _RIGHT_EYE,
    _UPPER_LIP,
    detect_all_face_landmarks_mediapipe,
    detect_face_bbox_mediapipe,
    detect_face_landmarks_mediapipe,
    landmarks_from_bbox,
    reset_mediapipe_video_clock,
)

_NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
_LEFT_IRIS = [468, 469, 470, 471, 472]
_RIGHT_IRIS = [473, 474, 475, 476, 477]

_haar_eyes = None
_frame_counter = 0
_smooth_points: dict[int, tuple[float, float]] | None = None
_BBOX_EMA = 0.62
_use_video_landmarker = False

# Multi-face tracking — independent state from the single-face path above
# so existing single-face callers (ink-protect mask, etc.) are unaffected.
_multi_frame_counter = 0
_face_slots: list["_FaceSlot"] = []
_MAX_MISSED_TICKS = 1
_last_cut_frame_small: np.ndarray | None = None
_CUT_DIFF_THRESHOLD = 40.0
_cached_seg_mask: np.ndarray | None = None

# Per-frame face priming — avoids re-running MediaPipe + segmentation for
# the same video frame when multiple pipeline stages call detect_all_faces.
# The pro/hybrid/animegan backends call detect_all_faces from several places
# (protect mask, face enhance, etc.) per frame; without this each call
# increments _multi_frame_counter, making MediaPipe fire every 2-3 frames
# instead of the intended every FACE_DETECT_INTERVAL frames.
#
# Usage: call begin_frame(bgr) once at the top of the per-frame consumer
# loop. All detect_all_faces calls inside that loop return the primed result
# without re-running the detector. Call end_frame() (or begin_frame for the
# next frame) to clear. Callers that don't use begin_frame are unaffected.
_primed_faces: list | None = None


def begin_frame(bgr: np.ndarray) -> list:
    """Prime face detection for a single video frame.

    Call once at the start of each frame's processing loop.  All subsequent
    calls to detect_all_faces within that frame return the primed result
    without incrementing _multi_frame_counter or re-running MediaPipe.
    """
    global _primed_faces
    _primed_faces = detect_all_faces(bgr)   # real call — increments counter once
    return _primed_faces


def end_frame() -> None:
    """Clear the per-frame face prime so the next begin_frame starts fresh."""
    global _primed_faces
    _primed_faces = None


def get_primed_faces() -> list | None:
    """Return faces from the current begin_frame() prime, if any."""
    return _primed_faces


def reset_face_overlay_tracker() -> None:
    global _frame_counter, _smooth_points, _use_video_landmarker
    global _multi_frame_counter, _face_slots, _last_cut_frame_small, _cached_seg_mask
    global _primed_faces
    _frame_counter = 0
    _smooth_points = None
    _use_video_landmarker = False
    _multi_frame_counter = 0
    _face_slots = []
    _last_cut_frame_small = None
    _cached_seg_mask = None
    _primed_faces = None
    reset_mediapipe_video_clock()


def get_cached_segmentation_mask() -> np.ndarray | None:
    """Face-skin+hair segmentation mask for the most recent detection
    tick (see detect_all_faces) — refreshed on the same cadence as face
    landmarks, not every single frame, since it's a heavier model."""
    return _cached_seg_mask


def set_face_overlay_video_mode(enabled: bool = True) -> None:
    global _use_video_landmarker
    _use_video_landmarker = enabled
    if enabled:
        reset_mediapipe_video_clock()


def _get_haar_eyes():
    global _haar_eyes
    if _haar_eyes is False:
        return None
    if _haar_eyes is not None:
        return _haar_eyes
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")
    if det.empty():
        det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    _haar_eyes = det if not det.empty() else False
    return _haar_eyes if _haar_eyes is not False else None


def _landmarks_from_haar(bgr: np.ndarray) -> dict[int, tuple[int, int]] | None:
    bbox = detect_face_bbox_mediapipe(bgr)
    if bbox is None:
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if not haar.empty():
            dets = haar.detectMultiScale(gray, 1.08, 3, minSize=(40, 40))
            if len(dets):
                bbox = tuple(max(dets, key=lambda d: d[2] * d[3]))
    if bbox is None:
        return None

    fx, fy, fw, fh = bbox
    roi = bgr[fy : fy + int(fh * 0.68), fx : fx + fw]
    if roi.size == 0:
        return landmarks_from_bbox(bbox)

    det = _get_haar_eyes()
    if det is None:
        return landmarks_from_bbox(bbox)

    gray = cv2.equalizeHist(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
    eyes = det.detectMultiScale(gray, scaleFactor=1.06, minNeighbors=2, minSize=(12, 12))
    base = landmarks_from_bbox(bbox)
    if len(eyes) >= 2:
        eyes = sorted(eyes, key=lambda e: e[0])[:2]
        for i, (ex, ey, ew, eh) in enumerate(eyes):
            cx = fx + ex + ew // 2
            cy = fy + ey + eh // 2
            eye_ids = _LEFT_EYE if i == 0 else _RIGHT_EYE
            for idx in eye_ids[:6]:
                base[idx] = (cx, cy)
            base[468 if i == 0 else 473] = (cx, cy - max(1, eh // 5))
    return base


def _smooth_landmarks(raw: dict[int, tuple[int, int]]) -> dict[int, tuple[int, int]]:
    global _smooth_points
    if _smooth_points is None:
        _smooth_points = {k: (float(v[0]), float(v[1])) for k, v in raw.items()}
        return raw
    out: dict[int, tuple[int, int]] = {}
    a = _BBOX_EMA
    for k, (x, y) in raw.items():
        if k in _smooth_points:
            ox, oy = _smooth_points[k]
            nx = a * x + (1 - a) * ox
            ny = a * y + (1 - a) * oy
        else:
            nx, ny = float(x), float(y)
        _smooth_points[k] = (nx, ny)
        out[k] = (int(round(nx)), int(round(ny)))
    return out


def detect_face_landmarks(bgr: np.ndarray, *, force: bool = False) -> dict[int, tuple[int, int]] | None:
    global _frame_counter
    _frame_counter += 1
    if not force and _frame_counter % max(1, FACE_DETECT_INTERVAL) != 0 and _smooth_points:
        return {k: (int(round(v[0])), int(round(v[1]))) for k, v in _smooth_points.items()}

    raw = detect_face_landmarks_mediapipe(bgr, video_mode=_use_video_landmarker)
    if raw is None:
        raw = _landmarks_from_haar(bgr)
    if raw is None:
        return None
    return _smooth_landmarks(raw)


def _looks_like_scene_cut(bgr: np.ndarray) -> bool:
    """
    Cheap downsampled frame-diff cut detector. Content isn't guaranteed to
    be pre-split at cut boundaries (interview cutaways, multi-camera
    podcasts, vlogs with jump cuts all have hard cuts mid-clip) — without
    this, a tracked face position/shape from *before* the cut would keep
    getting reused for up to FACE_DETECT_INTERVAL frames of a completely
    different shot.
    """
    global _last_cut_frame_small
    small = cv2.resize(bgr, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
    is_cut = False
    if _last_cut_frame_small is not None:
        is_cut = float(np.abs(small - _last_cut_frame_small).mean()) > _CUT_DIFF_THRESHOLD
    _last_cut_frame_small = small
    return is_cut


class _FaceSlot:
    __slots__ = ("points", "missed")

    def __init__(self, points: dict[int, tuple[float, float]]) -> None:
        self.points = points
        self.missed = 0


def _slot_centroid(points: dict[int, tuple[float, float]]) -> tuple[float, float]:
    xs = [p[0] for p in points.values()]
    ys = [p[1] for p in points.values()]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _slot_scale(points: dict[int, tuple[float, float]]) -> float:
    xs = [p[0] for p in points.values()]
    ys = [p[1] for p in points.values()]
    return max(max(xs) - min(xs), max(ys) - min(ys), 1.0)


def _update_face_slots(raw_faces: list[dict[int, tuple[int, int]]]) -> list[dict[int, tuple[int, int]]]:
    """
    Match this tick's raw detections to existing tracked slots by nearest
    centroid so each on-screen face keeps its own stable, independently
    EMA-smoothed identity across frames — required the moment there's more
    than one face (a single shared smoothing pool can't represent two
    people at once). A raw detection that's too far from every existing
    slot becomes a brand-new slot with no smoothing lag, which is also
    exactly the right behavior right after a cut swaps in a different face.
    """
    global _face_slots
    a = _BBOX_EMA
    raw_info = [(f, _slot_centroid(f), _slot_scale(f)) for f in raw_faces]
    used: set[int] = set()
    updated: list[_FaceSlot] = []

    for slot in _face_slots:
        scx, scy = _slot_centroid(slot.points)
        sscale = _slot_scale(slot.points)
        best_i, best_d = None, None
        for i, (_f, (cx, cy), _s) in enumerate(raw_info):
            if i in used:
                continue
            d = ((cx - scx) ** 2 + (cy - scy) ** 2) ** 0.5
            if best_d is None or d < best_d:
                best_i, best_d = i, d
        if best_i is not None and best_d is not None and best_d < sscale * 0.9:
            used.add(best_i)
            raw, _c, _s = raw_info[best_i]
            new_points: dict[int, tuple[float, float]] = {}
            for k, (x, y) in raw.items():
                if k in slot.points:
                    ox, oy = slot.points[k]
                    new_points[k] = (a * x + (1 - a) * ox, a * y + (1 - a) * oy)
                else:
                    new_points[k] = (float(x), float(y))
            updated.append(_FaceSlot(new_points))
        elif slot.missed < _MAX_MISSED_TICKS:
            slot.missed += 1
            updated.append(slot)

    for i, (raw, _c, _s) in enumerate(raw_info):
        if i not in used:
            updated.append(_FaceSlot({k: (float(x), float(y)) for k, (x, y) in raw.items()}))

    _face_slots = updated
    return [
        {k: (int(round(x)), int(round(y))) for k, (x, y) in slot.points.items()}
        for slot in _face_slots
    ]


def detect_all_faces(bgr: np.ndarray, *, force: bool = False) -> list[dict[int, tuple[int, int]]]:
    """
    Every tracked face this frame (up to MAX_TRACKED_FACES), each with its
    own independent smoothing — the multi-face counterpart of
    detect_face_landmarks(). This is what the shared face-enhancement pass
    uses so any video with more than one person on screen (interviews,
    co-hosted podcasts, group vlogs, reaction cams) gets every face
    cartoonized, not just whichever one MediaPipe returns first.

    When begin_frame() has been called for the current video frame the primed
    result is returned immediately — MediaPipe + segmentation are not re-run
    and _multi_frame_counter is not incremented.  This prevents the multiple
    pipeline stages that call detect_all_faces per frame (protect mask, face
    enhance, etc.) from making the detector fire far more often than
    FACE_DETECT_INTERVAL intends.
    """
    if not force and _primed_faces is not None:
        return _primed_faces

    global _multi_frame_counter, _face_slots, _cached_seg_mask
    _multi_frame_counter += 1
    cut = _looks_like_scene_cut(bgr)
    due = force or cut or _multi_frame_counter % max(1, FACE_DETECT_INTERVAL) == 0
    if not due and _face_slots:
        return [
            {k: (int(round(x)), int(round(y))) for k, (x, y) in slot.points.items()}
            for slot in _face_slots
        ]

    # 360p talking-heads often miss MediaPipe entirely — detect on an
    # upscaled copy, then map landmarks back to the real frame coords.
    det_bgr = bgr
    inv_scale = 1.0
    h0, w0 = bgr.shape[:2]
    min_side = min(h0, w0)
    if min_side > 0 and min_side < 480:
        inv_scale = min_side / 480.0
        scale = 480.0 / min_side
        det_bgr = cv2.resize(
            bgr,
            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )

    raw = detect_all_face_landmarks_mediapipe(det_bgr, video_mode=_use_video_landmarker)
    if not raw:
        single = _landmarks_from_haar(det_bgr)
        raw = [single] if single is not None else []
    if raw and inv_scale != 1.0:
        raw = [
            {
                k: (int(round(x * inv_scale)), int(round(y * inv_scale)))
                for k, (x, y) in lm.items()
            }
            for lm in raw
        ]
    if cut:
        # Hard cut: don't let a stale slot "catch" the new face's momentary
        # position and drag it in — start every slot fresh this tick.
        _face_slots = []

    if FACE_SEGMENTATION_ENABLED:
        try:
            from workers.face_segmentation import head_region_mask

            _cached_seg_mask = head_region_mask(bgr)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"  [WARN] face segmentation refresh failed ({exc}); using oval masks only.")
            _cached_seg_mask = None
    else:
        _cached_seg_mask = None

    return _update_face_slots(raw)


def _pts_center(indices: list[int], lm: dict[int, tuple[int, int]]) -> tuple[int, int] | None:
    pts = [lm[i] for i in indices if i in lm]
    if len(pts) < 2:
        return None
    return int(sum(p[0] for p in pts) / len(pts)), int(sum(p[1] for p in pts) / len(pts))


def _face_oval_points(lm: dict[int, tuple[int, int]]) -> np.ndarray | None:
    pts = [lm[i] for i in _FACE_OVAL if i in lm]
    if len(pts) < 8:
        return None
    return np.array(pts, dtype=np.int32)


def _face_oval_mask(
    h: int, w: int, lm: dict[int, tuple[int, int]], expand: float = 1.08
) -> tuple[np.ndarray, np.ndarray]:
    """Landmark oval with side-profile bias toward the back of the head."""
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
            # Looking right -> expand left (back of head / ear / headphones)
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


def _quantize_face_cel(bgr: np.ndarray, k: int) -> np.ndarray:
    k = max(3, min(k, 10))
    smooth = cv2.bilateralFilter(bgr, 5, 22, 22)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    pixels = lab.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 0.4)
    _ret, _labels, centers = cv2.kmeans(pixels, k, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    dist = np.sum((pixels[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dist, axis=1)
    out_lab = centers[labels].reshape(h, w, 3).astype(np.uint8)
    out = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * FACE_CEL_SAT_BOOST, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * FACE_CEL_VAL_BOOST, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _render_face_cel_from_source(
    source_bgr: np.ndarray,
    lm: dict[int, tuple[int, int]],
    n_colors: int,
) -> np.ndarray:
    """Flat cel from the original face — keeps real eyes, nose, mouth as color regions."""
    h, w = source_bgr.shape[:2]
    oval = _face_oval_points(lm)
    if oval is None:
        return source_bgr.copy()

    x, y, bw, bh = cv2.boundingRect(oval)
    pad = int(max(bw, bh) * 0.06)
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
    crop = source_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return source_bgr.copy()

    face_cel = _quantize_face_cel(crop, n_colors)
    layer = source_bgr.copy()
    layer[y1:y2, x1:x2] = face_cel
    return layer


def _composite_face_cel(
    canvas: np.ndarray,
    source_bgr: np.ndarray,
    lm: dict[int, tuple[int, int]],
    n_colors: int,
) -> np.ndarray:
    """Paste likeness-preserving face cel onto canvas — no drawn sticker features."""
    h, w = canvas.shape[:2]
    face_soft, face_hard = _face_oval_mask(h, w, lm)
    if face_hard.max() == 0:
        return canvas

    face_cel = _render_face_cel_from_source(source_bgr, lm, n_colors)
    skin = _dominant_skin_cel(face_cel, face_hard)
    base = _strip_face_ink(canvas, face_hard, skin)
    hard3 = (face_hard > 200)[..., None]
    soft_a = (face_soft.astype(np.float32) / 255.0)[..., None]

    out = np.where(hard3, face_cel, base)
    edge = (face_soft > 0) & (face_hard == 0)
    if edge.any():
        ea = soft_a[edge]
        out[edge] = (
            base[edge].astype(np.float32) * (1.0 - ea) + face_cel[edge].astype(np.float32) * ea
        ).astype(np.uint8)

    inside = face_hard > 200
    lum = out[:, :, 0].astype(np.int32) + out[:, :, 1] + out[:, :, 2]
    out[inside & (lum < 100)] = skin
    return out


def apply_face_cel_stylize(
    canvas: np.ndarray,
    source_bgr: np.ndarray,
    *,
    force: bool = False,
    n_colors: int | None = None,
) -> np.ndarray:
    """Cartoonize the real face from source — flat cel colors, keeps your likeness."""
    if not FACE_OVERLAY_ENABLED:
        return canvas

    lm = detect_face_landmarks(source_bgr, force=force or _frame_counter <= 1)
    if lm is None:
        return canvas

    k = n_colors if n_colors is not None else FACE_CEL_COLORS
    return _composite_face_cel(canvas, source_bgr, lm, k)


def _dominant_skin_cel(face_cel: np.ndarray, face_hard: np.ndarray) -> tuple[int, int, int]:
    sel = face_cel[face_hard > 200]
    if sel.size == 0:
        return (215, 185, 165)
    lum = sel[:, 0].astype(np.float32) + sel[:, 1] + sel[:, 2]
    order = np.argsort(lum)
    mid = sel[order[len(order) // 2]]
    return int(mid[0]), int(mid[1]), int(mid[2])


def _strip_face_ink(canvas: np.ndarray, face_hard: np.ndarray, fill_bgr: tuple[int, int, int]) -> np.ndarray:
    out = canvas.copy()
    inside = face_hard > 200
    if not inside.any():
        return out
    lum = out[:, :, 0].astype(np.int32) + out[:, :, 1] + out[:, :, 2]
    dark = inside & (lum < 120)
    out[dark] = fill_bgr
    return out


def _eye_axes(indices: list[int], lm: dict[int, tuple[int, int]]) -> tuple[int, int, int, int] | None:
    pts = [lm[i] for i in indices if i in lm]
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    w = max(int((max(xs) - min(xs)) * 0.54), 7)
    h = max(int((max(ys) - min(ys)) * 0.82), 6)
    return int(sum(xs) / len(xs)), int(sum(ys) / len(ys)), w, h


def _iris_center(
    indices: list[int], lm: dict[int, tuple[int, int]], fallback: tuple[int, int, int, int]
) -> tuple[int, int]:
    cx, cy, _ax, _ay = fallback
    iris = _pts_center(indices, lm)
    return iris if iris else (cx, cy)


def _eye_socket_mask(h: int, w: int, cx: int, cy: int, ax: int, ay: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (cx, cy),
        (max(int(ax * 1.30), 5), max(int(ay * 1.20), 5)),
        0, 0, 360, 255, -1,
    )
    return mask


def _draw_cartoon_eye(
    img: np.ndarray,
    cx: int,
    cy: int,
    ax: int,
    ay: int,
    *,
    iris_bgr: tuple[int, int, int] = (45, 70, 110),
) -> None:
    ax = max(ax, 7)
    ay = max(int(ay * 0.92), 6)
    cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (254, 254, 252), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (0, 0, 0), 1, cv2.LINE_AA)
    ir_x = max(int(ax * 0.54), 4)
    ir_y = max(int(ay * 0.68), 4)
    cv2.ellipse(img, (cx, cy + 1), (ir_x, ir_y), 0, 0, 360, iris_bgr, -1, cv2.LINE_AA)
    pu_x = max(int(ir_x * 0.40), 2)
    pu_y = max(int(ir_y * 0.45), 2)
    cv2.ellipse(img, (cx, cy + 1), (pu_x, pu_y), 0, 0, 360, (12, 12, 18), -1, cv2.LINE_AA)
    cv2.circle(
        img,
        (cx + max(1, ax // 4), cy - max(1, ay // 4)),
        max(2, ax // 4),
        (255, 255, 255),
        -1,
        cv2.LINE_AA,
    )


def _draw_brow(img: np.ndarray, indices: list[int], lm: dict[int, tuple[int, int]], thickness: int) -> None:
    pts = [lm[i] for i in indices if i in lm]
    if len(pts) < 2:
        return
    # Arc above eyes — trim to outer 70% to avoid nose-bridge ink
    n = len(pts)
    trim = max(1, n // 6)
    pts = pts[trim : n - trim]
    if len(pts) < 2:
        return
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (0, 0, 0), thickness, cv2.LINE_AA)


def _draw_nose(img: np.ndarray, lm: dict[int, tuple[int, int]], thickness: int) -> None:
    pts = [lm[i] for i in _NOSE_BRIDGE if i in lm]
    if len(pts) < 3:
        tip = _pts_center([1, 2, 98, 327], lm)
        top = _pts_center([168, 6, 197], lm)
        if tip and top:
            pts = [top, tip]
    if len(pts) < 2:
        return
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (0, 0, 0), thickness, cv2.LINE_AA)


def _draw_mouth(
    img: np.ndarray, lm: dict[int, tuple[int, int]], lip_bgr: tuple[int, int, int], thickness: int
) -> None:
    upper = [lm[i] for i in _UPPER_LIP if i in lm]
    lower = [lm[i] for i in _LOWER_LIP if i in lm]
    if len(upper) < 3:
        return
    cx = int(sum(p[0] for p in upper) / len(upper))
    cy = int(sum(p[1] for p in upper) / len(upper))
    if lower:
        cy = (cy + int(sum(p[1] for p in lower) / len(lower))) // 2
    mw = max(int((max(p[0] for p in upper) - min(p[0] for p in upper)) * 0.44), 10)
    mh = max(4, mw // 5)
    cv2.ellipse(img, (cx, cy), (mw, mh), 0, 0, 180, lip_bgr, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (mw, mh), 0, 0, 180, (0, 0, 0), thickness, cv2.LINE_AA)


def _draw_face_contour(img: np.ndarray, lm: dict[int, tuple[int, int]], thickness: int) -> None:
    oval = _face_oval_points(lm)
    if oval is None:
        return
    cv2.polylines(img, [oval], True, (0, 0, 0), thickness, cv2.LINE_AA)


def apply_cartoon_face_overlay(
    canvas: np.ndarray,
    source_bgr: np.ndarray,
    flat_cels: np.ndarray | None = None,
    *,
    force: bool = False,
) -> np.ndarray:
    """Alias — likeness cel stylize (no sticker eyes). Kept for backward compatibility."""
    return apply_face_cel_stylize(canvas, source_bgr, force=force)
