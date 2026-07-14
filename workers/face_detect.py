"""Robust face ROI for cartoon pipeline (MediaPipe + Haar fallback)."""

from __future__ import annotations

import cv2
import numpy as np

from config.settings import FACE_DETECT_INTERVAL

_mp_detector = None
_haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_haar = cv2.CascadeClassifier(_haar_path)
if _haar.empty():
    _haar = None

_last_bbox: tuple[float, float, float, float] | None = None
_frame_counter = 0
_frames_no_detect = 0
_BBOX_EMA = 0.55
_BBOX_DECAY = 45


def reset_face_detect_tracker() -> None:
    global _last_bbox, _frame_counter, _frames_no_detect
    _last_bbox = None
    _frame_counter = 0
    _frames_no_detect = 0


def _smooth_bbox(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    global _last_bbox
    bx, by, bw, bh = box
    if _last_bbox is None:
        _last_bbox = (float(bx), float(by), float(bw), float(bh))
    else:
        lx, ly, lw, lh = _last_bbox
        a = _BBOX_EMA
        _last_bbox = (
            a * bx + (1 - a) * lx,
            a * by + (1 - a) * ly,
            a * bw + (1 - a) * lw,
            a * bh + (1 - a) * lh,
        )
    return tuple(int(round(v)) for v in _last_bbox)


def _get_mediapipe():
    return "tasks"


def _detect_mediapipe(bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    from workers.mediapipe_face import detect_face_bbox_mediapipe

    return detect_face_bbox_mediapipe(bgr)


def _detect_haar(bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    if _haar is None:
        return None
    gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    dets = _haar.detectMultiScale(gray, 1.08, 3, minSize=(40, 40))
    if len(dets) == 0:
        return None
    return tuple(max(dets, key=lambda d: d[2] * d[3]))


def _detect_raw(bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    box = _detect_mediapipe(bgr)
    if box is None:
        box = _detect_haar(bgr)
    return box


def detect_face_bbox(bgr: np.ndarray, *, force: bool = False) -> tuple[int, int, int, int] | None:
    """Return (x, y, w, h) in pixels. Reuses smoothed bbox between detections."""
    global _frame_counter, _frames_no_detect, _last_bbox

    _frame_counter += 1
    interval = max(1, FACE_DETECT_INTERVAL)

    if force or _frame_counter % interval == 0 or _last_bbox is None:
        box = _detect_raw(bgr)
        if box is not None:
            return _smooth_bbox(box)
        _frames_no_detect += 1
        if _last_bbox is not None and _frames_no_detect <= _BBOX_DECAY:
            return tuple(int(round(v)) for v in _last_bbox)
        _last_bbox = None
        return None

    if _last_bbox is not None and _frames_no_detect <= _BBOX_DECAY:
        return tuple(int(round(v)) for v in _last_bbox)
    return None


def build_face_mask(
    bbox: tuple,
    h: int,
    w: int,
    sigma: float = 18.0,
    expand: float = 1.0,
) -> np.ndarray:
    fx, fy, fw, fh = bbox
    cx = fx + fw // 2
    cy = fy + int(fh * 0.42)
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        mask,
        (cx, cy),
        (max(int(fw * 0.82 * expand), 1), max(int(fh * 1.35 * expand), 1)),
        0, 0, 360, 1.0, -1,
    )
    if sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    return np.clip(mask, 0.0, 1.0)


def face_square_roi(
    bgr: np.ndarray,
    scale: float = 2.85,
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int] | None]:
    """
    Square crop covering forehead, eyebrows, eyes, nose, mouth, chin.
    Returns crop, (x1,y1,x2,y2), bbox_xywh.
    """
    h, w = bgr.shape[:2]
    bbox = detect_face_bbox(bgr)

    if bbox is None:
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        crop = bgr[y1 : y1 + side, x1 : x1 + side].copy()
        return crop, (x1, y1, x1 + side, y1 + side), None

    fx, fy, fw, fh = bbox
    cx = fx + fw // 2
    # Bias up for eyebrows, down for chin (Haar / MP box is tight on cheeks)
    cy = fy + int(fh * 0.48)
    side = int(max(fw, fh) * scale)
    side = max(side, 96)
    side = min(side, h, w)

    y2 = min(h, cy + int(side * 0.54))
    y1 = max(0, y2 - side)
    if y2 - y1 < side:
        y2 = min(h, y1 + side)
        y1 = max(0, y2 - side)

    x1 = max(0, cx - side // 2)
    x2 = min(w, x1 + side)
    if x2 - x1 < side:
        x1 = max(0, x2 - side)
        x2 = x1 + side

    crop = bgr[y1:y2, x1:x2].copy()
    return crop, (x1, y1, x2, y2), bbox


def ellipse_blend_mask(h: int, w: int, feather: float = 18.0) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (max(w // 2 - 2, 1), max(h // 2 - 2, 1)), 0, 0, 360, 255, -1)
    if feather > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), feather)
    return mask
