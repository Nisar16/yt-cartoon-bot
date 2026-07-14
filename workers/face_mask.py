"""Face tracking and portrait crops for AnimeGAN (forehead -> chin)."""

import cv2
import numpy as np

_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

_last_face        = None
_frames_no_detect = 0
_frame_counter    = 0

_DETECT_EVERY = 3
_FACE_DECAY   = 40
_EMA_ALPHA    = 0.45


def reset_face_tracker() -> None:
    global _last_face, _frames_no_detect, _frame_counter
    _last_face        = None
    _frames_no_detect = 0
    _frame_counter    = 0


def update_face_bbox(gray: np.ndarray) -> tuple | None:
    global _last_face, _frames_no_detect, _frame_counter

    _frame_counter += 1
    if _frame_counter % _DETECT_EVERY == 0:
        gray_eq = cv2.equalizeHist(gray)
        dets = _face_cascade.detectMultiScale(
            gray_eq, scaleFactor=1.04, minNeighbors=4, minSize=(40, 40)
        )
        if len(dets) > 0:
            bx, by, bw, bh = max(dets, key=lambda d: d[2] * d[3])
            if _last_face is None:
                _last_face = (float(bx), float(by), float(bw), float(bh))
            else:
                lx, ly, lw, lh = _last_face
                _last_face = (
                    _EMA_ALPHA * bx + (1 - _EMA_ALPHA) * lx,
                    _EMA_ALPHA * by + (1 - _EMA_ALPHA) * ly,
                    _EMA_ALPHA * bw + (1 - _EMA_ALPHA) * lw,
                    _EMA_ALPHA * bh + (1 - _EMA_ALPHA) * lh,
                )
            _frames_no_detect = 0
        else:
            _frames_no_detect += 1

    if _last_face is None or _frames_no_detect > _FACE_DECAY:
        return None
    return tuple(int(round(v)) for v in _last_face)


def extended_head_box(bbox: tuple, h: int, w: int) -> tuple[int, int, int, int]:
    """
    Haar box stops at cheeks — extend down for mouth/chin, up for forehead.
    Returns (top, bottom, left, right).
    """
    fx, fy, fw, fh = bbox
    top    = max(0, fy - int(fh * 0.62))
    bottom = min(h, fy + int(fh * 1.55))
    left   = max(0, fx - int(fw * 0.52))
    right  = min(w, fx + int(fw * 0.52))
    return top, bottom, left, right


def portrait_square_crop(
    bgr: np.ndarray,
    scale: float = 3.05,
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple | None, tuple | None]:
    """
    Square crop aligned to the full head (not geometric frame centre).
    Chin sits ~82% down the crop so the model gets mouth detail at 512px.

    Returns: crop, (x1,y1,x2,y2), face_bbox or None, pad_meta or None
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bbox = update_face_bbox(gray)

    if bbox is None:
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        crop = bgr[y1 : y1 + side, x1 : x1 + side].copy()
        return crop, (x1, y1, x1 + side, y1 + side), None, None

    fx, fy, fw, fh = bbox
    top, bottom, left, right = extended_head_box(bbox, h, w)

    head_h = bottom - top
    head_w = right - left
    side   = int(max(head_h, head_w, max(fw, fh) * scale))
    side   = min(side, h, w)
    side   = max(side, 128)

    cx = (left + right) // 2
    chin_y = min(h - 1, fy + int(fh * 1.18))
    y2     = min(h, chin_y + int(fh * 0.12))
    y1     = max(0, y2 - side)
    if y2 - y1 < side:
        y2 = min(h, y1 + side)
        y1 = max(0, y2 - side)

    x1 = max(0, cx - side // 2)
    x2 = min(w, x1 + side)
    if x2 - x1 < side:
        x1 = max(0, x2 - side)
        x2 = x1 + side

    crop = bgr[y1:y2, x1:x2].copy()
    crop, pad_meta = pad_to_square(crop)
    return crop, (x1, y1, x2, y2), bbox, pad_meta


def pad_to_square(bgr: np.ndarray) -> tuple[np.ndarray, tuple | None]:
    """Pad to square with edge replicate (avoids stretch on non-square clamp)."""
    ch, cw = bgr.shape[:2]
    if ch == cw:
        return bgr, None
    side = max(ch, cw)
    pad = np.zeros((side, side, 3), dtype=np.uint8)
    y0 = (side - ch) // 2
    x0 = (side - cw) // 2
    pad[y0 : y0 + ch, x0 : x0 + cw] = bgr
    if y0 > 0:
        pad[:y0, x0 : x0 + cw] = bgr[0:1, :]
    if y0 + ch < side:
        pad[y0 + ch :, x0 : x0 + cw] = bgr[-1:, :]
    if x0 > 0:
        pad[:, :x0] = pad[:, x0 : x0 + 1]
    if x0 + cw < side:
        pad[:, x0 + cw :] = pad[:, x0 + cw - 1 : x0 + cw]
    return pad, (y0, x0, ch, cw)


def unpad_from_square(padded: np.ndarray, meta: tuple | None) -> np.ndarray:
    if meta is None:
        return padded
    y0, x0, ch, cw = meta
    return padded[y0 : y0 + ch, x0 : x0 + cw]


def lower_face_rect(bbox: tuple, h: int, w: int) -> tuple[int, int, int, int]:
    """Mouth + chin region (below nose)."""
    fx, fy, fw, fh = bbox
    y1 = max(0, fy + int(fh * 0.30))
    y2 = min(h, fy + int(fh * 1.42))
    x1 = max(0, fx - int(fw * 0.40))
    x2 = min(w, fx + fw + int(fw * 0.40))
    return x1, y1, x2, y2


def lower_face_blend_mask(y1: int, y2: int, x1: int, x2: int) -> np.ndarray:
    """Strongest blend at mouth (lower half of patch)."""
    ph, pw = y2 - y1, x2 - x1
    mask = np.zeros((ph, pw), dtype=np.float32)
    for row in range(ph):
        t = row / max(ph - 1, 1)
        if t < 0.25:
            v = 0.0
        elif t < 0.45:
            v = (t - 0.25) / 0.20 * 0.55
        else:
            v = 0.55 + (t - 0.45) / 0.55 * 0.45
        mask[row, :] = v
    mask = cv2.GaussianBlur(mask, (0, 0), 3)
    return np.clip(mask, 0.0, 1.0)


def build_face_mask(bbox: tuple, h: int, w: int, sigma: float = 18.0) -> np.ndarray:
    fx, fy, fw, fh = bbox
    cx = fx + fw // 2
    cy = fy + fh // 2
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        mask,
        (cx, cy - int(fh * 0.06)),
        (max(int(fw * 0.78), 1), max(int(fh * 1.05), 1)),
        0, 0, 360, 1.0, -1,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    return np.clip(mask, 0.0, 1.0)


def face_mask_for_frame(bgr: np.ndarray, sigma: float = 18.0) -> np.ndarray:
    """
    Face-shaped blend mask (follows jaw/forehead contour via landmarks),
    unioned across every face on screen — a video isn't guaranteed to be a
    single talking head (interviews, co-hosted podcasts, group vlogs all
    have more than one face that needs the same protection).

    Falls back to a bbox ellipse only when no landmarks are found — the
    landmark oval is what stops the blend from reading as a big geometric
    "circle" pasted on top of the head.
    """
    h, w = bgr.shape[:2]

    from workers.face_cartoon_overlay import _face_oval_mask, detect_all_faces

    faces = detect_all_faces(bgr)
    if faces:
        combined = np.zeros((h, w), dtype=np.float32)
        any_hard = False
        for lm in faces:
            soft, hard = _face_oval_mask(h, w, lm, expand=1.1)
            if hard.max() > 0:
                any_hard = True
                combined = np.maximum(combined, soft.astype(np.float32) / 255.0)
        if any_hard:
            return combined

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bbox = update_face_bbox(gray)
    if bbox is None:
        return np.zeros((h, w), dtype=np.float32)
    return build_face_mask(bbox, h, w, sigma=sigma)


def center_square_crop(bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    crop, rect, _, _ = portrait_square_crop(bgr)
    return crop, rect
