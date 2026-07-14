import cv2
import numpy as np


def add_zoom_effect(frame: np.ndarray, zoom_scale: float = 1.05) -> np.ndarray:
    """
    Subtle Ken-Burns-style zoom crop.

    FIX: zoom_scale reduced from 1.08 → 1.05.
    1.08 cropped away 8% of each edge, which is noticeable at 1080p and forces
    a lower-quality upscale back to full size.  1.05 is barely perceptible but
    still gives the "slightly punched-in" shorts look without softening.

    The resize uses INTER_LANCZOS4 instead of the default INTER_LINEAR so the
    upscaled result stays sharp when the cropped region is smaller than the
    output canvas.
    """
    h, w = frame.shape[:2]

    new_w = int(w / zoom_scale)
    new_h = int(h / zoom_scale)

    x1 = (w - new_w) // 2
    y1 = (h - new_h) // 2

    cropped = frame[y1 : y1 + new_h, x1 : x1 + new_w]

    # FIX: INTER_LANCZOS4 preserves sharpness better than default INTER_LINEAR
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LANCZOS4)

    return zoomed