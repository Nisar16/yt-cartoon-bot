"""
Face-alignment math for the DCT-Net face engine.

Adapted (trimmed to the pure NumPy/OpenCV similarity-transform math only,
no PyTorch/MTCNN) from Alibaba DAMO Academy's DCT-Net:
  https://github.com/menyifang/DCT-Net
  (source/mtcnn_pytorch/src/align_trans.py + matlab_cp2tform.py)
  Copyright (c) Alibaba, Inc. — Apache License 2.0

This project already has its own MediaPipe-based face landmark detector
(workers/mediapipe_face.py), so only DCT-Net's *alignment* math is needed
here — given 5 facial points (left eye, right eye, nose, left mouth
corner, right mouth corner, all in image-x order i.e. smaller-x point of
each pair first), `warp_and_crop_face` produces the exact same canonical,
head-on, correctly-scaled crop that the DCT-Net head model was trained on,
plus the inverse transform needed to warp the stylized result back onto
the original frame.
"""

from __future__ import annotations

import cv2
import numpy as np

# DCT-Net's canonical 5-point layout inside a 96x112 reference frame.
_REFERENCE_FACIAL_POINTS = np.array(
    [
        [31.29459953, 52.69630051],  # left eye
        [66.53179932, 52.50139999],  # right eye
        [49.02519989, 72.73660278],  # nose
        [34.54930115, 93.3655014],  # left mouth corner
        [63.72990036, 93.20410156],  # right mouth corner
    ],
    dtype=np.float64,
)
_DEFAULT_CROP_SIZE = np.array([96.0, 112.0], dtype=np.float64)


def _reference_points_square() -> np.ndarray:
    """Reference points re-centered into a square (112x112) frame."""
    pts = _REFERENCE_FACIAL_POINTS.copy()
    crop = _DEFAULT_CROP_SIZE.copy()
    size_diff = crop.max() - crop
    pts += size_diff / 2.0
    return pts


def _tform_fwd(trans: np.ndarray, uv: np.ndarray) -> np.ndarray:
    uv1 = np.hstack((uv, np.ones((uv.shape[0], 1))))
    xy = uv1 @ trans
    return xy[:, :2]


def _find_nonreflective_similarity(uv: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = xy[:, 0:1], xy[:, 1:2]
    ones, zeros = np.ones_like(x), np.zeros_like(x)
    tmp1 = np.hstack((x, y, ones, zeros))
    tmp2 = np.hstack((y, -x, zeros, ones))
    big_x = np.vstack((tmp1, tmp2))
    u, v = uv[:, 0:1], uv[:, 1:2]
    big_u = np.vstack((u, v))
    r, *_ = np.linalg.lstsq(big_x, big_u, rcond=None)
    r = np.squeeze(r)
    sc, ss, tx, ty = float(r[0]), float(r[1]), float(r[2]), float(r[3])
    t_inv = np.array([[sc, -ss, 0], [ss, sc, 0], [tx, ty, 1]])
    t = np.linalg.inv(t_inv)
    t[:, 2] = np.array([0, 0, 1])
    return t, t_inv


def _find_similarity(uv: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    trans1, trans1_inv = _find_nonreflective_similarity(uv, xy)

    xy_r = xy.copy()
    xy_r[:, 0] = -xy_r[:, 0]
    trans2r, _ = _find_nonreflective_similarity(uv, xy_r)
    reflect_y = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    trans2 = trans2r @ reflect_y

    err1 = np.linalg.norm(_tform_fwd(trans1, uv) - xy)
    err2 = np.linalg.norm(_tform_fwd(trans2, uv) - xy)
    if err1 <= err2:
        return trans1, trans1_inv
    return trans2, np.linalg.inv(trans2)


def _similarity_transform_for_cv2(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    trans, trans_inv = _find_similarity(src_pts, dst_pts)
    cv2_trans = trans[:, 0:2].T.astype(np.float32)
    cv2_trans_inv = trans_inv[:, 0:2].T.astype(np.float32)
    return cv2_trans, cv2_trans_inv


def warp_and_crop_face(
    src_img: np.ndarray,
    facial_pts: np.ndarray,
    *,
    ratio: float = 0.75,
    crop_size: tuple[int, int] = (288, 288),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Align+crop `src_img` so the 5 given facial points land on DCT-Net's
    canonical reference layout at `crop_size`.

    Returns (aligned_crop, inverse_transform) — `inverse_transform` is a
    2x3 matrix that maps the aligned crop's coordinate space back onto
    `src_img`, for warping a stylized result back into place.
    """
    ref_pts = _reference_points_square()
    ref_pts = (ref_pts - 112.0 / 2.0) * ratio + 112.0 / 2.0
    ref_pts = ref_pts * (crop_size[0] / 112.0)

    src_pts = np.asarray(facial_pts, dtype=np.float64)
    tfm, tfm_inv = _similarity_transform_for_cv2(src_pts, ref_pts)

    aligned = cv2.warpAffine(src_img, tfm, crop_size, borderValue=(255, 255, 255))
    return aligned, tfm_inv
