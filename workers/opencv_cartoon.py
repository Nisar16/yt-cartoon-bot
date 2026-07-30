"""
OpenCV cartoon effect (no ML) â€” fast fallback when GPU/models unavailable.
"""

import cv2
import numpy as np
import os
import time

from workers.cartoon_common import extract_audio, finalize_video, open_video_writer
from workers.face_mask import build_face_mask, reset_face_tracker, update_face_bbox

_FACE_DETAIL = 0.22
_FACE_USM    = (1.25, -0.25)


def _remove_small_components(edges: np.ndarray, min_area: int = 20) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    clean = np.zeros_like(edges)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 255
    return clean


def _gradient_mask(gray: np.ndarray, percentile: float = 75) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    sx   = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    sy   = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag  = np.sqrt(sx ** 2 + sy ** 2)
    nz   = mag[mag > 0]
    if len(nz) == 0:
        return np.ones_like(gray, dtype=np.uint8) * 255
    return (mag > np.percentile(nz, percentile)).astype(np.uint8) * 255


def _saturation_gamma(color: np.ndarray, sat_boost: float = 1.0) -> np.ndarray:
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV).astype(np.float32)
    s   = hsv[:, :, 1] / 255.0
    v   = hsv[:, :, 2] / 255.0
    factor = (1.8 + 0.5 * (1.0 - s)) * sat_boost
    hsv[:, :, 1] = np.clip(s * factor * 255.0, 0, 255)
    hsv[:, :, 2] = np.clip((v ** 0.86) * 1.10 * 255.0, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _bilateral_stack(img: np.ndarray, passes: int, d: int, sigma: int) -> np.ndarray:
    out = img
    for _ in range(passes):
        out = cv2.bilateralFilter(out, d, sigma, sigma)
    return out


def _recover_face_detail(smoothed: np.ndarray, original: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return smoothed
    blur   = cv2.GaussianBlur(original, (0, 0), 2.5)
    detail = cv2.subtract(original, blur)
    return np.clip(
        smoothed.astype(np.int16) + (detail.astype(np.int16) * strength), 0, 255
    ).astype(np.uint8)


def _gentle_unsharp(img: np.ndarray, amount: float, blur_sigma: float) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    return np.clip(
        cv2.addWeighted(img, amount, blur, 1.0 - amount, 0), 0, 255
    ).astype(np.uint8)


def _apply_clahe_bgr(img: np.ndarray, clip_limit: float, tile: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    l_ch  = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def _build_edge_mask(bbox: tuple, h: int, w: int) -> np.ndarray:
    fx, fy, fw, fh = bbox
    cx = fx + fw // 2
    cy = fy + fh // 2
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        mask,
        (cx, cy + int(fh * 0.05)),
        (max(int(fw * 0.42), 1), max(int(fh * 0.55), 1)),
        0, 0, 360, 1.0, -1,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), 12)
    return np.clip(mask, 0.0, 1.0)


def _enhance_face_zone(
    result: np.ndarray,
    original: np.ndarray,
    face_mask: np.ndarray,
    strength: float = 0.65,
) -> np.ndarray:
    if face_mask.max() < 0.01:
        return result
    face_clahe = _apply_clahe_bgr(result, clip_limit=2.8, tile=6)
    lab = cv2.cvtColor(face_clahe, cv2.COLOR_BGR2LAB)
    l_ch = np.clip((lab[:, :, 0].astype(np.float32) - 128.0) * 1.08 + 128.0, 0, 255).astype(np.uint8)
    face_boost = cv2.cvtColor(cv2.merge([l_ch, lab[:, :, 1], lab[:, :, 2]]), cv2.COLOR_LAB2BGR)
    m3 = np.stack([face_mask, face_mask, face_mask], axis=-1) * strength
    out = (
        result.astype(np.float32) * (1.0 - m3) + face_boost.astype(np.float32) * m3
    ).astype(np.uint8)
    hint = _recover_face_detail(out, original, strength=0.08)
    return (
        out.astype(np.float32) * (1.0 - m3 * 0.5) + hint.astype(np.float32) * (m3 * 0.5)
    ).astype(np.uint8)


def _process_frame_opencv(frame: np.ndarray) -> np.ndarray:
    h, w      = frame.shape[:2]
    gray_orig = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bbox      = update_face_bbox(gray_orig)

    if bbox is not None:
        face_mask      = build_face_mask(bbox, h, w, sigma=20)
        face_edge_mask = _build_edge_mask(bbox, h, w)
    else:
        face_mask      = np.zeros((h, w), dtype=np.float32)
        face_edge_mask = np.zeros((h, w), dtype=np.float32)

    face_mask3 = np.stack([face_mask, face_mask, face_mask], axis=-1)

    w_half, h_half = w // 2, h // 2
    half = cv2.resize(frame, (w_half, h_half), interpolation=cv2.INTER_AREA)
    body_c = _bilateral_stack(half, passes=5, d=9, sigma=75)
    body_c = _saturation_gamma(body_c, sat_boost=1.0)

    w_face = max(w_half, int(w * 0.75))
    h_face = max(h_half, int(h * 0.75))
    face_src = cv2.resize(frame, (w_face, h_face), interpolation=cv2.INTER_AREA)
    face_c   = _bilateral_stack(face_src, passes=2, d=7, sigma=50)
    face_c   = _saturation_gamma(face_c, sat_boost=0.92)
    face_c   = _recover_face_detail(face_c, face_src, _FACE_DETAIL)
    face_c   = _gentle_unsharp(face_c, _FACE_USM[0], blur_sigma=1.2)

    body_full = cv2.resize(body_c, (w, h), interpolation=cv2.INTER_LANCZOS4)
    face_full = cv2.resize(face_c, (w, h), interpolation=cv2.INTER_LANCZOS4)
    body_full = _gentle_unsharp(body_full, 1.45, blur_sigma=1.5)

    color_full = (
        body_full.astype(np.float32) * (1.0 - face_mask3)
        + face_full.astype(np.float32) * face_mask3
    ).astype(np.uint8)

    strong_mask = _gradient_mask(gray_orig, percentile=78)
    edges       = cv2.Canny(cv2.GaussianBlur(gray_orig, (5, 5), 0), 40, 110)
    edges       = cv2.bitwise_and(edges, strong_mask)
    edges       = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges       = _remove_small_components(edges, min_area=18)
    edges       = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    edges       = np.clip(
        edges.astype(np.float32) / 255.0 * (1.0 - face_edge_mask) * 255.0, 0, 255
    ).astype(np.uint8)

    edge_mask3 = np.stack(
        [cv2.GaussianBlur((255 - edges).astype(np.float32) / 255.0, (3, 3), 0.5)] * 3,
        axis=-1,
    )
    result = (color_full.astype(np.float32) * edge_mask3).astype(np.uint8)
    result = _apply_clahe_bgr(result, clip_limit=2.0, tile=8)
    result = _enhance_face_zone(result, frame, face_mask, strength=0.70)
    from workers.face_enhance import enhance_cartoon_face

    return enhance_cartoon_face(result, frame, "opencv")


def stylize_frame_opencv(frame: np.ndarray) -> np.ndarray:
    """Public entry â€” cartoonize one frame with the OpenCV pipeline."""
    from workers.opencv_cartoon import _process_frame_opencv

    return _process_frame_opencv(frame)


def cartoonify_video_opencv(input_video: str, output_video: str) -> str | None:
    reset_face_tracker()

    base        = os.path.splitext(output_video)[0]
    silent_path = base + "_silent.mp4"
    audio_path  = base + "_audio.wav"

    print("Extracting audio...")
    has_audio = extract_audio(input_video, audio_path)

    try:
        cap, writer, fps, width, height, total, _ = open_video_writer(
            input_video, silent_path
        )
    except OSError as exc:
        print(f"[ERROR] {exc}")
        return None

    print(f"ðŸ“¹ {width}Ã—{height} @ {fps:.1f} fps | OpenCV cartoon")
    frame_count = 0
    _t_start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(_process_frame_opencv(frame))
        frame_count += 1
        if frame_count % 30 == 0:
            pct = (frame_count / total * 100) if total > 0 else 0.0
            elapsed = time.time() - _t_start
            fps_real = frame_count / elapsed if elapsed > 0 else 0.0
            remaining = (total - frame_count) / fps_real if fps_real > 0 else 0.0
            eta_m, eta_s = divmod(int(remaining), 60)
            print(f"  Frame {frame_count}/{total}  ({pct:.1f}%)  "
                  f"{elapsed:.0f}s elapsed  ~{eta_m}m{eta_s:02d}s remaining  "
                  f"({fps_real:.2f} fps)")

    cap.release()
    writer.release()
    finalize_video(input_video, silent_path, audio_path, output_video, has_audio)
    print(f"Done -> {output_video}")
    return output_video
