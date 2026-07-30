"""MediaPipe Tasks API — face detection + 478-point landmarks (MediaPipe >= 0.10)."""

from __future__ import annotations

import os
import urllib.request

import cv2
import numpy as np

from config.settings import MAX_TRACKED_FACES

_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "storage",
    "models",
)
_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_DETECTOR_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)

_landmarker = None
_landmarker_failed = False
_detector = None
_detector_failed = False
_video_ts = 0


def reset_mediapipe_video_clock() -> None:
    global _video_ts
    _video_ts = 0


def _ensure_model(name: str, url: str) -> str:
    os.makedirs(_MODEL_DIR, exist_ok=True)
    path = os.path.join(_MODEL_DIR, name)
    if os.path.isfile(path) and os.path.getsize(path) > 1024:
        return path
    print(f"  Downloading {name} ...")
    urllib.request.urlretrieve(url, path)
    return path


def _get_landmarker(*, video_mode: bool = False):
    global _landmarker, _landmarker_failed
    if _landmarker_failed:
        return None
    if _landmarker is not None and getattr(_landmarker, "_video_mode", False) == video_mode:
        return _landmarker
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core import base_options as base_opts

        model_path = _ensure_model("face_landmarker.task", _LANDMARKER_URL)
        mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE
        opts = vision.FaceLandmarkerOptions(
            base_options=base_opts.BaseOptions(model_asset_path=model_path),
            running_mode=mode,
            num_faces=max(1, MAX_TRACKED_FACES),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
        _landmarker._video_mode = video_mode  # type: ignore[attr-defined]
        return _landmarker
    except Exception as exc:
        print(f"  [WARN] FaceLandmarker unavailable: {exc}")
        _landmarker_failed = True
        return None


def _get_detector():
    global _detector, _detector_failed
    if _detector_failed:
        return None
    if _detector is not None:
        return _detector
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core import base_options as base_opts

        model_path = _ensure_model("blaze_face_short_range.tflite", _DETECTOR_URL)
        opts = vision.FaceDetectorOptions(
            base_options=base_opts.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=0.45,
        )
        _detector = vision.FaceDetector.create_from_options(opts)
        return _detector
    except Exception as exc:
        print(f"  [WARN] FaceDetector unavailable: {exc}")
        _detector_failed = True
        return None


def _mp_image(bgr: np.ndarray):
    import mediapipe as mp

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def detect_face_bbox_mediapipe(bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    det = _get_detector()
    if det is None:
        return None
    h, w = bgr.shape[:2]
    res = det.detect(_mp_image(bgr))
    if not res.detections:
        return None
    best = max(res.detections, key=lambda d: d.categories[0].score if d.categories else 0.0)
    box = best.bounding_box
    x1 = int(box.origin_x)
    y1 = int(box.origin_y)
    bw = int(box.width)
    bh = int(box.height)
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    bw = max(1, min(bw, w - x1))
    bh = max(1, min(bh, h - y1))
    return x1, y1, bw, bh


def detect_face_landmarks_mediapipe(
    bgr: np.ndarray,
    *,
    video_mode: bool = False,
) -> dict[int, tuple[int, int]] | None:
    lm = _get_landmarker(video_mode=video_mode)
    if lm is None:
        return None
    h, w = bgr.shape[:2]
    mp_img = _mp_image(bgr)

    if video_mode:
        global _video_ts
        _video_ts += 33
        res = lm.detect_for_video(mp_img, _video_ts)
    else:
        res = lm.detect(mp_img)

    if not res.face_landmarks:
        return None
    pts = res.face_landmarks[0]
    return {i: (int(p.x * w), int(p.y * h)) for i, p in enumerate(pts)}


def detect_all_face_landmarks_mediapipe(
    bgr: np.ndarray,
    *,
    video_mode: bool = False,
) -> list[dict[int, tuple[int, int]]]:
    """Same as detect_face_landmarks_mediapipe but returns every face found
    (up to MAX_TRACKED_FACES), for content with more than one person on
    screen (interviews, co-hosted podcasts, group vlogs, reaction cams)."""
    lm = _get_landmarker(video_mode=video_mode)
    if lm is None:
        return []
    h, w = bgr.shape[:2]
    mp_img = _mp_image(bgr)

    if video_mode:
        global _video_ts
        _video_ts += 33
        res = lm.detect_for_video(mp_img, _video_ts)
    else:
        res = lm.detect(mp_img)

    if not res.face_landmarks:
        return []
    return [
        {i: (int(p.x * w), int(p.y * h)) for i, p in enumerate(pts)}
        for pts in res.face_landmarks
    ][:MAX_TRACKED_FACES]


def landmarks_from_bbox(bbox: tuple[int, int, int, int]) -> dict[int, tuple[int, int]]:
    """Minimal synthetic landmarks when only a bbox is available."""
    fx, fy, fw, fh = bbox
    cx = fx + fw // 2
    eye_y = fy + int(fh * 0.38)
    brow_y = fy + int(fh * 0.28)
    mouth_y = fy + int(fh * 0.72)
    mouth_w = int(fw * 0.22)
    eye_off = int(fw * 0.18)
    pts: dict[int, tuple[int, int]] = {}
    for idx, ex in enumerate((cx - eye_off, cx + eye_off)):
        for j, ey in enumerate(_LEFT_EYE[:4] if idx == 0 else _RIGHT_EYE[:4]):
            pts[ey] = (ex, eye_y)
        iris = 468 if idx == 0 else 473
        pts[iris] = (ex, eye_y - max(2, fh // 20))
        brow_list = _LEFT_BROW if idx == 0 else _RIGHT_BROW
        for k, bx in enumerate(brow_list[:4]):
            pts[bx] = (ex + (k - 1) * 3, brow_y)
    for i, lx in enumerate(range(cx - mouth_w, cx + mouth_w + 1, max(1, mouth_w // 2))):
        if i < len(_UPPER_LIP):
            pts[_UPPER_LIP[i]] = (lx, mouth_y)
    # Ensure 5-point alignment keys exist (eyes already set; mouth corners + nose)
    pts[61] = (cx - mouth_w, mouth_y)
    pts[291] = (cx + mouth_w, mouth_y)
    pts[1] = (cx, fy + int(fh * 0.55))
    pts[2] = (cx, fy + int(fh * 0.58))
    pts[98] = (cx - max(2, fw // 16), fy + int(fh * 0.56))
    pts[327] = (cx + max(2, fw // 16), fy + int(fh * 0.56))
    oval = _FACE_OVAL
    for i, ang in enumerate(np.linspace(0, 2 * np.pi, len(oval), endpoint=False)):
        ox = cx + int(np.cos(ang) * fw * 0.46)
        oy = fy + int(fh * 0.5) + int(np.sin(ang) * fh * 0.52)
        pts[oval[i]] = (ox, oy)
    return pts


# Re-export landmark index lists for synthetic fallback
_FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
]
_LEFT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
_RIGHT_EYE = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
_LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
_RIGHT_BROW = [336, 296, 334, 293, 300, 285, 295, 282, 283, 276]
_UPPER_LIP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
_LOWER_LIP = [146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
