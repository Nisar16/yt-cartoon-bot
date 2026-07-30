"""
A/B face-restore test on a few frames (no full video re-encode).

Compares restore methods on REAL source face crops, then runs face_paint
so you can see what the cartoon face pass would get.

Usage:
  python scripts/ab_face_restore.py
  python scripts/ab_face_restore.py --video storage/downloads/video_1.mp4 --times 2,4,6
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

from utils.ml_bootstrap import configure_ml_environment

configure_ml_environment()


def _largest_face_crop(frame: np.ndarray, pad: float = 0.45):
    from workers.face_cartoon_overlay import detect_all_faces
    from workers.face_enhance import _face_square_crop

    faces = detect_all_faces(frame, force=True)
    if not faces:
        return None, None
    h, w = frame.shape[:2]
    best = max(
        faces,
        key=lambda lm: (
            max(p[0] for p in lm.values()) - min(p[0] for p in lm.values())
        )
        * (
            max(p[1] for p in lm.values()) - min(p[1] for p in lm.values())
        ),
    )
    x1, y1, x2, y2 = _face_square_crop(best, h, w, pad=pad)
    crop = frame[y1:y2, x1:x2].copy()
    return crop, (x1, y1, x2, y2)


def _face_paint(crop: np.ndarray) -> np.ndarray:
    from config.settings import ANIMEGAN_FACE_INFER_SIZE, FACE_PAINT_MODEL
    from workers.animegan_engine import load_generator, stylize_patch, get_device

    model = load_generator(FACE_PAINT_MODEL)
    device = get_device()
    return stylize_patch(crop, model, device, ANIMEGAN_FACE_INFER_SIZE)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(
        out,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def _stack_row(images: list[np.ndarray], height: int = 320) -> np.ndarray:
    resized = []
    for im in images:
        h, w = im.shape[:2]
        scale = height / float(h)
        resized.append(
            cv2.resize(im, (max(1, int(w * scale)), height), interpolation=cv2.INTER_AREA)
        )
    return np.hstack(resized)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        default=os.path.join("storage", "downloads", "video_1.mp4"),
        help="Source video for real face crops",
    )
    parser.add_argument(
        "--cartoon",
        default=os.path.join("storage", "shorts_output", "test_clip_animegan2.mp4"),
        help="Current cartoon clip (reference only)",
    )
    parser.add_argument("--times", default="1.5,2.5,4.0", help="Timestamps in seconds")
    parser.add_argument(
        "--outdir",
        default=os.path.join("storage", "shorts_output", "_ab_face_restore"),
    )
    parser.add_argument("--strength", type=float, default=0.55)
    args = parser.parse_args()

    times = [float(x.strip()) for x in args.times.split(",") if x.strip()]
    os.makedirs(args.outdir, exist_ok=True)

    if not os.path.isfile(args.video):
        print(f"Source video missing: {args.video}")
        return 1

    from workers.face_restore import reset_face_restore, restore_face_crop

    methods = [
        ("none", None),
        ("opencv", "opencv"),
        ("gfpgan", "gfpgan"),
        ("realesrgan", "realesrgan"),
    ]

    print(f"A/B face restore -> {args.outdir}")
    print(f"strength={args.strength}")

    for t in times:
        cap = cv2.VideoCapture(args.video)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            print(f"  skip t={t}: read failed")
            continue

        # Prefer higher-res face: if source is huge, downscale frame to ~960 for detect
        h, w = frame.shape[:2]
        if max(h, w) > 1280:
            sc = 960.0 / max(h, w)
            frame = cv2.resize(
                frame,
                (int(w * sc), int(h * sc)),
                interpolation=cv2.INTER_AREA,
            )

        crop, box = _largest_face_crop(frame)
        if crop is None or crop.size == 0:
            print(f"  skip t={t}: no face")
            continue
        print(f"  t={t:.1f}s face={crop.shape[1]}x{crop.shape[0]} box={box}")

        # Cartoon reference crop from test clip if available
        cart_crop = None
        if os.path.isfile(args.cartoon):
            ccap = cv2.VideoCapture(args.cartoon)
            ccap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            cok, cframe = ccap.read()
            ccap.release()
            if cok:
                cart_crop, _ = _largest_face_crop(cframe)

        row_src = [_label(crop, "source")]
        row_paint = []
        for name, method in methods:
            reset_face_restore()
            if method is None:
                restored = crop.copy()
            else:
                # Force method regardless of FACE_RESTORE_ENABLED
                os.environ["FACE_RESTORE_ENABLED"] = "true"
                restored = restore_face_crop(
                    crop, method=method, strength=args.strength
                )
            row_src.append(_label(restored, f"rest:{name}"))
            try:
                painted = _face_paint(restored)
            except Exception as exc:
                print(f"    face_paint failed for {name}: {exc}")
                painted = restored
            row_paint.append(_label(painted, f"paint:{name}"))

        if cart_crop is not None and cart_crop.size:
            row_paint.insert(0, _label(cart_crop, "current_clip"))

        sheet = np.vstack(
            [
                _stack_row(row_src, 280),
                _stack_row(row_paint, 280),
            ]
        )
        out = os.path.join(args.outdir, f"ab_t{t:.1f}.jpg")
        cv2.imwrite(out, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        print(f"  wrote {out}")

    print("\nDone. Open the ab_t*.jpg sheets and pick the best restore method.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
