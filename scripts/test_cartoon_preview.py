"""
Generate one preview image per cartoon backend for side-by-side comparison.

Outputs (storage/shorts_output/):
  preview_00_original.jpg
  preview_toon.jpg        — toon (DEFAULT — full bold cel cartoon)
  preview_clean.jpg       — clean (cel scene + cel face)
  preview_animegan2.jpg   — AnimeGAN full frame
  preview_pro.jpg         — White-box + AnimeGAN face
  preview_whitebox.jpg    — White-box only
  preview_hybrid.jpg      — legacy White-box + AnimeGAN blend
  preview_opencv.jpg      — OpenCV cartoon (no ML)
  face_test_preview.jpg   — copy of preview_toon.jpg (production default)
"""

from __future__ import annotations

import os
import shutil
import sys
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import cv2

from config.settings import (
    ANIMEGAN_MAX_SIDE,
    ANIMEGAN_PRETRAINED,
    WHITEBOX_MAX_SIDE,
)
from utils.torch_device import describe_torch_device, get_torch_device, log_torch_device

OUT = os.path.join(ROOT, "storage", "shorts_output")
VIDEO = os.path.join(ROOT, "storage", "downloads", "video_1.mp4")
FRAME_IDX = 500

PREVIEW_FILES: dict[str, str] = {
    "toon": "preview_toon.jpg",
    "clean": "preview_clean.jpg",
    "animegan2": "preview_animegan2.jpg",
    "pro": "preview_pro.jpg",
    "whitebox": "preview_whitebox.jpg",
    "hybrid": "preview_hybrid.jpg",
    "opencv": "preview_opencv.jpg",
}

BACKEND_ORDER = ("toon", "clean", "opencv", "whitebox", "animegan2", "pro", "hybrid")
DEFAULT_BACKEND = "toon"


def load_frame():
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_IDX)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise SystemExit(f"Cannot read frame {FRAME_IDX} from {VIDEO}")
    return frame


def _save(name: str, img) -> str:
    path = os.path.join(OUT, name)
    cv2.imwrite(path, img)
    return path


def render_toon(frame):
    from workers.toon_engine import ToonStylizer

    return ToonStylizer().stylize(frame)


def render_clean(frame):
    from workers.clean_cartoon_engine import CleanCartoonStylizer

    return CleanCartoonStylizer().stylize(frame)


def render_opencv(frame):
    from workers.opencv_cartoon import stylize_frame_opencv

    return stylize_frame_opencv(frame)


def render_whitebox(frame):
    from workers.whitebox_engine import load_whitebox, stylize_frame_whitebox

    wb = load_whitebox()
    return stylize_frame_whitebox(frame, wb, WHITEBOX_MAX_SIDE)


def render_animegan2(frame):
    from workers.animegan_engine import AnimeganStylizer

    return AnimeganStylizer(pretrained=ANIMEGAN_PRETRAINED).stylize(frame)


def render_pro(frame):
    from workers.pro_cartoon_engine import ProCartoonStylizer

    return ProCartoonStylizer().stylize(frame)


def render_hybrid(frame):
    from workers.face_enhance import enhance_cartoon_face
    from workers.whitebox_engine import load_whitebox, stylize_frame_whitebox

    wb = load_whitebox()
    wb_out = stylize_frame_whitebox(frame, wb, WHITEBOX_MAX_SIDE, apply_face_enhance=False)
    return enhance_cartoon_face(wb_out, frame, "hybrid")


RENDERERS = {
    "toon": render_toon,
    "clean": render_clean,
    "opencv": render_opencv,
    "whitebox": render_whitebox,
    "animegan2": render_animegan2,
    "pro": render_pro,
    "hybrid": render_hybrid,
}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    frame = load_frame()
    _save("preview_00_original.jpg", frame)

    print(f"\nCartoon backend previews  |  frame {FRAME_IDX}  |  {VIDEO}")
    print(f"Output folder: {OUT}\n")
    log_torch_device()
    print(f"  Device handle: {get_torch_device()}")
    print(f"  AnimeGAN max side: {ANIMEGAN_MAX_SIDE}px  |  weights: {ANIMEGAN_PRETRAINED}\n")

    results: list[tuple[str, str, float | None, str | None, str | None]] = []

    for backend in BACKEND_ORDER:
        out_name = PREVIEW_FILES[backend]
        print(f"-- {backend} -> {out_name}")
        t0 = time.perf_counter()
        try:
            from workers.face_enhance import active_face_engine, reset_face_enhance_tracker

            reset_face_enhance_tracker()
            img = RENDERERS[backend](frame)
            path = _save(out_name, img)
            elapsed = time.perf_counter() - t0
            engine = active_face_engine() or "n/a (no face detected)"
            print(f"   OK ({elapsed:.1f}s)  face engine: {engine}  {path}\n")
            results.append((backend, out_name, elapsed, None, engine))
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            print(f"   FAILED ({elapsed:.1f}s): {exc}\n")
            results.append((backend, out_name, None, str(exc), None))

    default_path = os.path.join(OUT, PREVIEW_FILES[DEFAULT_BACKEND])
    main_preview = os.path.join(OUT, "face_test_preview.jpg")
    if os.path.isfile(default_path):
        shutil.copy2(default_path, main_preview)

    print("=" * 60)
    print("Summary")
    print("=" * 60)
    for backend, out_name, elapsed, err, engine in results:
        status = f"{elapsed:.1f}s  face={engine}" if err is None else f"ERROR: {err[:70]}"
        print(f"  {backend:10}  {out_name:26}  {status}")

    print(
        f"\nProduction default: {PREVIEW_FILES[DEFAULT_BACKEND]}  "
        f"(also face_test_preview.jpg)"
    )
    print(
        "face=dctnet means the new geometry-aware engine rendered the face; "
        "face=animegan means it fell back (DCT-Net unavailable this run)."
    )
    if "DirectML" not in describe_torch_device() and "CUDA" not in describe_torch_device():
        print(
            "\nAMD GPU tip: activate .venv-amd for faster animegan2/pro/hybrid "
            "(toon/clean/opencv run fast on CPU)"
        )


if __name__ == "__main__":
    main()
