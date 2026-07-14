"""
Render a short test clip (default 5 seconds) from the source video using
the current cartoon backend, so the face processing can be verified in
motion without waiting for a full video to render.

Usage:
    python scripts/test_short_clip.py                  # 5 sec, toon backend
    python scripts/test_short_clip.py --backend pro    # 5 sec, pro backend
    python scripts/test_short_clip.py --seconds 8 --start 30  # 8 sec from t=30s

Output: storage/shorts_output/test_clip_<backend>.mp4
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import tempfile

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

SOURCE_VIDEO = os.path.join(ROOT, "storage", "downloads", "video_1.mp4")
OUT_DIR      = os.path.join(ROOT, "storage", "shorts_output")


def _ffmpeg_trim(src: str, dst: str, start: float, duration: float) -> bool:
    """Cut a segment from src into dst using ffmpeg (no re-encode on input)."""
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", src,
        "-t", str(duration),
        "-c", "copy",
        dst,
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        print("[WARN] ffmpeg trim failed, trying slow path")
        cmd2 = [
            "ffmpeg", "-y",
            "-i", src,
            "-ss", str(start),
            "-t", str(duration),
            dst,
        ]
        r2 = subprocess.run(cmd2, capture_output=True)
        return r2.returncode == 0
    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Render a short test cartoon clip")
    p.add_argument("--backend", default="toon",
                   choices=["toon", "clean", "animegan2", "pro", "hybrid", "whitebox", "opencv"],
                   help="Cartoon backend to test (default: toon)")
    p.add_argument("--seconds", type=float, default=5.0,
                   help="Clip duration in seconds (default: 5)")
    p.add_argument("--start",  type=float, default=10.0,
                   help="Start time in source video seconds (default: 10)")
    p.add_argument("--portrait", action="store_true",
                   help="Crop output to 9:16 portrait (same as actual shorts)")
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.isfile(SOURCE_VIDEO):
        sys.exit(f"[ERROR] Source video not found: {SOURCE_VIDEO}")

    # Step 1: trim the source to a short segment
    tmp_src = os.path.join(tempfile.gettempdir(), "sb_test_src.mp4")
    print(f"\nTrimming {args.seconds}s from t={args.start}s -> {tmp_src}")
    if not _ffmpeg_trim(SOURCE_VIDEO, tmp_src, args.start, args.seconds):
        sys.exit("[ERROR] Could not trim source video with ffmpeg")

    # Step 2: cartoonify the trimmed segment
    out_path = os.path.join(OUT_DIR, f"test_clip_{args.backend}.mp4")
    print(f"Rendering [{args.backend}] backend -> {out_path}\n")

    from workers.face_enhance import reset_face_enhance_tracker

    t0 = time.perf_counter()

    # Force the correct backend regardless of settings.py
    os.environ["CARTOON_BACKEND_OVERRIDE"] = args.backend

    if args.backend == "toon":
        from workers.toon_engine import cartoonify_video_toon
        reset_face_enhance_tracker()
        result = cartoonify_video_toon(tmp_src, out_path)
    elif args.backend == "clean":
        from workers.clean_cartoon_engine import cartoonify_video_clean
        reset_face_enhance_tracker()
        result = cartoonify_video_clean(tmp_src, out_path)
    elif args.backend == "pro":
        from utils.ml_bootstrap import warmup_cartoon_models
        warmup_cartoon_models()
        from workers.pro_cartoon_engine import cartoonify_video_pro
        reset_face_enhance_tracker()
        result = cartoonify_video_pro(tmp_src, out_path)
    elif args.backend == "animegan2":
        from utils.ml_bootstrap import warmup_cartoon_models
        warmup_cartoon_models()
        from workers.animegan_engine import cartoonify_video_animegan
        reset_face_enhance_tracker()
        result = cartoonify_video_animegan(tmp_src, out_path)
    elif args.backend == "hybrid":
        from utils.ml_bootstrap import warmup_cartoon_models
        warmup_cartoon_models()
        from workers.hybrid_cartoon import cartoonify_video_hybrid
        reset_face_enhance_tracker()
        result = cartoonify_video_hybrid(tmp_src, out_path)
    elif args.backend == "whitebox":
        from workers.whitebox_engine import cartoonify_video_whitebox
        reset_face_enhance_tracker()
        result = cartoonify_video_whitebox(tmp_src, out_path)
    else:  # opencv
        from workers.opencv_cartoon import cartoonify_video_opencv
        result = cartoonify_video_opencv(tmp_src, out_path)

    elapsed = time.perf_counter() - t0

    # ── Optional portrait crop (9:16) to match actual short format ───────
    if result and os.path.isfile(result) and args.portrait:
        portrait_path = result.replace(".mp4", "_portrait.mp4")
        print("Cropping to 9:16 portrait...")
        cmd = [
            "ffmpeg", "-y", "-i", result,
            "-vf", "crop=ih*9/16:ih:(iw-ih*9/16)/2:0",
            "-c:v", "libx264", "-c:a", "copy",
            portrait_path,
        ]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode == 0:
            result = portrait_path
            print(f"  Portrait clip: {portrait_path}")
        else:
            print("  (ffmpeg portrait crop failed — using landscape output)")

    if result and os.path.isfile(result):
        size_mb = os.path.getsize(result) / 1e6
        print(f"\nDone in {elapsed:.1f}s -> {result} ({size_mb:.1f} MB)")

        # ── Save preview frames so you can inspect without a video player ──
        try:
            import cv2 as _cv2
            cap = _cv2.VideoCapture(result)
            fps = cap.get(_cv2.CAP_PROP_FPS) or 25
            total = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT))
            saved = []
            for t in [1.0, 2.5, 4.0]:
                fidx = min(int(t * fps), total - 1)
                cap.set(_cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, fr = cap.read()
                if ok:
                    fname = os.path.join(OUT_DIR, f"test_clip_{args.backend}_frame_{int(t)}s.jpg")
                    _cv2.imwrite(fname, fr)
                    saved.append(fname)
            cap.release()
            if saved:
                print("  Preview frames saved:")
                for f in saved:
                    print(f"    {f}")
        except Exception as e:
            print(f"  (Could not extract preview frames: {e})")
    else:
        print(f"\nRender failed after {elapsed:.1f}s")


if __name__ == "__main__":
    main()
