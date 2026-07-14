"""
Render the same short clip through every cartoon backend in one run.

Outputs are named like the comparison set you already have:
  storage/shorts_output/video_1_short_1 (pro).mp4
  storage/shorts_output/video_1_short_1(animegan).mp4
  ...

Usage:
    python scripts/render_all_models.py
    python scripts/render_all_models.py --source storage/downloads/video_1.mp4
    python scripts/render_all_models.py --clip storage/temp_clips/video_1_clip_1.mp4
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Line-buffered progress when stdout is piped (batch render log files).
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from config.settings import SHORTS_OUTPUT_DIR
from workers.face_enhance import reset_face_enhance_tracker

# (backend id, output label in filename)
BACKENDS: list[tuple[str, str]] = [
    ("toon", "toon"),
    ("clean", "clean"),
    ("animegan2", "animegan"),
    ("pro", "pro"),
    ("hybrid", "hybrid"),
    ("whitebox", "whitebox"),
    ("opencv", "opencv"),
]

ML_BACKENDS = frozenset({"pro", "hybrid", "whitebox", "animegan2"})


def _resolve_input_clip(args: argparse.Namespace) -> str:
    if args.clip and os.path.isfile(args.clip):
        return args.clip
    temp_clip = os.path.join(ROOT, "storage", "temp_clips", "video_1_clip_1.mp4")
    if os.path.isfile(temp_clip):
        return temp_clip
    source = args.source or os.path.join(ROOT, "storage", "downloads", "video_1.mp4")
    if not os.path.isfile(source):
        raise SystemExit(
            f"No input clip found. Provide --clip or place source at:\n  {source}"
        )
    from workers.temp_clip_generator import generate_temp_clip

    print(f"Generating temp clip from {source} ({args.start:.1f}s -> {args.start + args.duration:.1f}s)")
    clip = generate_temp_clip(source, args.start, args.start + args.duration, "video_1", 0)
    if clip is None:
        raise SystemExit("Failed to generate temp clip.")
    return clip


def _render_backend(backend: str, input_clip: str, out_path: str) -> bool:
    os.environ["CARTOON_BACKEND_OVERRIDE"] = backend
    reset_face_enhance_tracker()

    if backend in ML_BACKENDS:
        from utils.ml_bootstrap import warmup_cartoon_models

        if not warmup_cartoon_models():
            print(f"  [FAIL] {backend}: ML models did not load.")
            return False

    if backend == "toon":
        from workers.toon_engine import cartoonify_video_toon

        result = cartoonify_video_toon(input_clip, out_path)
    elif backend == "clean":
        from workers.clean_cartoon_engine import cartoonify_video_clean

        result = cartoonify_video_clean(input_clip, out_path)
    elif backend == "pro":
        from workers.pro_cartoon_engine import cartoonify_video_pro

        result = cartoonify_video_pro(input_clip, out_path)
    elif backend == "animegan2":
        from workers.animegan_engine import cartoonify_video_animegan

        result = cartoonify_video_animegan(input_clip, out_path)
    elif backend == "hybrid":
        from workers.hybrid_cartoon import cartoonify_video_hybrid

        result = cartoonify_video_hybrid(input_clip, out_path)
    elif backend == "whitebox":
        from workers.whitebox_engine import cartoonify_video_whitebox

        result = cartoonify_video_whitebox(input_clip, out_path)
    else:
        from workers.opencv_cartoon import cartoonify_video_opencv

        result = cartoonify_video_opencv(input_clip, out_path)

    ok = bool(result and os.path.isfile(result))
    if ok:
        mb = os.path.getsize(result) / 1e6
        print(f"  [OK] {backend} -> {result} ({mb:.1f} MB)")
    else:
        print(f"  [FAIL] {backend}")
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description="Render all cartoon backends for one clip")
    p.add_argument("--source", default=None, help="Full source video (if no temp clip)")
    p.add_argument("--clip", default=None, help="Pre-cut clip to cartoonify")
    p.add_argument("--start", type=float, default=0.0, help="Clip start when generating from --source")
    p.add_argument("--duration", type=float, default=66.0, help="Clip length in seconds")
    p.add_argument("--stem", default="video_1_short_1", help="Output filename stem")
    p.add_argument(
        "--skip",
        nargs="*",
        default=[],
        help="Backend ids to skip (e.g. --skip toon clean)",
    )
    p.add_argument(
        "--only",
        nargs="*",
        default=[],
        help="Render only these backend ids (e.g. --only pro animegan2)",
    )
    args = p.parse_args()

    skip = {b.strip().lower() for b in args.skip}
    only = {b.strip().lower() for b in args.only}
    if only:
        backends = [(b, l) for b, l in BACKENDS if b in only]
    else:
        backends = [(b, l) for b, l in BACKENDS if b not in skip]

    os.makedirs(SHORTS_OUTPUT_DIR, exist_ok=True)
    input_clip = _resolve_input_clip(args)
    print(f"\nInput clip: {input_clip}\n")

    log_path = os.path.join(SHORTS_OUTPUT_DIR, f"render_all_log_{int(time.time())}.txt")
    results: list[tuple[str, bool, float]] = []

    for backend, label in backends:
        if label in ("hybrid", "whitebox", "pro", "opencv", "clean", "toon"):
            out_name = f"{args.stem} ({label}).mp4"
        else:
            out_name = f"{args.stem}({label}).mp4"
        out_path = os.path.join(SHORTS_OUTPUT_DIR, out_name)

        print(f"── Rendering [{backend}] ──")
        t0 = time.perf_counter()
        ok = _render_backend(backend, input_clip, out_path)
        elapsed = time.perf_counter() - t0
        results.append((backend, ok, elapsed))
        try:
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(f"{backend}: {'ok' if ok else 'fail'} in {elapsed:.1f}s -> {out_path}\n")
        except OSError as exc:
            print(f"  [WARN] Could not write log ({exc})")

    print("\n=== Summary ===")
    for backend, ok, elapsed in results:
        status = "OK" if ok else "FAIL"
        print(f"  {status:4}  {backend:10}  {elapsed:6.1f}s")

    failed = [b for b, ok, _ in results if not ok]
    if failed:
        raise SystemExit(f"Some backends failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
