"""Regenerate a single short with the latest cartoon pipeline."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from utils.ml_bootstrap import configure_ml_environment, warmup_cartoon_models

configure_ml_environment()

from config.settings import SHORTS_OUTPUT_DIR, generate_video_settings
from workers.highlight_detector import detect_highlights
from workers.transcriber import transcribe_video
from workers.video_processor import create_shorts


def regenerate_short(
    video_path: str,
    video_id: str = "video_1",
    short_index: int = 1,
    *,
    channel_name: str = "YourChannel",
) -> None:
    if not os.path.isfile(video_path):
        raise SystemExit(f"Source video not found: {video_path}")

    print(f"\n=== Regenerating {video_id}_short_{short_index} ===\n")

    transcript = transcribe_video(video_path)
    if transcript is None:
        raise SystemExit("Transcription failed.")

    settings = generate_video_settings(video_path)
    highlights = detect_highlights(transcript, settings, video_path)
    if not highlights:
        raise SystemExit("No highlights detected.")

    idx = short_index - 1
    if idx >= len(highlights):
        raise SystemExit(
            f"Short {short_index} not available — only {len(highlights)} highlight(s) found."
        )

    target = os.path.join(SHORTS_OUTPUT_DIR, f"{video_id}_short_{short_index}.mp4")
    if os.path.isfile(target):
        backup = target + ".bak"
        if os.path.isfile(backup):
            os.remove(backup)
        os.replace(target, backup)
        print(f"Backed up existing short -> {backup}")

    if not warmup_cartoon_models():
        raise SystemExit("Cartoon models failed to load.")

    clip = highlights[idx]
    print(
        f"Clip {short_index}: {clip['start']:.1f}s -> {clip['end']:.1f}s "
        f"({clip['end'] - clip['start']:.1f}s)"
    )

    paths = create_shorts(
        video_path,
        [clip],
        video_id,
        transcript,
        channel_name=channel_name,
        add_subtitles=True,
        start_index=idx,  # keep output name video_id_short_{short_index}
    )

    if paths:
        print(f"\nDone: {paths[0]}")
    else:
        raise SystemExit("Short creation failed.")


if __name__ == "__main__":
    source = os.path.join(ROOT, "storage", "downloads", "video_1.mp4")
    regenerate_short(source, video_id="video_1", short_index=1)
