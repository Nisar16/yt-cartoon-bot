"""
Regenerate SEO metadata JSON for an existing short.

Usage:
  python scripts/regenerate_metadata.py video_1 1
  python scripts/regenerate_metadata.py video_1 1 --start 250 --end 303
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.settings import SHORTS_OUTPUT_DIR, TRANSCRIPTS_DIR
from workers.metadata_generator import generate_metadata, save_metadata


def _load_transcript(video_id: str) -> dict:
    path = os.path.join(TRANSCRIPTS_DIR, f"{video_id}.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Transcript not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # Whisper cache wraps result under "result"
    if isinstance(data, dict) and "result" in data:
        return data["result"]
    return data


def _clip_text(transcript: dict, start: float | None, end: float | None) -> str:
    segs = transcript.get("segments") or []
    if start is None and end is None:
        return (transcript.get("text") or "")[:3500]
    start = 0.0 if start is None else float(start)
    end = 1e12 if end is None else float(end)
    parts = [
        s.get("text", "")
        for s in segs
        if not (float(s.get("end", 0)) < start or float(s.get("start", 0)) > end)
    ]
    return " ".join(parts).strip()


def main() -> int:
    p = argparse.ArgumentParser(description="Regenerate Shorts metadata JSON")
    p.add_argument("video_id", help="e.g. video_1")
    p.add_argument("short_num", type=int, help="1-based short index")
    p.add_argument("--start", type=float, default=None, help="clip start (sec)")
    p.add_argument("--end", type=float, default=None, help="clip end (sec)")
    args = p.parse_args()

    transcript = _load_transcript(args.video_id)
    text = _clip_text(transcript, args.start, args.end)
    if not text:
        print("No transcript text for that range.")
        return 1

    print(f"Clip text ({len(text)} chars): {text[:180]!r}...")
    from workers.transcriber import output_language_for

    source_lang = (transcript.get("language") or "en").strip().lower() or "en"
    meta_lang = transcript.get("output_language") or output_language_for(source_lang)
    print(f"Language: spoken={source_lang} captions/meta={meta_lang}")
    meta = generate_metadata(
        text, part_number=args.short_num, language=meta_lang
    )
    meta["source_language"] = source_lang
    meta["language"] = meta_lang
    path = save_metadata(args.video_id, args.short_num - 1, meta, SHORTS_OUTPUT_DIR)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
