"""Manual highlight clips — user-defined start/end + hook hints."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from config.settings import BASE_DIR, MANUAL_CLIPS_DIR, MANUAL_CLIPS_FILE, MANUAL_CLIPS_JSON
from workers.highlight_detector import Highlight, Segment

_CLIP_KEYS = ("start", "end", "hook_hint", "hook", "title_hint")


def _video_id_from_path(video_path: str | None) -> str:
    if not video_path:
        return "video_1"
    return os.path.splitext(os.path.basename(video_path))[0]


def _default_clips_path(video_id: str) -> str:
    return os.path.join(MANUAL_CLIPS_DIR, f"{video_id}.json")


def _parse_clips_payload(data: Any, *, source: str) -> list[dict[str, Any]]:
    if isinstance(data, list):
        clips = data
    elif isinstance(data, dict):
        clips = data.get("clips") or data.get("highlights") or data.get("shorts") or []
    else:
        raise ValueError(f"{source}: expected JSON object or array")

    if not isinstance(clips, list):
        raise ValueError(f"{source}: clips must be a list")

    out: list[dict[str, Any]] = []
    for i, item in enumerate(clips, start=1):
        if not isinstance(item, dict):
            print(f"[manual_highlight] Skipping clip {i}: not an object")
            continue
        try:
            start = float(item.get("start", item.get("start_sec", item.get("start_seconds"))))
            end = float(item.get("end", item.get("end_sec", item.get("end_seconds"))))
        except (TypeError, ValueError):
            print(f"[manual_highlight] Skipping clip {i}: missing start/end")
            continue
        if end <= start:
            print(f"[manual_highlight] Skipping clip {i}: end must be after start")
            continue
        hook_hint = str(
            item.get("hook_hint")
            or item.get("hook")
            or item.get("title_hint")
            or ""
        ).strip()
        out.append({"start": start, "end": end, "hook_hint": hook_hint})
    return out


def load_manual_clip_defs(video_path: str | None = None) -> list[dict[str, Any]]:
    """
    Load manual clips from (first match wins):
      1) MANUAL_CLIPS_JSON env inline JSON
      2) MANUAL_CLIPS_FILE env path
      3) storage/manual_clips/{video_id}.json
    """
    if MANUAL_CLIPS_JSON.strip():
        try:
            data = json.loads(MANUAL_CLIPS_JSON)
        except json.JSONDecodeError as exc:
            raise ValueError(f"MANUAL_CLIPS_JSON is invalid JSON: {exc}") from exc
        return _parse_clips_payload(data, source="MANUAL_CLIPS_JSON")

    candidates: list[str] = []
    if MANUAL_CLIPS_FILE.strip():
        path = MANUAL_CLIPS_FILE.strip()
        if not os.path.isabs(path):
            path = os.path.join(BASE_DIR, path)
        candidates.append(path)

    video_id = _video_id_from_path(video_path)
    candidates.append(_default_clips_path(video_id))

    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            clips = _parse_clips_payload(data, source=path)
            print(f"[manual_highlight] Loaded {len(clips)} clip(s) from {path}")
            return clips
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            print(f"[manual_highlight] Failed to read {path}: {exc}")
            continue

    tried = ", ".join(candidates)
    raise FileNotFoundError(
        f"No manual clips file found. Tried: {tried}. "
        f"Create storage/manual_clips/{video_id}.json or set MANUAL_CLIPS_FILE."
    )


def _collect_text(segments: list[Segment], start: float, end: float) -> str:
    parts = [
        s["text"].strip()
        for s in segments
        if s["end"] > start and s["start"] < end and s["text"].strip()
    ]
    return " ".join(parts)


def detect_manual_highlights(
    segments: list[Segment],
    *,
    video_path: str | None,
    total_dur: float,
) -> list[Highlight]:
    """Build highlights from user-defined start/end pairs + hook hints."""
    defs = load_manual_clip_defs(video_path)
    if not defs:
        print("[manual_highlight] No clips defined.")
        return []

    all_segments: list[Segment] = [
        {"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip()}
        for s in segments
        if s.get("text", "").strip()
    ]

    highlights: list[Highlight] = []
    for i, clip in enumerate(defs, start=1):
        start = max(0.0, float(clip["start"]))
        end = min(float(clip["end"]), total_dur)
        if end <= start:
            print(f"[manual_highlight] Clip {i} out of range — skipped")
            continue

        text = _collect_text(all_segments, start, end)
        hook_hint = clip.get("hook_hint") or ""
        highlights.append({
            "start": start,
            "end": end,
            "text": text,
            "score": 1.0,
            "hook_hint": hook_hint,
            "reason": "manual",
        })

    highlights.sort(key=lambda h: h["start"])
    return highlights
