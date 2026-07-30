"""Thumbnail discovery and optional mid-frame extraction."""

from __future__ import annotations

import os
import subprocess
from typing import Optional

from config.settings import AUTO_THUMBNAIL


def find_existing_thumbnail(video_path: str) -> Optional[str]:
    """Look for sidecar images next to the short."""
    base = os.path.splitext(video_path)[0]
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = base + ext
        if os.path.isfile(candidate):
            return candidate
    # also accept explicit *_thumb.*
    for ext in (".jpg", ".jpeg", ".png"):
        candidate = f"{base}_thumb{ext}"
        if os.path.isfile(candidate):
            return candidate
    return None


def extract_mid_frame(video_path: str, output_path: Optional[str] = None) -> Optional[str]:
    """Extract a JPEG around the middle of the clip via ffmpeg."""
    if not os.path.isfile(video_path):
        return None
    out = output_path or (os.path.splitext(video_path)[0] + ".jpg")
    try:
        # Probe duration
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                video_path,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        dur = float((probe.stdout or "1").strip() or "1")
        ts = max(0.5, min(dur * 0.4, max(0.0, dur - 0.5)))
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ts:.2f}",
                "-i",
                video_path,
                "-frames:v",
                "1",
                "-q:v",
                "2",
                out,
            ],
            capture_output=True,
            check=False,
        )
        if os.path.isfile(out) and os.path.getsize(out) > 0:
            return out
    except Exception as exc:
        print(f"  Thumbnail extract skipped: {exc}")
    return None


def resolve_thumbnail(
    video_path: str,
    explicit: Optional[str] = None,
) -> Optional[str]:
    """
    Return a thumbnail path if available.

    Order: explicit path -> sidecar image -> auto mid-frame (if AUTO_THUMBNAIL).
    Never raises — missing thumb is OK.
    """
    if explicit and os.path.isfile(explicit):
        return explicit
    existing = find_existing_thumbnail(video_path)
    if existing:
        return existing
    if not AUTO_THUMBNAIL:
        return None
    return extract_mid_frame(video_path)


def set_youtube_thumbnail(youtube, video_id: str, thumb_path: str) -> bool:
    """Upload thumbnail via thumbnails.set. Returns True on success."""
    if not thumb_path or not os.path.isfile(thumb_path):
        return False
    try:
        from googleapiclient.http import MediaFileUpload

        media = MediaFileUpload(thumb_path, mimetype="image/jpeg", resumable=False)
        youtube.thumbnails().set(videoId=video_id, media_body=media).execute()
        print(f"  Thumbnail set: {os.path.basename(thumb_path)}")
        return True
    except Exception as exc:
        # Custom thumbs may require channel verification — never fail the upload
        print(f"  Thumbnail upload skipped: {exc}")
        return False
