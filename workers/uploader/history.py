"""
Duplicate-upload history + upload logging.

History key = SHA-256 of file bytes + platform (same file can go to YT and IG).
Legacy single-key entries (no platform suffix) are treated as youtube.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from typing import Any, Optional

from config.settings import LOGS_DIR, UPLOAD_HISTORY_FILE, UPLOAD_LOG_FILE

_lock = threading.Lock()


def file_sha256(path: str, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _history_key(digest: str, platform: str) -> str:
    return f"{digest}:{platform}"


def _load_history() -> dict[str, Any]:
    path = UPLOAD_HISTORY_FILE
    if not os.path.isfile(path):
        return {"videos": {}}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"videos": {}}
        data.setdefault("videos", {})
        return data
    except Exception:
        return {"videos": {}}


def _save_history(data: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(UPLOAD_HISTORY_FILE), exist_ok=True)
    with open(UPLOAD_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def find_history(
    video_path: str,
    platform: str = "youtube",
) -> Optional[dict[str, Any]]:
    """Return prior upload record for this file on the given platform."""
    if not os.path.isfile(video_path):
        return None
    digest = file_sha256(video_path)
    platform = (platform or "youtube").lower()
    with _lock:
        videos = _load_history()["videos"]
        entry = videos.get(_history_key(digest, platform))
        if entry:
            return {"sha256": digest, **entry}
        # Legacy: bare sha256 key counted as youtube
        if platform == "youtube":
            legacy = videos.get(digest)
            if legacy and (legacy.get("platform") or "youtube") == "youtube":
                return {"sha256": digest, **legacy}
    return None


def record_history(
    video_path: str,
    *,
    video_id: str,
    title: str,
    url: str,
    platform: str = "youtube",
    status: str = "uploaded",
) -> str:
    digest = file_sha256(video_path)
    platform = (platform or "youtube").lower()
    entry = {
        "video_id": video_id,
        "title": title,
        "url": url,
        "platform": platform,
        "status": status,
        "path": os.path.abspath(video_path),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    with _lock:
        data = _load_history()
        data["videos"][_history_key(digest, platform)] = entry
        _save_history(data)
    return digest


def log_upload(
    *,
    title: str,
    video_id: Optional[str],
    status: str,
    retries: int = 0,
    duration_sec: float = 0.0,
    path: str = "",
    error: str = "",
    response: Optional[dict] = None,
    platform: str = "",
) -> None:
    os.makedirs(LOGS_DIR, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    plat = f" | platform={platform}" if platform else ""
    line = (
        f"{ts}{plat} | status={status} | id={video_id or '-'} | retries={retries} | "
        f"duration={duration_sec:.1f}s | title={title!r} | path={path}"
    )
    if error:
        line += f" | error={error}"
    if response:
        line += f" | api={json.dumps(response, ensure_ascii=False)[:300]}"
    with _lock:
        with open(UPLOAD_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
