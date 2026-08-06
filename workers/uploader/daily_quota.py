"""Persistent per-platform daily upload counters (YouTube, Instagram)."""

from __future__ import annotations

import json
import os
import threading
from datetime import date, datetime, timezone
from typing import Any, Optional

from config.settings import (
    INSTAGRAM_DAILY_UPLOAD_LIMIT,
    UPLOAD_DAILY_QUOTA_FILE,
    YOUTUBE_DAILY_UPLOAD_LIMIT,
)

_lock = threading.Lock()

PLATFORMS = ("youtube", "instagram")


def _today_key() -> str:
    return date.today().isoformat()


def _daily_limit(platform: str) -> int:
    platform = (platform or "youtube").lower()
    if platform == "instagram":
        return max(0, int(INSTAGRAM_DAILY_UPLOAD_LIMIT))
    return max(0, int(YOUTUBE_DAILY_UPLOAD_LIMIT))


def _load_quota() -> dict[str, Any]:
    path = UPLOAD_DAILY_QUOTA_FILE
    if not os.path.isfile(path):
        return {"platforms": {}}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"platforms": {}}
        data.setdefault("platforms", {})
        return data
    except Exception:
        return {"platforms": {}}


def _save_quota(data: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(UPLOAD_DAILY_QUOTA_FILE), exist_ok=True)
    with open(UPLOAD_DAILY_QUOTA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_daily_count(platform: str, *, day: Optional[str] = None) -> int:
    """Uploads recorded for platform on day (default: today, local date)."""
    platform = (platform or "youtube").lower()
    day = day or _today_key()
    with _lock:
        platforms = _load_quota().get("platforms") or {}
        entry = (platforms.get(platform) or {}).get(day) or {}
        return int(entry.get("count") or 0)


def get_daily_limit(platform: str) -> int:
    """Configured daily cap; 0 means unlimited."""
    return _daily_limit(platform)


def remaining_today(platform: str) -> Optional[int]:
    """Remaining uploads today, or None when no daily limit is configured."""
    limit = _daily_limit(platform)
    if limit <= 0:
        return None
    return max(0, limit - get_daily_count(platform))


def can_upload_today(platform: str, *, ignore_daily_limit: bool = False) -> bool:
    if ignore_daily_limit:
        return True
    remaining = remaining_today(platform)
    return remaining is None or remaining > 0


def record_daily_upload(platform: str) -> int:
    """Increment today's counter after a successful upload. Returns new count."""
    platform = (platform or "youtube").lower()
    day = _today_key()
    now = datetime.now(timezone.utc).isoformat()
    with _lock:
        data = _load_quota()
        platforms = data.setdefault("platforms", {})
        plat = platforms.setdefault(platform, {})
        day_entry = plat.setdefault(day, {"count": 0})
        day_entry["count"] = int(day_entry.get("count") or 0) + 1
        day_entry["last_upload_at"] = now
        _save_quota(data)
        return int(day_entry["count"])


def cap_upload_batch(
    platform: str,
    targets: list[str],
    *,
    run_limit: Optional[int] = None,
    ignore_daily_limit: bool = False,
) -> list[str]:
    """Apply per-run limit and remaining daily quota to the upload queue."""
    capped = list(targets)
    if run_limit is not None:
        capped = capped[: max(0, int(run_limit))]
    if not ignore_daily_limit:
        remaining = remaining_today(platform)
        if remaining is not None:
            capped = capped[:remaining]
    return capped


def format_quota_status(platform: str) -> str:
    """Human-readable quota line for CLI output."""
    platform = (platform or "youtube").lower()
    label = "YouTube" if platform == "youtube" else "Instagram"
    limit = _daily_limit(platform)
    if limit <= 0:
        return f"Daily upload quota ({label}): unlimited"
    used = get_daily_count(platform)
    remaining = max(0, limit - used)
    return (
        f"Daily upload quota ({label}): {used}/{limit} used today, "
        f"{remaining} remaining"
    )


def print_quota_status(platform: str) -> None:
    print(format_quota_status(platform))
