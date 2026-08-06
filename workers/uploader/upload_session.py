"""Persistent upload queue — resume until the last short is uploaded."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from config.settings import UPLOAD_SESSION_FILE

_lock = threading.Lock()

STOP_COMPLETE = "complete"
STOP_DAILY_LIMIT = "daily_limit"
STOP_RUN_LIMIT = "run_limit"
STOP_PLATFORM_QUOTA = "platform_quota"
STOP_FAILED = "failed"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_sessions() -> dict[str, Any]:
    if not os.path.isfile(UPLOAD_SESSION_FILE):
        return {"platforms": {}}
    try:
        with open(UPLOAD_SESSION_FILE, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"platforms": {}}
        data.setdefault("platforms", {})
        return data
    except Exception:
        return {"platforms": {}}


def _save_sessions(data: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(UPLOAD_SESSION_FILE), exist_ok=True)
    with open(UPLOAD_SESSION_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _platform_entry(platform: str) -> dict[str, Any]:
    platform = (platform or "youtube").lower()
    with _lock:
        data = _load_sessions()
        return dict((data.get("platforms") or {}).get(platform) or {})


def is_uploaded(path: str, platform: str, *, force: bool, uploaded_check: Callable[[str], bool]) -> bool:
    if force:
        return False
    return uploaded_check(path)


def resolve_queue(
    platform: str,
    discovered: list[str],
    *,
    explicit_paths: Optional[list[str]] = None,
    force: bool = False,
    uploaded_check: Callable[[str], bool],
) -> tuple[list[str], list[str], bool]:
    """
    Return (full_queue, remaining_queue, resumed).

    full_queue — every short in the current batch (uploaded + pending).
    remaining_queue — shorts still waiting to upload, in order.
    """
    platform = (platform or "youtube").lower()
    explicit = [os.path.abspath(p) for p in (explicit_paths or [])]

    if explicit:
        queue = explicit
        resumed = False
    else:
        entry = _platform_entry(platform)
        saved_queue = [os.path.abspath(p) for p in (entry.get("queue") or [])]
        saved_queue = [p for p in saved_queue if os.path.isfile(p)]
        discovered_abs = [os.path.abspath(p) for p in discovered]

        if saved_queue:
            queue = list(saved_queue)
            for path in discovered_abs:
                if path not in queue:
                    queue.append(path)
            resumed = bool(entry.get("last_stop_reason")) and entry.get("last_stop_reason") != STOP_COMPLETE
        else:
            queue = discovered_abs
            resumed = False

    remaining = [
        p
        for p in queue
        if os.path.isfile(p)
        and not is_uploaded(p, platform, force=force, uploaded_check=uploaded_check)
    ]
    return queue, remaining, resumed


def save_session(
    platform: str,
    queue: list[str],
    *,
    stop_reason: str,
    last_path: str = "",
    uploaded_check: Optional[Callable[[str], bool]] = None,
) -> None:
    platform = (platform or "youtube").lower()
    queue = [os.path.abspath(p) for p in queue]

    with _lock:
        data = _load_sessions()
        platforms = data.setdefault("platforms", {})
        prev = platforms.get(platform) or {}
        uploaded_so_far = 0
        remaining = len(queue)
        if uploaded_check:
            uploaded_so_far = sum(1 for p in queue if uploaded_check(p))
            remaining = sum(
                1 for p in queue if os.path.isfile(p) and not uploaded_check(p)
            )
        entry: dict[str, Any] = {
            "queue": queue,
            "updated_at": _now_iso(),
            "last_stop_reason": stop_reason,
            "last_path": os.path.abspath(last_path) if last_path else prev.get("last_path", ""),
            "uploaded_in_batch": uploaded_so_far,
            "remaining_in_batch": remaining,
        }
        if not prev.get("started_at"):
            entry["started_at"] = _now_iso()
        else:
            entry["started_at"] = prev["started_at"]
        if stop_reason == STOP_COMPLETE or remaining == 0:
            platforms.pop(platform, None)
        else:
            platforms[platform] = entry
        _save_sessions(data)


def update_session_after_upload(
    platform: str,
    queue: list[str],
    uploaded_path: str,
    *,
    uploaded_check: Callable[[str], bool],
) -> None:
    """Persist progress after each successful upload."""
    platform = (platform or "youtube").lower()
    remaining = [
        p
        for p in queue
        if os.path.isfile(p) and not uploaded_check(p)
    ]
    if not remaining:
        save_session(platform, queue, stop_reason=STOP_COMPLETE, last_path=uploaded_path)
        return

    with _lock:
        data = _load_sessions()
        platforms = data.setdefault("platforms", {})
        prev = platforms.get(platform) or {}
        uploaded_so_far = sum(1 for p in queue if uploaded_check(p))
        platforms[platform] = {
            "queue": [os.path.abspath(p) for p in queue],
            "started_at": prev.get("started_at") or _now_iso(),
            "updated_at": _now_iso(),
            "last_stop_reason": prev.get("last_stop_reason", ""),
            "last_path": os.path.abspath(uploaded_path),
            "uploaded_in_batch": uploaded_so_far,
            "remaining_in_batch": len(remaining),
        }
        _save_sessions(data)


def session_summary(
    platform: str,
    full_queue: list[str],
    remaining: list[str],
    *,
    resumed: bool,
    uploaded_check: Callable[[str], bool],
) -> str:
    platform = (platform or "youtube").lower()
    label = "YouTube" if platform == "youtube" else "Instagram"
    total = len(full_queue)
    done = sum(1 for p in full_queue if uploaded_check(p))
    left = len(remaining)

    if total == 0:
        return f"Upload session ({label}): no shorts in queue"

    entry = _platform_entry(platform)
    reason = entry.get("last_stop_reason") or ""
    reason_text = {
        STOP_DAILY_LIMIT: "stopped: daily limit",
        STOP_RUN_LIMIT: "stopped: --limit for this run",
        STOP_PLATFORM_QUOTA: "stopped: platform quota",
        STOP_FAILED: "stopped: upload error",
    }.get(reason, "")

    if left == 0:
        return f"Upload session ({label}): all {total} short(s) uploaded"

    if resumed and reason_text:
        return (
            f"Upload session ({label}): resuming — {done}/{total} done, "
            f"{left} left ({reason_text})"
        )
    if done > 0:
        return (
            f"Upload session ({label}): continuing — {done}/{total} done, "
            f"{left} left"
        )
    return f"Upload session ({label}): {total} short(s) in queue, {left} to upload"


def print_session_summary(
    platform: str,
    full_queue: list[str],
    remaining: list[str],
    *,
    resumed: bool,
    uploaded_check: Callable[[str], bool],
) -> None:
    print(session_summary(platform, full_queue, remaining, resumed=resumed, uploaded_check=uploaded_check))
