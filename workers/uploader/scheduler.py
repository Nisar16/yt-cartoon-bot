"""Map visibility / publish_time into a YouTube videos.insert status body."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional


def _normalize_iso(publish_time: str) -> str:
    """Accept common ISO forms and return RFC3339 UTC for YouTube."""
    text = publish_time.strip()
    if text.endswith("Z"):
        return text
    try:
        # fromisoformat handles 2026-07-23T18:00:00+00:00 and without tz
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return text


def build_status(
    visibility: Optional[str] = None,
    *,
    publish_time: Optional[str] = None,
    made_for_kids: bool = False,
) -> dict[str, Any]:
    """
    Build YouTube `status` object.

    visibility: private | unlisted | public | scheduled
    scheduled requires publish_time (ISO-8601); video stays private until then.
    """
    vis = (visibility or "private").strip().lower()
    status: dict[str, Any] = {
        "selfDeclaredMadeForKids": bool(made_for_kids),
    }

    if vis in ("scheduled", "schedule"):
        if not publish_time:
            # Fall back to private if no schedule time configured
            status["privacyStatus"] = "private"
            return status
        status["privacyStatus"] = "private"
        status["publishAt"] = _normalize_iso(publish_time)
        return status

    if vis not in ("private", "unlisted", "public"):
        vis = "private"

    status["privacyStatus"] = vis

    # Optional future publish while keeping current privacy private/unlisted
    if publish_time and vis == "private":
        status["publishAt"] = _normalize_iso(publish_time)

    return status
