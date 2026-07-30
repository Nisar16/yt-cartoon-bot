"""
Multi-channel YouTube registry.

YouTube OAuth is bound to ONE channel per login. To support multiple channels
under the same Google email we store one token file per channel and let the
user pick which channel to use on each upload run.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

from config.settings import STORAGE_DIR, YOUTUBE_TOKEN_FILE

UPLOADS_DIR = os.path.join(STORAGE_DIR, "uploads")
YOUTUBE_TOKENS_DIR = os.path.join(UPLOADS_DIR, "youtube_tokens")
YOUTUBE_CHANNELS_FILE = os.path.join(UPLOADS_DIR, "youtube_channels.json")

# Prefer settings if present (ignore empty / missing values)
try:
    from config import settings as _settings

    _uploads = getattr(_settings, "UPLOADS_DIR", "") or ""
    _tokens = getattr(_settings, "YOUTUBE_TOKENS_DIR", "") or ""
    _file = getattr(_settings, "YOUTUBE_CHANNELS_FILE", "") or ""
    if _uploads:
        UPLOADS_DIR = _uploads
    if _tokens:
        YOUTUBE_TOKENS_DIR = _tokens
    if _file:
        YOUTUBE_CHANNELS_FILE = _file
except Exception:
    pass



def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dirs() -> None:
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    os.makedirs(YOUTUBE_TOKENS_DIR, exist_ok=True)


def _load_registry() -> dict[str, Any]:
    _ensure_dirs()
    path = YOUTUBE_CHANNELS_FILE
    if not os.path.isfile(path):
        return {"channels": {}}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"channels": {}}
        data.setdefault("channels", {})
        return data
    except Exception:
        return {"channels": {}}


def _save_registry(data: dict[str, Any]) -> None:
    _ensure_dirs()
    with open(YOUTUBE_CHANNELS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def token_path_for(channel_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", channel_id)
    return os.path.join(YOUTUBE_TOKENS_DIR, f"{safe}.json")


def list_channels() -> list[dict[str, Any]]:
    """Return connected channels sorted by title."""
    migrate_legacy_token()
    channels = _load_registry().get("channels") or {}
    items = list(channels.values())
    items.sort(key=lambda c: (c.get("title") or "").lower())
    return items


def get_channel(channel_id: str) -> Optional[dict[str, Any]]:
    return (_load_registry().get("channels") or {}).get(channel_id)


def find_channel(query: str) -> Optional[dict[str, Any]]:
    """Match by channel id, exact title, or case-insensitive title contains."""
    q = (query or "").strip()
    if not q:
        return None
    channels = list_channels()
    for ch in channels:
        if ch.get("id") == q:
            return ch
    ql = q.lower()
    for ch in channels:
        if (ch.get("title") or "").lower() == ql:
            return ch
    matches = [ch for ch in channels if ql in (ch.get("title") or "").lower()]
    if len(matches) == 1:
        return matches[0]
    return None


def register_channel(info: dict[str, Any], token_path: str) -> dict[str, Any]:
    channel_id = info.get("id") or ""
    if not channel_id:
        raise ValueError("Channel info missing id")
    entry = {
        "id": channel_id,
        "title": info.get("title") or channel_id,
        "custom_url": info.get("custom_url") or "",
        "token_path": os.path.abspath(token_path),
        "updated_at": _now(),
    }
    data = _load_registry()
    data["channels"][channel_id] = entry
    data["last_used_id"] = channel_id
    _save_registry(data)
    return entry


def set_last_used(channel_id: str) -> None:
    data = _load_registry()
    if channel_id in (data.get("channels") or {}):
        data["last_used_id"] = channel_id
        _save_registry(data)


def migrate_legacy_token() -> None:
    """If old root token.json exists and registry empty, import it once."""
    data = _load_registry()
    if data.get("channels"):
        return
    legacy = YOUTUBE_TOKEN_FILE
    if not os.path.isfile(legacy):
        return
    try:
        from workers.uploader.oauth import (
            build_youtube_service_from_token,
            get_channel_info,
        )

        youtube = build_youtube_service_from_token(legacy, interactive=False)
        info = get_channel_info(youtube)
        if not info.get("id"):
            return
        dest = token_path_for(info["id"])
        if os.path.abspath(legacy) != os.path.abspath(dest):
            import shutil

            shutil.copy2(legacy, dest)
        register_channel(info, dest)
        print(f"Imported legacy token into channel registry: {info.get('title')}")
    except Exception as exc:
        print(f"Could not import legacy token.json: {exc}")


def add_channel_interactive() -> dict[str, Any]:
    """
    Open browser OAuth. User must select the desired YouTube channel / Brand Account.
    Saves a dedicated token file and registers the channel.
    """
    from workers.uploader.oauth import (
        authorize_new_channel,
        build_youtube_service_from_token,
        get_channel_info,
    )

    print(
        "\nBrowser will open. Sign in with your Google account, then SELECT the "
        "YouTube channel you want to add (Brand Account picker if shown).\n"
    )
    # Temp token path; rename after we know channel id
    _ensure_dirs()
    temp_path = os.path.join(YOUTUBE_TOKENS_DIR, "_pending.json")
    creds = authorize_new_channel(token_path=temp_path)
    youtube = build_youtube_service_from_token(temp_path, interactive=False, creds=creds)
    info = get_channel_info(youtube)
    if not info.get("id"):
        raise RuntimeError(
            "Login worked but no YouTube channel was returned. "
            "Create a channel first, or pick a Brand Account in the Google picker."
        )
    dest = token_path_for(info["id"])
    if os.path.abspath(temp_path) != os.path.abspath(dest):
        if os.path.isfile(dest):
            os.remove(dest)
        os.replace(temp_path, dest)
    entry = register_channel(info, dest)
    print(f"\nAdded channel: {entry['title']} ({entry['id']})")
    return entry


def prompt_select_channel(
    *,
    allow_add: bool = True,
    query: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """
    Interactive channel picker for uploader.py.

    Returns selected channel entry, or None if user quits.
    """
    if query:
        found = find_channel(query)
        if found:
            set_last_used(found["id"])
            return found
        print(f"No connected channel matched: {query!r}")

    while True:
        channels = list_channels()
        print("\n========== Select YouTube channel ==========\n")
        if not channels:
            print("No channels connected yet.")
        else:
            for i, ch in enumerate(channels, start=1):
                url = ch.get("custom_url") or ""
                extra = f"  @{url.lstrip('@')}" if url else ""
                print(f"  {i}) {ch.get('title')}{extra}")
                print(f"     id: {ch.get('id')}")
        if allow_add:
            print("  a) Add another channel (browser — pick the channel there)")
        print("  q) Quit")
        choice = input("\nChoice: ").strip().lower()
        if choice in ("q", "quit", "exit"):
            return None
        if allow_add and choice in ("a", "add", "+"):
            try:
                return add_channel_interactive()
            except Exception as exc:
                print(f"Add channel failed: {exc}")
                continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(channels):
                selected = channels[idx - 1]
                set_last_used(selected["id"])
                print(f"\nUsing channel: {selected.get('title')}")
                return selected
        print("Invalid choice. Try again.")
