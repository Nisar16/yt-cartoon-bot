"""
YouTube OAuth 2.0 helpers.

Supports:
  - default token.json (legacy)
  - per-channel tokens under storage/uploads/youtube_tokens/
"""

from __future__ import annotations

import json
import os
import pickle
from typing import Any, Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from config.settings import (
    YOUTUBE_CLIENT_SECRET,
    YOUTUBE_PICKLE_TOKEN,
    YOUTUBE_TOKEN_FILE,
)

# upload + channel/playlist management
SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube",
]


def _token_path() -> str:
    return YOUTUBE_TOKEN_FILE


def ensure_client_secret() -> str:
    path = YOUTUBE_CLIENT_SECRET
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Missing OAuth client file: {path}\n"
            "Create a Desktop OAuth client in Google Cloud Console,\n"
            "enable YouTube Data API v3, and save the JSON as client_secret.json."
        )
    return path


def _save_credentials(creds: Credentials, path: Optional[str] = None) -> None:
    path = path or _token_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    data = {
        "token": creds.token,
        "refresh_token": creds.refresh_token,
        "token_uri": creds.token_uri,
        "client_id": creds.client_id,
        "client_secret": creds.client_secret,
        "scopes": list(creds.scopes or SCOPES),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved YouTube auth token -> {path}")


def _load_json_credentials(path: str) -> Optional[Credentials]:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return Credentials.from_authorized_user_info(data, SCOPES)


def _clear_token_file(path: str) -> None:
    try:
        if os.path.isfile(path):
            os.remove(path)
            print(f"Removed invalid token file: {path}")
    except OSError as exc:
        print(f"Could not remove {path}: {exc}")


def _clear_tokens() -> None:
    """Remove broken legacy token files."""
    for path in (_token_path(), YOUTUBE_PICKLE_TOKEN):
        _clear_token_file(path)


def _migrate_pickle_if_needed() -> Optional[Credentials]:
    """Load legacy token.pickle once and rewrite as token.json."""
    pickle_path = YOUTUBE_PICKLE_TOKEN
    json_path = _token_path()
    if os.path.isfile(json_path) or not os.path.isfile(pickle_path):
        return None
    try:
        with open(pickle_path, "rb") as f:
            creds = pickle.load(f)
        if creds:
            _save_credentials(creds, json_path)
            print(f"Migrated {pickle_path} -> {json_path}")
            try:
                os.replace(pickle_path, pickle_path + ".bak")
            except OSError:
                pass
            return creds
    except Exception as exc:
        print(f"Could not migrate token.pickle: {exc}")
    return None


def authorize_new_channel(*, token_path: str) -> Credentials:
    """Force a fresh browser login (channel / Brand Account picker)."""
    ensure_client_secret()
    print("Opening browser for YouTube channel authorization...")
    flow = InstalledAppFlow.from_client_secrets_file(ensure_client_secret(), SCOPES)
    creds = flow.run_local_server(
        port=0,
        prompt="consent",
        access_type="offline",
    )
    _save_credentials(creds, token_path)
    return creds


def _run_browser_login(token_path: Optional[str] = None) -> Credentials:
    return authorize_new_channel(token_path=token_path or _token_path())


def load_credentials(
    *,
    interactive: bool = True,
    token_path: Optional[str] = None,
) -> Credentials:
    """
    Return valid YouTube credentials for a token file.

    Opens the browser only when no usable refresh token exists and interactive=True.
    """
    ensure_client_secret()
    path = token_path or _token_path()

    creds = _load_json_credentials(path)
    if creds is None and path == _token_path():
        creds = _migrate_pickle_if_needed()

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        print("Refreshing YouTube access token...")
        try:
            creds.refresh(Request())
            _save_credentials(creds, path)
            return creds
        except Exception as exc:
            msg = str(exc).lower()
            print(f"Token refresh failed: {exc}")
            if "invalid_grant" in msg or "bad request" in msg:
                print(
                    "Old login is invalid (revoked or from a different Google client). "
                    "Starting a fresh browser login..."
                )
                _clear_token_file(path)
                creds = None
            elif not interactive:
                raise
            else:
                _clear_token_file(path)
                creds = None

    if not interactive:
        raise RuntimeError(
            "YouTube credentials missing or expired. "
            "Run: python setup_youtube.py   or choose 'Add another channel' in uploader."
        )

    return _run_browser_login(path)


def build_youtube_service(*, interactive: bool = True, token_path: Optional[str] = None):
    """Build an authenticated YouTube Data API v3 client."""
    creds = load_credentials(interactive=interactive, token_path=token_path)
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def build_youtube_service_from_token(
    token_path: str,
    *,
    interactive: bool = False,
    creds: Optional[Credentials] = None,
):
    """Build API client from an explicit token path (multi-channel)."""
    if creds is None:
        creds = load_credentials(interactive=interactive, token_path=token_path)
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def get_channel_info(youtube=None) -> dict[str, Any]:
    """Return the authenticated channel (id, title, customUrl)."""
    youtube = youtube or build_youtube_service(interactive=True)
    resp = (
        youtube.channels()
        .list(part="snippet,contentDetails,status", mine=True)
        .execute()
    )
    items = resp.get("items") or []
    if not items:
        return {}
    ch = items[0]
    snip = ch.get("snippet") or {}
    return {
        "id": ch.get("id"),
        "title": snip.get("title"),
        "custom_url": snip.get("customUrl"),
        "uploads_playlist": (ch.get("contentDetails") or {})
        .get("relatedPlaylists", {})
        .get("uploads"),
        "raw": ch,
    }


def credentials_ready(token_path: Optional[str] = None) -> bool:
    """True if the token file exists and can be refreshed without a browser."""
    try:
        path = token_path or _token_path()
        creds = _load_json_credentials(path)
        if creds is None and path == _token_path():
            creds = _migrate_pickle_if_needed()
        if not creds:
            return False
        if creds.valid:
            return True
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            _save_credentials(creds, path)
            return True
    except Exception:
        return False
    return False
