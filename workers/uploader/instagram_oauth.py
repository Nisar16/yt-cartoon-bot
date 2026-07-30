"""
Instagram Graph API helpers — token validate, Page → IG account discovery.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from config.settings import (
    INSTAGRAM_ACCESS_TOKEN,
    INSTAGRAM_GRAPH_VERSION,
    INSTAGRAM_USER_ID,
    META_APP_ID,
    META_APP_SECRET,
)


class InstagramAPIError(RuntimeError):
    def __init__(self, message: str, *, payload: Optional[dict] = None):
        super().__init__(message)
        self.payload = payload or {}


def graph_base() -> str:
    ver = (INSTAGRAM_GRAPH_VERSION or "v21.0").strip()
    if not ver.startswith("v"):
        ver = f"v{ver}"
    return f"https://graph.facebook.com/{ver}"


def graph_get(path: str, params: dict[str, Any], *, token: str) -> dict[str, Any]:
    q = dict(params)
    q["access_token"] = token
    if path.startswith("http"):
        url = path
        if "access_token=" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}access_token={urllib.parse.quote(token)}"
    else:
        url = f"{graph_base()}/{path.lstrip('/')}?{urllib.parse.urlencode(q)}"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(body)
        except Exception:
            payload = {"raw": body}
        msg = (
            (payload.get("error") or {}).get("message")
            if isinstance(payload.get("error"), dict)
            else body
        )
        raise InstagramAPIError(f"Graph GET failed: {msg}", payload=payload) from e


def graph_post(
    path: str,
    data: dict[str, Any],
    *,
    token: str,
    timeout: int = 120,
) -> dict[str, Any]:
    payload = dict(data)
    payload["access_token"] = token
    body = urllib.parse.urlencode(payload).encode("utf-8")
    url = f"{graph_base()}/{path.lstrip('/')}"
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            err_payload = json.loads(raw)
        except Exception:
            err_payload = {"raw": raw}
        msg = (
            (err_payload.get("error") or {}).get("message")
            if isinstance(err_payload.get("error"), dict)
            else raw
        )
        raise InstagramAPIError(f"Graph POST failed: {msg}", payload=err_payload) from e


def exchange_long_lived_user_token(short_token: str) -> str:
    """Exchange a short-lived user token for a ~60-day long-lived token."""
    if not META_APP_ID or not META_APP_SECRET:
        raise InstagramAPIError(
            "META_APP_ID and META_APP_SECRET required for long-lived token exchange"
        )
    q = urllib.parse.urlencode(
        {
            "grant_type": "fb_exchange_token",
            "client_id": META_APP_ID,
            "client_secret": META_APP_SECRET,
            "fb_exchange_token": short_token,
        }
    )
    url = f"{graph_base()}/oauth/access_token?{q}"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise InstagramAPIError(f"Long-lived exchange failed: {body}") from e
    token = data.get("access_token")
    if not token:
        raise InstagramAPIError(
            "Long-lived exchange returned no access_token", payload=data
        )
    return token


def debug_token(token: str) -> dict[str, Any]:
    if not META_APP_ID or not META_APP_SECRET:
        return {}
    app_token = f"{META_APP_ID}|{META_APP_SECRET}"
    return graph_get(
        "debug_token",
        {"input_token": token},
        token=app_token,
    )


def list_pages(user_token: str) -> list[dict[str, Any]]:
    """Return Facebook Pages the user manages (with page access tokens)."""
    data = graph_get(
        "me/accounts",
        {"fields": "id,name,access_token,instagram_business_account"},
        token=user_token,
    )
    return list(data.get("data") or [])


def get_ig_account(page_token: str, ig_user_id: str) -> dict[str, Any]:
    data = graph_get(
        ig_user_id,
        {"fields": "id,username,name,profile_picture_url"},
        token=page_token,
    )
    return data


def discover_ig_accounts(user_token: str) -> list[dict[str, Any]]:
    """
    Discover Instagram Business accounts linked to the user's Pages.

    Each item: page_id, page_name, page_access_token, ig_user_id, username
    """
    pages = list_pages(user_token)
    found: list[dict[str, Any]] = []
    for page in pages:
        ig = page.get("instagram_business_account") or {}
        ig_id = ig.get("id")
        if not ig_id:
            continue
        page_token = page.get("access_token") or user_token
        try:
            profile = get_ig_account(page_token, ig_id)
        except InstagramAPIError:
            profile = {"id": ig_id}
        found.append(
            {
                "page_id": page.get("id"),
                "page_name": page.get("name"),
                "page_access_token": page_token,
                "ig_user_id": profile.get("id") or ig_id,
                "username": profile.get("username") or "",
                "name": profile.get("name") or page.get("name") or "",
            }
        )
    return found


def resolve_env_account() -> Optional[dict[str, Any]]:
    """Build an account dict from .env INSTAGRAM_ACCESS_TOKEN + INSTAGRAM_USER_ID."""
    token = (INSTAGRAM_ACCESS_TOKEN or "").strip()
    ig_id = (INSTAGRAM_USER_ID or "").strip()
    if not token or not ig_id:
        return None
    username = ""
    name = ""
    try:
        profile = get_ig_account(token, ig_id)
        username = profile.get("username") or ""
        name = profile.get("name") or ""
    except Exception:
        pass
    return {
        "page_id": "",
        "page_name": "",
        "page_access_token": token,
        "ig_user_id": ig_id,
        "username": username,
        "name": name or ig_id,
    }
