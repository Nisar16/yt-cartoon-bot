"""
Instagram account registry (multi-account, similar to YouTube channels).
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

from config.settings import STORAGE_DIR

UPLOADS_DIR = os.path.join(STORAGE_DIR, "uploads")
INSTAGRAM_TOKENS_DIR = os.path.join(UPLOADS_DIR, "instagram_tokens")
INSTAGRAM_ACCOUNTS_FILE = os.path.join(UPLOADS_DIR, "instagram_accounts.json")

try:
    from config import settings as _settings

    UPLOADS_DIR = getattr(_settings, "UPLOADS_DIR", None) or UPLOADS_DIR
    INSTAGRAM_TOKENS_DIR = (
        getattr(_settings, "INSTAGRAM_TOKENS_DIR", None) or INSTAGRAM_TOKENS_DIR
    )
    INSTAGRAM_ACCOUNTS_FILE = (
        getattr(_settings, "INSTAGRAM_ACCOUNTS_FILE", None) or INSTAGRAM_ACCOUNTS_FILE
    )
except Exception:
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dirs() -> None:
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    os.makedirs(INSTAGRAM_TOKENS_DIR, exist_ok=True)


def _load_registry() -> dict[str, Any]:
    _ensure_dirs()
    path = INSTAGRAM_ACCOUNTS_FILE
    if not os.path.isfile(path):
        return {"accounts": {}}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"accounts": {}}
        data.setdefault("accounts", {})
        return data
    except Exception:
        return {"accounts": {}}


def _save_registry(data: dict[str, Any]) -> None:
    _ensure_dirs()
    with open(INSTAGRAM_ACCOUNTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def token_path_for(ig_user_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", ig_user_id)
    return os.path.join(INSTAGRAM_TOKENS_DIR, f"{safe}.json")


def list_accounts() -> list[dict[str, Any]]:
    import_env_account()
    accounts = list((_load_registry().get("accounts") or {}).values())
    accounts.sort(key=lambda a: (a.get("username") or a.get("name") or "").lower())
    return accounts


def get_account(ig_user_id: str) -> Optional[dict[str, Any]]:
    return (_load_registry().get("accounts") or {}).get(ig_user_id)


def find_account(query: str) -> Optional[dict[str, Any]]:
    q = (query or "").strip().lstrip("@")
    if not q:
        return None
    accounts = list_accounts()
    for acc in accounts:
        if acc.get("ig_user_id") == q:
            return acc
    ql = q.lower()
    for acc in accounts:
        if (acc.get("username") or "").lower() == ql:
            return acc
        if (acc.get("name") or "").lower() == ql:
            return acc
    matches = [
        a
        for a in accounts
        if ql in (a.get("username") or "").lower() or ql in (a.get("name") or "").lower()
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def _read_token_file(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return str(data.get("access_token") or "")


def load_access_token(account: dict[str, Any]) -> str:
    path = account.get("token_path") or ""
    if path and os.path.isfile(path):
        return _read_token_file(path)
    return str(account.get("access_token") or "")


def register_account(info: dict[str, Any], access_token: str) -> dict[str, Any]:
    ig_id = info.get("ig_user_id") or ""
    if not ig_id:
        raise ValueError("Missing ig_user_id")
    if not access_token:
        raise ValueError("Missing access_token")

    dest = token_path_for(ig_id)
    _ensure_dirs()
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(
            {
                "access_token": access_token,
                "ig_user_id": ig_id,
                "updated_at": _now(),
            },
            f,
            indent=2,
        )

    entry = {
        "ig_user_id": ig_id,
        "username": info.get("username") or "",
        "name": info.get("name") or info.get("page_name") or ig_id,
        "page_id": info.get("page_id") or "",
        "page_name": info.get("page_name") or "",
        "token_path": os.path.abspath(dest),
        "updated_at": _now(),
    }
    data = _load_registry()
    data["accounts"][ig_id] = entry
    data["last_used_id"] = ig_id
    _save_registry(data)
    return entry


def set_last_used(ig_user_id: str) -> None:
    data = _load_registry()
    if ig_user_id in (data.get("accounts") or {}):
        data["last_used_id"] = ig_user_id
        _save_registry(data)


def import_env_account() -> None:
    """If registry empty and .env has token+user id, import once."""
    data = _load_registry()
    if data.get("accounts"):
        return
    try:
        from workers.uploader.instagram_oauth import resolve_env_account

        info = resolve_env_account()
        if not info:
            return
        register_account(info, info["page_access_token"])
        print(
            f"Imported Instagram account from .env: "
            f"@{info.get('username') or info.get('ig_user_id')}"
        )
    except Exception as exc:
        print(f"Could not import Instagram .env account: {exc}")


def add_account_interactive() -> dict[str, Any]:
    """
    Prompt for a Meta user/page token, discover IG accounts, let user pick one.
    """
    from workers.uploader.instagram_oauth import (
        InstagramAPIError,
        discover_ig_accounts,
        exchange_long_lived_user_token,
    )

    print(
        "\nPaste a Meta User access token (or Page token) with Instagram publish "
        "permissions.\n"
        "Generate one in Meta Developer → Graph API Explorer, or use a long-lived "
        "Page token.\n"
    )
    token = input("Access token: ").strip()
    if not token:
        raise RuntimeError("No token provided")

    # Optional long-lived exchange
    try:
        from config.settings import META_APP_ID, META_APP_SECRET

        if META_APP_ID and META_APP_SECRET:
            ans = input("Exchange for long-lived token? [Y/n]: ").strip().lower()
            if ans in ("", "y", "yes"):
                token = exchange_long_lived_user_token(token)
                print("Long-lived token ready.")
    except InstagramAPIError as exc:
        print(f"Long-lived exchange skipped: {exc}")

    print("Discovering Instagram Business accounts...")
    try:
        accounts = discover_ig_accounts(token)
    except InstagramAPIError as exc:
        # Token might already be a Page token — try env-style single id
        print(f"Page list failed ({exc}).")
        ig_id = input(
            "Enter numeric IG Business user id (digits only, not @username): "
        ).strip()
        if not ig_id:
            raise
        if not ig_id.isdigit():
            raise RuntimeError(
                f"Invalid id {ig_id!r}. Use the numeric Instagram Business "
                "Account id from Graph API Explorer (usually starts with 178414…), "
                "not your @username."
            )
        info = {
            "ig_user_id": ig_id,
            "username": "",
            "name": ig_id,
            "page_id": "",
            "page_name": "",
            "page_access_token": token,
        }
        entry = register_account(info, token)
        print(f"\nAdded Instagram account: {entry.get('name')} ({entry.get('ig_user_id')})")
        return entry

    if not accounts:
        raise RuntimeError(
            "No Instagram Business accounts found on your Pages.\n"
            "Convert IG to Business/Creator and link it to a Facebook Page first."
        )

    print("\nFound Instagram accounts:")
    for i, acc in enumerate(accounts, start=1):
        handle = f"@{acc['username']}" if acc.get("username") else acc.get("ig_user_id")
        print(f"  {i}) {handle}  (Page: {acc.get('page_name')})")
    choice = input("\nChoice: ").strip()
    if not choice.isdigit() or not (1 <= int(choice) <= len(accounts)):
        raise RuntimeError("Invalid choice")
    selected = accounts[int(choice) - 1]
    entry = register_account(selected, selected["page_access_token"])
    handle = f"@{entry['username']}" if entry.get("username") else entry["ig_user_id"]
    print(f"\nAdded Instagram account: {handle}")
    return entry


def prompt_select_account(
    *,
    allow_add: bool = True,
    query: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    if query:
        found = find_account(query)
        if found:
            set_last_used(found["ig_user_id"])
            return found
        print(f"No connected Instagram account matched: {query!r}")

    while True:
        accounts = list_accounts()
        print("\n========== Select Instagram account ==========\n")
        if not accounts:
            print("No Instagram accounts connected yet.")
        else:
            for i, acc in enumerate(accounts, start=1):
                handle = f"@{acc['username']}" if acc.get("username") else acc.get("ig_user_id")
                print(f"  {i}) {handle}  — {acc.get('name')}")
                print(f"     id: {acc.get('ig_user_id')}")
        if allow_add:
            print("  a) Add account (paste Meta token)")
        print("  q) Quit")
        choice = input("\nChoice: ").strip().lower()
        if choice in ("q", "quit", "exit"):
            return None
        if allow_add and choice in ("a", "add", "+"):
            try:
                return add_account_interactive()
            except Exception as exc:
                print(f"Add account failed: {exc}")
                continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(accounts):
                selected = accounts[idx - 1]
                set_last_used(selected["ig_user_id"])
                handle = (
                    f"@{selected['username']}"
                    if selected.get("username")
                    else selected.get("ig_user_id")
                )
                print(f"\nUsing Instagram: {handle}")
                return selected
        print("Invalid choice. Try again.")
