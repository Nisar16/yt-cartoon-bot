"""
Connect Instagram Business / Creator account for Reels upload.

Prerequisites:
  1) Instagram account is Business or Creator
  2) Linked to a Facebook Page
  3) Meta Developer app with Instagram content publishing permissions
  4) A User or Page access token with:
       instagram_basic, instagram_content_publish, pages_show_list, pages_read_engagement

Usage:
  python setup_instagram.py
  python setup_instagram.py --list

Optional .env (skips paste prompt if both set):
  INSTAGRAM_ACCESS_TOKEN=...
  INSTAGRAM_USER_ID=...          # IG Business user id
  META_APP_ID=...                # for long-lived token exchange
  META_APP_SECRET=...
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Connect Instagram account(s)")
    parser.add_argument("--list", action="store_true", help="List connected accounts")
    parser.add_argument(
        "--from-env",
        action="store_true",
        help="Import INSTAGRAM_ACCESS_TOKEN + INSTAGRAM_USER_ID from .env",
    )
    args = parser.parse_args(argv)

    print("\n========== Instagram Setup ==========\n")

    from workers.uploader.instagram_accounts import (
        add_account_interactive,
        import_env_account,
        list_accounts,
        register_account,
    )

    if args.list:
        accounts = list_accounts()
        if not accounts:
            print("No Instagram accounts connected yet.")
            return 0
        print("Connected accounts:")
        for acc in accounts:
            handle = f"@{acc['username']}" if acc.get("username") else acc.get("ig_user_id")
            print(f"  - {handle} ({acc.get('ig_user_id')})")
            print(f"    token: {acc.get('token_path')}")
        return 0

    if args.from_env:
        from workers.uploader.instagram_oauth import resolve_env_account

        info = resolve_env_account()
        if not info:
            print(
                "Set INSTAGRAM_ACCESS_TOKEN and INSTAGRAM_USER_ID in .env first, "
                "or run without --from-env to paste a token."
            )
            return 1
        entry = register_account(info, info["page_access_token"])
        handle = f"@{entry['username']}" if entry.get("username") else entry["ig_user_id"]
        print(f"\nConnected\n\nAccount:\n{handle}")
        print("\nUploads Enabled\nReady\n")
        return 0

    # Prefer env import if registry empty
    before = list_accounts()
    if not before:
        import_env_account()
        after = list_accounts()
        if after and len(after) > len(before):
            acc = after[0]
            handle = f"@{acc['username']}" if acc.get("username") else acc.get("ig_user_id")
            print(f"Imported from .env: {handle}")
            print("\nUploads Enabled\nReady\n")
            return 0

    try:
        entry = add_account_interactive()
    except Exception as exc:
        print(f"\nSetup failed: {exc}")
        return 1

    handle = f"@{entry['username']}" if entry.get("username") else entry["ig_user_id"]
    print("\nConnected")
    print(f"\nAccount:\n{handle}")
    print(f"ID: {entry.get('ig_user_id')}")
    print("\nUploads Enabled")
    print("Ready")
    print("\nThen run:  python instagram_uploader.py\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
