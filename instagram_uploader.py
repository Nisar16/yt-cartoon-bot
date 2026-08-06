"""
Instagram Reels uploader CLI (separate from YouTube uploader.py).

Setup:
  python setup_instagram.py

Upload (two-step after generation):
  python instagram_uploader.py
  python instagram_uploader.py --dry-run
  python instagram_uploader.py --limit 1 --account "@myhandle"
"""

from __future__ import annotations

import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _ask_account() -> bool:
    try:
        from config.settings import INSTAGRAM_ASK_ACCOUNT

        return bool(INSTAGRAM_ASK_ACCOUNT)
    except Exception:
        return os.getenv("INSTAGRAM_ASK_ACCOUNT", "true").lower() in (
            "1",
            "true",
            "yes",
        )


def _resolve_account(args):
    from workers.uploader.instagram_accounts import (
        find_account,
        list_accounts,
        prompt_select_account,
    )

    if args.no_prompt or not _ask_account():
        if args.account:
            acc = find_account(args.account)
            if not acc:
                print(f"No connected Instagram account matched: {args.account!r}")
                print("Run: python setup_instagram.py")
                return None, 1
            return acc, 0
        accounts = list_accounts()
        if len(accounts) == 1:
            handle = (
                f"@{accounts[0]['username']}"
                if accounts[0].get("username")
                else accounts[0].get("ig_user_id")
            )
            print(f"Using only connected Instagram: {handle}")
            return accounts[0], 0
        if not accounts:
            print("No Instagram accounts connected. Run: python setup_instagram.py")
            return None, 1
        print("Multiple Instagram accounts. Pass --account @handle_or_id")
        for a in accounts:
            handle = f"@{a['username']}" if a.get("username") else a.get("ig_user_id")
            print(f"  - {handle} ({a.get('ig_user_id')})")
        return None, 1

    acc = prompt_select_account(query=args.account)
    if acc is None:
        print("Cancelled.")
        return None, 1
    return acc, 0


def main(argv: list[str] | None = None) -> int:
    from workers.uploader import upload_pending_instagram

    parser = argparse.ArgumentParser(
        description="Upload cartoon shorts to Instagram Reels"
    )
    parser.add_argument(
        "--file",
        action="append",
        dest="files",
        help="Specific mp4 path (repeatable). Default: all pending *_short_*.mp4",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max videos this run")
    parser.add_argument("--dry-run", action="store_true", help="List only, do not upload")
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete mp4+json after successful upload (off by default)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-upload even if already recorded for Instagram",
    )
    parser.add_argument(
        "--account",
        default=None,
        help="Instagram @username or IG user id",
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Non-interactive (uses --account or the only connected account)",
    )
    parser.add_argument(
        "--ignore-daily-limit",
        action="store_true",
        help="Ignore INSTAGRAM_DAILY_UPLOAD_LIMIT for this run",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        upload_pending_instagram(
            paths=args.files,
            limit=args.limit,
            dry_run=True,
            force=args.force,
            ignore_daily_limit=args.ignore_daily_limit,
        )
        return 0

    account, code = _resolve_account(args)
    if code != 0:
        return code

    upload_pending_instagram(
        paths=args.files,
        limit=args.limit,
        dry_run=False,
        force=args.force,
        delete_after=args.delete,
        account=account,
        ignore_daily_limit=args.ignore_daily_limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
