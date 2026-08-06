"""
YouTube Shorts uploader CLI.

Setup:
  python setup_youtube.py

Upload (two-step after generation):
  python uploader.py
  python uploader.py --dry-run
  python uploader.py --limit 1 --channel "My Channel"

For Instagram Reels use the separate script:
  python instagram_uploader.py
"""

from __future__ import annotations

import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _ask_youtube_channel() -> bool:
    try:
        from config.settings import YOUTUBE_ASK_CHANNEL

        return bool(YOUTUBE_ASK_CHANNEL)
    except Exception:
        return os.getenv("YOUTUBE_ASK_CHANNEL", "true").lower() in (
            "1",
            "true",
            "yes",
        )


def _resolve_youtube_channel(args):
    from workers.uploader.channels import (
        find_channel,
        list_channels,
        prompt_select_channel,
    )

    if args.no_prompt or not _ask_youtube_channel():
        if args.channel:
            ch = find_channel(args.channel)
            if not ch:
                print(f"No connected YouTube channel matched: {args.channel!r}")
                print("Run: python setup_youtube.py --add")
                return None, 1
            return ch, 0
        channels = list_channels()
        if len(channels) == 1:
            print(f"Using only connected channel: {channels[0].get('title')}")
            return channels[0], 0
        if not channels:
            print("No YouTube channels connected. Run: python setup_youtube.py")
            return None, 1
        print("Multiple YouTube channels. Pass --channel NAME_OR_ID")
        for c in channels:
            print(f"  - {c.get('title')} ({c.get('id')})")
        return None, 1

    ch = prompt_select_channel(query=args.channel)
    if ch is None:
        print("Cancelled.")
        return None, 1
    return ch, 0


def main(argv: list[str] | None = None) -> int:
    from config.settings import YOUTUBE_VISIBILITY
    from workers.uploader import upload_pending

    parser = argparse.ArgumentParser(description="Upload cartoon shorts to YouTube")
    parser.add_argument(
        "--file",
        action="append",
        dest="files",
        help="Specific mp4 path (repeatable). Default: all pending *_short_*.mp4",
    )
    parser.add_argument(
        "--privacy",
        choices=("private", "unlisted", "public", "scheduled"),
        default=None,
        help=f"Default: {YOUTUBE_VISIBILITY}",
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
        help="Re-upload even if already recorded for YouTube",
    )
    parser.add_argument(
        "--channel",
        default=None,
        help="YouTube channel title or id",
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Non-interactive (uses --channel or the only connected channel)",
    )
    parser.add_argument(
        "--ignore-daily-limit",
        action="store_true",
        help="Ignore YOUTUBE_DAILY_UPLOAD_LIMIT for this run",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        upload_pending(
            paths=args.files,
            limit=args.limit,
            dry_run=True,
            force=args.force,
            ignore_daily_limit=args.ignore_daily_limit,
        )
        return 0

    channel, code = _resolve_youtube_channel(args)
    if code != 0:
        return code

    upload_pending(
        paths=args.files,
        visibility=args.privacy,
        limit=args.limit,
        dry_run=False,
        force=args.force,
        delete_after=args.delete,
        channel=channel,
        ignore_daily_limit=args.ignore_daily_limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
