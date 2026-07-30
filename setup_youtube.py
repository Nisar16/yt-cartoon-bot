"""
YouTube OAuth setup — connect one or more channels under the same Google email.

Usage:
  python setup_youtube.py           # add / refresh a channel (browser)
  python setup_youtube.py --add     # same: add another channel
  python setup_youtube.py --list    # show connected channels

Important:
  YouTube binds each login to ONE channel. To use 2 channels, run setup twice
  and pick a different Brand Account / channel in the Google picker each time.
  Then `python uploader.py` will ask which channel to use.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Connect YouTube channel(s)")
    parser.add_argument(
        "--add",
        action="store_true",
        help="Add another channel via browser login",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List connected channels and exit",
    )
    args = parser.parse_args(argv)

    print("\n========== YouTube Setup ==========\n")

    try:
        from workers.uploader.oauth import ensure_client_secret

        secret = ensure_client_secret()
        print(f"Client secret : {secret}")
    except FileNotFoundError as exc:
        print(exc)
        return 1

    from workers.uploader.channels import (
        add_channel_interactive,
        list_channels,
        migrate_legacy_token,
    )

    migrate_legacy_token()

    if args.list:
        channels = list_channels()
        if not channels:
            print("No channels connected yet.")
            return 0
        print("Connected channels:")
        for ch in channels:
            print(f"  - {ch.get('title')} ({ch.get('id')})")
            print(f"    token: {ch.get('token_path')}")
        return 0

    try:
        entry = add_channel_interactive()
    except Exception as exc:
        print(f"\nSetup failed: {exc}")
        return 1

    print("\nConnected")
    print(f"\nChannel:\n{entry.get('title')}")
    if entry.get("custom_url"):
        print(f"URL: https://youtube.com/{entry['custom_url']}")
    print(f"ID: {entry.get('id')}")
    print("\nUploads Enabled")
    print("Ready")
    print("\nTip: run setup again with --add to connect your second channel.")
    print("Then `python uploader.py` will ask which channel to use.\n")

    channels = list_channels()
    if len(channels) > 1:
        print(f"You now have {len(channels)} connected channel(s):")
        for ch in channels:
            print(f"  - {ch.get('title')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
