"""Discover and upload pending shorts with progress (Uploading i/n)."""

from __future__ import annotations

import os
import re
from typing import Any, Optional

from config.settings import INSTAGRAM_ENABLED, SHORTS_OUTPUT_DIR, YOUTUBE_ENABLED
from workers.uploader.history import find_history
from workers.uploader.metadata import load_sidecar_metadata
from workers.uploader.uploader_common import UploadRequest, UploadResult
from workers.uploader.youtube import YouTubeUploader

SHORT_NAME_RE = re.compile(r".+_short_\d+\.mp4$", re.I)


def list_pending_shorts(
    output_dir: str = SHORTS_OUTPUT_DIR,
    *,
    include_uploaded: bool = False,
    platform: str = "youtube",
) -> list[str]:
    """Return absolute paths to *_short_*.mp4 that still need upload on platform."""
    if not os.path.isdir(output_dir):
        return []

    platform = (platform or "youtube").lower()
    id_key = "youtube_id" if platform == "youtube" else "instagram_id"

    pending: list[str] = []
    for name in sorted(os.listdir(output_dir)):
        if not SHORT_NAME_RE.match(name):
            continue
        path = os.path.abspath(os.path.join(output_dir, name))
        if not os.path.isfile(path):
            continue
        if not include_uploaded:
            meta = load_sidecar_metadata(path)
            if meta.get(id_key):
                continue
            if find_history(path, platform=platform):
                continue
        pending.append(path)
    return pending


def upload_pending(
    paths: Optional[list[str]] = None,
    *,
    visibility: Optional[str] = None,
    limit: Optional[int] = None,
    dry_run: bool = False,
    force: bool = False,
    delete_after: bool = False,
    token_path: Optional[str] = None,
    channel_title: Optional[str] = None,
    channel: Optional[dict[str, Any]] = None,
) -> list[UploadResult]:
    """
    Upload a queue of shorts.

    If paths is None, auto-discovers pending files under SHORTS_OUTPUT_DIR.
    Pass channel= from the interactive picker to upload to a specific channel.
    """
    if not YOUTUBE_ENABLED and not dry_run:
        print("YOUTUBE_ENABLED=false — skipping uploads.")
        return []

    if channel:
        token_path = channel.get("token_path") or token_path
        channel_title = channel.get("title") or channel_title

    if paths:
        targets = [os.path.abspath(p) for p in paths]
    else:
        targets = list_pending_shorts(include_uploaded=force, platform="youtube")

    if limit is not None:
        targets = targets[: max(0, int(limit))]

    if not targets:
        print("No pending shorts to upload.")
        print(f"(Looking for *_short_*.mp4 in {SHORTS_OUTPUT_DIR})")
        return []

    total = len(targets)
    print(f"Found {total} short(s):")
    for p in targets:
        print(f"  - {os.path.basename(p)}")
    if channel_title:
        print(f"Destination channel: {channel_title}")

    if dry_run:
        print("Dry run — nothing uploaded.")
        return []

    uploader = YouTubeUploader(
        token_path=token_path,
        channel_title=channel_title,
    )
    results: list[UploadResult] = []

    for index, video_path in enumerate(targets, start=1):
        print(f"\nUploading {index}/{total}")
        if not os.path.isfile(video_path):
            print(f"Missing file, skip: {video_path}")
            results.append(
                UploadResult(
                    success=False,
                    platform="youtube",
                    status="missing_file",
                    error=video_path,
                )
            )
            continue

        result = uploader.upload(
            UploadRequest(
                video_path=video_path,
                visibility=visibility,
                extra={"force": force},
            )
        )
        results.append(result)

        if result.status in ("quota_exceeded",):
            print("Stopping queue due to quota / daily upload limit.")
            break

        if result.success and delete_after and not result.skipped:
            json_path = os.path.splitext(video_path)[0] + ".json"
            try:
                os.remove(video_path)
                if os.path.isfile(json_path):
                    os.remove(json_path)
                print(f"  Deleted local files for {os.path.basename(video_path)}")
            except OSError as exc:
                print(f"  Delete skipped: {exc}")

    ok = sum(1 for r in results if r.success and not r.skipped)
    skipped = sum(1 for r in results if r.skipped)
    failed = sum(1 for r in results if not r.success)
    print(f"\nDone. uploaded={ok} skipped={skipped} failed={failed}")
    for r in results:
        if r.url:
            print(f"  {r.url}")
    return results


def upload_pending_instagram(
    paths: Optional[list[str]] = None,
    *,
    limit: Optional[int] = None,
    dry_run: bool = False,
    force: bool = False,
    delete_after: bool = False,
    account: Optional[dict[str, Any]] = None,
) -> list[UploadResult]:
    """Upload pending shorts as Instagram Reels."""
    if not INSTAGRAM_ENABLED and not dry_run:
        print("INSTAGRAM_ENABLED=false — skipping uploads.")
        return []

    if paths:
        targets = [os.path.abspath(p) for p in paths]
    else:
        targets = list_pending_shorts(include_uploaded=force, platform="instagram")

    if limit is not None:
        targets = targets[: max(0, int(limit))]

    if not targets:
        print("No pending shorts to upload to Instagram.")
        print(f"(Looking for *_short_*.mp4 in {SHORTS_OUTPUT_DIR})")
        return []

    total = len(targets)
    print(f"Found {total} short(s) for Instagram:")
    for p in targets:
        print(f"  - {os.path.basename(p)}")
    if account:
        handle = (
            f"@{account['username']}"
            if account.get("username")
            else account.get("ig_user_id")
        )
        print(f"Destination account: {handle}")

    if dry_run:
        print("Dry run — nothing uploaded.")
        return []

    if not account:
        print("No Instagram account selected.")
        return []

    from workers.uploader.instagram import InstagramUploader

    uploader = InstagramUploader(account)
    results: list[UploadResult] = []

    for index, video_path in enumerate(targets, start=1):
        print(f"\nUploading {index}/{total}")
        if not os.path.isfile(video_path):
            print(f"Missing file, skip: {video_path}")
            results.append(
                UploadResult(
                    success=False,
                    platform="instagram",
                    status="missing_file",
                    error=video_path,
                )
            )
            continue

        result = uploader.upload(
            UploadRequest(
                video_path=video_path,
                extra={"force": force},
            )
        )
        results.append(result)

        if result.success and delete_after and not result.skipped:
            json_path = os.path.splitext(video_path)[0] + ".json"
            try:
                os.remove(video_path)
                if os.path.isfile(json_path):
                    os.remove(json_path)
                print(f"  Deleted local files for {os.path.basename(video_path)}")
            except OSError as exc:
                print(f"  Delete skipped: {exc}")
        elif not result.success:
            print(f"  ERROR: {result.error or result.status}")

    ok = sum(1 for r in results if r.success and not r.skipped)
    skipped = sum(1 for r in results if r.skipped)
    failed = sum(1 for r in results if not r.success)
    print(f"\nDone. uploaded={ok} skipped={skipped} failed={failed}")
    for r in results:
        if r.url:
            print(f"  {r.url}")
        elif not r.success and r.error:
            print(f"  FAIL: {r.error}")
    return results
