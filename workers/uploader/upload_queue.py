"""Discover and upload pending shorts with progress (Uploading i/n)."""

from __future__ import annotations

import os
import re
from typing import Any, Callable, Optional

from config.settings import INSTAGRAM_ENABLED, SHORTS_OUTPUT_DIR, YOUTUBE_ENABLED
from workers.uploader.daily_quota import (
    can_upload_today,
    cap_upload_batch,
    print_quota_status,
    record_daily_upload,
    remaining_today,
)
from workers.uploader.history import find_history
from workers.uploader.metadata import load_sidecar_metadata
from workers.uploader.upload_session import (
    STOP_COMPLETE,
    STOP_DAILY_LIMIT,
    STOP_PLATFORM_QUOTA,
    STOP_RUN_LIMIT,
    print_session_summary,
    resolve_queue,
    save_session,
    update_session_after_upload,
)
from workers.uploader.uploader_common import BaseUploader, UploadRequest, UploadResult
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


def _is_uploaded(path: str, platform: str, *, force: bool) -> bool:
    if force:
        return False
    platform = (platform or "youtube").lower()
    id_key = "youtube_id" if platform == "youtube" else "instagram_id"
    meta = load_sidecar_metadata(path)
    if meta.get(id_key):
        return True
    return bool(find_history(path, platform=platform))


def _make_uploaded_check(platform: str, *, force: bool) -> Callable[[str], bool]:
    def check(path: str) -> bool:
        return _is_uploaded(path, platform, force=force)

    return check


def _run_upload_loop(
    platform: str,
    *,
    full_queue: list[str],
    targets: list[str],
    remaining_before_run: int,
    run_limit: Optional[int],
    uploader: BaseUploader,
    results: list[UploadResult],
    visibility: Optional[str] = None,
    force: bool = False,
    delete_after: bool = False,
    ignore_daily_limit: bool = False,
    uploaded_check: Callable[[str], bool],
    quota_statuses: tuple[str, ...] = ("quota_exceeded",),
) -> str:
    """Upload targets in order. Returns stop reason."""
    total = len(targets)
    stop_reason = STOP_COMPLETE
    last_path = ""

    for index, video_path in enumerate(targets, start=1):
        if not ignore_daily_limit and not can_upload_today(platform):
            print(f"\nDaily {platform.title()} upload limit reached — stopping queue.")
            stop_reason = STOP_DAILY_LIMIT
            break

        print(f"\nUploading {index}/{total}")
        if not os.path.isfile(video_path):
            print(f"Missing file, skip: {video_path}")
            results.append(
                UploadResult(
                    success=False,
                    platform=platform,
                    status="missing_file",
                    error=video_path,
                )
            )
            continue

        extra: dict[str, Any] = {"force": force}
        request = UploadRequest(
            video_path=video_path,
            visibility=visibility,
            extra=extra,
        )
        result = uploader.upload(request)
        results.append(result)
        last_path = video_path

        if result.success and not result.skipped:
            record_daily_upload(platform)
            update_session_after_upload(
                platform,
                full_queue,
                video_path,
                uploaded_check=uploaded_check,
            )

        if result.status in quota_statuses:
            print("Stopping queue — platform daily/quota limit hit.")
            stop_reason = STOP_PLATFORM_QUOTA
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
        elif not result.success and platform == "instagram":
            print(f"  ERROR: {result.error or result.status}")

    remaining_after = [
        p for p in full_queue if os.path.isfile(p) and not uploaded_check(p)
    ]
    if remaining_after and stop_reason == STOP_COMPLETE:
        if run_limit is not None and len(targets) <= int(run_limit):
            stop_reason = STOP_RUN_LIMIT
        elif len(targets) < remaining_before_run:
            stop_reason = STOP_DAILY_LIMIT
        else:
            stop_reason = STOP_RUN_LIMIT

    if remaining_after:
        save_session(
            platform,
            full_queue,
            stop_reason=stop_reason,
            last_path=last_path,
            uploaded_check=uploaded_check,
        )
    else:
        save_session(
            platform,
            full_queue,
            stop_reason=STOP_COMPLETE,
            last_path=last_path,
            uploaded_check=uploaded_check,
        )

    return stop_reason


def _prepare_upload_batch(
    platform: str,
    paths: Optional[list[str]],
    *,
    limit: Optional[int],
    dry_run: bool,
    force: bool,
    ignore_daily_limit: bool,
) -> tuple[list[str], list[str], list[str], bool] | None:
    """Resolve session queue and cap this run. Returns None when nothing to do."""
    discovered = list_pending_shorts(include_uploaded=force, platform=platform)
    uploaded_check = _make_uploaded_check(platform, force=force)

    full_queue, remaining, resumed = resolve_queue(
        platform,
        discovered,
        explicit_paths=paths,
        force=force,
        uploaded_check=uploaded_check,
    )

    print_quota_status(platform)
    print_session_summary(
        platform,
        full_queue,
        remaining,
        resumed=resumed,
        uploaded_check=uploaded_check,
    )

    if not remaining:
        if full_queue:
            print("All shorts in this batch are already uploaded.")
        else:
            print(f"No pending shorts to upload.")
            print(f"(Looking for *_short_*.mp4 in {SHORTS_OUTPUT_DIR})")
        save_session(
            platform,
            full_queue,
            stop_reason=STOP_COMPLETE,
            uploaded_check=uploaded_check,
        )
        return None

    if (
        not dry_run
        and not ignore_daily_limit
        and not can_upload_today(platform)
    ):
        print("Daily upload limit reached for today. Run again tomorrow to continue.")
        save_session(
            platform,
            full_queue,
            stop_reason=STOP_DAILY_LIMIT,
            uploaded_check=uploaded_check,
        )
        return None

    pending_total = len(remaining)
    targets = cap_upload_batch(
        platform,
        remaining,
        run_limit=limit,
        ignore_daily_limit=ignore_daily_limit or dry_run,
    )

    if pending_total and not targets and not dry_run:
        print("Daily upload limit reached for today. Run again tomorrow to continue.")
        save_session(
            platform,
            full_queue,
            stop_reason=STOP_DAILY_LIMIT,
            uploaded_check=uploaded_check,
        )
        return None

    return full_queue, remaining, targets, resumed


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
    ignore_daily_limit: bool = False,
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

    batch = _prepare_upload_batch(
        "youtube",
        paths,
        limit=limit,
        dry_run=dry_run,
        force=force,
        ignore_daily_limit=ignore_daily_limit,
    )
    if batch is None:
        return []

    full_queue, remaining, targets, _resumed = batch
    uploaded_check = _make_uploaded_check("youtube", force=force)

    total = len(targets)
    print(f"\nThis run: uploading {total} short(s):")
    for p in targets:
        print(f"  - {os.path.basename(p)}")

    left_in_batch = len(remaining) - total
    if left_in_batch > 0:
        print(f"  ({left_in_batch} more will upload on the next run)")

    quota_left = remaining_today("youtube")
    if quota_left is not None and left_in_batch > quota_left:
        print(
            f"  (daily quota allows {quota_left} more today — "
            f"rest continue tomorrow)"
        )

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

    stop_reason = _run_upload_loop(
        "youtube",
        full_queue=full_queue,
        targets=targets,
        remaining_before_run=len(remaining),
        run_limit=limit,
        uploader=uploader,
        results=results,
        visibility=visibility,
        force=force,
        delete_after=delete_after,
        ignore_daily_limit=ignore_daily_limit,
        uploaded_check=uploaded_check,
    )

    _print_done_summary("youtube", full_queue, results, stop_reason, uploaded_check)
    return results


def upload_pending_instagram(
    paths: Optional[list[str]] = None,
    *,
    limit: Optional[int] = None,
    dry_run: bool = False,
    force: bool = False,
    delete_after: bool = False,
    account: Optional[dict[str, Any]] = None,
    ignore_daily_limit: bool = False,
) -> list[UploadResult]:
    """Upload pending shorts as Instagram Reels."""
    if not INSTAGRAM_ENABLED and not dry_run:
        print("INSTAGRAM_ENABLED=false — skipping uploads.")
        return []

    batch = _prepare_upload_batch(
        "instagram",
        paths,
        limit=limit,
        dry_run=dry_run,
        force=force,
        ignore_daily_limit=ignore_daily_limit,
    )
    if batch is None:
        return []

    full_queue, remaining, targets, _resumed = batch
    uploaded_check = _make_uploaded_check("instagram", force=force)

    total = len(targets)
    print(f"\nThis run: uploading {total} short(s):")
    for p in targets:
        print(f"  - {os.path.basename(p)}")

    left_in_batch = len(remaining) - total
    if left_in_batch > 0:
        print(f"  ({left_in_batch} more will upload on the next run)")

    quota_left = remaining_today("instagram")
    if quota_left is not None and left_in_batch > quota_left:
        print(
            f"  (daily quota allows {quota_left} more today — "
            f"rest continue tomorrow)"
        )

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

    stop_reason = _run_upload_loop(
        "instagram",
        full_queue=full_queue,
        targets=targets,
        remaining_before_run=len(remaining),
        run_limit=limit,
        uploader=uploader,
        results=results,
        force=force,
        delete_after=delete_after,
        ignore_daily_limit=ignore_daily_limit,
        uploaded_check=uploaded_check,
    )

    _print_done_summary("instagram", full_queue, results, stop_reason, uploaded_check)
    return results


def _print_done_summary(
    platform: str,
    full_queue: list[str],
    results: list[UploadResult],
    stop_reason: str,
    uploaded_check: Callable[[str], bool],
) -> None:
    ok = sum(1 for r in results if r.success and not r.skipped)
    skipped = sum(1 for r in results if r.skipped)
    failed = sum(1 for r in results if not r.success)
    done = sum(1 for p in full_queue if uploaded_check(p))
    left = sum(1 for p in full_queue if os.path.isfile(p) and not uploaded_check(p))

    print(f"\nDone this run. uploaded={ok} skipped={skipped} failed={failed}")
    print(f"Batch progress: {done}/{len(full_queue)} uploaded, {left} left")

    if left > 0:
        if stop_reason == STOP_DAILY_LIMIT:
            print("Stopped: daily limit. Run again tomorrow — queue resumes automatically.")
        elif stop_reason == STOP_PLATFORM_QUOTA:
            print("Stopped: platform quota. Run again later — queue resumes automatically.")
        elif stop_reason == STOP_RUN_LIMIT:
            print("Stopped: --limit for this run. Run again — queue resumes automatically.")
        else:
            print("Run again to continue — queue resumes automatically.")
    else:
        print("Batch complete — all shorts uploaded.")

    for r in results:
        if r.url:
            print(f"  {r.url}")
        elif not r.success and r.error:
            print(f"  FAIL: {r.error}")
