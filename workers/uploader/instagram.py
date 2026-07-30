"""Instagram Graph API Reels uploader (resumable local file upload)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Optional

from config.settings import INSTAGRAM_GRAPH_VERSION, INSTAGRAM_SHARE_TO_FEED
from workers.uploader.history import find_history, log_upload, record_history
from workers.uploader.instagram_accounts import load_access_token
from workers.uploader.instagram_oauth import InstagramAPIError, graph_base, graph_get, graph_post
from workers.uploader.metadata import (
    build_instagram_caption,
    resolve_metadata,
    save_sidecar_metadata,
)
from workers.uploader.retry import with_retries
from workers.uploader.uploader_common import BaseUploader, UploadRequest, UploadResult


def _graph_version() -> str:
    ver = (INSTAGRAM_GRAPH_VERSION or "v21.0").strip()
    return ver if ver.startswith("v") else f"v{ver}"


def _reel_url(media_id: str) -> str:
    return f"https://www.instagram.com/reel/{media_id}/"


def _poll_container(container_id: str, token: str, *, timeout_sec: int = 600) -> str:
    """Poll until FINISHED / ERROR. Returns final status_code."""
    started = time.time()
    delay = 3.0
    while time.time() - started < timeout_sec:
        data = graph_get(
            container_id,
            {"fields": "status_code,status"},
            token=token,
        )
        status = (data.get("status_code") or "").upper()
        if status in ("FINISHED", "ERROR", "EXPIRED"):
            return status
        print(f"  IG processing: {status or data.get('status') or 'IN_PROGRESS'}...")
        time.sleep(delay)
        delay = min(delay * 1.3, 15.0)
    return "TIMEOUT"


def _rupload_video(container_id: str, video_path: str, token: str) -> dict[str, Any]:
    """Upload local bytes to Meta rupload host for the given container."""
    file_size = os.path.getsize(video_path)
    ver = _graph_version()
    url = f"https://rupload.facebook.com/ig-api-upload/{ver}/{container_id}"
    headers = {
        "Authorization": f"OAuth {token}",
        "offset": "0",
        "file_size": str(file_size),
        "Content-Type": "application/octet-stream",
    }
    with open(video_path, "rb") as f:
        body = f.read()
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return json.loads(raw) if raw else {"success": True}
            except Exception:
                return {"raw": raw, "success": True}
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        raise InstagramAPIError(f"rupload failed: {err}") from e


class InstagramUploader(BaseUploader):
    """Publish a local short as an Instagram Reel."""

    platform = "instagram"

    def __init__(self, account: dict[str, Any]):
        self.account = account
        self.ig_user_id = account.get("ig_user_id") or ""
        self.access_token = load_access_token(account)
        self.handle = (
            f"@{account['username']}" if account.get("username") else self.ig_user_id
        )

    def upload(self, request: UploadRequest) -> UploadResult:
        started = time.time()
        path = request.video_path
        if not path or not os.path.isfile(path):
            return UploadResult(
                success=False,
                platform=self.platform,
                status="missing_file",
                error=f"Video not found: {path}",
            )
        if not self.ig_user_id or not self.access_token:
            return UploadResult(
                success=False,
                platform=self.platform,
                status="auth_missing",
                error="Instagram account missing ig_user_id or access_token",
            )
        if not str(self.ig_user_id).isdigit():
            return UploadResult(
                success=False,
                platform=self.platform,
                status="bad_ig_user_id",
                error=(
                    f"ig_user_id must be a numeric Instagram Business id, "
                    f"not a username ({self.ig_user_id!r}). "
                    "Re-run: python setup_instagram.py"
                ),
            )

        if not request.extra.get("force"):
            prior = find_history(path, platform="instagram")
            if prior and prior.get("video_id"):
                url = prior.get("url") or _reel_url(prior["video_id"])
                log_upload(
                    title=prior.get("title") or "",
                    video_id=prior["video_id"],
                    status="skipped_duplicate",
                    path=path,
                    platform="instagram",
                )
                return UploadResult(
                    success=True,
                    platform=self.platform,
                    video_id=prior["video_id"],
                    url=url,
                    title=prior.get("title"),
                    status="skipped_duplicate",
                    skipped=True,
                    duration_sec=time.time() - started,
                )

        meta = resolve_metadata(request)
        if meta.get("instagram_id") and not request.extra.get("force"):
            vid = meta["instagram_id"]
            url = meta.get("instagram_url") or _reel_url(vid)
            return UploadResult(
                success=True,
                platform=self.platform,
                video_id=vid,
                url=url,
                title=meta.get("title"),
                status="skipped_sidecar",
                skipped=True,
                duration_sec=time.time() - started,
            )

        caption = build_instagram_caption(meta)
        title = meta.get("title") or "Cartoon Reel"
        share_to_feed = INSTAGRAM_SHARE_TO_FEED
        if request.extra.get("share_to_feed") is not None:
            share_to_feed = bool(request.extra.get("share_to_feed"))

        retries_used = 0
        print(f"Uploading Reel: {os.path.basename(path)}")
        print(f"  account : {self.handle}")
        print(f"  caption : {caption[:80]}{'...' if len(caption) > 80 else ''}")

        try:

            def _publish_flow() -> dict[str, Any]:
                # 1) Create resumable REELS container
                container = graph_post(
                    f"{self.ig_user_id}/media",
                    {
                        "media_type": "REELS",
                        "upload_type": "resumable",
                        "caption": caption,
                        "share_to_feed": "true" if share_to_feed else "false",
                    },
                    token=self.access_token,
                )
                container_id = container.get("id")
                if not container_id:
                    raise InstagramAPIError(
                        "No container id from /media", payload=container
                    )
                print(f"  container: {container_id}")

                # 2) Upload local bytes
                print("  uploading video bytes to Meta...")
                _rupload_video(container_id, path, self.access_token)

                # 3) Wait for processing
                status = _poll_container(container_id, self.access_token)
                if status != "FINISHED":
                    raise InstagramAPIError(
                        f"Container not ready: status_code={status}"
                    )

                # 4) Publish
                published = graph_post(
                    f"{self.ig_user_id}/media_publish",
                    {"creation_id": container_id},
                    token=self.access_token,
                )
                media_id = published.get("id")
                if not media_id:
                    raise InstagramAPIError(
                        "media_publish returned no id", payload=published
                    )
                return {"id": media_id, "container_id": container_id}

            result_body, retries_used = with_retries(_publish_flow, label="instagram")
        except Exception as exc:  # noqa: BLE001
            elapsed = time.time() - started
            log_upload(
                title=title,
                video_id=None,
                status="failed",
                retries=retries_used,
                duration_sec=elapsed,
                path=path,
                error=str(exc),
                platform="instagram",
            )
            return UploadResult(
                success=False,
                platform=self.platform,
                title=title,
                status="failed",
                retries=retries_used,
                duration_sec=elapsed,
                error=str(exc),
            )

        media_id = result_body["id"]
        url = _reel_url(media_id)
        meta["instagram_id"] = media_id
        meta["instagram_url"] = url
        meta["instagram_account"] = self.handle
        save_sidecar_metadata(path, meta)
        record_history(
            path,
            video_id=media_id,
            title=title,
            url=url,
            platform="instagram",
        )
        elapsed = time.time() - started
        log_upload(
            title=title,
            video_id=media_id,
            status="uploaded",
            retries=retries_used,
            duration_sec=elapsed,
            path=path,
            response=result_body,
            platform="instagram",
        )
        print(f"  OK -> {url}")
        return UploadResult(
            success=True,
            platform=self.platform,
            video_id=media_id,
            url=url,
            title=title,
            status="uploaded",
            retries=retries_used,
            duration_sec=elapsed,
            raw=result_body,
        )


def upload_reel(
    video_path: str,
    account: dict[str, Any],
    **kwargs: Any,
) -> UploadResult:
    """One-shot Reel upload helper."""
    uploader = InstagramUploader(account)
    return uploader.upload(
        UploadRequest(
            video_path=video_path,
            title=kwargs.get("title"),
            description=kwargs.get("description"),
            tags=kwargs.get("tags"),
            hashtags=kwargs.get("hashtags"),
            extra={"force": bool(kwargs.get("force")), **kwargs.get("extra", {})},
        )
    )
