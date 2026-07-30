"""YouTube Data API v3 uploader implementing BaseUploader."""

from __future__ import annotations

import os
import time
from typing import Any, Optional

from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from config.settings import (
    YOUTUBE_CATEGORY_ID,
    YOUTUBE_DEFAULT_LANGUAGE,
    YOUTUBE_MADE_FOR_KIDS,
    YOUTUBE_PLAYLIST,
    YOUTUBE_PUBLISH_AT,
    YOUTUBE_VISIBILITY,
)
from workers.uploader.history import find_history, log_upload, record_history
from workers.uploader.metadata import resolve_metadata, save_sidecar_metadata
from workers.uploader.oauth import build_youtube_service, build_youtube_service_from_token
from workers.uploader.retry import is_fatal_quota, with_retries
from workers.uploader.scheduler import build_status
from workers.uploader.thumbnail import resolve_thumbnail, set_youtube_thumbnail
from workers.uploader.uploader_common import BaseUploader, UploadRequest, UploadResult


def _progress_bar(fraction: float, width: int = 28) -> str:
    filled = int(max(0.0, min(1.0, fraction)) * width)
    return "█" * filled + "░" * (width - filled)


def _shorts_url(video_id: str) -> str:
    return f"https://youtube.com/shorts/{video_id}"


class YouTubeUploader(BaseUploader):
    """Production YouTube Shorts uploader."""

    platform = "youtube"

    def __init__(
        self,
        youtube=None,
        *,
        token_path: Optional[str] = None,
        interactive_auth: bool = True,
        channel_title: Optional[str] = None,
    ):
        self._youtube = youtube
        self._token_path = token_path
        self._interactive_auth = interactive_auth
        self._channel_title = channel_title
        self._playlist_cache: dict[str, str] = {}

    @property
    def youtube(self):
        if self._youtube is None:
            if self._token_path:
                self._youtube = build_youtube_service_from_token(
                    self._token_path,
                    interactive=self._interactive_auth,
                )
            else:
                self._youtube = build_youtube_service(interactive=self._interactive_auth)
        return self._youtube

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

        # Duplicate protection (content hash) — bypass with force=True
        if not request.extra.get("force"):
            prior = find_history(path, platform="youtube")
            if prior and prior.get("video_id"):
                url = prior.get("url") or _shorts_url(prior["video_id"])
                log_upload(
                    title=prior.get("title") or "",
                    video_id=prior["video_id"],
                    status="skipped_duplicate",
                    path=path,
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
        title = meta["title"]
        description = meta["description"]
        tags = meta["tags"]

        # Sidecar already uploaded?
        if meta.get("youtube_id") and not request.extra.get("force"):
            vid = meta["youtube_id"]
            url = meta.get("youtube_url") or _shorts_url(vid)
            return UploadResult(
                success=True,
                platform=self.platform,
                video_id=vid,
                url=url,
                title=title,
                status="skipped_sidecar",
                skipped=True,
                duration_sec=time.time() - started,
            )

        visibility = (
            request.visibility
            or YOUTUBE_VISIBILITY
            or "private"
        )
        publish_time = request.publish_time or YOUTUBE_PUBLISH_AT or None
        category = str(request.category or YOUTUBE_CATEGORY_ID or "23")
        language = request.language or YOUTUBE_DEFAULT_LANGUAGE or "en"
        made_for_kids = (
            YOUTUBE_MADE_FOR_KIDS
            if request.made_for_kids is None
            else bool(request.made_for_kids)
        )
        playlist_name = request.playlist if request.playlist is not None else YOUTUBE_PLAYLIST
        thumb = resolve_thumbnail(path, request.thumbnail)

        body: dict[str, Any] = {
            "snippet": {
                "title": title,
                "description": description,
                "tags": tags,
                "categoryId": category,
                "defaultLanguage": language,
                "defaultAudioLanguage": language,
            },
            "status": build_status(
                visibility,
                publish_time=publish_time,
                made_for_kids=made_for_kids,
            ),
        }

        retries_used = 0

        def _do_insert() -> dict:
            media = MediaFileUpload(
                path,
                mimetype="video/mp4",
                resumable=True,
                chunksize=8 * 1024 * 1024,
            )
            req = self.youtube.videos().insert(
                part="snippet,status",
                body=body,
                media_body=media,
            )
            print(f"Uploading: {os.path.basename(path)}")
            if self._channel_title:
                print(f"  channel : {self._channel_title}")
            print(f"  title   : {title}")
            print(f"  privacy : {body['status'].get('privacyStatus')}")
            response = None
            while response is None:
                status, response = req.next_chunk()
                if status:
                    frac = status.progress()
                    pct = int(frac * 100)
                    print(f"  {_progress_bar(frac)} {pct}%", end="\r")
            print()
            return response

        try:
            response, retries_used = with_retries(_do_insert, label="youtube")
        except HttpError as exc:
            elapsed = time.time() - started
            status = "quota_exceeded" if is_fatal_quota(exc) else "failed"
            log_upload(
                title=title,
                video_id=None,
                status=status,
                retries=retries_used,
                duration_sec=elapsed,
                path=path,
                error=str(exc),
            )
            return UploadResult(
                success=False,
                platform=self.platform,
                title=title,
                status=status,
                retries=retries_used,
                duration_sec=elapsed,
                error=str(exc),
            )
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

        video_id = response["id"]
        url = _shorts_url(video_id)

        if thumb:
            set_youtube_thumbnail(self.youtube, video_id, thumb)

        if playlist_name:
            try:
                self._ensure_playlist_and_add(playlist_name, video_id)
            except Exception as exc:
                print(f"  Playlist step skipped: {exc}")

        # Persist on sidecar + history
        meta["youtube_id"] = video_id
        meta["youtube_url"] = url
        meta["youtube_privacy"] = body["status"].get("privacyStatus")
        save_sidecar_metadata(path, meta)
        record_history(path, video_id=video_id, title=title, url=url)

        elapsed = time.time() - started
        log_upload(
            title=title,
            video_id=video_id,
            status="uploaded",
            retries=retries_used,
            duration_sec=elapsed,
            path=path,
            response={"id": video_id},
        )

        print(f"  OK -> {url}")
        return UploadResult(
            success=True,
            platform=self.platform,
            video_id=video_id,
            url=url,
            title=title,
            status="uploaded",
            retries=retries_used,
            duration_sec=elapsed,
            raw={"id": video_id},
        )

    def _ensure_playlist_and_add(self, title: str, video_id: str) -> None:
        title = title.strip()
        if not title:
            return
        playlist_id = self._playlist_cache.get(title.lower())
        if not playlist_id:
            playlist_id = self._find_playlist_id(title)
        if not playlist_id:
            created = (
                self.youtube.playlists()
                .insert(
                    part="snippet,status",
                    body={
                        "snippet": {
                            "title": title,
                            "description": "Auto-created by shorts bot",
                        },
                        "status": {"privacyStatus": "public"},
                    },
                )
                .execute()
            )
            playlist_id = created["id"]
            print(f"  Created playlist: {title}")
        self._playlist_cache[title.lower()] = playlist_id
        self.youtube.playlistItems().insert(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": playlist_id,
                    "resourceId": {
                        "kind": "youtube#video",
                        "videoId": video_id,
                    },
                }
            },
        ).execute()
        print(f"  Added to playlist: {title}")

    def _find_playlist_id(self, title: str) -> Optional[str]:
        target = title.strip().lower()
        page_token = None
        while True:
            resp = (
                self.youtube.playlists()
                .list(part="snippet", mine=True, maxResults=50, pageToken=page_token)
                .execute()
            )
            for item in resp.get("items") or []:
                name = ((item.get("snippet") or {}).get("title") or "").strip().lower()
                if name == target:
                    return item["id"]
            page_token = resp.get("nextPageToken")
            if not page_token:
                return None


def upload_video(
    video_path: str,
    *,
    title: Optional[str] = None,
    description: Optional[str] = None,
    tags: Optional[list[str]] = None,
    thumbnail: Optional[str] = None,
    category: Optional[str] = None,
    visibility: Optional[str] = None,
    playlist: Optional[str] = None,
    language: Optional[str] = None,
    made_for_kids: Optional[bool] = None,
    publish_time: Optional[str] = None,
    force: bool = False,
    youtube=None,
    token_path: Optional[str] = None,
    channel_title: Optional[str] = None,
) -> UploadResult:
    """Public one-shot upload helper (everything optional except video_path)."""
    uploader = YouTubeUploader(
        youtube=youtube,
        token_path=token_path,
        channel_title=channel_title,
    )
    return uploader.upload(
        UploadRequest(
            video_path=video_path,
            title=title,
            description=description,
            tags=tags,
            thumbnail=thumbnail,
            category=category,
            visibility=visibility,
            playlist=playlist,
            language=language,
            made_for_kids=made_for_kids,
            publish_time=publish_time,
            extra={"force": force},
        )
    )
