"""
Reusable social upload package.

Platforms: YouTube Shorts, Instagram Reels
(Facebook / TikTok can implement BaseUploader later.)
"""

from workers.uploader.channels import (
    add_channel_interactive,
    list_channels,
    prompt_select_channel,
)
from workers.uploader.instagram import InstagramUploader, upload_reel
from workers.uploader.instagram_accounts import (
    add_account_interactive,
    list_accounts,
    prompt_select_account,
)
from workers.uploader.oauth import credentials_ready, get_channel_info, load_credentials
from workers.uploader.upload_queue import (
    list_pending_shorts,
    upload_pending,
    upload_pending_instagram,
)
from workers.uploader.uploader_common import BaseUploader, UploadRequest, UploadResult
from workers.uploader.youtube import YouTubeUploader, upload_video


def setup_youtube() -> dict:
    """Connect a YouTube channel via browser OAuth and register it."""
    from workers.uploader.oauth import ensure_client_secret

    ensure_client_secret()
    return add_channel_interactive()


def setup_instagram() -> dict:
    """Connect an Instagram Business account (token paste / .env)."""
    return add_account_interactive()


def upload_short(video_path: str, **kwargs) -> UploadResult:
    """Upload a single short path to YouTube (wrapper around upload_video)."""
    return upload_video(video_path, **kwargs)


__all__ = [
    "BaseUploader",
    "UploadRequest",
    "UploadResult",
    "YouTubeUploader",
    "InstagramUploader",
    "upload_video",
    "upload_reel",
    "upload_short",
    "upload_pending",
    "upload_pending_instagram",
    "list_pending_shorts",
    "setup_youtube",
    "setup_instagram",
    "credentials_ready",
    "get_channel_info",
    "load_credentials",
    "list_channels",
    "prompt_select_channel",
    "add_channel_interactive",
    "list_accounts",
    "prompt_select_account",
    "add_account_interactive",
]
