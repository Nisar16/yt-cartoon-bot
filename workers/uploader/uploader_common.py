"""
Platform-agnostic upload contracts.

YouTube, Facebook, Instagram, and TikTok uploaders should implement BaseUploader
so the pipeline can call the same interface regardless of destination.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class UploadRequest:
    """Normalized upload payload shared across platforms."""

    video_path: str
    title: Optional[str] = None
    description: Optional[str] = None
    tags: Optional[list[str]] = None
    hashtags: Optional[list[str]] = None
    thumbnail: Optional[str] = None
    category: Optional[str] = None
    visibility: Optional[str] = None
    playlist: Optional[str] = None
    language: Optional[str] = None
    made_for_kids: Optional[bool] = None
    publish_time: Optional[str] = None
    clip_text: Optional[str] = None
    part_number: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class UploadResult:
    """Result returned by any platform uploader."""

    success: bool
    platform: str
    video_id: Optional[str] = None
    url: Optional[str] = None
    title: Optional[str] = None
    status: str = "unknown"
    retries: int = 0
    duration_sec: float = 0.0
    error: Optional[str] = None
    skipped: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


class BaseUploader(ABC):
    """Common uploader interface for all social platforms."""

    platform: str = "base"

    @abstractmethod
    def upload(self, request: UploadRequest) -> UploadResult:
        """Upload one video. Must not raise for expected API failures."""

    def upload_path(self, video_path: str, **kwargs: Any) -> UploadResult:
        """Convenience wrapper around UploadRequest."""
        return self.upload(UploadRequest(video_path=video_path, **kwargs))
