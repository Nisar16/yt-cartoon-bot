"""Exponential backoff retries for transient upload failures."""

from __future__ import annotations

import random
import time
from typing import Callable, Optional, TypeVar

from googleapiclient.errors import HttpError

from config.settings import AUTO_RETRY, UPLOAD_MAX_RETRIES

T = TypeVar("T")

# HTTP statuses worth retrying
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    if isinstance(exc, HttpError):
        status = getattr(exc.resp, "status", None) or 0
        if status in _RETRY_STATUS:
            return True
        msg = str(exc).lower()
        return any(
            s in msg
            for s in (
                "backenderror",
                "internalerror",
                "ratelimitexceeded",
                "userate limit",
                "timeout",
                "temporarily",
            )
        )
    name = type(exc).__name__.lower()
    return "timeout" in name or "connection" in name


def is_fatal_quota(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "uploadlimitexceeded" in msg or "quotaexceeded" in msg


def with_retries(
    fn: Callable[[], T],
    *,
    max_retries: Optional[int] = None,
    base_delay: float = 2.0,
    label: str = "upload",
) -> tuple[T, int]:
    """
    Run fn with exponential backoff.

    Returns (result, attempts_used_after_first) where retries count is
    extra attempts beyond the first try.
    """
    if not AUTO_RETRY:
        return fn(), 0

    limit = UPLOAD_MAX_RETRIES if max_retries is None else max_retries
    last_exc: Optional[BaseException] = None

    for attempt in range(limit + 1):
        try:
            return fn(), attempt
        except Exception as exc:  # noqa: BLE001 — classified below
            last_exc = exc
            if is_fatal_quota(exc):
                raise
            if attempt >= limit or not is_retryable(exc):
                raise
            delay = base_delay * (2**attempt) + random.uniform(0, 0.5)
            print(
                f"  [{label}] retry {attempt + 1}/{limit} "
                f"after {delay:.1f}s ({type(exc).__name__}: {exc})"
            )
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc
