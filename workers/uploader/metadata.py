"""
Upload-side metadata helpers — wraps workers.metadata_generator.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

from config.settings import AUTO_METADATA
from workers.metadata_generator import generate_metadata, normalize_metadata
from workers.uploader.uploader_common import UploadRequest


def sidecar_json_path(video_path: str) -> str:
    return os.path.splitext(video_path)[0] + ".json"


def load_sidecar_metadata(video_path: str) -> dict[str, Any]:
    path = sidecar_json_path(video_path)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_sidecar_metadata(video_path: str, metadata: dict[str, Any]) -> None:
    path = sidecar_json_path(video_path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)


def _part_number_from_path(video_path: str) -> Optional[int]:
    m = re.search(r"_short_(\d+)\.mp4$", video_path, re.I)
    return int(m.group(1)) if m else None


def resolve_metadata(request: UploadRequest) -> dict[str, Any]:
    """
    Merge request fields + sidecar JSON + optional LLM/local generation
    into a complete metadata dict for upload.
    """
    side = load_sidecar_metadata(request.video_path)
    part = request.part_number or _part_number_from_path(request.video_path)

    needs_gen = AUTO_METADATA and (
        not side.get("title")
        or not side.get("description")
        or not (side.get("tags") or side.get("hashtags"))
    )

    if needs_gen:
        clip_text = request.clip_text or side.get("clip_text") or ""
        generated = generate_metadata(clip_text or "cartoon comedy short", part_number=part)
        # Prefer existing non-empty fields over generated
        for key in ("title", "description", "hashtags", "tags", "hook"):
            if side.get(key):
                generated[key] = side[key]
        side = generated

    # Explicit request overrides win
    if request.title:
        side["title"] = request.title
    if request.description:
        side["description"] = request.description
    if request.tags is not None:
        side["tags"] = list(request.tags)
    if request.hashtags is not None:
        side["hashtags"] = list(request.hashtags)

    meta = normalize_metadata(side, clip_text=request.clip_text or "", part_number=part)

    # Ensure #Shorts for Shorts shelf
    hashes = list(meta.get("hashtags") or [])
    if not any(h.lower() == "#shorts" for h in hashes):
        hashes.append("#Shorts")
    meta["hashtags"] = hashes

    title = str(meta.get("title") or "Cartoon Short").strip()[:100]
    description = str(meta.get("description") or "").strip()
    hash_line = " ".join(hashes)
    if hash_line and "#shorts" not in description.lower():
        description = (description + "\n\n" + hash_line).strip()
    elif hash_line and not description.endswith(hash_line):
        # still append hashtags block if missing from description
        if not any(h.lower() in description.lower() for h in hashes[:3]):
            description = (description + "\n\n" + hash_line).strip()

    tags = [str(t).lstrip("#").strip() for t in (meta.get("tags") or []) if str(t).strip()]
    if not tags:
        tags = [h.lstrip("#") for h in hashes if h.lstrip("#")]

    meta["title"] = title
    meta["description"] = description[:5000]
    meta["tags"] = tags[:15]
    return meta


def build_instagram_caption(meta: dict[str, Any], *, max_len: int = 2200) -> str:
    """
    Instagram uses a single caption field (no separate title).

    Combines title + description + hashtags, capped at IG's limit.
    """
    title = str(meta.get("title") or "").strip()
    description = str(meta.get("description") or "").strip()
    # Description may already include hashtags — avoid doubling
    hashes = meta.get("hashtags") or []
    hash_line = " ".join(str(h) if str(h).startswith("#") else f"#{h}" for h in hashes)

    parts: list[str] = []
    if title:
        parts.append(title)
    if description:
        # Strip a trailing hashtag block from description if we will re-append
        desc = description
        if hash_line and hash_line in desc:
            desc = desc.replace(hash_line, "").strip()
        if desc:
            parts.append(desc)
    # Prefer Reels-friendly tags; keep #shorts too (harmless on IG)
    if hash_line:
        lower = " ".join(parts).lower()
        if "#reels" not in lower and "#Reels" not in hash_line:
            hash_line = (hash_line + " #reels #instagram").strip()
        parts.append(hash_line)

    caption = "\n\n".join(parts).strip()
    if len(caption) > max_len:
        caption = caption[: max_len - 1].rstrip() + "…"
    return caption or "Cartoon comedy reel"
