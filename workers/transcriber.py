
import json
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import whisper

from config.settings import TRANSCRIPTS_DIR, WHISPER_BEST_OF, WHISPER_MODEL

_model = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _get_model():
    global _model
    if _model is None:
        print(f"Loading Whisper ({WHISPER_MODEL}) on {_device}...")
        _model = whisper.load_model(WHISPER_MODEL, device=_device)
    return _model


def _cache_path(video_path: str) -> str:
    video_id = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(TRANSCRIPTS_DIR, f"{video_id}.json")


def _load_cached(video_path: str) -> dict | None:
    """Returns the cached Whisper result if a valid cache exists for this
    exact video file (same size/mtime) and Whisper model, else None. Any
    mismatch (video re-downloaded/replaced, model changed, corrupt cache
    file) is treated as a cache miss rather than an error — falls through
    to a normal from-scratch transcription."""
    cache_file = _cache_path(video_path)
    if not os.path.isfile(cache_file):
        return None
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        stat = os.stat(video_path)
        if (
            cached.get("_source_size") != stat.st_size
            or cached.get("_source_mtime") != stat.st_mtime
            or cached.get("_whisper_model") != WHISPER_MODEL
        ):
            print("Cached transcript is stale (video or Whisper model changed); re-transcribing.")
            return None
        return cached.get("result")
    except (json.JSONDecodeError, KeyError, OSError, TypeError) as exc:
        print(f"Cached transcript unreadable ({exc}); re-transcribing.")
        return None


def _save_cache(video_path: str, result: dict) -> None:
    try:
        os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
        stat = os.stat(video_path)
        payload = {
            "_source_size": stat.st_size,
            "_source_mtime": stat.st_mtime,
            "_whisper_model": WHISPER_MODEL,
            "result": result,
        }
        with open(_cache_path(video_path), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except OSError as exc:
        print(f"[WARN] Could not save transcript cache ({exc}); next run will re-transcribe.")


def transcribe_video(video_path):
    """
    Convert speech in the video into text with timestamps.

    Results are cached to storage/transcripts/<video_id>.json, keyed to
    the exact source file (size + mtime) and the configured Whisper
    model. Whisper is one of the slowest steps in the pipeline (often
    minutes for a long video), so re-running the bot on a video that's
    already been transcribed — e.g. while iterating on cartoon/highlight
    settings — reuses the saved transcript instead of redoing it.
    """

    cached = _load_cached(video_path)
    if cached is not None:
        print(f"Using cached transcript ({len(cached.get('segments', []))} segments) — skipping Whisper.")
        return cached

    try:
        model = _get_model()
        fp16 = _device == "cuda"

        result = model.transcribe(
            video_path,
            task="translate",
            temperature=0,
            best_of=max(1, WHISPER_BEST_OF),
            fp16=fp16,
        )

        print("Transcription completed.")
        _save_cache(video_path, result)

        return result

    except Exception as e:

        print("Transcription failed:", e)

        return None
