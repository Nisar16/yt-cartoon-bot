import json
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import whisper

from config.settings import (
    CAPTION_FORCE_ENGLISH_LANGS,
    CAPTION_POLICY,
    TRANSCRIPTS_DIR,
    WHISPER_BEST_OF,
    WHISPER_MODEL,
)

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


def _force_english_langs() -> set[str]:
    raw = CAPTION_FORCE_ENGLISH_LANGS or "hi,ur"
    return {x.strip().lower() for x in str(raw).split(",") if x.strip()}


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
            or cached.get("_caption_policy") != CAPTION_POLICY
        ):
            print("Cached transcript is stale (video, model, or caption policy changed); re-transcribing.")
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
            "_caption_policy": CAPTION_POLICY,
            "result": result,
        }
        with open(_cache_path(video_path), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except OSError as exc:
        print(f"[WARN] Could not save transcript cache ({exc}); next run will re-transcribe.")


def _detect_language(model, video_path: str) -> str:
    """Cheap language ID on the first ~30s of audio."""
    audio = whisper.load_audio(video_path)
    audio = whisper.pad_or_trim(audio)
    try:
        mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels)
    except TypeError:
        mel = whisper.log_mel_spectrogram(audio)
    mel = mel.to(model.device)
    if next(model.parameters()).dtype == torch.float16:
        mel = mel.half()
    _lang_token, probs = model.detect_language(mel)
    lang = max(probs, key=probs.get)
    conf = float(probs[lang]) * 100.0
    print(f"Detected spoken language: {lang} ({conf:.0f}% confidence)")
    return str(lang).strip().lower()


def output_language_for(source_lang: str | None) -> str:
    """
    Caption + metadata language policy:
      - Hindi / Urdu (and any CAPTION_FORCE_ENGLISH_LANGS) → English
      - Everything else → keep the video's language
    """
    src = (source_lang or "en").strip().lower() or "en"
    if src in _force_english_langs():
        return "en"
    return src


def transcribe_video(video_path):
    """
    Convert speech in the video into text with timestamps.

    Language policy (CAPTION_POLICY):
      - Hindi / Urdu audio → Whisper *translate* to English (captions + SEO in EN)
      - All other languages → Whisper *transcribe* in the source language

    Results are cached to storage/transcripts/<video_id>.json, keyed to
    the exact source file (size + mtime), Whisper model, and caption policy.
    """

    cached = _load_cached(video_path)
    if cached is not None:
        src = (cached.get("language") or "?").lower()
        out = cached.get("output_language") or output_language_for(src)
        print(
            f"Using cached transcript ({len(cached.get('segments', []))} segments) "
            f"— source={src} captions/meta={out}"
        )
        return cached

    try:
        model = _get_model()
        fp16 = _device == "cuda"

        source_lang = _detect_language(model, video_path)
        out_lang = output_language_for(source_lang)
        force_en = _force_english_langs()

        if source_lang in force_en:
            task = "translate"
            print(
                f"Caption policy: {source_lang} → English translate "
                f"(hi/ur-style languages use English captions + metadata)"
            )
        else:
            task = "transcribe"
            print(
                f"Caption policy: keep {source_lang} "
                f"(subtitles + hook + metadata in source language)"
            )

        result = model.transcribe(
            video_path,
            task=task,
            language=source_lang,
            temperature=0,
            best_of=max(1, WHISPER_BEST_OF),
            fp16=fp16,
        )

        # Whisper's "language" is the detected audio language; keep it and
        # add our output language for captions/metadata consumers.
        result["language"] = source_lang or (result.get("language") or "en")
        result["output_language"] = out_lang
        result["whisper_task"] = task

        print(
            f"Transcription completed (task={task}, "
            f"source={result['language']}, output={out_lang})."
        )
        _save_cache(video_path, result)

        return result

    except Exception as e:

        print("Transcription failed:", e)

        return None
