"""
YouTube Shorts / Reels metadata generator.

Provider chain (first success wins):
  1) Groq
  2) OpenRouter
  3) Google Gemini
  4) OpenAI
  5) Local heuristic fallback (always works)
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Optional

from config.settings import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
)

# Optional SDK clients — constructed only when keys exist
try:
    from groq import Groq
except Exception:  # pragma: no cover
    Groq = None  # type: ignore

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore

# Hard timeouts — without these, a slow/hung provider can freeze the whole short.
_LLM_TIMEOUT_SEC = 45.0

groq_client = (
    Groq(api_key=GROQ_API_KEY, timeout=_LLM_TIMEOUT_SEC, max_retries=1)
    if (Groq and GROQ_API_KEY)
    else None
)
openrouter_client = (
    OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        timeout=_LLM_TIMEOUT_SEC,
        max_retries=1,
    )
    if (OpenAI and OPENROUTER_API_KEY)
    else None
)
openai_client = (
    OpenAI(api_key=OPENAI_API_KEY, timeout=_LLM_TIMEOUT_SEC, max_retries=1)
    if (OpenAI and OPENAI_API_KEY)
    else None
)


def _is_auth_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "401",
            "403",
            "invalid api key",
            "invalid_api_key",
            "authentication",
            "unauthorized",
            "permission",
        )
    )


# Words that often hurt monetization / ads — soften in titles/descriptions
_RISKY = re.compile(
    r"\b("
    r"kill|murder|shoot(?:ing|er)?|gun|guns|blood|suicide|"
    r"rape|porn|nude|naked|fuck|shit|bitch|whore|slut|"
    r"nazi|terrorist"
    r")\b",
    re.I,
)

_STOP = {
    "the", "a", "an", "and", "or", "but", "so", "to", "of", "in", "on", "at",
    "for", "is", "are", "was", "were", "be", "been", "i", "im", "i'm", "you",
    "your", "my", "me", "we", "they", "he", "she", "it", "this", "that",
    "with", "as", "from", "like", "just", "have", "had", "has", "do", "did",
    "dont", "don't", "what", "when", "where", "how", "why", "yeah", "okay",
    "ok", "oh", "uh", "um", "well", "then", "there", "here", "not", "no",
    "yes", "all", "some", "any", "into", "out", "up", "down", "about",
    # leftover fragments from softened risky phrases
    "mass", "survived", "should", "guys", "you're", "youre",
}

# ISO-639-1 → English name for LLM prompts
_LANG_NAMES = {
    "en": "English",
    "it": "Italian",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "hi": "Hindi",
    "ur": "Urdu",
    "ar": "Arabic",
    "tr": "Turkish",
    "ru": "Russian",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "nl": "Dutch",
    "pl": "Polish",
    "sv": "Swedish",
    "id": "Indonesian",
    "vi": "Vietnamese",
    "th": "Thai",
    "bn": "Bengali",
    "pa": "Punjabi",
}


def _lang_display(code: str) -> str:
    c = (code or "en").strip().lower() or "en"
    return _LANG_NAMES.get(c, c)


def build_prompt(
    clip_text: str,
    part_number: Optional[int] = None,
    *,
    language: str = "en",
) -> str:
    part_hint = f"This is Part {part_number}." if part_number else ""
    lang = (language or "en").strip().lower() or "en"
    lang_name = _lang_display(lang)
    if lang == "en":
        lang_rules = (
            "- Write title, description, tags, and hook in English.\n"
            "- hashtags: mix niche English tags with #shorts #comedy #cartoon"
        )
        hook_example = "YOU WONT EXPECT THIS"
    else:
        lang_rules = (
            f"- Write title, description, tags, and hook ENTIRELY in {lang_name} "
            f"(language code: {lang}).\n"
            f"- Do NOT translate the hook/title into English.\n"
            f"- hashtags: prefer {lang_name} words where natural; you may also include "
            f"global tags #shorts #comedy #cartoon"
        )
        hook_example = f"(a punchy {lang_name} teaser, ALL CAPS if the script allows)"

    return f"""
You are a YouTube Shorts + Instagram Reels SEO engine for cartoon comedy clips.

Return ONLY valid JSON. No markdown. No extra text.

SCHEMA:
{{
  "title": "string",
  "description": "string",
  "hashtags": ["#tag1", "#tag2"],
  "tags": ["tag1", "tag2"],
  "hook": "string"
}}

RULES:
- title: max 70 chars, max 10 words, curiosity-driven, NO emoji spam
- description: 1-2 sentences, single string, include a soft CTA
- hashtags: 6-10 items, each starts with #, mix niche + broad
- tags: 8-12 YouTube tags WITHOUT # (used in upload tags field)
- hook: on-screen teaser, max 5 words — example style: {hook_example}
- Monetization-safe: avoid graphic violence, weapons, sexual/explicit wording
- Keep it funny and specific to the clip — do not invent facts
- Prefer comedy / hospital / Gen-Z punchline angles when present
{lang_rules}
{part_hint}

OUTPUT LANGUAGE: {lang_name} ({lang})

CLIP TRANSCRIPT:
{clip_text[:3500]}
""".strip()


def extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    try:
        text = re.sub(r"```(?:json)?|```", "", text).strip()
        # Prefer first balanced object
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        return json.loads(match.group())
    except Exception as e:
        print("JSON parsing failed:", e)
        return None


def _clean_text(s: Any, max_len: int = 500) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s


def _normalize_hashtag(tag: str) -> str:
    tag = str(tag).strip()
    if not tag:
        return ""
    tag = tag if tag.startswith("#") else f"#{tag}"
    # Keep letters from any language (Italian accents, etc.), digits, underscore
    tag = re.sub(r"[^\w#]", "", tag, flags=re.UNICODE)
    return tag[:40]


def _normalize_tag(tag: str) -> str:
    tag = str(tag).strip().lstrip("#")
    tag = re.sub(r"\s+", " ", tag)
    return tag[:60]


def _soften(text: str) -> str:
    return _RISKY.sub("wild", text)


def normalize_metadata(
    raw: Optional[dict],
    *,
    clip_text: str = "",
    part_number: Optional[int] = None,
    language: str = "en",
) -> dict:
    """Validate / fill a metadata dict into a stable schema."""
    if not isinstance(raw, dict):
        raw = {}

    lang = (language or "en").strip().lower() or "en"
    title = _soften(_clean_text(raw.get("title"), 70))
    description = _soften(_clean_text(raw.get("description"), 400))
    # Strip apostrophes/quotes — FFmpeg drawtext cannot host them safely
    hook = _soften(_clean_text(raw.get("hook"), 40))
    # Latin scripts → ALL CAPS hook; other scripts leave casing alone
    if re.search(r"[A-Za-zÀ-ÿ]", hook):
        hook = hook.upper()
    for ch in ("'", "\u2019", "\u2018", "`", '"', "\u201c", "\u201d"):
        hook = hook.replace(ch, "")
    hook = hook.strip()

    hashtags: list[str] = []
    for h in raw.get("hashtags") or []:
        nh = _normalize_hashtag(h)
        if nh and nh.lower() not in {x.lower() for x in hashtags}:
            hashtags.append(nh)

    tags: list[str] = []
    for t in raw.get("tags") or []:
        nt = _normalize_tag(t)
        if nt and nt.lower() not in {x.lower() for x in tags}:
            tags.append(nt)

    # Drop risky upload tags even if an LLM returned them
    tags = [t for t in tags if t and not _RISKY.search(t)]
    hashtags = [h for h in hashtags if h and not _RISKY.search(h.lstrip("#"))]

    # Ensure defaults from hashtags -> tags
    if not tags and hashtags:
        tags = [_normalize_tag(h) for h in hashtags]

    defaults = local_fallback_metadata(
        clip_text, part_number=part_number, language=lang
    )
    if not title:
        title = defaults["title"]
    if not description:
        description = defaults["description"]
    if not hook:
        hook = defaults["hook"]
    if len(hashtags) < 5:
        for h in defaults["hashtags"]:
            if h.lower() not in {x.lower() for x in hashtags}:
                hashtags.append(h)
            if len(hashtags) >= 8:
                break
    if len(tags) < 6:
        for t in defaults["tags"]:
            if t.lower() not in {x.lower() for x in tags}:
                tags.append(t)
            if len(tags) >= 10:
                break

    # Always keep platform staples
    for must in ("#shorts", "#comedy", "#cartoon"):
        if must.lower() not in {x.lower() for x in hashtags}:
            hashtags.append(must)

    return {
        "title": title,
        "description": description,
        "hashtags": hashtags[:12],
        "tags": tags[:15],
        "hook": hook,
        "language": lang,
        "provider": raw.get("_provider") or raw.get("provider") or "unknown",
    }


def local_fallback_metadata(
    clip_text: str,
    part_number: Optional[int] = None,
    *,
    language: str = "en",
) -> dict:
    """Content-aware offline SEO when every API is down / missing keys."""
    lang = (language or "en").strip().lower() or "en"
    text = _clean_text(clip_text, 2000).lower()
    words = re.findall(r"[a-zA-ZÀ-ÿ']{3,}", text)
    freq: dict[str, int] = {}
    for w in words:
        wl = w.lower()
        if wl in _STOP or len(wl) < 4:
            continue
        freq[wl] = freq.get(wl, 0) + 1
    top = [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]

    themes = []
    checks = [
        (("neurology", "lesion", "mri", "brain scan", "brain scans", "ms "), "brainscan"),
        (("doctor", "doctors", "nurse", "hospital", "ospedale", "dottore"), "doctors"),
        (("social media", "instagram", "tiktok", "gen z", "genz"), "genz"),
        (("comedy", "joke", "laugh", "standup", "stand", "commedia"), "standup"),
        (("dog", "wheelchair"), "pets"),
    ]
    for keys, label in checks:
        if any(k in text for k in keys):
            themes.append(label)

    # Offline fallback stays English-leaning; LLM path is the real localized SEO.
    if "brainscan" in themes:
        title = "Hospital said its giving stroke"
        description = (
            "Gen Z hospital comedy - brain scan chaos and the worst doctor hang ever. "
            "Watch till the punchline. #shorts"
        )
        hook = "WAIT FOR THE DOCTOR"
    elif "doctors" in themes:
        title = "Doctors are the worst hangs"
        description = (
            "Stand-up bit about awkward doctor vibes. Cartoon comedy short - "
            "watch till the end."
        )
        hook = "THIS GETS CRAZY"
    elif "genz" in themes:
        title = "Only Gen Z will get this"
        description = (
            "Cartoon comedy short with Gen Z energy. Follow for the next part."
        )
        hook = "YOU WONT EXPECT THIS"
    elif top:
        # Prefer non-risky keywords for title
        safe_top = [w for w in top if not _RISKY.search(w)][:4] or top[:3]
        title = " ".join(w.capitalize() for w in safe_top)
        if len(title) > 60:
            title = title[:57] + "..."
        description = (
            f"Cartoon comedy short about {', '.join(safe_top[:3])}. "
            "Watch till the end!"
        )
        hook = "YOU WONT EXPECT THIS"
    else:
        part = part_number or 1
        title = f"Part {part} You Wont Believe This"
        description = "Watch till the end! Cartoon comedy short."
        hook = "WATCH THIS"

    if part_number:
        title = f"Part {part_number}: {title}"
        if len(title) > 70:
            title = title[:67] + "..."

    hashtags = [
        "#shorts",
        "#comedy",
        "#standup",
        "#cartoon",
        "#funny",
        "#reels",
        "#viral",
    ]
    if "doctors" in themes or "brainscan" in themes:
        hashtags.extend(["#hospital", "#darkhumor"])
    if "genz" in themes:
        hashtags.append("#genz")

    safe_kw = [w for w in top if not _RISKY.search(w)][:5]
    tags = [
        "shorts",
        "comedy shorts",
        "standup comedy",
        "cartoon comedy",
        "funny video",
        "viral shorts",
        *safe_kw,
        *[t for t in themes if t not in ("standup",)],
    ]

    return {
        "title": _soften(title),
        "description": _soften(_clean_text(description, 400)),
        "hashtags": hashtags[:10],
        "tags": [
            t for t in (_normalize_tag(x) for x in tags if x)
            if t and not _RISKY.search(t)
        ][:12],
        "hook": hook,
        "language": lang,
        "_provider": "local",
    }


def _chat_openai_compatible(client, model: str, prompt: str) -> Optional[str]:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Return only valid JSON for YouTube Shorts metadata.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.6,
        "timeout": _LLM_TIMEOUT_SEC,
    }
    # json_object helps Groq / OpenAI; OpenRouter varies by model
    try:
        kwargs["response_format"] = {"type": "json_object"}
        response = client.chat.completions.create(**kwargs)
    except Exception as exc:
        # Bad keys / auth → fail fast (do not retry without response_format).
        if _is_auth_error(exc):
            raise
        kwargs.pop("response_format", None)
        response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content


def _call_groq(prompt: str) -> Optional[dict]:
    if groq_client is None:
        return None
    raw = _chat_openai_compatible(groq_client, GROQ_MODEL, prompt)
    data = extract_json(raw or "")
    if data:
        data["_provider"] = "groq"
    return data


def _call_openrouter(prompt: str) -> Optional[dict]:
    if openrouter_client is None:
        return None
    raw = _chat_openai_compatible(openrouter_client, OPENROUTER_MODEL, prompt)
    data = extract_json(raw or "")
    if data:
        data["_provider"] = "openrouter"
    return data


def _call_openai(prompt: str) -> Optional[dict]:
    if openai_client is None:
        return None
    raw = _chat_openai_compatible(openai_client, OPENAI_MODEL, prompt)
    data = extract_json(raw or "")
    if data:
        data["_provider"] = "openai"
    return data


def _call_gemini(prompt: str) -> Optional[dict]:
    if not GEMINI_API_KEY:
        return None
    model = GEMINI_MODEL or "gemini-2.0-flash"
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={GEMINI_API_KEY}"
    )
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.6,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    text = (
        payload.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "")
    )
    data = extract_json(text)
    if data:
        data["_provider"] = "gemini"
    return data


def generate_metadata(
    clip_text: str,
    part_number: Optional[int] = None,
    *,
    language: str | None = None,
) -> dict:
    """
    Generate upload metadata. Always returns a usable dict (never None).

    `language` is the caption/SEO language (e.g. "it", "en"). Hindi/Urdu
    videos should pass "en" so titles/hooks match English captions.
    """
    clip_text = _clean_text(clip_text or "", 4000)
    lang = (language or "en").strip().lower() or "en"
    prompt = build_prompt(clip_text, part_number=part_number, language=lang)
    print(f"Metadata language: {_lang_display(lang)} ({lang})")

    providers = [
        ("Groq", _call_groq, bool(GROQ_API_KEY and groq_client)),
        ("OpenRouter", _call_openrouter, bool(OPENROUTER_API_KEY and openrouter_client)),
        ("Gemini", _call_gemini, bool(GEMINI_API_KEY)),
        ("OpenAI", _call_openai, bool(OPENAI_API_KEY and openai_client)),
    ]

    available = [name for name, _, ok in providers if ok]
    if available:
        print(f"Metadata providers ready: {', '.join(available)}")
    else:
        print(
            "Metadata: no API keys set "
            "(GROQ_API_KEY / OPENROUTER_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY) "
            "- using local SEO fallback"
        )

    for name, fn, ok in providers:
        if not ok:
            continue
        print(f"Metadata: trying {name} (timeout {_LLM_TIMEOUT_SEC:.0f}s)...")
        try:
            parsed = fn(prompt)
            if parsed:
                meta = normalize_metadata(
                    parsed,
                    clip_text=clip_text,
                    part_number=part_number,
                    language=lang,
                )
                print(f"Metadata OK via {name}: {meta['title']!r}")
                return meta
            print(f"{name} returned invalid JSON, trying next...")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:240]
            print(f"{name} failed HTTP {e.code}: {detail}")
            if e.code in (401, 403):
                print(f"  → skip {name} (bad/expired API key)")
        except Exception as e:
            print(f"{name} failed: {e}")
            if _is_auth_error(e):
                print(f"  → skip {name} (auth error; fix the key in .env)")

    meta = normalize_metadata(
        local_fallback_metadata(
            clip_text, part_number=part_number, language=lang
        ),
        clip_text=clip_text,
        part_number=part_number,
        language=lang,
    )
    print(f"Metadata local fallback: {meta['title']!r}")
    return meta


def save_metadata(video_id, index, metadata, output_dir):
    part = index + 1
    if metadata is None:
        metadata = generate_metadata("", part_number=part)
    else:
        lang = (metadata.get("language") or "en").strip().lower() or "en"
        source_lang = metadata.get("source_language")
        metadata = normalize_metadata(
            metadata, part_number=part, language=lang
        )
        if source_lang:
            metadata["source_language"] = source_lang

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{video_id}_short_{part}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print(f"Metadata saved: {path}")
    return path


if __name__ == "__main__":
    sample = (
        "I spent some time in the neurology hospital, and I am 26, so I was the "
        "youngest one in there. They told me that I have MS. The neurologist "
        "said it's giving stroke. That's how he said it, it's a Gen Z hospital."
    )
    print(json.dumps(generate_metadata(sample, part_number=1), indent=2))
