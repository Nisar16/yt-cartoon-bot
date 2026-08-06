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
    "it's", "its", "that's", "thats", "there's", "theres",
    "gonna", "wanna", "kinda", "really", "very", "pretty",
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
    hook_hint: Optional[str] = None,
) -> str:
    part_hint = f"This is Part {part_number}." if part_number else ""
    lang = (language or "en").strip().lower() or "en"
    lang_name = _lang_display(lang)
    hook_hint_block = ""
    if hook_hint and str(hook_hint).strip():
        hint = _clean_text(hook_hint, 120)
        hook_hint_block = f"""
EDITOR HOOK HINT (critical — follow closely):
The human editor wants the on-screen hook to align with this idea:
"{hint}"

Rules for using the hint:
- The final "hook" field must be clearly inspired by this hint — same angle, topic, and energy.
- Polish it into a scroll-stopping Shorts hook (ALL CAPS for Latin scripts), do NOT ignore the hint.
- You may rephrase for punch, but a viewer should recognize the hint in the hook.
- Title and description should also support the same angle as the hint and if possiblle u can take the same hint as a hook and adjust the titles and other stuff accordingly and make sure it should not much longer to not well fit in the frame.
"""
    if lang == "en":
        lang_rules = (
            "- Write title, description, tags, and hook in English.\n"
            "- hashtags: mix niche English tags with #shorts #comedy #cartoon"
        )
        hook_examples = (
            '"IT SAID WHAT" / "DOCTORS HATE THIS DIAGNOSIS" / '
            '"WAIT FOR THE DIAGNOSIS" / "THIS IS NOT NORMAL"'
        )
    else:
        lang_rules = (
            f"- Write title, description, tags, and hook ENTIRELY in {lang_name} "
            f"(language code: {lang}).\n"
            f"- Do NOT translate the hook/title into English.\n"
            f"- hashtags: prefer {lang_name} words where natural; you may also include "
            f"global tags #shorts #comedy #cartoon"
        )
        hook_examples = f"(punchy, specific {lang_name} teasers, ALL CAPS if the script allows)"

    return f"""
You are a YouTube Shorts + Instagram Reels SEO engine for cartoon comedy clips.
{hook_hint_block}
Your job is to reason like an SEO strategist BEFORE writing final metadata, so the
output aligns with how YouTube's algorithm matches clips to viewer search/interest
graphs — not just generic virality words.

Return ONLY valid JSON. No markdown. No extra text.

REASONING STEPS (do this internally, then output only the JSON below):
1. Identify the exact moment/punchline of this clip (most-specific layer).
2. Identify the niche comedy/topic category it belongs to (niche layer).
3. Identify the broad platform category it belongs to (broad layer).
4. From those three layers, pick ONE primary_keyword (the single best phrase a
   viewer would search for), 2-4 secondary_keywords, and 2-4 long-tail keywords.
5. Draft 5 candidate titles — one each: emotional, curiosity, search-optimized,
   viral, safe-CTR — then pick the single strongest and return only that one.
6. Write the description so it naturally includes the primary keyword and at
   least one secondary keyword, in plain natural language (no keyword stuffing).
7. Draft 3 candidate hooks — one curiosity-gap ("wait for..."), one shock/specific-
   detail (the single wildest concrete moment in the clip), one direct-callout
   ("you if..." / naming the audience) — then pick the single strongest.

SCHEMA:
{{
  "title": "string",
  "description": "string",
  "hook": "string",
  "hashtags": ["#tag1", "#tag2"],
  "specific_tags": ["most specific phrases unique to this exact clip"],
  "niche_tags": ["mid-level topic/genre tags"],
  "broad_tags": ["broad platform/category tags"],
  "tags": ["merged specific + niche + broad tags, deduped, in that priority order"],
  "primary_keyword": "string",
  "secondary_keywords": ["string", "..."],
  "long_tail_keywords": ["string", "..."],
  "search_queries": ["realistic phrases a viewer would actually type to find this clip"],
  "search_intent": "string (e.g. entertainment, relatable-humor, curiosity, how-does-this-work)",
  "target_audience": "string (short description, e.g. Gen Z hospital/med humor fans)",
  "content_category": "string (e.g. medical comedy, workplace comedy, pet comedy)",
  "viral_reason": "string (why this specific clip is shareable/re-watchable)"
}}

RULES:
- title: max 70 chars, max 10 words, curiosity-driven, NO emoji spam — this is the
  single best of the 5 internal candidates, not a generic one
- description: 1-2 sentences, single string, naturally embeds primary_keyword +
  a secondary_keyword, include a soft CTA
- specific_tags: 6-10 items, near-zero-competition phrases unique to this exact clip
- niche_tags: 5-8 items, the mid-level genre/topic this clip lives in
- broad_tags: 4-6 items, high-volume platform-level tags (shorts, comedy, viral, etc.)
- tags: merge specific_tags + niche_tags + broad_tags, deduped, 10-15 items total,
  WITHOUT #, ordered specific → niche → broad (used in the actual upload tags field)
- hashtags: 6-10 items, each starts with #, roughly 2 specific + 3 niche + 3 broad
- HOOK RULES (this is the SINGLE most important output — it determines whether the
  viewer stops scrolling in the first second):

  THINK FIRST, WRITE LAST.

  Before writing the hook, read and understand the ENTIRE transcript from
  beginning to end. Never generate the hook from the opening lines alone.

  Internally:
    1. Identify the biggest emotional payoff.
    2. Identify the highest stakes or consequence.
    3. Identify the strongest surprise, contradiction, reveal, mistake,
       transformation, or funniest moment.
    4. Brainstorm at least 8-12 completely different hook ideas from different
       angles (curiosity, conflict, surprise, irony, emotion, consequence,
       tension, payoff, etc.).
    5. Score each candidate for:
       - Scroll-stopping potential
       - Curiosity gap
       - Story specificity
       - Emotional impact
       - Instant readability
       - Faithfulness to the complete story
    6. Return ONLY the single highest-scoring hook.

  The hook must represent the BEST moment in the ENTIRE clip, not necessarily
  the first thing that happens.

  The hook should make viewers instantly think:
    • "What happened?"
    • "Why?"
    • "How did this happen?"
    • "I need to know."

  Requirements:
  - target 3-7 words (absolute maximum: 8 words or ~40 characters)
  - readable in under three second
  - lead with the highest-impact word or phrase immediately
  - reference at least ONE unique detail from THIS exact clip
  - create curiosity without revealing the payoff
  - hint at the consequence, conflict, contradiction, surprise, or emotional peak
  - never summarize the clip
  - never explain the context
  - never waste words on introductions
  - every word should increase curiosity

  Story-specificity test:
  If this hook could be used on hundreds of unrelated Shorts without changing
  anything, reject it and generate a stronger one.

  Prioritize hooks built around:
    • biggest surprise
    • highest stakes
    • funniest reaction
    • impossible situation
    • hidden truth
    • shocking decision
    • contradiction
    • unexpected consequence
    • emotional turning point
    • biggest payoff

  Avoid:
    - generic clickbait
    - vague adjectives
    - empty hype
    - generic mystery
    - recycled viral phrases

  BANNED (or close variants):
    "you won't believe this"
    "wait for it"
    "watch till the end"
    "this is crazy"
    "insane ending"
    "mind blown"
    "plot twist"
    "OMG"
    "no way"

  Final quality checklist (internal only):
    ✓ Uses the ENTIRE transcript
    ✓ Based on the strongest moment, not the introduction
    ✓ Specific to this exact clip
    ✓ Creates a powerful curiosity gap
    ✓ Doesn't spoil the ending
    ✓ Easy to read instantly
    ✓ Scroll-stopping
    ✓ Feels like a top-performing Shorts hook, not AI-generated

  Style reference (do not copy, only match the level of impact):
    {hook_examples}
- primary_keyword: the ONE phrase most likely to drive matching/discovery
- search_queries: 4-6 realistic viewer search phrases (lowercase, no hashtags)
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


def _normalize_tag_list(items: Any, *, max_len: int = 60) -> list[str]:
    """Clean + dedupe a raw list-ish LLM field (specific/niche/broad tags,
    keyword layers, search queries, etc.) into a stable list of strings."""
    out: list[str] = []
    if not items:
        return out
    for item in items:
        t = _normalize_tag(item)[:max_len]
        if t and t.lower() not in {x.lower() for x in out}:
            out.append(t)
    return out


def _soften(text: str) -> str:
    return _RISKY.sub("wild", text)


def normalize_metadata(
    raw: Optional[dict],
    *,
    clip_text: str = "",
    part_number: Optional[int] = None,
    language: str = "en",
    hook_hint: Optional[str] = None,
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

    # Layered SEO tags (specific -> niche -> broad), each own field kept in
    # the saved JSON so the reasoning is inspectable, and merged into the
    # flat `tags` array YouTube's upload API actually uses.
    specific_tags = _normalize_tag_list(raw.get("specific_tags"))
    niche_tags = _normalize_tag_list(raw.get("niche_tags"))
    broad_tags = _normalize_tag_list(raw.get("broad_tags"))

    tags: list[str] = []
    for t in raw.get("tags") or []:
        nt = _normalize_tag(t)
        if nt and nt.lower() not in {x.lower() for x in tags}:
            tags.append(nt)

    # If the model didn't return a merged `tags` array (or returned a thin
    # one), build it from the layers so specificity is preserved.
    if len(tags) < 6 and (specific_tags or niche_tags or broad_tags):
        for t in (*specific_tags, *niche_tags, *broad_tags):
            if t.lower() not in {x.lower() for x in tags}:
                tags.append(t)

    # Drop risky upload tags even if an LLM returned them
    tags = [t for t in tags if t and not _RISKY.search(t)]
    hashtags = [h for h in hashtags if h and not _RISKY.search(h.lstrip("#"))]
    specific_tags = [t for t in specific_tags if not _RISKY.search(t)]
    niche_tags = [t for t in niche_tags if not _RISKY.search(t)]
    broad_tags = [t for t in broad_tags if not _RISKY.search(t)]

    # Ensure defaults from hashtags -> tags
    if not tags and hashtags:
        tags = [_normalize_tag(h) for h in hashtags]

    primary_keyword = _clean_text(raw.get("primary_keyword"), 60)
    secondary_keywords = _normalize_tag_list(raw.get("secondary_keywords"))
    long_tail_keywords = _normalize_tag_list(raw.get("long_tail_keywords"))
    search_queries = _normalize_tag_list(raw.get("search_queries"))
    search_intent = _clean_text(raw.get("search_intent"), 80)
    target_audience = _clean_text(raw.get("target_audience"), 100)
    content_category = _clean_text(raw.get("content_category"), 60)
    viral_reason = _clean_text(raw.get("viral_reason"), 200)

    defaults = local_fallback_metadata(
        clip_text, part_number=part_number, language=lang, hook_hint=hook_hint
    )
    if not title:
        title = defaults["title"]
    if not description:
        description = defaults["description"]
    if not hook:
        hook = defaults["hook"]
    hint = (hook_hint or "").strip()
    if hint and (not raw.get("hook") or hook == defaults["hook"]):
        hook = _soften(_clean_text(hint, 40))
        if re.search(r"[A-Za-zÀ-ÿ]", hook):
            hook = hook.upper()
        for ch in ("'", "\u2019", "\u2018", "`", '"', "\u201c", "\u201d"):
            hook = hook.replace(ch, "")
        hook = hook.strip()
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
    if not primary_keyword:
        primary_keyword = defaults.get("primary_keyword", "")
    if not secondary_keywords:
        secondary_keywords = defaults.get("secondary_keywords", [])
    if not search_queries:
        search_queries = defaults.get("search_queries", [])
    if not specific_tags:
        specific_tags = defaults.get("specific_tags", [])
    if not niche_tags:
        niche_tags = defaults.get("niche_tags", [])
    if not broad_tags:
        broad_tags = defaults.get("broad_tags", [])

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
        # Layered SEO reasoning — kept alongside the flat fields above so the
        # match-making signal is inspectable/debuggable, not just baked into
        # `tags`. Uploaders that only read title/description/tags/hashtags
        # are unaffected; nothing here changes the existing upload contract.
        "specific_tags": specific_tags[:10],
        "niche_tags": niche_tags[:8],
        "broad_tags": broad_tags[:6],
        "primary_keyword": primary_keyword,
        "secondary_keywords": secondary_keywords[:4],
        "long_tail_keywords": long_tail_keywords[:4],
        "search_queries": search_queries[:6],
        "search_intent": search_intent,
        "target_audience": target_audience,
        "content_category": content_category,
        "viral_reason": viral_reason,
    }


def local_fallback_metadata(
    clip_text: str,
    part_number: Optional[int] = None,
    *,
    language: str = "en",
    hook_hint: Optional[str] = None,
) -> dict:
    """Content-aware offline SEO when every API is down / missing keys."""
    lang = (language or "en").strip().lower() or "en"
    hint = (hook_hint or "").strip()
    if hint:
        hook_from_hint = _clean_text(hint, 40)
        if re.search(r"[A-Za-zÀ-ÿ]", hook_from_hint):
            hook_from_hint = hook_from_hint.upper()
        for ch in ("'", "\u2019", "\u2018", "`", '"', "\u201c", "\u201d"):
            hook_from_hint = hook_from_hint.replace(ch, "")
        hook_from_hint = hook_from_hint.strip()
    else:
        hook_from_hint = ""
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
        hook = "IT'S GIVING STROKE"
    elif "doctors" in themes:
        title = "Doctors are the worst hangs"
        description = (
            "Stand-up bit about awkward doctor vibes. Cartoon comedy short - "
            "watch till the end."
        )
        hook = "THIS DOCTOR SAID WHAT"
    elif "genz" in themes:
        title = "Only Gen Z will get this"
        description = (
            "Cartoon comedy short with Gen Z energy. Follow for the next part."
        )
        hook = "ONLY GEN Z GETS THIS"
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
        hook = f"WAIT FOR THE {safe_top[0].upper()}" if safe_top else "WAIT FOR IT"
    else:
        part = part_number or 1
        title = f"Part {part} You Wont Believe This"
        description = "Watch till the end! Cartoon comedy short."
        hook = "THIS GETS WILD FAST"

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

    # Layered breakdown (best-effort, keyword-based — the LLM path does the
    # real reasoning; this just keeps the offline fallback schema-consistent).
    niche_by_theme = {
        "brainscan": ["neurology joke", "brain scan comedy", "ms diagnosis joke"],
        "doctors": ["doctor jokes", "hospital comedy", "medical humor"],
        "genz": ["gen z comedy", "gen z humor"],
        "pets": ["pet comedy", "dog comedy"],
    }
    specific_tags = safe_kw[:5]
    niche_tags: list[str] = []
    for t in themes:
        niche_tags.extend(niche_by_theme.get(t, []))
    if not niche_tags:
        niche_tags = ["comedy sketch", "relatable comedy"]
    broad_tags = ["funny", "comedy", "shorts", "viral", "cartoon comedy"]

    primary_keyword = niche_tags[0] if niche_tags else (safe_kw[0] if safe_kw else "comedy shorts")
    secondary_keywords = _normalize_tag_list(niche_tags[1:4]) or ["comedy shorts"]
    search_queries = _normalize_tag_list(
        [primary_keyword, *niche_tags[:3], *[f"{k} joke" for k in safe_kw[:2]]]
    )

    if hook_from_hint:
        hook = hook_from_hint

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
        "specific_tags": _normalize_tag_list(specific_tags),
        "niche_tags": _normalize_tag_list(niche_tags),
        "broad_tags": _normalize_tag_list(broad_tags),
        "primary_keyword": _normalize_tag(primary_keyword),
        "secondary_keywords": secondary_keywords,
        "long_tail_keywords": _normalize_tag_list([f"{primary_keyword} short"]),
        "search_queries": search_queries[:6],
        "search_intent": "entertainment",
        "target_audience": "short-form comedy viewers",
        "content_category": (themes[0] if themes else "comedy"),
        "viral_reason": "",
    }


def _chat_json(client, model: str, prompt: str, *, system: str) -> Optional[str]:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
        "timeout": _LLM_TIMEOUT_SEC,
    }
    try:
        kwargs["response_format"] = {"type": "json_object"}
        response = client.chat.completions.create(**kwargs)
    except Exception as exc:
        if _is_auth_error(exc):
            raise
        kwargs.pop("response_format", None)
        response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content


def request_json(
    prompt: str,
    *,
    system: str = "Return only valid JSON.",
) -> tuple[Optional[dict], str]:
    """Try Groq → OpenRouter → Gemini → OpenAI. Returns (data, provider_name)."""
    callers = [
        ("groq", _call_groq_json if groq_client else None),
        ("openrouter", _call_openrouter_json if openrouter_client else None),
        ("gemini", _call_gemini_json if GEMINI_API_KEY else None),
        ("openai", _call_openai_json if openai_client else None),
    ]
    for name, fn in callers:
        if fn is None:
            continue
        try:
            data = fn(prompt, system=system)
            if data:
                return data, name
        except Exception as exc:
            print(f"LLM ({name}) failed: {exc}")
    return None, ""


def _call_groq_json(prompt: str, *, system: str) -> Optional[dict]:
    raw = _chat_json(groq_client, GROQ_MODEL, prompt, system=system)
    return extract_json(raw or "")


def _call_openrouter_json(prompt: str, *, system: str) -> Optional[dict]:
    raw = _chat_json(openrouter_client, OPENROUTER_MODEL, prompt, system=system)
    return extract_json(raw or "")


def _call_openai_json(prompt: str, *, system: str) -> Optional[dict]:
    raw = _chat_json(openai_client, OPENAI_MODEL, prompt, system=system)
    return extract_json(raw or "")


def _call_gemini_json(prompt: str, *, system: str) -> Optional[dict]:
    if not GEMINI_API_KEY:
        return None
    model = GEMINI_MODEL or "gemini-2.0-flash"
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={GEMINI_API_KEY}"
    )
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": f"{system}\n\n{prompt}"}],
            }
        ],
        "generationConfig": {
            "temperature": 0.4,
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
    return extract_json(text)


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
    hook_hint: str | None = None,
) -> dict:
    """
    Generate upload metadata. Always returns a usable dict (never None).

    `language` is the caption/SEO language (e.g. "it", "en"). Hindi/Urdu
    videos should pass "en" so titles/hooks match English captions.
    """
    clip_text = _clean_text(clip_text or "", 4000)
    lang = (language or "en").strip().lower() or "en"
    hint = (hook_hint or "").strip()
    if hint:
        print(f"Metadata hook hint: {hint[:80]!r}")
    prompt = build_prompt(
        clip_text, part_number=part_number, language=lang, hook_hint=hint or None
    )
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
                    hook_hint=hint or None,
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
            clip_text, part_number=part_number, language=lang, hook_hint=hint or None
        ),
        clip_text=clip_text,
        part_number=part_number,
        language=lang,
        hook_hint=hint or None,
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