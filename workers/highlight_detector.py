"""
Highlight detector — three modes, one consistent interface.

AI (default)
  Sends the timestamped transcript (after intro/outro skip) to a free LLM
  (Groq → OpenRouter → Gemini → OpenAI). The model picks viral-worthy clips
  where each clip is a complete conversation / story beat — not fixed length.
  Boring filler is skipped. Falls back to smart mode if the LLM fails.

MANUAL
  You define each clip in storage/manual_clips/{video_id}.json with start, end,
  and an optional hook_hint. The AI uses the hint + transcript to write a
  matching on-screen hook and SEO metadata. Intro/outro skip is ignored for
  clip boundaries (times are absolute in the source video).

SEQUENTIAL
  Cuts the video into back-to-back clips of the requested length. Every
  cut is aligned to the nearest sentence boundary in the transcript so
  clips never break mid-sentence. Text content and energy are also used
  to score each window so the most engaging N clips are returned (not just
  the first N). Ideal for long-form videos where you want uniform coverage
  (sports, movies, lectures, vlogs).

SMART
  Groups transcript segments into self-contained "topic blocks" — a full
  question + answer, a complete joke + punchline, a thematic argument —
  regardless of exact duration. Cuts only happen at natural speech
  boundaries (sentence ends, topic transitions, long silences). Each block
  is scored by energy, keyword density, and emotional cues; the top-N
  blocks are returned. Ideal for podcasts, interviews, stand-up, debates.

All modes:
  • Respect intro_skip / outro_skip (set INTRO_SKIP_SECONDS / OUTRO_SKIP_SECONDS in .env).
  • Never exceed max_clips.
  • Return clips sorted by start time so the encoder processes them in order.
  • Fall back gracefully if primary detection returns nothing.
"""

from __future__ import annotations

import re
from typing import TypedDict


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class Segment(TypedDict):
    start: float
    end:   float
    text:  str


class Highlight(TypedDict, total=False):
    start: float
    end:   float
    text:  str
    score: float
    hook_hint: str
    reason: str
    blocks: str


# ---------------------------------------------------------------------------
# Shared scoring helpers
# ---------------------------------------------------------------------------

# Words that strongly correlate with high-engagement moments in podcast/interview content.
_HIGH_ENERGY_WORDS = {
    "actually", "honestly", "literally", "seriously", "incredible", "amazing",
    "never", "always", "everyone", "nobody", "secret", "truth", "fact",
    "mistake", "failed", "success", "shocked", "surprised", "finally",
    "basically", "the thing is", "here's the thing", "what happened",
    "i realized", "i found out", "turns out", "believe it or not",
    "the reason", "the problem", "the solution", "the key",
    "most people", "nobody talks about", "what nobody tells you",
    "the biggest", "the worst", "the best", "most important",
}

# Interrogative openers that reliably signal a question (not mid-answer clauses).
_QUESTION_STARTERS = (
    "why ", "why?", "what ", "how ", "when ", "where ", "who ",
    "do you", "can you", "is it", "are you", "have you",
    "did you", "would you", "could you", "should we", "should you",
    "does it", "isn't it", "aren't you", "don't you",
)

# Phrases that mark a hard topic boundary — always close the current clip.
_TOPIC_BREAK_PHRASES = (
    "moving on", "next topic", "another topic", "let's switch",
    "on a different note", "let's talk about", "next question",
    "alright so", "okay so let's", "changing gears", "shifting to",
    "before we move on", "one more thing", "one last thing",
)

_SENTENCE_ENDS = {".", "!", "?", "…", "..."}


def _score_text(text: str) -> float:
    """
    0.0 – 1.0 energy score for a block of text.

    Components:
      • High-energy keyword density (0 – 0.5)
      • Sentence-final punctuation variety — questions and exclamations
        lift the score more than plain periods (0 – 0.25)
      • Capitalised words mid-sentence (emphasis) (0 – 0.25)
    """
    if not text:
        return 0.0

    t_lower = text.lower()
    words   = t_lower.split()
    if not words:
        return 0.0

    # Keyword density
    keyword_hits = sum(1 for kw in _HIGH_ENERGY_WORDS if kw in t_lower)
    keyword_score = min(0.5, keyword_hits * 0.08)

    # Punctuation character — questions and exclamations are more shareable
    punct_score = 0.0
    if "?" in text:
        punct_score += 0.15
    if "!" in text:
        punct_score += 0.10
    punct_score = min(0.25, punct_score)

    # Mid-sentence capitalised words (speaker emphasis, proper nouns, etc.)
    caps_words = sum(
        1 for w in text.split()
        if len(w) > 1 and w[0].isupper() and not w.isupper()
    )
    emphasis_score = min(0.25, caps_words * 0.03)

    return round(keyword_score + punct_score + emphasis_score, 4)


def _ends_sentence(text: str) -> bool:
    return any(text.rstrip().endswith(p) for p in _SENTENCE_ENDS)


def _is_question(text: str) -> bool:
    """
    True when the segment is a standalone question rather than a
    mid-answer clause. Three conditions must all hold:
      1. Ends with '?' OR starts with a recognised interrogative.
      2. Not excessively long (very long segments are usually answers
         that happen to contain a rhetorical question mid-way).
      3. Does not look like a running sentence from a previous thought
         (starts with a connector like 'and', 'but', 'so', 'because').
    """
    t       = text.strip()
    t_lower = t.lower()

    has_question_mark    = t.endswith("?")
    has_question_starter = any(t_lower.startswith(p) for p in _QUESTION_STARTERS)

    if not (has_question_mark or has_question_starter):
        return False

    # Long text is almost certainly mid-answer rhetorical speech, not a question.
    if len(t) > 200:
        return False

    # Segment starts with a continuation connector → still part of previous answer.
    continuation_starters = ("and ", "but ", "so ", "because ", "since ", "also ", "or ")
    if any(t_lower.startswith(c) for c in continuation_starters):
        return False

    return True


def _is_topic_break(text: str) -> bool:
    t = text.lower()
    return any(phrase in t for phrase in _TOPIC_BREAK_PHRASES)


def _gap_between(seg_a: Segment, seg_b: Segment) -> float:
    """Seconds of silence between two consecutive segments."""
    return max(0.0, seg_b["start"] - seg_a["end"])


# ---------------------------------------------------------------------------
# Sequential mode
# ---------------------------------------------------------------------------

def _sequential(
    segments:    list[Segment],
    start_limit: float,
    end_limit:   float,
    min_len:     float,
    max_len:     float,
    max_clips:   int,
) -> list[Highlight]:
    """
    Divide the usable video into fixed-length clips, but align every cut
    to the nearest sentence boundary so clips never break mid-sentence.
    Scores each window by text energy so the most engaging clips rise to
    the top when we have more windows than max_clips.
    """
    if not segments:
        return []

    # Build candidate windows of approximately max_len seconds, aligned to
    # sentence boundaries in the transcript.
    windows: list[Highlight] = []
    i = 0
    n = len(segments)

    while i < n and len(windows) < max_clips * 3:  # generous candidate pool
        seg = segments[i]
        win_start = seg["start"]
        if win_start < start_limit:
            i += 1
            continue
        if win_start >= end_limit:
            break

        # Accumulate segments until we reach max_len.
        win_text  = ""
        win_end   = win_start
        j         = i
        last_sentence_j = i

        while j < n and (segments[j]["start"] < end_limit):
            s = segments[j]
            win_text += " " + s["text"].strip()
            win_end   = s["end"]

            # Track the last clean sentence boundary.
            if _ends_sentence(s["text"]):
                last_sentence_j = j

            dur = win_end - win_start
            if dur >= max_len:
                break
            j += 1

        # Snap the cut to the nearest sentence end within the window,
        # as long as it still meets min_len.
        cut_j   = last_sentence_j if last_sentence_j > i else j
        cut_seg = segments[cut_j]
        cut_end = cut_seg["end"]

        if cut_end - win_start < min_len:
            # Window too short even at the sentence boundary — extend to j.
            cut_j  = j
            cut_end = win_end

        # Re-collect clean text up to cut_j.
        clean_text = " ".join(segments[k]["text"].strip() for k in range(i, min(cut_j + 1, n)))
        dur        = cut_end - win_start

        if dur >= min_len and cut_end <= end_limit:
            windows.append({
                "start": win_start,
                "end":   cut_end,
                "text":  clean_text.strip(),
                "score": _score_text(clean_text),
            })

        i = cut_j + 1

    # Return the top-N by score, then sort back by start time for the encoder.
    windows.sort(key=lambda w: w["score"], reverse=True)
    chosen = windows[:max_clips]
    chosen.sort(key=lambda w: w["start"])
    return chosen


# ---------------------------------------------------------------------------
# Smart mode
# ---------------------------------------------------------------------------

def _smart(
    segments:    list[Segment],
    start_limit: float,
    end_limit:   float,
    min_len:     float,
    max_len:     float,
    max_clips:   int,
) -> list[Highlight]:
    """
    Group segments into self-contained topic blocks:
      • A QUESTION starts a new block, capturing the full Q+A until the
        answer reaches a natural end.
      • A TOPIC BREAK always closes the current block and starts fresh.
      • A LONG SILENCE (> 2.5 s) acts as a soft topic break.
      • A block that reaches max_len is force-closed at the next sentence end.
      • Blocks with no question are also eligible — they are scored and kept
        if they contain enough high-energy content.

    After collecting all candidate blocks, the top-N by score are returned.
    If that yields fewer than max_clips, a second pass lowers the quality
    bar progressively until the list is full or all candidates are exhausted.
    """
    if not segments:
        return []

    SILENCE_GAP     = 2.5   # seconds — treat as soft paragraph break
    MIN_SCORE       = 0.05  # minimum quality gate (first pass)

    blocks: list[Highlight] = []

    # ── State machine ──────────────────────────────────────────────────────
    clip_start:       float | None = None
    clip_end:         float | None = None
    clip_text:        str          = ""
    in_question_flow: bool         = False
    prev_seg:         Segment | None = None

    def flush(force: bool = False) -> None:
        nonlocal clip_start, clip_end, clip_text, in_question_flow
        if clip_start is None or clip_end is None:
            return
        dur = clip_end - clip_start
        if dur < min_len and not force:
            return
        blocks.append({
            "start": clip_start,
            "end":   clip_end,
            "text":  clip_text.strip(),
            "score": _score_text(clip_text),
        })
        clip_start       = None
        clip_end         = None
        clip_text        = ""
        in_question_flow = False

    for seg in segments:
        start = seg["start"]
        end   = seg["end"]
        text  = seg["text"].strip()

        if not text:
            prev_seg = seg
            continue
        if start >= end_limit:
            break

        dur_now = (clip_end - clip_start) if (clip_start is not None and clip_end is not None) else 0.0

        # ── Silence gap → soft break ───────────────────────────────────────
        if prev_seg is not None and _gap_between(prev_seg, seg) > SILENCE_GAP:
            if clip_start is not None and dur_now >= min_len:
                flush()
            # If the clip is too short, just continue accumulating.

        # ── Hard topic break ───────────────────────────────────────────────
        if _is_topic_break(text):
            flush()
            prev_seg = seg
            continue

        # ── Detected question — start a new Q&A block ──────────────────────
        if _is_question(text) and not in_question_flow:
            flush()  # close whatever was open (may be too short, that's OK)
            clip_start       = start
            clip_end         = end
            clip_text        = text
            in_question_flow = True
            prev_seg         = seg
            continue

        # ── Accumulate into current block ──────────────────────────────────
        if clip_start is None:
            clip_start = start
        clip_end   = end
        clip_text += " " + text
        dur_now    = clip_end - clip_start

        # ── Q&A flow: close when answer reaches a natural end ──────────────
        if in_question_flow:
            answer_complete = _ends_sentence(text) and dur_now >= min_len
            overlong        = dur_now >= max_len
            if answer_complete or overlong:
                flush()
                prev_seg = seg
                continue

        # ── Force-cut at max_len (on a sentence boundary if possible) ──────
        if dur_now >= max_len:
            if _ends_sentence(text):
                flush()
            # else keep going until sentence ends (up to 1.5× max_len safety valve)
            elif dur_now >= max_len * 1.5:
                flush(force=True)
            prev_seg = seg
            continue

        # ── Normal cut: min_len reached and sentence finished ──────────────
        if dur_now >= min_len and _ends_sentence(text):
            flush()

        prev_seg = seg

    # Flush any remaining open clip.
    flush(force=True)

    # ── Quality filtering with automatic fallback ──────────────────────────
    # Pass 1: keep only clips above MIN_SCORE, take top-N.
    # Pass 2: if still short, progressively drop the score threshold.
    threshold = MIN_SCORE
    chosen: list[Highlight] = []

    while threshold >= 0.0:
        candidates = [b for b in blocks if b["score"] >= threshold]
        candidates.sort(key=lambda b: b["score"], reverse=True)
        chosen = candidates[:max_clips]
        if len(chosen) >= min(max_clips, len(blocks)):
            break
        threshold -= 0.02  # widen net gradually

    # Sort back to timeline order for the encoder.
    chosen.sort(key=lambda b: b["start"])
    return chosen


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def detect_highlights(
    transcript: dict,
    settings:   dict,
    video_path: str | None = None,
) -> list[Highlight]:
    """
    Detect highlight clips from a Whisper transcript.

    Returns a list of dicts with keys: start, end, text, score.
    Always sorted by start time. Never longer than max_clips entries.
    """
    segments   = transcript.get("segments", [])
    min_len    = float(settings["min_short_length"])
    max_len    = float(settings["max_short_length"])
    max_clips  = int(settings["max_clips"])
    total_dur  = float(settings["duration"])
    intro_skip = float(settings["intro_skip"])
    outro_skip = float(settings["outro_skip"])
    mode       = settings.get("mode", "smart")

    start_limit = intro_skip
    end_limit   = total_dur - outro_skip

    if end_limit <= start_limit:
        end_limit = total_dur  # safety: if the skips overlap, ignore them

    if mode == "manual":
        from workers.manual_highlight_detector import detect_manual_highlights

        highlights = detect_manual_highlights(
            segments,
            video_path=video_path,
            total_dur=total_dur,
        )
        if not highlights:
            print("[highlight_detector] Manual mode returned nothing.")
        print(
            f"[highlight_detector] mode=manual  found={len(highlights)}  "
            f"(absolute timestamps, intro/outro skip not applied to clips)"
        )
        for i, h in enumerate(highlights, 1):
            dur = h["end"] - h["start"]
            extra = f"  hook_hint={h['hook_hint'][:40]!r}" if h.get("hook_hint") else ""
            print(
                f"  clip {i:2d}: {h['start']:7.1f}s – {h['end']:7.1f}s  "
                f"({dur:.0f}s){extra}  {h['text'][:60].strip()!r}"
            )
        return highlights

    # Normalise and filter segments to the usable window.
    usable: list[Segment] = [
        {"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip()}
        for s in segments
        if s["start"] >= start_limit and s["end"] <= end_limit and s["text"].strip()
    ]

    if not usable:
        print("[highlight_detector] No usable segments in the usable window.")
        return []

    if mode == "ai":
        from workers.ai_highlight_detector import detect_ai_highlights

        min_viral = float(settings.get("ai_min_viral_score", 0.55))
        highlights = detect_ai_highlights(
            usable,
            start_limit=start_limit,
            end_limit=end_limit,
            min_len=min_len,
            max_len=max_len,
            max_clips=max_clips,
            min_viral_score=min_viral,
        )
        if not highlights:
            print("[highlight_detector] AI mode returned nothing; falling back to smart.")
            highlights = _smart(usable, start_limit, end_limit, min_len, max_len, max_clips)
    elif mode == "sequential":
        highlights = _sequential(usable, start_limit, end_limit, min_len, max_len, max_clips)
    else:
        highlights = _smart(usable, start_limit, end_limit, min_len, max_len, max_clips)

    if not highlights and mode != "manual":
        # Last-resort fallback: equal-length windows with no quality gating.
        print("[highlight_detector] Primary detection returned nothing; falling back to sequential.")
        highlights = _sequential(usable, start_limit, end_limit, min_len, max_len, max_clips)

    print(
        f"[highlight_detector] mode={mode}  found={len(highlights)}  "
        f"window={start_limit:.0f}s–{end_limit:.0f}s  "
        + ("" if mode == "manual" else f"clip={min_len:.0f}–{max_len:.0f}s")
    )
    for i, h in enumerate(highlights, 1):
        dur = h["end"] - h["start"]
        extra = ""
        if h.get("hook_hint"):
            extra = f"  hook_hint={h['hook_hint'][:40]!r}"
        print(
            f"  clip {i:2d}: {h['start']:7.1f}s – {h['end']:7.1f}s  "
            f"({dur:.0f}s)  score={h.get('score', 0):.3f}{extra}  "
            f"{h['text'][:60].strip()!r}"
        )

    return highlights
