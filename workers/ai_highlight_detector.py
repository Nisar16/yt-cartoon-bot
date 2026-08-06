from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from workers.highlight_detector import Highlight, Segment, _ends_sentence, _score_text
from workers.metadata_generator import request_json

# Gaps longer than this start a new speech block (natural pause / beat change).
_BLOCK_GAP_SEC = 2.5
# When expanding, merge across slightly larger gaps so setup + punchline stay together.
_EXPAND_GAP_SEC = 5.0

# Long videos (podcasts, interviews) can produce transcripts far bigger than any
# single LLM call can safely reason over. Instead of truncating the transcript
# (which silently drops the back half of the video and any shorts in it), we
# split it into overlapping chunks and run one LLM pass per chunk, then merge
# results. This guarantees the ENTIRE video is considered, not just the start.
_CHUNK_CHAR_LIMIT = 90_000
# Blocks carried over from the end of one chunk into the start of the next, so
# a story/joke/Q&A that straddles a chunk boundary is still visible whole to
# at least one of the two LLM calls.
_CHUNK_OVERLAP_BLOCKS = 6

# Lowercase leading words that signal a clip starts mid-thought (continuing a
# sentence from an earlier, unseen block) rather than at a clean beginning.
_CONTINUATION_STARTERS = {
    "and", "but", "so", "because", "which", "that", "then",
    "also", "or", "yet", "plus", "however", "though",
}


@dataclass
class SpeechBlock:
    index: int
    start: float
    end: float
    text: str
    segment_start: int
    segment_end: int


def _merge_into_blocks(
    segments: list[Segment],
    *,
    gap_threshold: float = _BLOCK_GAP_SEC,
) -> list[SpeechBlock]:
    if not segments:
        return []

    blocks: list[SpeechBlock] = []
    seg_start_idx = 0
    cur_start = segments[0]["start"]
    cur_end = segments[0]["end"]
    cur_text = [segments[0]["text"].strip()]

    for i in range(1, len(segments)):
        seg = segments[i]
        text = seg["text"].strip()
        if not text:
            continue
        gap = seg["start"] - cur_end
        if gap > gap_threshold:
            blocks.append(
                SpeechBlock(
                    index=len(blocks),
                    start=cur_start,
                    end=cur_end,
                    text=" ".join(t for t in cur_text if t),
                    segment_start=seg_start_idx,
                    segment_end=i - 1,
                )
            )
            seg_start_idx = i
            cur_start = seg["start"]
            cur_end = seg["end"]
            cur_text = [text]
        else:
            cur_end = seg["end"]
            cur_text.append(text)

    blocks.append(
        SpeechBlock(
            index=len(blocks),
            start=cur_start,
            end=cur_end,
            text=" ".join(t for t in cur_text if t),
            segment_start=seg_start_idx,
            segment_end=len(segments) - 1,
        )
    )
    return blocks


def _format_blocks_for_prompt(blocks: list[SpeechBlock]) -> str:
    lines: list[str] = []
    for b in blocks:
        preview = b.text.replace("\n", " ")
        if len(preview) > 320:
            preview = preview[:317] + "…"
        lines.append(
            f"Block {b.index} [{b.start:.1f}s – {b.end:.1f}s] ({b.end - b.start:.0f}s): {preview}"
        )
    return "\n".join(lines)


def _chunk_blocks(
    blocks: list[SpeechBlock],
    *,
    max_chars: int = _CHUNK_CHAR_LIMIT,
    overlap_blocks: int = _CHUNK_OVERLAP_BLOCKS,
) -> list[list[SpeechBlock]]:
    """Split the full block list into LLM-sized windows that together cover the
    entire video, overlapping slightly at the seams so nothing near a chunk
    boundary gets missed or split in half."""
    if not blocks:
        return []

    chunks: list[list[SpeechBlock]] = []
    cur: list[SpeechBlock] = []
    cur_chars = 0

    def block_len(b: SpeechBlock) -> int:
        # Rough char cost of one formatted prompt line for this block.
        return len(b.text) + 40

    for b in blocks:
        blen = block_len(b)
        if cur and cur_chars + blen > max_chars:
            chunks.append(cur)
            overlap_start = max(0, len(cur) - overlap_blocks)
            cur = list(cur[overlap_start:])
            cur_chars = sum(block_len(x) for x in cur)
        cur.append(b)
        cur_chars += blen

    if cur:
        chunks.append(cur)

    return chunks


def _build_prompt(
    block_lines: str,
    *,
    start_limit: float,
    end_limit: float,
    min_len: float,
    max_len: float,
    max_clips: int,
    min_viral_score: float,
    num_blocks: int,
    chunk_note: str = "",
) -> str:
    usable = end_limit - start_limit

    return f"""You are one of the world's best viral short-form content editors.

Your job is NOT simply to find interesting moments.

Your job is to identify COMPLETE YouTube Shorts that people are highly likely to watch until the end, replay, share, comment on and remember.

The input has already been merged into natural speech blocks.
{chunk_note}
USABLE VIDEO:
{start_limit:.0f}s to {end_limit:.0f}s
({usable:.0f}s after intro/outro skip)

There are {num_blocks} numbered speech blocks below (block numbers are the
block's true position in the full video, not renumbered — use them exactly
as shown when you report start_block / end_block).

SPEECH BLOCKS:

{block_lines}


=========================
PRIMARY OBJECTIVE
=========================

Each selected clip must feel like a complete short.

The viewer should never feel that:

• something important happened before it
• something important was cut afterwards
• the joke is incomplete
• the answer is missing
• the story suddenly ends

Every clip must contain:

Hook
↓

Setup

↓

Development

↓

Payoff / Reveal / Punchline

↓

Natural Ending


=========================
WHAT MAKES A CLIP VIRAL
=========================

When selecting clips, mentally score every candidate using ALL of these factors.

1. Hook Strength
Does the first few seconds immediately grab attention?

Strong examples:

"I got arrested..."

"You won't believe..."

"The doctor looked at me and..."

Weak examples:

"So today..."

"As I was saying..."

2. Curiosity Gap

Does the opening make viewers want to keep watching?

3. Story Completeness

Does the clip contain the ENTIRE story?

Never return only the middle.

4. Emotional Build-up

Does tension, curiosity, excitement or emotion increase naturally?

5. Payoff Quality

Does the clip end with:

• a joke
• a reveal
• an answer
• a surprise
• an emotional moment
• a satisfying conclusion

6. Humor / Entertainment

Prioritize clips that are genuinely entertaining.

7. Viewer Retention

Would most viewers continue watching until the end?

Avoid flat conversations.

8. Replay Value

Would people immediately replay it?

Examples:

• clever joke
• unexpected twist
• amazing fact
• emotional reveal

9. Shareability

Would someone send this clip to a friend?

10. Natural Ending

The clip should end naturally.

Never stop during:

• a sentence
• a joke
• an answer
• a reveal
• an emotional moment

=========================
GENRE ADAPTATION
=========================

Adapt automatically.

Comedy
→ prioritize setup + punchline. Include the FULL joke — every clip must start
at the beginning of the bit (the premise/setup line) and end after the
punchline lands, never mid-story and never cut before the laugh.

Podcast
→ prioritize valuable insight + satisfying answer. A clip must contain the
COMPLETE question and the COMPLETE answer — never just the tail of an answer,
never a question with no answer, never an answer cut off before its
conclusion.

Interview
→ prioritize complete question + complete answer, same rule as podcast: both
halves of the exchange must be fully present.

Movie
→ prioritize complete dramatic beat.

Documentary
→ prioritize interesting fact + conclusion.

Sports
→ prioritize build-up + outcome.

Gaming
→ prioritize exciting moment + reaction.

Debate
→ prioritize argument + conclusion.

Anime
→ prioritize emotional payoff or reveal.

Educational
→ prioritize complete explanation.

Do NOT assume only one genre.

=========================
IMPORTANT SELECTION RULES
=========================

1.

Always prefer ONE complete conversation over several incomplete moments.

2.

If a viral moment spans multiple adjacent blocks,
include ALL required blocks.

3.

Never cut before the payoff.

4.

Never cut before the answer.

5.

Never cut before the punchline.

6.

Never sacrifice completeness simply to reach a target duration.

Clip duration is flexible.

Target:

{min_len:.0f}s–{max_len:.0f}s

Completeness is MORE important than exact duration.

7.

If two clips are equally good,

prefer the one with

• stronger hook
• stronger payoff
• better emotional arc
• higher replay value

8.

Skip:

• introductions
• filler
• repeated explanations
• off-topic discussion
• awkward silence
• weak endings

unless required for story completeness.

9.

Clips must NOT overlap.

10.

Sort by start_block.

11.

Only return clips with

viral_score >= {min_viral_score:.2f}

12.

There is NO cap on how many clips you may return. Scan the ENTIRE set of
speech blocks above from first to last and return EVERY complete, qualifying
moment you find — do not stop after the first few good ones, and do not
ignore moments later in the blocks. Missing a valid clip is worse than
returning one extra.

=========================
OUTPUT FORMAT
=========================

Return JSON only.

{{
  "clips": [
    {{
      "start_block": 0,
      "end_block": 4,
      "viral_score": 0.95,
      "reason": "Complete story with a powerful hook, excellent curiosity gap, strong emotional build-up, satisfying payoff and high replay value.",
      "summary": "One-line description of why viewers will watch this short."
    }}
  ]
}}

Return NOTHING except valid JSON.
"""

def _blocks_from_range(
    blocks: list[SpeechBlock],
    start_block: int,
    end_block: int,
) -> list[SpeechBlock]:
    if not blocks:
        return []
    lo = max(0, min(start_block, end_block))
    hi = min(len(blocks) - 1, max(start_block, end_block))
    return blocks[lo : hi + 1]


def _expand_block_range(
    blocks: list[SpeechBlock],
    start_block: int,
    end_block: int,
    *,
    min_len: float,
    max_len: float,
) -> tuple[int, int] | None:
    """Expand block range to include adjacent blocks if same beat / under min length."""
    if not blocks:
        return None

    lo = max(0, min(start_block, end_block))
    hi = min(len(blocks) - 1, max(start_block, end_block))

    def duration(l: int, h: int) -> float:
        return blocks[h].end - blocks[l].start

    # Expand backward across small gaps (setup before punchline)
    while lo > 0 and duration(lo, hi) < min_len:
        gap = blocks[lo].start - blocks[lo - 1].end
        if gap <= _EXPAND_GAP_SEC and duration(lo - 1, hi) <= max_len * 1.05:
            lo -= 1
        else:
            break

    # Expand forward for payoff / tag after main bit
    while hi < len(blocks) - 1 and duration(lo, hi) < min_len:
        gap = blocks[hi + 1].start - blocks[hi].end
        if gap <= _EXPAND_GAP_SEC and duration(lo, hi + 1) <= max_len * 1.05:
            hi += 1
        else:
            break

    # If still short, include next block when gap is small (complete tag line)
    while hi < len(blocks) - 1 and duration(lo, hi) < min_len * 0.9:
        gap = blocks[hi + 1].start - blocks[hi].end
        if gap <= _EXPAND_GAP_SEC and duration(lo, hi + 1) <= max_len * 1.1:
            hi += 1
        else:
            break

    dur = duration(lo, hi)
    if dur < min_len * 0.65:
        return None
    if dur > max_len * 1.15:
        # Trim from end block-by-block until within max (keep start/setup)
        while hi > lo and duration(lo, hi) > max_len * 1.15:
            hi -= 1
        if duration(lo, hi) < min_len * 0.65:
            return None

    return lo, hi


def _starts_cleanly(text: str) -> bool:
    """Heuristic: does this clip open at a natural beginning, or does it read
    like the tail end of a sentence that started in an earlier, unseen block?"""
    if not text:
        return True
    first_word = text.strip().split(None, 1)[0].strip(".,!?;:—-").lower()
    return first_word not in _CONTINUATION_STARTERS


def _parse_ai_clips(raw: dict[str, Any], num_blocks: int) -> list[dict[str, Any]]:
    clips = raw.get("clips") or raw.get("highlights") or raw.get("shorts") or []
    if isinstance(clips, dict):
        clips = list(clips.values())
    if not isinstance(clips, list):
        return []

    out: list[dict[str, Any]] = []
    for item in clips:
        if not isinstance(item, dict):
            continue

        score_raw = item.get("viral_score", item.get("score", 0.5))
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            score = 0.5

        reason = str(item.get("reason") or item.get("summary") or "")

        # Preferred: block indices
        if "start_block" in item or "end_block" in item:
            try:
                sb = int(item.get("start_block", item.get("end_block", 0)))
                eb = int(item.get("end_block", item.get("start_block", sb)))
            except (TypeError, ValueError):
                continue
            if sb < 0 or eb < 0 or sb >= num_blocks:
                continue
            out.append({
                "start_block": sb,
                "end_block": min(eb, num_blocks - 1),
                "score": max(0.0, min(1.0, score)),
                "reason": reason,
            })
            continue

        # Legacy: timestamps → map to blocks later
        try:
            start = float(item.get("start_sec", item.get("start", 0)))
            end = float(item.get("end_sec", item.get("end", 0)))
        except (TypeError, ValueError):
            continue
        if end <= start:
            continue
        out.append({
            "start_sec": start,
            "end_sec": end,
            "score": max(0.0, min(1.0, score)),
            "reason": reason,
        })
    return out


def _blocks_for_timestamp_range(
    blocks: list[SpeechBlock],
    start: float,
    end: float,
) -> tuple[int, int]:
    """Map timestamp range to inclusive block indices."""
    hit = [b.index for b in blocks if b.end > start and b.start < end]
    if not hit:
        nearest = min(blocks, key=lambda b: abs(b.start - start))
        return nearest.index, nearest.index
    return min(hit), max(hit)


def _remove_overlaps(clips: list[Highlight]) -> list[Highlight]:
    if not clips:
        return []
    ordered = sorted(clips, key=lambda c: (-c["score"], c["start"]))
    kept: list[Highlight] = []
    for clip in ordered:
        if any(not (clip["end"] <= k["start"] or clip["start"] >= k["end"]) for k in kept):
            continue
        kept.append(clip)
    kept.sort(key=lambda c: c["start"])
    return kept


def _collect_raw_clips(
    blocks: list[SpeechBlock],
    *,
    start_limit: float,
    end_limit: float,
    min_len: float,
    max_len: float,
    max_clips: int,
    min_viral_score: float,
) -> list[dict[str, Any]]:
    """Run one LLM pass per chunk so the WHOLE video is considered, then merge
    every chunk's clips into a single raw list (still in global block indices)."""
    chunks = _chunk_blocks(blocks)
    total_blocks = len(blocks)
    multi_chunk = len(chunks) > 1

    if multi_chunk:
        print(
            f"[ai_highlight] Transcript is large — split into {len(chunks)} "
            f"overlapping chunk(s) to cover the full video without truncation."
        )

    all_raw: list[dict[str, Any]] = []

    for ci, chunk in enumerate(chunks, 1):
        block_lines = _format_blocks_for_prompt(chunk)

        chunk_note = ""
        if multi_chunk:
            chunk_note = (
                f"\nNOTE: This is excerpt {ci} of {len(chunks)} from a single "
                f"longer video. It covers blocks {chunk[0].index}-{chunk[-1].index} "
                f"out of {total_blocks} total blocks in the full video — earlier "
                f"and/or later blocks exist outside this excerpt. Only select clips "
                f"that are fully contained within the blocks shown below; do not "
                f"reference blocks you cannot see.\n"
            )

        prompt = _build_prompt(
            block_lines,
            start_limit=start_limit,
            end_limit=end_limit,
            min_len=min_len,
            max_len=max_len,
            max_clips=max_clips,
            min_viral_score=min_viral_score,
            num_blocks=total_blocks,
            chunk_note=chunk_note,
        )
        system = (
            "You are a professional short-form comedy editor. "
            "Always include full setup-through-punchline arcs and full "
            "question-through-answer arcs using block ranges. "
            "Return only valid JSON."
        )

        print(
            f"[ai_highlight] chunk {ci}/{len(chunks)}: {len(chunk)} block(s) "
            f"(blocks {chunk[0].index}-{chunk[-1].index}) → asking LLM…"
        )

        try:
            data, provider = request_json(prompt, system=system)
        except Exception as exc:  # noqa: BLE001 — keep scanning remaining chunks
            print(f"[ai_highlight] chunk {ci}/{len(chunks)} failed: {exc!r} — skipping.")
            continue

        if not data:
            print(f"[ai_highlight] chunk {ci}/{len(chunks)} returned nothing — skipping.")
            continue

        print(f"[ai_highlight] chunk {ci}/{len(chunks)} provider: {provider or 'unknown'}")
        chunk_clips = _parse_ai_clips(data, total_blocks)
        print(f"[ai_highlight] chunk {ci}/{len(chunks)} → {len(chunk_clips)} candidate clip(s).")
        all_raw.extend(chunk_clips)

    return all_raw


def detect_ai_highlights(
    segments: list[Segment],
    *,
    start_limit: float,
    end_limit: float,
    min_len: float,
    max_len: float,
    max_clips: int,
    min_viral_score: float = 0.55,
) -> list[Highlight]:
    """Ask an LLM to pick viral complete-conversation clips by block range,
    scanning the ENTIRE usable window (chunked as needed for long videos) so
    every qualifying short across the whole video gets a chance to be found."""
    usable_segs = [
        s for s in segments
        if s["start"] >= start_limit and s["end"] <= end_limit and s["text"].strip()
    ]
    if not usable_segs:
        print("[ai_highlight] No transcript in usable window.")
        return []

    blocks = _merge_into_blocks(usable_segs)
    if not blocks:
        return []

    raw_clips = _collect_raw_clips(
        blocks,
        start_limit=start_limit,
        end_limit=end_limit,
        min_len=min_len,
        max_len=max_len,
        max_clips=max_clips,
        min_viral_score=min_viral_score,
    )
    if not raw_clips:
        print("[ai_highlight] No clips found across any chunk.")
        return []

    highlights: list[Highlight] = []
    for raw in raw_clips:
        if raw["score"] < min_viral_score:
            continue

        if "start_block" in raw:
            lo, hi = raw["start_block"], raw["end_block"]
        else:
            lo, hi = _blocks_for_timestamp_range(
                blocks, raw["start_sec"], raw["end_sec"]
            )

        expanded = _expand_block_range(
            blocks, lo, hi, min_len=min_len, max_len=max_len
        )
        if not expanded:
            print(
                f"[ai_highlight] Skipped clip blocks {lo}-{hi}: "
                f"could not fit {min_len:.0f}–{max_len:.0f}s window"
            )
            continue

        lo, hi = expanded
        chosen = _blocks_from_range(blocks, lo, hi)
        start = chosen[0].start
        end = chosen[-1].end
        text = " ".join(b.text for b in chosen).strip()
        if not text:
            continue

        # Must start at a clean beginning when possible — pull in the previous
        # block if this one reads like a mid-sentence continuation (e.g. the
        # setup/question got left behind on the other side of the cut).
        if not _starts_cleanly(text) and lo > 0:
            prev = blocks[lo - 1]
            if start - prev.end <= _EXPAND_GAP_SEC and (end - prev.start) <= max_len * 1.15:
                start = prev.start
                text = (prev.text + " " + text).strip()
                lo -= 1

        # Must end on a sentence boundary when possible
        if not _ends_sentence(text) and hi < len(blocks) - 1:
            nxt = blocks[hi + 1]
            if nxt.start - end <= _EXPAND_GAP_SEC and (nxt.end - start) <= max_len * 1.1:
                end = nxt.end
                text = (text + " " + nxt.text).strip()
                hi += 1

        dur = end - start
        if dur < min_len * 0.65 or dur > max_len * 1.15:
            continue

        highlights.append({
            "start": start,
            "end": end,
            "text": text,
            "score": raw["score"],
            "reason": raw.get("reason", ""),
            "blocks": f"{lo}-{hi}",
        })

    highlights = _remove_overlaps(highlights)
    highlights.sort(key=lambda h: h["score"], reverse=True)
    highlights = highlights[:max_clips]
    highlights.sort(key=lambda h: h["start"])

    for h in highlights:
        local = _score_text(h["text"])
        h["score"] = round(h["score"] * 0.75 + local * 0.25, 4)

    print(f"[ai_highlight] Accepted {len(highlights)} complete clip(s).")
    for i, h in enumerate(highlights, 1):
        dur = h["end"] - h["start"]
        reason = h.get("reason") or ""
        blk = h.get("blocks", "")
        print(
            f"  clip {i:2d}: {h['start']:7.1f}s – {h['end']:7.1f}s  "
            f"({dur:.0f}s)  blocks={blk}  score={h['score']:.3f}  "
            f"{reason[:48]!r}"
        )

    return highlights