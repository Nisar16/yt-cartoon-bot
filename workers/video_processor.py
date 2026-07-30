import os
import subprocess
import random

from config.settings import (
    FINAL_CRF,
    FFMPEG_PRESET,
    SHORT_LAYOUT,
    SHORT_PAD_COLOR,
    SHORTS_OUTPUT_DIR,
    SHORT_RESOLUTION,
    SHORT_FG_HEIGHT,
    VOICE_MODE,
    VOICE_TRANSFORM_ENABLED,
)
from workers.metadata_generator import generate_metadata, save_metadata
from workers.temp_clip_generator import generate_temp_clip
from workers.cartoonify import cartoonify_video
from workers.transcriber import output_language_for


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

def escape_text(text: str) -> str:
    """Make a string safe for FFmpeg drawtext=text='...'.

    Apostrophes cannot be reliably escaped inside single-quoted drawtext
    values on Windows filtergraphs - they terminate the quote early and
    cascade into Invalid argument / broken subtitles= paths. Strip them.
    """
    if text is None:
        return ""
    s = str(text)
    for ch in ("'", '’', '‘', '`', '´', '"', '“', '”'):
        s = s.replace(ch, "")
    s = s.replace('\n', " ").replace('\r', " ")
    s = (
        s.replace('\\', '\\\\')
        .replace(':', '\\:')
        .replace(',', '\\,')
        .replace('[', '\\[')
        .replace(']', '\\]')
        .replace('%', '%%')
    )
    return s.strip()

def escape_subtitle_path(path: str) -> str:
    """
    Escape a file path for use inside FFmpeg's subtitles= filter.
    On Windows the drive letter colon must be doubled (C: → C\\:).
    Forward slashes are safe; backslashes must be doubled.
    """
    p = os.path.abspath(path).replace("\\", "/")
    # Escape the drive-letter colon only (first colon in the string)
    if len(p) >= 2 and p[1] == ":":
        p = p[0] + "\\:" + p[2:]
    return p


def generate_hook(text: str) -> str:
    hooks = [
        "WAIT FOR IT...",
        "THIS GETS CRAZY",
        "DONT BLINK",        # removed apostrophe — avoids shell-escape issues
        "WATCH THIS",
        "YOU WONT EXPECT THIS",
    ]
    return random.choice(hooks)


# ─────────────────────────────────────────────
#  SRT GENERATOR
# ─────────────────────────────────────────────

def generate_srt(segments, clip_start, clip_end, output_path):

    def format_time(seconds):
        hrs  = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        ms   = int((seconds - int(seconds)) * 1000)
        return f"{hrs:02}:{mins:02}:{secs:02},{ms:03}"

    def split_text(text):
        words = text.split()
        chunks, i = [], 0
        while i < len(words):
            step = random.choice([3, 4, 5])
            chunks.append(" ".join(words[i : i + step]))
            i += step
        return chunks

    index = 1
    lines = []

    for seg in segments:
        start, end = seg["start"], seg["end"]
        if end < clip_start or start > clip_end:
            continue

        rel_start = max(0, start - clip_start)
        rel_end   = max(0, min(end, clip_end) - clip_start)
        text      = seg["text"].strip().replace("\n", " ")
        if not text:
            continue

        chunks        = split_text(text)
        duration      = rel_end - rel_start
        chunk_dur     = max(0.5, duration / max(len(chunks), 1))
        current_time  = rel_start + 0.15

        for chunk in chunks:
            chunk_end = current_time + chunk_dur
            lines += [
                str(index),
                f"{format_time(current_time)} --> {format_time(chunk_end)}",
                chunk,
                "",
            ]
            index += 1
            current_time = chunk_end

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ─────────────────────────────────────────────
#  SUBTITLE FILTER BUILDER
# ─────────────────────────────────────────────

def _build_subtitle_filter(subtitle_file: str, in_stream: str, out_stream: str) -> str:
    """
    Build an ASS-override subtitle filter that is safe from FFmpeg
    filter-graph parser errors caused by commas inside force_style.

    FIX: The old code put all style key=value pairs as a single
    comma-separated string inside force_style='...'.  FFmpeg's filter
    parser splits on commas BEFORE it splits on quotes, so every comma
    inside force_style was treated as a new filter option → "Invalid
    argument" crash.

    Solution: write the style options to a temporary ASS style block via
    a .ass subtitle file instead of inline force_style, OR pass each
    style property individually using the styles= dict approach.

    Simplest robust fix: use the `subtitles` filter with an explicit
    .ass override file that has no commas in the filter string itself.
    We achieve this by putting ALL style options into a separate
    `ass_styles` string and passing it via the `si=0` stream index,
    keeping the filter argument comma-free except for the stream selector.

    Actually the cleanest cross-platform approach: replace `subtitles`
    with `ass` filter via a dynamically written .ass script.  But to
    keep changes minimal we instead use `subtitles` with force_style
    where EVERY value is written without commas — achieved by splitting
    the force_style into multiple chained `subtitles` calls isn't
    possible either.  The real fix is to pass force_style as a single
    key=value where the value is wrapped in a second layer of escaping.

    The correct escaping for FFmpeg filter options:
      - The entire filter option value must have its commas escaped as \\,
      - Colons inside the value must be escaped as \\:
    """
    srt_path = escape_subtitle_path(subtitle_file)

    # Each style property — NO commas in individual values here
    style_props = [
        "Fontname=Arial Bold",
        "Fontsize=14",
        "PrimaryColour=&H00FFFFFF&",
        "OutlineColour=&H00000000&",
        "BackColour=&H44000000&",
        "BorderStyle=3",
        "Outline=2",
        "Shadow=1",
        "MarginV=40",
        "Alignment=2",
    ]

    # Join with \, so FFmpeg sees commas as literal characters, not
    # option separators
    force_style_value = "\\,".join(style_props)

    return (
        f"[{in_stream}]subtitles='{srt_path}'"
        f":force_style='{force_style_value}'"
        f"[{out_stream}];"
    )


def _build_layout_filter(width: int, height: int) -> str:
    """
    Scale video into 9:16 canvas without cutting edges.
    'fit'     → letterbox/pillarbox — entire frame visible (default).
    'overlay' → blurred background + tall foreground crop (legacy).
    """
    layout = (SHORT_LAYOUT or "fit").strip().lower()
    pad = SHORT_PAD_COLOR or "black"

    if layout == "overlay":
        fg_h = min(SHORT_FG_HEIGHT, height)
        return (
            f"[0:v]split=2[cart_src][bg_src];"
            f"[bg_src]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},"
            f"gblur=sigma=22,"
            f"eq=brightness=-0.04:saturation=0.85:contrast=1.04[bg];"
            f"[cart_src]scale={width}:{fg_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{fg_h},"
            f"unsharp=lx=3:ly=3:la=0.45[cart_fg];"
            f"[bg][cart_fg]overlay=(W-w)/2:(H-h)/2:format=auto[scaled];"
        )

    return (
        f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={pad},"
        f"setsar=1,"
        f"unsharp=lx=5:ly=5:la=0.58[scaled];"
    )


# ─────────────────────────────────────────────
#  MAIN SHORT CREATOR
# ─────────────────────────────────────────────

def create_shorts(
    video_path,
    highlights,
    video_id,
    transcript,
    channel_name="YourChannel",
    add_subtitles=True,
    start_index: int = 0,
):
    shorts_paths = []
    width, height = SHORT_RESOLUTION

    for index, clip in enumerate(highlights):
        short_num = start_index + index + 1

        part_text = f"PART {short_num}"
        start, end = clip["start"], clip["end"]

        output_file   = os.path.join(SHORTS_OUTPUT_DIR, f"{video_id}_short_{short_num}.mp4")
        subtitle_file = os.path.join(SHORTS_OUTPUT_DIR, f"{video_id}_short_{short_num}.srt")
        cartoon_file  = os.path.join(SHORTS_OUTPUT_DIR, f"{video_id}_cartoon_{short_num}.mp4")

        print(f"\n── Creating short {short_num} ──────────────────────")

        # ── Temp clip ─────────────────────────────────────────────────────
        print("  Generating temp clip…")
        temp_clip = generate_temp_clip(video_path, start, end, video_id, start_index + index)
        if temp_clip is None:
            print("  ❌ Temp clip failed, skipping.")
            continue

        # ── Cartoonify ───────────────────────────────────────────────────
        print("  Applying cartoon effect…")
        result = cartoonify_video(temp_clip, cartoon_file)
        if result is None:
            print("  ❌ Cartoonify failed, skipping.")
            if os.path.exists(temp_clip):
                os.remove(temp_clip)
            continue

        # ── SRT ───────────────────────────────────────────────────────────
        if add_subtitles:
            generate_srt(transcript["segments"], start, end, subtitle_file)

        # ── Metadata ──────────────────────────────────────────────────────
        clip_text = " ".join(
            s["text"]
            for s in transcript["segments"]
            if not (s["end"] < start or s["start"] > end)
        )
        source_lang = (transcript.get("language") or "en").strip().lower() or "en"
        meta_lang = (
            transcript.get("output_language")
            or output_language_for(source_lang)
        )
        print(
            f"  Language: spoken={source_lang} captions/meta={meta_lang}"
        )
        print("  Generating metadata (SEO title/tags)...")
        metadata = generate_metadata(
            clip_text, part_number=short_num, language=meta_lang
        )
        if isinstance(metadata, dict):
            metadata["source_language"] = source_lang
            metadata["language"] = meta_lang
        save_metadata(video_id, short_num - 1, metadata, SHORTS_OUTPUT_DIR)

        print("  Muxing final short (FFmpeg overlays)...")
        # ── Hook text ─────────────────────────────────────────────────────
        # Prefer LLM/local SEO hook from metadata; fall back to random bank.
        # escape_text strips apostrophes (e.g. WON'T) that break FFmpeg drawtext.
        hook_raw = (metadata or {}).get("hook") or generate_hook(clip_text)
        hook = escape_text(hook_raw)
        if not hook:
            hook = escape_text(generate_hook(clip_text))
        part_escaped = escape_text(part_text)
        channel_escaped = escape_text(f"@{channel_name}")

        if add_subtitles:
            sub_filter  = _build_subtitle_filter(subtitle_file, "v0", "v1")
            last_stream = "v1"
        else:
            sub_filter  = ""
            last_stream = "v0"

        filter_complex = (
            _build_layout_filter(width, height)
            + f"[scaled]eq=contrast=1.10:saturation=1.14:brightness=0.01[enhanced];"
            + f"[enhanced]drawtext="
            f"fontfile='C\\:/Windows/Fonts/arialbd.ttf':"
            f"text='{part_escaped}':"
            f"fontsize=52:fontcolor=white:borderw=3:"
            f"x=(w-text_w)/2:y=80[p0];"
            + f"[p0]drawtext="
            f"fontfile='C\\:/Windows/Fonts/arialbd.ttf':"
            f"text='{hook}':"
            f"fontsize=70:fontcolor=yellow:borderw=4:"
            f"x=(w-text_w)/2:y=150:"
            f"enable='lt(t\\,2.5)'[v0];"
            + sub_filter
            + f"[{last_stream}]drawtext="
            f"fontfile='C\\:/Windows/Fonts/arial.ttf':"
            f"text='{channel_escaped}':"
            f"fontsize=24:fontcolor=white@0.6:"
            f"x=w-tw-25:y=h-th-30[final]"
        )

        # Optional redub: replace cartoon audio with Edge-TTS (new voice).
        # Transform mode already ran inside cartoonify → finalize_video.
        redub_audio = None
        if VOICE_TRANSFORM_ENABLED and VOICE_MODE == "redub" and clip_text.strip():
            redub_audio = os.path.join(
                SHORTS_OUTPUT_DIR, f"{video_id}_redub_{short_num}.aac"
            )
            try:
                from workers.voice_transform import redub_audio_from_text

                if not redub_audio_from_text(clip_text, end - start, redub_audio):
                    redub_audio = None
            except Exception as exc:
                print(f"  [WARN] voice redub skipped: {exc}")
                redub_audio = None

        command = [
            "ffmpeg", "-y",
            "-i", cartoon_file,
        ]
        if redub_audio and os.path.isfile(redub_audio):
            command += ["-i", redub_audio]
            audio_map = ["-map", "1:a:0", "-shortest"]
        else:
            audio_map = ["-map", "0:a?"]

        command += [
            "-filter_complex", filter_complex,
            "-map", "[final]",
            *audio_map,
            "-c:v", "libx264",
            "-preset", FFMPEG_PRESET,
            "-crf", str(FINAL_CRF),
            "-c:a", "aac",
            "-b:a", "192k",
            "-vsync", "cfr",
            "-movflags", "+faststart",
            "-pix_fmt", "yuv420p",
            output_file,
        ]

        ffmpeg_ok = False
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            print(f"  ✅ Short saved: {output_file}")
            shorts_paths.append(output_file)
            ffmpeg_ok = True

        except subprocess.CalledProcessError as e:
            print("  ❌ FFmpeg error:")
            print(e.stderr[-1500:] if e.stderr else str(e))

        finally:
            # Always drop temp/redub; keep cartoon on FFmpeg failure for faster retry
            for path in (temp_clip, redub_audio):
                if path and os.path.exists(path):
                    os.remove(path)
            if ffmpeg_ok and cartoon_file and os.path.exists(cartoon_file):
                os.remove(cartoon_file)
            if add_subtitles and os.path.exists(subtitle_file):
                os.remove(subtitle_file)

    return shorts_paths