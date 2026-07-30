import os
import subprocess

from config.settings import (
    CARTOON_PROCESS_MAX_WIDTH,
    CLIP_UPSCALE_WIDTH,
    TEMP_CLIP_CRF,
    TEMP_CLIPS_DIR,
)

os.makedirs(TEMP_CLIPS_DIR, exist_ok=True)


def generate_temp_clip(
    video_path: str,
    start: float,
    end: float,
    video_id: str,
    clip_index: int,
) -> str | None:
    """
    Extract a high-quality clip with stable frame timing.

    Uses -ss before -i (fast seek) + -t duration for exact length.
    CFR output prevents dropped/duplicated frames in later ML passes.
    """
    output_path = os.path.join(
        TEMP_CLIPS_DIR,
        f"{video_id}_clip_{clip_index + 1}.mp4",
    )
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    src = os.path.abspath(video_path)
    if not os.path.isfile(src):
        print(f"Temp clip generation failed: source not found: {src}")
        return None

    duration = max(0.1, end - start)

    if os.path.isfile(output_path):
        try:
            os.remove(output_path)
        except OSError as exc:
            print(f"Temp clip generation failed: cannot overwrite {output_path}: {exc}")
            return None

    # Never encode wider than the ML working size — avoids 1280→720 waste.
    clip_w = CLIP_UPSCALE_WIDTH
    if CARTOON_PROCESS_MAX_WIDTH > 0:
        clip_w = min(clip_w, CARTOON_PROCESS_MAX_WIDTH)

    command = [
        "ffmpeg",
        "-y",
        "-ss",
        str(start),
        "-i",
        src,
        "-t",
        str(duration),
        "-vf",
        f"scale={clip_w}:-2:flags=lanczos",
        "-c:v",
        "libx264",
        "-crf",
        str(TEMP_CLIP_CRF),
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-fps_mode",
        "cfr",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        output_path,
    ]

    try:
        subprocess.run(command, check=True, capture_output=True)
        print(f"Temp clip created: {output_path} ({duration:.1f}s)")
        return output_path

    except subprocess.CalledProcessError as e:
        print("Temp clip generation failed")
        print(e.stderr.decode(errors="replace")[-800:] if e.stderr else str(e))
        return None
