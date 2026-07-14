import os

import subprocess



from config.settings import CLIP_UPSCALE_WIDTH, TEMP_CLIP_CRF



TEMP_DIR = "storage/temp_clips"



os.makedirs(TEMP_DIR, exist_ok=True)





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

        TEMP_DIR,

        f"{video_id}_clip_{clip_index + 1}.mp4"

    )

    duration = max(0.1, end - start)



    command = [

        "ffmpeg", "-y",

        "-ss", str(start),

        "-i", video_path,

        "-t", str(duration),

        "-vf", f"scale={CLIP_UPSCALE_WIDTH}:-2:flags=lanczos",

        "-c:v", "libx264",

        "-crf", str(TEMP_CLIP_CRF),

        "-preset", "veryfast",

        "-c:a", "aac",

        "-b:a", "192k",

        "-vsync", "cfr",

        "-avoid_negative_ts", "make_zero",

        "-movflags", "+faststart",

        output_path,

    ]



    try:

        subprocess.run(command, check=True, capture_output=True)

        print(f"Temp clip created: {output_path} ({duration:.1f}s)")

        return output_path



    except subprocess.CalledProcessError as e:

        print("Temp clip generation failed")

        print(e.stderr.decode(errors="replace")[-500:] if e.stderr else str(e))

        return None

