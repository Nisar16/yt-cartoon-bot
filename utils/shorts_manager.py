import os
from config.settings import SHORTS_OUTPUT_DIR


def shorts_already_exist(video_id):
    """
    Check if shorts already generated for this video.
    """

    if not os.path.exists(SHORTS_OUTPUT_DIR):
        return False

    files = os.listdir(SHORTS_OUTPUT_DIR)

    # Find files starting with video_id
    video_shorts = [
        f for f in files if f.startswith(video_id)
    ]

    return len(video_shorts) > 0