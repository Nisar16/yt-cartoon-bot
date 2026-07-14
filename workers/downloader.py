import os
import yt_dlp


def download_video(url, video_id):

    output_path = f"storage/downloads/{video_id}.mp4"

    # ---------- NEW PART ----------
    # Skip download if file already exists
    if os.path.exists(output_path):
        print("Video already downloaded. Skipping download.")
        return output_path
    # --------------------------------

    ydl_opts = {
        "format": "best",
        "outtmpl": output_path,
        "noplaylist": True,
    }

    try:

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        if os.path.exists(output_path):

            print("Download completed.")
            return output_path

        else:

            print("Download failed: file not created.")
            return None

    except Exception as e:

        print("Download failed:", e)
        return None