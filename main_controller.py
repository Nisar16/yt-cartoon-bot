import os

from utils.ml_bootstrap import configure_ml_environment, warmup_cartoon_models

configure_ml_environment()

from workers.temp_clip_generator import generate_temp_clip
from workers.cartoonify import cartoonify_video
from config.settings import (
    QUEUE_FILE,
    YOUTUBE_ENABLED,
    AUTO_UPLOAD,
    INSTAGRAM_ENABLED,
    AUTO_UPLOAD_INSTAGRAM,
)
from utils.file_manager import ensure_directories
from workers.downloader import download_video
from workers.transcriber import transcribe_video
from workers.highlight_detector import detect_highlights
# from workers.video_cutter import cut_clips
# from workers.shorts_formatter import convert_to_vertical
from workers.video_processor import create_shorts
from config.settings import generate_video_settings
from utils.shorts_manager import shorts_already_exist


def _release_ml_models() -> None:
    """Free GPU/RAM after all shorts for one source video are done."""
    try:
        from workers.toon_engine import release_toon_stylizer
        release_toon_stylizer()
    except ImportError:
        pass
    try:
        from workers.clean_cartoon_engine import release_clean_stylizer
        release_clean_stylizer()
    except ImportError:
        pass
    try:
        from workers.pro_cartoon_engine import release_pro_stylizer
        release_pro_stylizer()
    except ImportError:
        pass
    try:
        from workers.animegan_engine import release_animegan_stylizer
        release_animegan_stylizer()
    except ImportError:
        pass

def load_tasks():
    """
    Load all YouTube URLs from the queue file.
    """

    if not os.path.exists(QUEUE_FILE):
        print("Queue file not found.")
        return []

    with open(QUEUE_FILE, "r", encoding="utf-8") as file:
        lines = file.readlines()

    tasks = []

    for line in lines:
        url = line.strip()

        if url:
            tasks.append(url)

    return tasks


def main():

    print("\n========== SHORTS BOT STARTED ==========\n")

    # Step 1: Ensure storage folders exist
    ensure_directories()

    # Step 2: Load queue tasks
    tasks = load_tasks()

    if not tasks:
        print("No tasks found in queue.")
        return

    print(f"{len(tasks)} tasks found.\n")

    # Step 3: Process tasks (for now just print)
    for index, url in enumerate(tasks):

        video_id = f"video_{index+1}"

        print("Processing Task")
        print("Video ID :", video_id)
        print("URL      :", url)

        video_path = download_video(url, video_id)

        if video_path is None:
            print("Skipping task due to download error")
            continue

        print("Video stored at:", video_path)

        transcript = transcribe_video(video_path)

        if transcript is None:
            print("Skipping task due to transcription error")
            continue

        print(f"Transcription finished for {video_id}")
        print("Segments found:", len(transcript["segments"]))

        # print(transcript["segments"])
        # Generate dynamic settings
        settings = generate_video_settings(video_path)

        print("Dynamic Settings:", settings)

        # Smart highlight detection
        highlights = detect_highlights(
                transcript,
                settings,
                video_path
            )

        if shorts_already_exist(video_id):
            print(f"Shorts already exist for {video_id}. Skipping creation.")
            continue

        if not warmup_cartoon_models():
            print("Cartoon models could not be loaded. Skipping short creation.")
            continue

        # shorts = create_shorts(video_path, highlights, video_id)
        shorts=create_shorts(video_path, highlights, video_id, transcript, add_subtitles=True)
        # Example usage:
        # shorts=create_shorts(video_path, highlights, video_id, channel_name="MyChan", logo_path=r"C:\Users\akhte\Downloads\channels4_profile.jpg")


        print("Total shorts created:", len(shorts))

        # Two-step workflow by default (AUTO_UPLOAD*=false):
        #   1) main_controller.py      -> generate shorts, then STOP
        #   2) uploader.py             -> YouTube when ready
        #   3) instagram_uploader.py   -> Instagram when ready
        if YOUTUBE_ENABLED and AUTO_UPLOAD and shorts:
            print("\n── Auto-upload to YouTube ──────────────────")
            try:
                from workers.uploader import upload_pending

                results = upload_pending(paths=shorts)
                for r in results:
                    if r.url:
                        print(f"Video URL:\n{r.url}")
            except Exception as exc:
                print(f"YouTube upload skipped: {exc}")

        if INSTAGRAM_ENABLED and AUTO_UPLOAD_INSTAGRAM and shorts:
            print("\n── Auto-upload to Instagram ────────────────")
            try:
                from workers.uploader import upload_pending_instagram
                from workers.uploader.instagram_accounts import list_accounts

                accounts = list_accounts()
                if not accounts:
                    print("No Instagram account connected. Run: python setup_instagram.py")
                else:
                    results = upload_pending_instagram(
                        paths=shorts, account=accounts[0]
                    )
                    for r in results:
                        if r.url:
                            print(f"Reel URL:\n{r.url}")
            except Exception as exc:
                print(f"Instagram upload skipped: {exc}")

        if shorts and not (
            (YOUTUBE_ENABLED and AUTO_UPLOAD)
            or (INSTAGRAM_ENABLED and AUTO_UPLOAD_INSTAGRAM)
        ):
            print("\nGeneration complete. Upload is a separate step.")
            print("When ready, run:")
            print("  python uploader.py              # YouTube")
            print("  python instagram_uploader.py    # Instagram")

        _release_ml_models()

    print("\n========== SHORTS BOT FINISHED ==========\n")

if __name__ == "__main__":
    main()

