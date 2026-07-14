import os
import shutil

from config.settings import (
    STORAGE_DIR,
    DOWNLOADS_DIR,
    CLIPS_DIR,
    SHORTS_OUTPUT_DIR,
    TRANSCRIPTS_DIR,
)


def ensure_directories():
    """
    Create all required storage directories if they do not exist.
    """

    folders = [
        STORAGE_DIR,
        DOWNLOADS_DIR,
        CLIPS_DIR,
        SHORTS_OUTPUT_DIR,
        TRANSCRIPTS_DIR,
    ]

    for folder in folders:
        os.makedirs(folder, exist_ok=True)


def clear_clips():
    """
    Remove all temporary clips after processing.
    """

    if os.path.exists(CLIPS_DIR):

        for file in os.listdir(CLIPS_DIR):

            file_path = os.path.join(CLIPS_DIR, file)

            if os.path.isfile(file_path):
                os.remove(file_path)


def delete_file(file_path):
    """
    Safely delete a file.
    """

    if os.path.exists(file_path):
        os.remove(file_path)


def clear_downloads():
    """
    Remove downloaded videos after processing.
    """

    if os.path.exists(DOWNLOADS_DIR):

        for file in os.listdir(DOWNLOADS_DIR):

            file_path = os.path.join(DOWNLOADS_DIR, file)

            if os.path.isfile(file_path):
                os.remove(file_path)