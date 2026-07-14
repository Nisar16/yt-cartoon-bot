"""Process exact trimmed-clip frames through animegan+face pipeline."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from workers.animegan_engine import AnimeganStylizer, reset_animegan_frame_cache
from workers.face_enhance import reset_face_enhance_tracker
from workers.face_mask import reset_face_tracker


def main() -> None:
    src = os.path.join(ROOT, "storage", "downloads", "video_1.mp4")
    tmp = os.path.join(tempfile.gettempdir(), "sb_test_src.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-ss", "10", "-i", src, "-t", "5", "-c", "copy", tmp],
        capture_output=True,
    )

    reset_face_tracker()
    reset_animegan_frame_cache()
    reset_face_enhance_tracker()
    sty = AnimeganStylizer("paprika")

    cap = cv2.VideoCapture(tmp)
    outdir = os.path.join(ROOT, "storage", "shorts_output", "dbg_trimmed")
    os.makedirs(outdir, exist_ok=True)
    for t in (1.0, 2.0, 4.0):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        out = sty.stylize(fr)
        cv2.imwrite(os.path.join(outdir, f"frame_{int(t)}s.jpg"), out)
        print(f"saved frame {t}s")
    cap.release()


if __name__ == "__main__":
    main()
