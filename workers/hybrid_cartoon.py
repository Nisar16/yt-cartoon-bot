"""
Hybrid cartoon: White-box full scene + cel-shaded face.

Kept as a separate backend id for A/B previews. The face is handled
centrally by workers.face_enhance.enhance_cartoon_face (same seam-free
cel conversion every other backend uses), so this no longer runs a second
full-frame AnimeGAN pass just to blend a face region.
"""

from __future__ import annotations

import os
import queue
import threading
import time

from workers.cartoon_common import extract_audio, finalize_video, open_video_writer
from workers.face_cartoon_overlay import begin_frame, end_frame, reset_face_overlay_tracker
from workers.face_enhance import enhance_cartoon_face, reset_face_enhance_tracker
from workers.whitebox_engine import (
    load_whitebox,
    reset_whitebox_scene_cache,
    stylize_frame_whitebox_cached,
)


def cartoonify_video_hybrid(input_video: str, output_video: str) -> str | None:
    try:
        infer_wb = load_whitebox()
    except Exception as exc:
        print(f"[ERROR] Hybrid cartoon load failed: {exc}")
        return None

    reset_face_enhance_tracker()
    reset_face_overlay_tracker()
    reset_whitebox_scene_cache()

    base        = os.path.splitext(output_video)[0]
    silent_path = base + "_silent.mp4"
    audio_path  = base + "_audio.wav"

    print("Extracting audio...")
    has_audio = extract_audio(input_video, audio_path)

    try:
        cap, writer, fps, width, height, total, _ = open_video_writer(
            input_video, silent_path
        )
    except OSError as exc:
        print(f"[ERROR] {exc}")
        return None

    print(f"Video {width}x{height} @ {fps:.1f} fps")

    QUEUE_DEPTH = 4
    _DONE       = object()
    wb_queue: queue.Queue = queue.Queue(maxsize=QUEUE_DEPTH)

    def _wb_producer() -> None:
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                try:
                    scene = stylize_frame_whitebox_cached(frame, infer_wb)
                except Exception as exc:
                    print(f"  [WARN] White-box failed ({str(exc)[:80]}); passing source through.")
                    scene = frame
                wb_queue.put((frame, scene))
        finally:
            wb_queue.put(_DONE)

    threading.Thread(target=_wb_producer, name="wb-producer", daemon=True).start()

    frame_count = 0
    _t_start = time.time()
    while True:
        item = wb_queue.get()
        if item is _DONE:
            break
        frame, wb = item
        begin_frame(frame)
        try:
            out = enhance_cartoon_face(wb, frame, "hybrid")
        except Exception as exc:
            print(f"  [WARN] Face enhance failed ({str(exc)[:80]}); using scene frame.")
            out = wb
        finally:
            end_frame()
        writer.write(out)
        frame_count += 1
        if frame_count % 30 == 0:
            pct = (frame_count / total * 100) if total > 0 else 0.0
            elapsed = time.time() - _t_start
            fps_real = frame_count / elapsed if elapsed > 0 else 0.0
            remaining = (total - frame_count) / fps_real if fps_real > 0 else 0.0
            eta_m, eta_s = divmod(int(remaining), 60)
            print(f"  Frame {frame_count}/{total}  ({pct:.1f}%)  "
                  f"{elapsed:.0f}s elapsed  ~{eta_m}m{eta_s:02d}s remaining  "
                  f"({fps_real:.2f} fps)")

    cap.release()
    writer.release()
    finalize_video(input_video, silent_path, audio_path, output_video, has_audio)
    print(f"Done -> {output_video}")
    return output_video
