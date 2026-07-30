"""
Full-frame cel cartoon â€” flat LAB colors + independent line art (no ML).

Tom & Jerry / classic American cel look. Temporal K-means seeding for stable video.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from config.settings import (
    CARTOON_ENCODE_CRF,
    CARTOON_ENCODE_PRESET,
    TOON_CANNY_HIGH,
    TOON_CANNY_LOW,
    TOON_COLORS,
    TOON_KMEANS_INTERVAL,
    TOON_MAX_SIDE,
    TOON_SAT_BOOST,
    TOON_TEMPORAL_ALPHA,
    TOON_VAL_BOOST,
    effective_ml_max_side,
)
from workers.cartoon_common import extract_audio, finalize_video, open_video_writer
from workers.toon_render import CelCartoonRenderer
from workers.face_enhance import enhance_cartoon_face, reset_face_enhance_tracker
from workers.face_cartoon_overlay import set_face_overlay_video_mode


class ToonStylizer:
    def __init__(self) -> None:
        self._max_side = TOON_MAX_SIDE
        self._renderer = CelCartoonRenderer(
            n_colors=TOON_COLORS,
            max_side=self._max_side,
            sat_boost=TOON_SAT_BOOST,
            val_boost=TOON_VAL_BOOST,
            temporal_alpha=TOON_TEMPORAL_ALPHA,
            kmeans_interval=TOON_KMEANS_INTERVAL,
            canny_low=TOON_CANNY_LOW,
            canny_high=TOON_CANNY_HIGH,
        )
        print(
            f"  Cel cartoon ready  colors={TOON_COLORS}  "
            f"sat={TOON_SAT_BOOST:.2f}  max={self._max_side}px"
        )

    def set_source_size(self, width: int, height: int) -> None:
        self._max_side = effective_ml_max_side(width, height, TOON_MAX_SIDE)
        self._renderer.max_side = self._max_side

    def reset(self) -> None:
        self._renderer.reset()

    def stylize(self, bgr):
        return self._renderer.render(bgr, temporal=True)


_stylizer: ToonStylizer | None = None


def _get_stylizer() -> ToonStylizer:
    global _stylizer
    if _stylizer is None:
        _stylizer = ToonStylizer()
    return _stylizer


def release_toon_stylizer() -> None:
    global _stylizer
    _stylizer = None


def reset_toon_tracker() -> None:
    sty = _stylizer
    if sty is not None:
        sty.reset()


def cartoonify_video_toon(input_video: str, output_video: str) -> str | None:
    global _stylizer
    _stylizer = None
    from workers.face_cartoon_overlay import reset_face_overlay_tracker

    reset_face_enhance_tracker()
    set_face_overlay_video_mode(True)
    sty = _get_stylizer()

    base = os.path.splitext(output_video)[0]
    silent_path = base + "_silent.mp4"
    audio_path = base + "_audio.wav"

    has_audio = extract_audio(input_video, audio_path)

    try:
        cap, writer, fps, width, height, total, _ = open_video_writer(
            input_video,
            silent_path,
            crf=CARTOON_ENCODE_CRF,
            preset=CARTOON_ENCODE_PRESET,
        )
    except OSError as exc:
        print(f"[ERROR] {exc}")
        return None

    sty.set_source_size(width, height)
    print(f"Cel cartoon {width}x{height} @ {fps:.1f}fps | ~{total} frames")

    n = 0
    _t_start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(sty.stylize(frame))
        n += 1
        if n % 30 == 0:
            pct = (n / total * 100) if total > 0 else 0.0
            elapsed = time.time() - _t_start
            fps_real = n / elapsed if elapsed > 0 else 0.0
            remaining = (total - n) / fps_real if fps_real > 0 else 0.0
            eta_m, eta_s = divmod(int(remaining), 60)
            print(f"  {n}/{total} ({pct:.0f}%)  "
                  f"{elapsed:.0f}s elapsed  ~{eta_m}m{eta_s:02d}s remaining  "
                  f"({fps_real:.2f} fps)")

    cap.release()
    writer.release()
    finalize_video(input_video, silent_path, audio_path, output_video, has_audio)
    print(f"Done -> {output_video} ({n} frames)")
    return output_video
