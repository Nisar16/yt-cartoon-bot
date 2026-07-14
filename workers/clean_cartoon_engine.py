"""
Clean cartoon — same cel pipeline as toon (flat LAB + line art).

Kept as a separate backend id for A/B previews; visually matches toon on single frames.
"""

from __future__ import annotations

import os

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


class CleanCartoonStylizer:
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
        print(f"  Clean cel cartoon  colors={TOON_COLORS}")

    def set_source_size(self, width: int, height: int) -> None:
        self._max_side = effective_ml_max_side(width, height, TOON_MAX_SIDE)
        self._renderer.max_side = self._max_side

    def stylize(self, bgr):
        return self._renderer.render(bgr, temporal=False)


_stylizer: CleanCartoonStylizer | None = None


def _get_stylizer() -> CleanCartoonStylizer:
    global _stylizer
    if _stylizer is None:
        _stylizer = CleanCartoonStylizer()
    return _stylizer


def release_clean_stylizer() -> None:
    global _stylizer
    _stylizer = None


def reset_clean_tracker() -> None:
    pass


def cartoonify_video_clean(input_video: str, output_video: str) -> str | None:
    from workers.toon_engine import cartoonify_video_toon

    return cartoonify_video_toon(input_video, output_video)
