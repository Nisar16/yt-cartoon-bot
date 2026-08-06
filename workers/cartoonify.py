"""
Cartoonify router — picks backend from config.settings.CARTOON_BACKEND.

Backends:
  toon      — full-frame bold cel cartoon (default — complete cartoon look)
  clean     — cel-shaded scene + cel face (podcast tuned)
  animegan2 — AnimeGAN full frame
  pro       — legacy White-box + AnimeGAN face blend
  whitebox  — White-box only
  hybrid    — legacy blend
  opencv    — fast OpenCV cartoon (no ML)
"""

from __future__ import annotations

import os

from config.settings import CARTOON_BACKEND


def cartoonify_video(input_video: str, output_video: str) -> str | None:
    """
    Cartoonify every frame, preserve audio, write output_video.
    Backend is controlled by CARTOON_BACKEND in config/settings.py, or
    CARTOON_BACKEND_OVERRIDE for one-off batch renders.
    """
    backend = os.getenv("CARTOON_BACKEND_OVERRIDE", CARTOON_BACKEND or "toon").strip().lower()
    print(f"Cartoon backend: {backend}")

    try:
        from workers.face_prelift import install_pipeline_hooks

        install_pipeline_hooks()
    except Exception as exc:
        print(f"  [WARN] face side-profile hooks skipped ({str(exc)[:100]})")

    if backend in ("pro", "whitebox", "hybrid", "animegan2"):
        from utils.ml_bootstrap import warmup_cartoon_models

        if not warmup_cartoon_models():
            print("[ERROR] Cartoon models failed to load.")
            return None

    if backend == "toon":
        from workers.toon_engine import cartoonify_video_toon
        return cartoonify_video_toon(input_video, output_video)

    if backend == "clean":
        from workers.clean_cartoon_engine import cartoonify_video_clean
        return cartoonify_video_clean(input_video, output_video)

    if backend == "pro":
        from workers.pro_cartoon_engine import cartoonify_video_pro
        return cartoonify_video_pro(input_video, output_video)

    if backend == "opencv":
        from workers.opencv_cartoon import cartoonify_video_opencv
        return cartoonify_video_opencv(input_video, output_video)

    if backend == "whitebox":
        from workers.whitebox_engine import cartoonify_video_whitebox
        return cartoonify_video_whitebox(input_video, output_video)

    if backend == "hybrid":
        from workers.hybrid_cartoon import cartoonify_video_hybrid
        return cartoonify_video_hybrid(input_video, output_video)

    # animegan2
    from workers.animegan_engine import cartoonify_video_animegan
    return cartoonify_video_animegan(input_video, output_video)
