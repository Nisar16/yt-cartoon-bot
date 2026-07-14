"""Dump scene-matched paprika crop pipeline stages."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from workers.animegan_engine import (
    _prepare_frame_for_animegan_scene,
    get_device,
    load_generator,
    stylize_full_frame,
    stylize_patch,
)
from workers.face_cartoon_overlay import begin_frame, detect_all_faces
from workers.face_enhance import (
    _face_oval_mask,
    _face_square_crop,
    _freq_blend_face_onto_canvas,
    _harmonize_face_to_canvas_ring,
    _segmentation_refined_mask,
    _stylize_face_paprika_scene_unified,
)


def main() -> None:
    t_ms = float(os.environ.get("DBG_T_MS", "12000"))
    tag = os.environ.get("DBG_TAG", "dbg_unified")
    cap = cv2.VideoCapture(os.path.join(ROOT, "storage", "downloads", "video_1.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, t_ms)
    ok, src = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("no frame")

    model = load_generator("paprika")
    device = get_device()
    scene_src = _prepare_frame_for_animegan_scene(src)
    canvas = stylize_full_frame(scene_src, model, device)

    begin_frame(src)
    lm = detect_all_faces(src)[0]
    h, w = src.shape[:2]
    _, face_hard = _face_oval_mask(h, w, lm, expand=1.08)
    refined = _segmentation_refined_mask(face_hard)
    if refined is not None:
        face_hard = refined

    x1, y1, x2, y2 = _face_square_crop(lm, h, w, pad=0.38)
    src_crop = src[y1:y2, x1:x2]
    canvas_crop = canvas[y1:y2, x1:x2]
    face_mask = face_hard[y1:y2, x1:x2]
    feed = _prepare_frame_for_animegan_scene(src_crop)
    bg = np.clip(src_crop[face_mask > 127].mean(axis=0), 0, 255).astype(np.uint8)
    feed[face_mask == 0] = bg
    crop_paprika = stylize_patch(feed, model, device, 512)
    harmonized = _harmonize_face_to_canvas_ring(crop_paprika, canvas_crop, face_mask)
    blended = _freq_blend_face_onto_canvas(
        canvas, harmonized, y1, y2, x1, x2, face_hard, sigma=5.5, hf_sigma=2.0
    )
    final = _stylize_face_paprika_scene_unified(
        canvas, src, lm, face_hard, face_slot=0, feather_sigma=5.5, crop_pad=0.38
    )

    outdir = os.path.join(ROOT, "storage", "shorts_output", tag)
    os.makedirs(outdir, exist_ok=True)
    cv2.imwrite(os.path.join(outdir, "01_canvas_scene.jpg"), canvas)
    cv2.imwrite(os.path.join(outdir, "02_crop_paprika.jpg"), crop_paprika)
    cv2.imwrite(os.path.join(outdir, "03_harmonized.jpg"), harmonized)
    cv2.imwrite(os.path.join(outdir, "04_freq_blend.jpg"), blended)
    cv2.imwrite(os.path.join(outdir, "05_final.jpg"), final)
    d = cv2.absdiff(canvas, final)
    cv2.imwrite(os.path.join(outdir, "06_diff.jpg"), np.clip(d * 5, 0, 255).astype(np.uint8))
    print(f"saved -> {outdir}")


if __name__ == "__main__":
    main()
