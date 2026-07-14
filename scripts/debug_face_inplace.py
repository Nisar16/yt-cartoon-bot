"""Dump intermediate face-enhance stages for one source frame."""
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
)
from workers.face_cartoon_overlay import begin_frame, detect_all_faces
from workers.face_enhance import (
    _apply_cartoon_feature_pass,
    _face_oval_mask,
    _face_square_crop,
    _freq_blend_face_onto_canvas,
    _segmentation_refined_mask,
    _stylize_face_animegan_aligned,
)


def main() -> None:
    t_ms = float(os.environ.get("DBG_T_MS", "12000"))
    cap = cv2.VideoCapture(os.path.join(ROOT, "storage", "downloads", "video_1.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, t_ms)
    ok, src = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("could not read source frame")

    model = load_generator("paprika")
    device = get_device()
    scene_src = _prepare_frame_for_animegan_scene(src)
    canvas = stylize_full_frame(scene_src, model, device)

    begin_frame(src)
    faces = detect_all_faces(src)
    if not faces:
        raise SystemExit("no faces detected")
    lm = faces[0]

    h, w = src.shape[:2]
    _, face_hard = _face_oval_mask(h, w, lm, expand=1.08)
    refined = _segmentation_refined_mask(face_hard)
    if refined is not None:
        face_hard = refined
    x1, y1, x2, y2 = _face_square_crop(lm, h, w, pad=0.38)

    cc = canvas[y1:y2, x1:x2].copy()
    sc = src[y1:y2, x1:x2]
    feat = _apply_cartoon_feature_pass(cc.copy(), sc, lm, x1, y1, pure_toon=False)
    blended = _freq_blend_face_onto_canvas(
        canvas, feat, y1, y2, x1, x2, face_hard, sigma=5.5, hf_sigma=2.0, hf_gain=0.95
    )
    final = _stylize_face_animegan_aligned(
        canvas,
        src,
        lm,
        strength=1.0,
        harmonize_amount=0.0,
        feather_sigma=5.5,
        face_slot=0,
        pure_toon=False,
    )

    outdir = os.path.join(ROOT, "storage", "shorts_output", "dbg_inplace")
    os.makedirs(outdir, exist_ok=True)
    cv2.imwrite(os.path.join(outdir, "01_source.jpg"), src)
    cv2.imwrite(os.path.join(outdir, "02_canvas.jpg"), canvas)
    cv2.imwrite(os.path.join(outdir, "03_canvas_crop.jpg"), cc)
    cv2.imwrite(os.path.join(outdir, "04_feature_pass.jpg"), feat)
    cv2.imwrite(os.path.join(outdir, "05_freq_blend.jpg"), blended)
    cv2.imwrite(os.path.join(outdir, "06_aligned_final.jpg"), final)
    d_feat = cv2.absdiff(cc, feat)
    d_blend = cv2.absdiff(canvas, blended)
    cv2.imwrite(
        os.path.join(outdir, "07_diff_feat.jpg"),
        np.clip(d_feat * 4, 0, 255).astype(np.uint8),
    )
    cv2.imwrite(
        os.path.join(outdir, "08_diff_blend.jpg"),
        np.clip(d_blend * 4, 0, 255).astype(np.uint8),
    )
    print(f"crop=({x1},{y1},{x2},{y2}) size={x2 - x1}x{y2 - y1}")
    print(f"saved -> {outdir}")


if __name__ == "__main__":
    main()
