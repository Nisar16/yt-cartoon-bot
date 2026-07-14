"""
Engineering audit — face enhancement pipeline for animegan2.

Maps every pixel-modifying stage after scene stylization, records LAB L /
saturation / histogram / mask, and writes a dependency graph.

Usage:
    python scripts/audit_face_pipeline.py
    python scripts/audit_face_pipeline.py --t-ms 228880
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from workers.animegan_engine import (
    _prepare_frame_for_animegan_scene,
    _scene_max_side_for_frame,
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
    _paprika_face_crop_scene_matched,
    _prepare_paprika_face_feed,
    _segmentation_refined_mask,
)


def _metrics(img: np.ndarray, mask: np.ndarray | None = None) -> dict:
    sel = mask > 127 if mask is not None and mask.any() else np.ones(img.shape[:2], bool)
    if not sel.any():
        sel = np.ones(img.shape[:2], bool)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    L = lab[:, :, 0][sel]
    hist_l, _ = np.histogram(L, bins=16, range=(0, 256))
    return {
        "mean_L": round(float(L.mean()), 2),
        "p10_L": round(float(np.percentile(L, 10)), 2),
        "p90_L": round(float(np.percentile(L, 90)), 2),
        "mean_sat": round(float(hsv[:, :, 1][sel].mean()), 2),
        "hist_L": hist_l.astype(int).tolist(),
    }


def _save_stage(
    outdir: str,
    name: str,
    img: np.ndarray,
    mask: np.ndarray | None,
    meta: dict,
) -> dict:
    path = os.path.join(outdir, f"{name}.jpg")
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if mask is not None:
        cv2.imwrite(os.path.join(outdir, f"{name}_mask.jpg"), mask)
    m = _metrics(img, mask)
    m.update(meta)
    m["image"] = path
    return m


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--t-ms", type=float, default=228880.0)
    ap.add_argument("--tag", default="audit")
    args = ap.parse_args()

    outdir = os.path.join(ROOT, "storage", "shorts_output", f"audit_face_{args.tag}")
    os.makedirs(outdir, exist_ok=True)

    cap = cv2.VideoCapture(os.path.join(ROOT, "storage", "downloads", "video_1.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, args.t_ms)
    ok, raw_bgr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("could not read frame")

    model = load_generator("paprika")
    device = get_device()

    stages: list[dict] = []
    graph: list[str] = []

    # ── Stage 0: raw source ──────────────────────────────────────────────
    stages.append(_save_stage(outdir, "00_raw_bgr", raw_bgr, None, {"fn": "source"}))
    graph.append("00_raw_bgr")

    # ── Stage 1: scene prep (CLAHE) ──────────────────────────────────────
    scene_prep = _prepare_frame_for_animegan_scene(raw_bgr)
    stages.append(
        _save_stage(outdir, "01_scene_prep", scene_prep, None, {"fn": "_prepare_frame_for_animegan_scene"})
    )
    graph.append("00_raw_bgr -> _prepare_frame_for_animegan_scene -> 01_scene_prep")

    begin_frame(raw_bgr)
    faces = detect_all_faces(raw_bgr)
    lm = faces[0]
    h, w = raw_bgr.shape[:2]
    max_side = _scene_max_side_for_frame(raw_bgr, faces, apply_face_enhance=True)

    # ── Stage 2: scene canvas ────────────────────────────────────────────
    canvas = stylize_full_frame(scene_prep, model, device, max_side=max_side)
    stages.append(
        _save_stage(outdir, "02_scene_canvas", canvas, None, {"fn": "stylize_full_frame", "max_side": max_side})
    )
    graph.append("01_scene_prep -> stylize_full_frame -> 02_scene_canvas")

    _, face_hard = _face_oval_mask(h, w, lm, expand=1.08)
    refined = _segmentation_refined_mask(face_hard)
    if refined is not None:
        face_hard = refined

    x1, y1, x2, y2 = _face_square_crop(lm, h, w, pad=0.38)
    canvas_crop = canvas[y1:y2, x1:x2]
    prep_crop = scene_prep[y1:y2, x1:x2]
    raw_crop = raw_bgr[y1:y2, x1:x2]
    face_mask = face_hard[y1:y2, x1:x2]

    stages.append(
        _save_stage(outdir, "03_canvas_face_crop", canvas_crop, face_mask, {"fn": "crop from 02"})
    )
    stages.append(
        _save_stage(
            outdir,
            "03b_prep_crop_OLD_path",
            raw_crop,
            face_mask,
            {"fn": "OLD: raw bgr crop (mismatched source)"},
        )
    )
    stages.append(
        _save_stage(
            outdir,
            "03c_prep_crop_NEW_path",
            prep_crop,
            face_mask,
            {"fn": "NEW: scene_prep crop (matched source)"},
        )
    )
    graph.append("02_scene_canvas + crop -> 03_canvas_face_crop")
    graph.append("DIVERGENCE: 03b uses raw bgr; 03c uses scene_prep (fixed path)")

    # ── Stage 4: paprika face crop ─────────────────────────────────────────
    feed = _prepare_paprika_face_feed(prep_crop, face_mask, skip_clahe=True)
    stages.append(
        _save_stage(outdir, "04_face_feed", feed, face_mask, {"fn": "_prepare_paprika_face_feed(skip_clahe=True)"})
    )
    paprika = _paprika_face_crop_scene_matched(
        0, prep_crop, face_mask, stylize_patch, model, device, lm, (x2 - x1, y2 - y1), scene_prep=True
    )
    if paprika is None:
        print("[WARN] paprika crop rejected as too_damaged")
        paprika = stylize_patch(feed, model, device, 512)
        if paprika.shape[:2] != canvas_crop.shape[:2]:
            paprika = cv2.resize(paprika, (canvas_crop.shape[1], canvas_crop.shape[0]))
    stages.append(
        _save_stage(outdir, "05_paprika_crop", paprika, face_mask, {"fn": "_paprika_face_crop_scene_matched"})
    )
    graph.append("03c_prep_crop -> 04_face_feed -> stylize_patch -> 05_paprika_crop")

    # ── Stage 5: harmonize (single colour stage) ─────────────────────────
    harmonized = _harmonize_face_to_canvas_ring(paprika, canvas_crop, face_mask, amount=0.82)
    stages.append(
        _save_stage(
            outdir,
            "06_harmonized",
            harmonized,
            face_mask,
            {"fn": "_harmonize_face_to_canvas_ring", "amount": 0.82},
        )
    )
    graph.append("05_paprika_crop + 03_canvas -> _harmonize_face_to_canvas_ring -> 06_harmonized")

    # ── Stage 6: composite (single soft paste) ───────────────────────────
    from workers.face_enhance import _composite_harmonized_face

    final = _composite_harmonized_face(
        canvas, harmonized, y1, y2, x1, x2, face_hard, sigma=5.5
    )
    stages.append(
        _save_stage(outdir, "07_final", final, face_hard, {"fn": "_composite_harmonized_face"})
    )
    graph.append("02_scene_canvas + 06_harmonized -> _composite_harmonized_face -> 07_final")

    report = {
        "pipeline": "animegan2 simplified (2 stages after scene)",
        "stages_after_scene": [
            "_paprika_face_crop_scene_matched",
            "_harmonize_face_to_canvas_ring",
            "_composite_harmonized_face",
        ],
        "removed_symptom_stages": [
            "_recover_charcoal_head_tone",
            "_apply_feature_restore_pass",
            "_refine_cheek_tones",
            "_finalize_cartoon_shadows",
            "_decharcoal_eye_sockets",
            "_apply_face_shadow_lift",
            "_gentle_lift_charcoal_skin",
            "lf_mix / shadow_gate in freq_blend",
        ],
        "source_fix": "face enhance now receives scene_prep (CLAHE) not raw bgr",
        "metrics": stages,
        "dependency_graph": graph,
    }

    report_path = os.path.join(outdir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_path = os.path.join(outdir, "PIPELINE.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Face pipeline audit (animegan2)\n\n")
        f.write("## Dependency graph\n\n")
        for line in graph:
            f.write(f"- {line}\n")
        f.write("\n## Stage metrics\n\n")
        f.write("| Stage | fn | mean L | mean sat | p10 L | p90 L |\n")
        f.write("|-------|-----|--------|----------|-------|-------|\n")
        for s in stages:
            fn = s.get("fn", "")
            name = os.path.basename(s["image"]).replace(".jpg", "")
            f.write(
                f"| {name} | {fn} | {s['mean_L']} | {s['mean_sat']} | {s['p10_L']} | {s['p90_L']} |\n"
            )
        f.write("\n## Removed redundant stages\n\n")
        for r in report["removed_symptom_stages"]:
            f.write(f"- `{r}`\n")

    print(f"Audit saved -> {outdir}")
    print(f"  report: {report_path}")
    print(f"  graph:  {md_path}")
    for s in stages:
        print(f"  {os.path.basename(s['image'])}: L={s['mean_L']} sat={s['mean_sat']}")


if __name__ == "__main__":
    main()
