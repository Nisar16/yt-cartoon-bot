"""Single-frame audience check: side / far-group / medium faces after gates."""
from __future__ import annotations

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("ANIMEGAN2_FACE_CROP_ENABLED", "true")
os.environ.setdefault("FACE_RESTORE_ENABLED", "true")
os.environ.setdefault("FACE_ENHANCE_ENABLED", "true")
os.environ.setdefault("FACE_REGION_PRELIFT", "true")

from workers.animegan_engine import (
    _prepare_frame_for_animegan_scene,
    _scene_max_side_for_frame,
    get_device,
    load_generator,
    stylize_full_frame,
)
from workers.face_cartoon_overlay import begin_frame, detect_all_faces
from workers.face_enhance import (
    _face_scale_in_frame,
    _face_yaw_deg,
    _select_enhanceable_faces,
    enhance_cartoon_face,
    reset_face_enhance_tracker,
)


def main() -> None:
    src = os.path.join(ROOT, "storage", "downloads", "video_1.mp4")
    outdir = os.path.join(
        os.path.expanduser("~"),
        ".cursor",
        "projects",
        "c-projects",
        "agent-tools",
        "forensic_fix_v1",
    )
    os.makedirs(outdir, exist_ok=True)

    # Source times aligned to video_1_short_1 (~starts at 470s)
    samples = [
        ("side_profile", 472.0),
        ("group_far", 510.0),
        ("medium_front", 520.0),
    ]

    print("Loading paprika...", flush=True)
    model = load_generator("paprika")
    device = get_device()
    cap = cv2.VideoCapture(src)

    for tag, t in samples:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, raw = cap.read()
        if not ok:
            print(f"FAIL read {tag} t={t}", flush=True)
            continue

        begin_frame(raw)
        faces = detect_all_faces(raw, force=True)
        print(f"\n=== {tag} t={t}s faces={len(faces)} ===", flush=True)
        for i, lm in enumerate(faces):
            yaw = _face_yaw_deg(lm)
            scale = _face_scale_in_frame(lm, raw)
            print(f"  raw[{i}] yaw={yaw:.1f} scale={scale:.3f}", flush=True)

        selected = _select_enhanceable_faces(faces, raw, max_faces=2)
        print(f"  selected={len(selected)}", flush=True)
        for i, lm in enumerate(selected):
            print(
                f"  sel[{i}] yaw={_face_yaw_deg(lm):.1f} "
                f"scale={_face_scale_in_frame(lm, raw):.3f}",
                flush=True,
            )

        prep = _prepare_frame_for_animegan_scene(raw)
        max_side = _scene_max_side_for_frame(raw, faces, apply_face_enhance=True)
        canvas = stylize_full_frame(prep, model, device, max_side=max_side)
        reset_face_enhance_tracker()
        begin_frame(raw)
        enhanced = enhance_cartoon_face(
            canvas, prep, "animegan2", force=True, source_is_scene_prep=True
        )

        cv2.imwrite(os.path.join(outdir, f"{tag}_raw.jpg"), raw)
        cv2.imwrite(os.path.join(outdir, f"{tag}_scene.jpg"), canvas)
        cv2.imwrite(os.path.join(outdir, f"{tag}_final.jpg"), enhanced)
        # face zoom
        if faces:
            primary = max(faces, key=lambda lm: _face_scale_in_frame(lm, raw))
            xs = [p[0] for p in primary.values()]
            ys = [p[1] for p in primary.values()]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            pad = int(max(x2 - x1, y2 - y1) * 0.35)
            h, w = enhanced.shape[:2]
            X1, Y1 = max(0, x1 - pad), max(0, y1 - pad)
            X2, Y2 = min(w, x2 + pad), min(h, y2 + pad)
            cv2.imwrite(
                os.path.join(outdir, f"{tag}_face.jpg"),
                enhanced[Y1:Y2, X1:X2],
            )
        print(f"  wrote {tag}_*.jpg", flush=True)

    cap.release()
    print("\nDONE", outdir, flush=True)


if __name__ == "__main__":
    main()
