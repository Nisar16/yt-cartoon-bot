"""Audience forensic pass on a finished short — faces, yaw, distance, quality."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from workers.face_cartoon_overlay import begin_frame, detect_all_faces
from workers.face_enhance import (
    _content_bbox,
    _face_bbox_side,
    _face_scale_in_frame,
    _face_yaw_deg,
    _filter_trackable_faces,
    _select_enhanceable_faces,
    _suppress_nested_faces,
)


def _profile(yaw: float) -> str:
    a = abs(yaw)
    if a > 55:
        return "extreme_profile"
    if a > 35:
        return "side"
    if a > 18:
        return "three_quarter"
    return "front"


def _dist(scale: float) -> str:
    if scale >= 0.35:
        return "close"
    if scale >= 0.18:
        return "medium"
    if scale >= 0.10:
        return "far"
    return "tiny"


def main() -> None:
    src = os.path.join(ROOT, "storage", "shorts_output", "video_1_short_1.mp4")
    outdir = os.path.join(
        os.path.expanduser("~"),
        ".cursor",
        "projects",
        "c-projects",
        "agent-tools",
        "forensic_v1s1",
    )
    os.makedirs(outdir, exist_ok=True)

    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = n / fps
    print(f"video {w}x{h} @ {fps}fps, {n} frames, {dur:.1f}s")

    report: list[dict] = []
    flag_counter: Counter[str] = Counter()

    for t in range(0, int(dur) + 1):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue

        begin_frame(frame)
        faces = detect_all_faces(frame, force=True)
        cx1, _, cx2, _ = _content_bbox(frame)
        tracked = _filter_trackable_faces(
            faces, frame.shape[1], content_w=max(1, cx2 - cx1)
        )
        nested = _suppress_nested_faces(tracked, frame)
        selected = _select_enhanceable_faces(nested, frame, max_faces=2)

        face_infos: list[dict] = []
        for i, lm in enumerate(faces):
            yaw = _face_yaw_deg(lm)
            scale = _face_scale_in_frame(lm, frame)
            side = _face_bbox_side(lm)
            xs = [p[0] for p in lm.values()]
            ys = [p[1] for p in lm.values()]
            fx1, fy1, fx2, fy2 = min(xs), min(ys), max(xs), max(ys)
            patch = frame[max(0, fy1) : min(h, fy2 + 1), max(0, fx1) : min(w, fx2 + 1)]
            mean_l = 0.0
            sharp = 0.0
            sat = 0.0
            if patch.size:
                mean_l = float(
                    cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)[:, :, 0].mean()
                )
                gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                sat = float(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 1].mean())

            in_selected = False
            for s in selected:
                sxs = [p[0] for p in s.values()]
                sys_ = [p[1] for p in s.values()]
                if abs(min(sxs) - fx1) < 10 and abs(min(sys_) - fy1) < 10:
                    in_selected = True
                    break

            info = {
                "i": i,
                "yaw": round(yaw, 1),
                "scale": round(scale, 3),
                "side_px": round(side, 1),
                "mean_L": round(mean_l, 1),
                "sharp": round(sharp, 1),
                "sat": round(sat, 1),
                "profile": _profile(yaw),
                "dist": _dist(scale),
                "selected": in_selected,
                "bbox": [int(fx1), int(fy1), int(fx2), int(fy2)],
                "n_lm": len(lm),
            }
            face_infos.append(info)

            flags: list[str] = []
            if in_selected and info["profile"] in ("side", "extreme_profile"):
                flags.append("side_enhanced")
            if in_selected and info["dist"] in ("far", "tiny"):
                flags.append("far_enhanced")
            if in_selected and mean_l < 50:
                flags.append("dark_face")
            if in_selected and sat < 28:
                flags.append("grey_face")
            if in_selected and sharp < 50:
                flags.append("soft_face")
            if (
                not in_selected
                and info["dist"] in ("close", "medium")
                and info["profile"] != "extreme_profile"
                and mean_l >= 40
            ):
                flags.append("missed_good_face")
            for fl in flags:
                flag_counter[fl] += 1

        if t % 2 == 0:
            vis = frame.copy()
            for info in face_infos:
                x1, y1, x2, y2 = info["bbox"]
                color = (0, 255, 0) if info["selected"] else (0, 0, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                label = (
                    f"y{info['yaw']} {info['profile']} "
                    f"{info['dist']} L{info['mean_L']}"
                )
                cv2.putText(
                    vis,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
            cv2.imwrite(
                os.path.join(outdir, f"ann_{t:03d}s.jpg"),
                vis,
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )
            if face_infos:
                primary = max(face_infos, key=lambda x: x["scale"])
                x1, y1, x2, y2 = primary["bbox"]
                pad = int(max(x2 - x1, y2 - y1) * 0.4)
                X1, Y1 = max(0, x1 - pad), max(0, y1 - pad)
                X2, Y2 = min(w, x2 + pad), min(h, y2 + pad)
                crop = frame[Y1:Y2, X1:X2]
                if crop.size:
                    cv2.imwrite(
                        os.path.join(outdir, f"face_{t:03d}s.jpg"),
                        crop,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                    )

        report.append(
            {
                "t": t,
                "n_raw": len(faces),
                "n_selected": len(selected),
                "faces": face_infos,
            }
        )

        interesting = any(
            fi["selected"]
            and (
                fi["profile"] in ("side", "extreme_profile")
                or fi["dist"] in ("far", "tiny")
                or fi["mean_L"] < 50
                or fi["sat"] < 28
            )
            for fi in face_infos
        ) or any(not fi["selected"] and fi["dist"] in ("close", "medium") for fi in face_infos)

        if interesting or t % 5 == 0:
            parts = [
                (
                    f"{fi['profile']}/{fi['dist']}/yaw{fi['yaw']}/"
                    f"L{fi['mean_L']}/sat{fi['sat']}/sel={fi['selected']}"
                )
                for fi in face_infos[:3]
            ]
            print(
                f"t={t:02d}s raw={len(faces)} sel={len(selected)} | "
                + " ; ".join(parts)
            )

    cap.release()
    with open(os.path.join(outdir, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"flags": dict(flag_counter), "frames": report}, f, indent=2)

    sel_prof: Counter[str] = Counter()
    for row in report:
        for fi in row["faces"]:
            if fi["selected"]:
                sel_prof[fi["profile"]] += 1
                sel_prof["dist_" + fi["dist"]] += 1
    print("SELECTED counts:", dict(sel_prof))
    print("FLAG counts:", dict(flag_counter))
    print("outdir", outdir)


if __name__ == "__main__":
    main()
