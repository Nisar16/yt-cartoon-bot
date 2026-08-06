"""Global shot-aware full-frame face clarity (no paste) after paprika."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    # --- settings knobs ---
    sp = ROOT / "config" / "settings.py"
    st = sp.read_text(encoding="utf-8")
    if "FACE_FULLFRAME_CLARITY" not in st:
        needle = (
            "FACE_SIDE_FULLFRAME_FIX = os.getenv(\"FACE_SIDE_FULLFRAME_FIX\", \"true\").lower() in (\n"
            "    \"1\",\n"
            "    \"true\",\n"
            "    \"yes\",\n"
            ")\n"
        )
        insert = needle + (
            "# After full-frame paprika: in-place chalk/mud/clarity by shot type\n"
            "# (solo / side / far / group). Never pastes a second face layer.\n"
            "FACE_FULLFRAME_CLARITY = os.getenv(\"FACE_FULLFRAME_CLARITY\", \"true\").lower() in (\n"
            "    \"1\",\n"
            "    \"true\",\n"
            "    \"yes\",\n"
            ")\n"
            "ANIMEGAN_SCENE_MAX_SIDE_GROUP = int(os.getenv(\"ANIMEGAN_SCENE_MAX_SIDE_GROUP\", \"768\"))\n"
        )
        if needle not in st:
            raise SystemExit("settings needle missing")
        sp.write_text(st.replace(needle, insert, 1), encoding="utf-8")
        print("[ok] settings clarity knobs")
    else:
        print("[skip] settings")

    # Raise default face-heavy scene side a bit for readability
    st = sp.read_text(encoding="utf-8")
    old_hi = 'ANIMEGAN_SCENE_MAX_SIDE_FACE = int(os.getenv("ANIMEGAN_SCENE_MAX_SIDE_FACE", "640"))'
    new_hi = 'ANIMEGAN_SCENE_MAX_SIDE_FACE = int(os.getenv("ANIMEGAN_SCENE_MAX_SIDE_FACE", "704"))'
    if old_hi in st:
        sp.write_text(st.replace(old_hi, new_hi, 1), encoding="utf-8")
        print("[ok] SCENE_MAX_SIDE_FACE 704")

    # --- replace scene max side + deflate with shot-aware versions ---
    ae = ROOT / "workers" / "animegan_engine.py"
    text = ae.read_text(encoding="utf-8")

    # Update _scene_max_side_for_frame for group/far
    old_scene = '''def _scene_max_side_for_frame(
    bgr: np.ndarray,
    faces: list | None = None,
    *,
    apply_face_enhance: bool = False,
) -> int:
    """Pick scene resolution. Larger when a real face is on screen so full-frame
    paprika keeps cheeks readable without any face crop-paste layer."""
    base = int(ANIMEGAN_MAX_SIDE)
    try:
        from config.settings import ANIMEGAN_FACE_HEAVY_FRAC, ANIMEGAN_SCENE_MAX_SIDE_FACE
    except Exception:
        return base
    hi = int(ANIMEGAN_SCENE_MAX_SIDE_FACE)
    if hi <= base:
        return base
    h, w = bgr.shape[:2]
    area = float(max(h * w, 1))
    if faces:
        for lm in faces:
            xs = [p[0] for p in lm.values()]
            ys = [p[1] for p in lm.values()]
            if not xs:
                continue
            frac = (max(xs) - min(xs)) * (max(ys) - min(ys)) / area
            if frac >= float(ANIMEGAN_FACE_HEAVY_FRAC):
                return hi
    return base
'''
    new_scene = '''def _scene_max_side_for_frame(
    bgr: np.ndarray,
    faces: list | None = None,
    *,
    apply_face_enhance: bool = False,
) -> int:
    """Pick scene resolution from shot type (global, any video).

    Close/solo faces → higher side. Wide group / many small faces → even
    higher so far faces keep a little structure without any crop-paste.
    """
    base = int(ANIMEGAN_MAX_SIDE)
    try:
        from config.settings import (
            ANIMEGAN_FACE_HEAVY_FRAC,
            ANIMEGAN_SCENE_MAX_SIDE_FACE,
            ANIMEGAN_SCENE_MAX_SIDE_GROUP,
        )
        hi = int(ANIMEGAN_SCENE_MAX_SIDE_FACE)
        group_hi = int(ANIMEGAN_SCENE_MAX_SIDE_GROUP)
    except Exception:
        return base

    if not faces:
        return base
    h, w = bgr.shape[:2]
    area = float(max(h * w, 1))
    scales = []
    for lm in faces:
        xs = [p[0] for p in lm.values()]
        ys = [p[1] for p in lm.values()]
        if not xs:
            continue
        side = float(max(max(xs) - min(xs), max(ys) - min(ys)))
        scales.append(side / float(min(h, w)))
        frac = (max(xs) - min(xs)) * (max(ys) - min(ys)) / area
        if frac >= float(ANIMEGAN_FACE_HEAVY_FRAC):
            hi = max(hi, int(ANIMEGAN_SCENE_MAX_SIDE_FACE))
    if not scales:
        return base
    # Group / far: bump resolution so paprika has more pixels per face.
    if len(scales) >= 3 or (len(scales) >= 2 and max(scales) < 0.28):
        return max(base, group_hi, hi)
    if max(scales) >= 0.17 or any(
        (max(p[0] for p in lm.values()) - min(p[0] for p in lm.values()))
        * (max(p[1] for p in lm.values()) - min(p[1] for p in lm.values()))
        / area
        >= float(ANIMEGAN_FACE_HEAVY_FRAC)
        for lm in faces
        if lm
    ):
        return max(base, hi)
    if max(scales) < 0.17:
        return max(base, group_hi)
    return base
'''
    if old_scene in text:
        text = text.replace(old_scene, new_scene, 1)
        print("[ok] scene max side shot-aware")
    else:
        print("[warn] scene max side block not exact — continuing")

    # Expand deflate into full clarity pass — replace call site name
    if "repair_fullframe_faces" not in text:
        # Rename wrapper after deflate function
        marker = "def deflate_fullframe_face_chalk(styled: np.ndarray, source: np.ndarray) -> np.ndarray:"
        if marker not in text:
            raise SystemExit("deflate fn missing")
        # Append new function after deflate and change stylize to call repair
        repair_fn = '''

def repair_fullframe_faces(styled: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Global post-paprika face clarity by shot type — never pastes a face.

    Editor rules (any video):
      - Keep one full-frame cartoon (no oval sticker).
      - Side / three-quarter: lift charcoal mud + chalk + fringe.
      - Far / group: gentle midtone lift + light unsharp inside ovals only.
      - Close frontal: chalk + mild mud only.
    """
    try:
        from config.settings import FACE_FULLFRAME_CLARITY
        if not FACE_FULLFRAME_CLARITY:
            return deflate_fullframe_face_chalk(styled, source)
    except Exception:
        pass

    if styled is None or styled.size == 0:
        return styled
    try:
        from workers.face_cartoon_overlay import (
            _face_oval_mask,
            begin_frame,
            detect_all_faces,
        )
    except Exception:
        return styled
    try:
        begin_frame(source)
        faces = detect_all_faces(source)
    except Exception:
        faces = []
    if not faces:
        return styled

    # Shot classification from geometry only.
    scales = []
    yaws = []
    for lm in faces:
        xs = [p[0] for p in lm.values()]
        ys = [p[1] for p in lm.values()]
        if not xs:
            continue
        side = float(max(max(xs) - min(xs), max(ys) - min(ys)))
        scales.append(side / float(min(styled.shape[0], styled.shape[1])))
        yaws.append(abs(_estimate_face_yaw_deg(lm)))
    if not scales:
        return deflate_fullframe_face_chalk(styled, source)

    n = len(scales)
    max_scale = max(scales)
    group = n >= 3 or (n >= 2 and max_scale < 0.30)
    far_shot = max_scale < 0.18 or group
    side_shot = any(y >= 22.0 for y in yaws)

    # Always run chalk path first (also does side mud when yaw in band).
    # Temporarily widen side band by treating extreme yaw as side via estimator.
    out = deflate_fullframe_face_chalk(styled, source)

    h, w = out.shape[:2]
    for i, lm in enumerate(faces):
        yaw = yaws[i] if i < len(yaws) else 0.0
        scale = scales[i] if i < len(scales) else 0.0
        is_side = yaw >= 22.0
        is_far = scale < 0.18 or (group and scale < 0.28)
        expand = 1.14 if is_side else (1.08 if is_far else 1.10)
        try:
            from workers.face_prelift import profile_aware_oval_mask

            soft, hard = profile_aware_oval_mask(h, w, lm, expand=expand)
        except Exception:
            soft, hard = _face_oval_mask(h, w, lm, expand=expand)
        sel = hard > 127
        if int(sel.sum()) < 40:
            continue
        alpha = soft.astype(np.float32) / 255.0
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[:, :, 0]
        a = lab[:, :, 1]
        b = lab[:, :, 2]
        face_L = L[sel]
        med = float(np.percentile(face_L, 55))
        p30 = float(np.percentile(face_L, 30))

        # Universal mud lift — audit showed ~all faces muddy after paprika.
        mud_thr = 115.0 if (is_side or is_far) else 105.0
        mud = sel & (L < mud_thr)
        if mud.any():
            target = float(np.clip(med + (8.0 if is_far else 5.0), 118.0, 148.0))
            depth = np.clip((mud_thr - L) / 55.0, 0.0, 1.0) * alpha
            depth = depth * mud.astype(np.float32)
            depth = cv2.GaussianBlur(depth, (0, 0), 6.0 if is_side else 4.0)
            amt = 0.88 if is_side else (0.80 if is_far else 0.70)
            L = L * (1.0 - depth * amt) + target * (depth * amt)
            a = a + (133.0 - a) * depth * 0.30
            b = b + (137.0 - b) * depth * 0.32

        # Far/group: tiny unsharp inside oval so features don't vanish.
        if is_far or group:
            lab[:, :, 0] = np.clip(L, 0, 255)
            lab[:, :, 1] = np.clip(a, 0, 255)
            lab[:, :, 2] = np.clip(b, 0, 255)
            tmp = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
            blur = cv2.GaussianBlur(tmp, (0, 0), 1.2)
            sharp = cv2.addWeighted(tmp, 1.35, blur, -0.35, 0)
            a3 = alpha[..., None]
            out = np.clip(
                out.astype(np.float32) * (1.0 - a3) + sharp.astype(np.float32) * a3,
                0,
                255,
            ).astype(np.uint8)
            continue

        # Side close: extra midtone open if still crushed.
        if is_side and p30 < 100.0:
            lift = np.clip((105.0 - L) / 40.0, 0.0, 1.0) * alpha * 0.45
            L = np.clip(L + lift * 18.0, 0, 255)

        lab[:, :, 0] = np.clip(L, 0, 255)
        lab[:, :, 1] = np.clip(a, 0, 255)
        lab[:, :, 2] = np.clip(b, 0, 255)
        out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    return out

'''
        # Find end of deflate function — insert before _scene_max_side
        insert_at = text.find("\ndef _scene_max_side_for_frame(")
        if insert_at < 0:
            raise SystemExit("insert point missing")
        text = text[:insert_at] + repair_fn + text[insert_at:]
        text = text.replace(
            "out = deflate_fullframe_face_chalk(out, bgr)\n",
            "out = repair_fullframe_faces(out, bgr)\n",
            1,
        )
        # Widen side band inside deflate (tone-only): allow up to 90
        text = text.replace(
            "is_side = side_on and (max(18.0, yaw_min - 6.0) <= yaw <= yaw_max)",
            "is_side = side_on and (yaw >= max(18.0, yaw_min - 6.0))",
            1,
        )
        ae.write_text(text, encoding="utf-8")
        print("[ok] repair_fullframe_faces + wire")
    else:
        print("[skip] repair already present")
        ae.write_text(text, encoding="utf-8")

    # Milder CLAHE when many faces — adaptive prep
    text = ae.read_text(encoding="utf-8")
    if "_prepare_frame_for_animegan_scene_adaptive" not in text:
        # Hook stylize to lower CLAHE for group shots
        old_prep_call = None  # leave prep; scene res handles most
        print("[info] relying on higher group max_side + clarity pass")

    # env
    env = ROOT / ".env.example"
    et = env.read_text(encoding="utf-8")
    if "FACE_FULLFRAME_CLARITY" not in et:
        et = et.replace(
            "FACE_SIDE_FULLFRAME_FIX=true\n",
            "FACE_SIDE_FULLFRAME_FIX=true\nFACE_FULLFRAME_CLARITY=true\nANIMEGAN_SCENE_MAX_SIDE_GROUP=768\n",
            1,
        )
        env.write_text(et, encoding="utf-8")
        print("[ok] env example")
    local = ROOT / ".env"
    if local.is_file():
        raw = local.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        keys = {
            "FACE_FULLFRAME_CLARITY": "true",
            "ANIMEGAN_SCENE_MAX_SIDE_GROUP": "768",
            "ANIMEGAN_SCENE_MAX_SIDE_FACE": "704",
            "FULL_FRAME_CARTOON_ONLY": "true",
            "FACE_ENHANCE_ENABLED": "false",
        }
        seen = set()
        out_lines = []
        for line in lines:
            if "=" in line and not line.strip().startswith("#"):
                k = line.split("=", 1)[0].strip()
                if k in keys:
                    out_lines.append(f"{k}={keys[k]}")
                    seen.add(k)
                    continue
            out_lines.append(line)
        for k, v in keys.items():
            if k not in seen:
                out_lines.append(f"{k}={v}")
        local.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print("[ok] local .env clarity flags")

    print("done")


if __name__ == "__main__":
    main()
