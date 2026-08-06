"""Strengthen full-frame side-profile chalk/mud repair (no face paste)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "workers" / "animegan_engine.py"
text = path.read_text(encoding="utf-8")

old = '''def deflate_fullframe_face_chalk(styled: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Tone-correct chalk-white face blobs in full-frame paprika (no paste).

    Paprika posterizes bright cheeks into flat white polygons that read as a
    hovering mask. Soft-pull those pixels toward local skin midtones inside
    landmark ovals — same cartoon pixels, no second face layer.
    """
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

    out = styled
    h, w = out.shape[:2]
    for lm in faces:
        try:
            from workers.face_prelift import profile_aware_oval_mask

            soft, hard = profile_aware_oval_mask(h, w, lm, expand=1.12)
        except Exception:
            soft, hard = _face_oval_mask(h, w, lm, expand=1.12)
        sel = hard > 127
        if int(sel.sum()) < 60:
            continue
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[:, :, 0]
        a = lab[:, :, 1]
        b = lab[:, :, 2]
        face_L = L[sel]
        med = float(np.percentile(face_L, 55))
        p90 = float(np.percentile(face_L, 90))
        chroma = np.hypot(a - 128.0, b - 128.0)
        face_chroma = float(np.median(chroma[sel]))
        chalk = sel & (L > max(155.0, med + 22.0)) & (
            chroma < max(18.0, face_chroma * 0.85)
        )
        if not chalk.any() and p90 > 170:
            chalk = sel & (L > max(165.0, p90 - 8.0))
        if not chalk.any():
            continue
        alpha = soft.astype(np.float32) / 255.0
        pull = np.clip((L - (med + 12.0)) / 40.0, 0.0, 1.0) * alpha
        pull = pull * chalk.astype(np.float32)
        target = float(np.clip(med + 8.0, 110.0, 150.0))
        L2 = L * (1.0 - pull * 0.85) + target * (pull * 0.85)
        a2 = a + (134.0 - a) * pull * 0.35
        b2 = b + (138.0 - b) * pull * 0.35
        lab[:, :, 0] = np.clip(L2, 0, 255)
        lab[:, :, 1] = np.clip(a2, 0, 255)
        lab[:, :, 2] = np.clip(b2, 0, 255)
        out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out
'''

new = '''def _estimate_face_yaw_deg(lm: dict) -> float:
    """Rough yaw from nose vs ears — geometry only, any video."""
    import math

    nose = lm.get(1) or lm.get(4)
    l_ear, r_ear = lm.get(234), lm.get(454)
    if None in (nose, l_ear, r_ear):
        return 0.0
    face_w = abs(float(r_ear[0]) - float(l_ear[0]))
    if face_w < 1.0:
        return 0.0
    mid_x = (float(l_ear[0]) + float(r_ear[0])) / 2.0
    ratio = (float(nose[0]) - mid_x) / (face_w / 2.0)
    return math.degrees(math.asin(max(-1.0, min(1.0, ratio))))


def _side_fullframe_fix_enabled() -> tuple[bool, float, float]:
    """No-paste side fix knobs. Separate from the old crop-paste side path."""
    try:
        from config.settings import (
            FACE_SIDE_FULLFRAME_FIX,
            FACE_SIDE_MAX_YAW,
            FACE_SIDE_MIN_YAW,
        )

        return (
            bool(FACE_SIDE_FULLFRAME_FIX),
            float(FACE_SIDE_MIN_YAW),
            float(FACE_SIDE_MAX_YAW),
        )
    except Exception:
        return True, 28.0, 56.0


def deflate_fullframe_face_chalk(styled: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Tone-correct chalk + side-profile mud in full-frame paprika (no paste).

    Same cartoon pixels only — never pastes a second face layer. On angled
    heads (yaw band) uses a stronger chalk/mud pull inside a profile-aware oval.
    """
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

    side_on, yaw_min, yaw_max = _side_fullframe_fix_enabled()
    out = styled
    h, w = out.shape[:2]
    for lm in faces:
        yaw = abs(_estimate_face_yaw_deg(lm))
        is_side = side_on and (yaw_min <= yaw <= yaw_max)
        expand = 1.16 if is_side else 1.10
        try:
            from workers.face_prelift import profile_aware_oval_mask

            soft, hard = profile_aware_oval_mask(h, w, lm, expand=expand)
        except Exception:
            soft, hard = _face_oval_mask(h, w, lm, expand=expand)
        sel = hard > 127
        if int(sel.sum()) < 60:
            continue

        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[:, :, 0]
        a = lab[:, :, 1]
        b = lab[:, :, 2]
        face_L = L[sel]
        med = float(np.percentile(face_L, 55))
        p25 = float(np.percentile(face_L, 25))
        p90 = float(np.percentile(face_L, 90))
        chroma = np.hypot(a - 128.0, b - 128.0)
        face_chroma = float(np.median(chroma[sel]))
        alpha = soft.astype(np.float32) / 255.0

        # --- chalk / white polygon pull (stronger on side profiles) ---
        chalk_thr = max(148.0 if is_side else 155.0, med + (16.0 if is_side else 22.0))
        chalk = sel & (L > chalk_thr) & (chroma < max(20.0, face_chroma * 0.90))
        if not chalk.any() and p90 > (160.0 if is_side else 170.0):
            chalk = sel & (L > max(158.0, p90 - 10.0))
        chalk_amt = 0.92 if is_side else 0.85
        if chalk.any():
            pull = np.clip((L - (med + 10.0)) / 36.0, 0.0, 1.0) * alpha
            pull = pull * chalk.astype(np.float32)
            target = float(np.clip(med + (6.0 if is_side else 8.0), 108.0, 148.0))
            L = L * (1.0 - pull * chalk_amt) + target * (pull * chalk_amt)
            a = a + (134.0 - a) * pull * (0.45 if is_side else 0.35)
            b = b + (138.0 - b) * pull * (0.45 if is_side else 0.35)

        # --- charcoal / muddy cheek lift (side profiles mainly) ---
        if is_side or p25 < 95.0:
            mud_thr = 108.0 if is_side else 95.0
            mud = sel & (L < mud_thr)
            if mud.any():
                mud_target = float(np.clip(med + (4.0 if is_side else 2.0), 112.0, 142.0))
                depth = np.clip((mud_thr - L) / 50.0, 0.0, 1.0) * alpha
                depth = depth * mud.astype(np.float32)
                depth = cv2.GaussianBlur(depth, (0, 0), 5.0 if is_side else 3.5)
                amt = 0.78 if is_side else 0.55
                L = L * (1.0 - depth * amt) + mud_target * (depth * amt)
                # keep a bit of warm chroma so lifted mud doesn't go grey
                a = a + (132.0 - a) * depth * 0.25
                b = b + (136.0 - b) * depth * 0.28

        # --- mild edge halo kill on side silhouettes (white fringe) ---
        if is_side:
            edge = cv2.morphologyEx(hard, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
            fringe = (edge > 0) & (L > 170.0) & (chroma < 22.0)
            if fringe.any():
                ring = alpha * fringe.astype(np.float32) * 0.65
                L = L * (1.0 - ring) + med * ring

        lab[:, :, 0] = np.clip(L, 0, 255)
        lab[:, :, 1] = np.clip(a, 0, 255)
        lab[:, :, 2] = np.clip(b, 0, 255)
        out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out
'''

if "FACE_SIDE_FULLFRAME_FIX" in text and "_estimate_face_yaw_deg" in text:
    print("[skip] side fullframe fix already present")
else:
    if old not in text:
        raise SystemExit("old deflate block missing")
    text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    print("[ok] side fullframe chalk/mud repair")

# settings
sp = ROOT / "config" / "settings.py"
st = sp.read_text(encoding="utf-8")
if "FACE_SIDE_FULLFRAME_FIX" not in st:
    needle = (
        "FACE_SIDE_PROFILE_ENABLED = os.getenv(\"FACE_SIDE_PROFILE_ENABLED\", \"false\").lower() in (\n"
        "    \"1\",\n"
        "    \"true\",\n"
        "    \"yes\",\n"
        ")\n"
    )
    insert = needle + (
        "# No-paste side-profile repair inside full-frame paprika (chalk/mud only).\n"
        "FACE_SIDE_FULLFRAME_FIX = os.getenv(\"FACE_SIDE_FULLFRAME_FIX\", \"true\").lower() in (\n"
        "    \"1\",\n"
        "    \"true\",\n"
        "    \"yes\",\n"
        ")\n"
    )
    if needle not in st:
        raise SystemExit("settings needle missing")
    sp.write_text(st.replace(needle, insert, 1), encoding="utf-8")
    print("[ok] FACE_SIDE_FULLFRAME_FIX setting")
else:
    print("[skip] settings")

# env example
env = ROOT / ".env.example"
et = env.read_text(encoding="utf-8")
if "FACE_SIDE_FULLFRAME_FIX" not in et:
    et = et.replace(
        "FACE_SIDE_PROFILE_ENABLED=false\n",
        "FACE_SIDE_PROFILE_ENABLED=false\nFACE_SIDE_FULLFRAME_FIX=true\n",
        1,
    )
    env.write_text(et, encoding="utf-8")
    print("[ok] .env.example")

local = ROOT / ".env"
if local.is_file():
    raw = local.read_text(encoding="utf-8", errors="replace")
    lines = []
    found = False
    for line in raw.splitlines():
        if line.strip().startswith("FACE_SIDE_FULLFRAME_FIX="):
            lines.append("FACE_SIDE_FULLFRAME_FIX=true")
            found = True
        else:
            lines.append(line)
    if not found:
        lines.append("FACE_SIDE_FULLFRAME_FIX=true")
    local.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[ok] local .env")

print("done")
