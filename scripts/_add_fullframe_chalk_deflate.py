"""Add full-frame chalk deflate (no paste) after paprika stylize."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "workers" / "animegan_engine.py"
text = path.read_text(encoding="utf-8")

if "deflate_fullframe_face_chalk" in text:
    print("[skip] chalk helper exists")
else:
    helper = '''
def deflate_fullframe_face_chalk(styled: np.ndarray, source: np.ndarray) -> np.ndarray:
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
    marker = "def _scene_max_side_for_frame(\n"
    if marker not in text:
        raise SystemExit("insert marker missing")
    text = text.replace(marker, helper + marker, 1)
    print("[ok] chalk helper")

old = "            out = stylize_full_frame_cached(bgr, self.model, self.device, max_side=max_side)\n"
new = (
    "            out = stylize_full_frame_cached(bgr, self.model, self.device, max_side=max_side)\n"
    "            out = deflate_fullframe_face_chalk(out, bgr)\n"
)
if "deflate_fullframe_face_chalk(out, bgr)" in text:
    print("[skip] chalk already wired")
elif old in text:
    text = text.replace(old, new, 1)
    print("[ok] chalk wired into stylize")
else:
    raise SystemExit("stylize wire missing")

path.write_text(text, encoding="utf-8")

# Soften prelift default — blown highlights feed chalk into paprika
sp = ROOT / "config" / "settings.py"
st = sp.read_text(encoding="utf-8")
oldp = 'FACE_REGION_PRELIFT = os.getenv("FACE_REGION_PRELIFT", "true").lower() in ('
newp = 'FACE_REGION_PRELIFT = os.getenv("FACE_REGION_PRELIFT", "false").lower() in ('
if oldp in st:
    sp.write_text(st.replace(oldp, newp, 1), encoding="utf-8")
    print("[ok] FACE_REGION_PRELIFT default false")
else:
    print("[skip] prelift default")

# .env.example
env = ROOT / ".env.example"
et = env.read_text(encoding="utf-8")
if "FACE_REGION_PRELIFT=true" in et:
    et = et.replace("FACE_REGION_PRELIFT=true", "FACE_REGION_PRELIFT=false", 1)
    env.write_text(et, encoding="utf-8")
    print("[ok] env prelift false")

local = ROOT / ".env"
if local.is_file():
    raw = local.read_text(encoding="utf-8", errors="replace")
    lines = []
    found = False
    for line in raw.splitlines():
        if line.strip().startswith("FACE_REGION_PRELIFT="):
            lines.append("FACE_REGION_PRELIFT=false")
            found = True
        else:
            lines.append(line)
    if not found:
        lines.append("FACE_REGION_PRELIFT=false")
    local.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[ok] local .env prelift false")

print("done")
