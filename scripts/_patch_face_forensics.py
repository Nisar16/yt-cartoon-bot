"""One-shot patch for side-profile + lighting forensic fixes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ANIME_OLD = '''def _prepare_frame_for_animegan_scene(
    bgr: np.ndarray,
    *,
    clahe_clip: float | None = None,
    gamma: float | None = None,
) -> np.ndarray:
    """Lighting flatten + mild midtone lift before paprika / face feed.

    Podcast studio shadows often read as black ink after AnimeGAN; CLAHE on L
    plus gamma>1 lifts midtones without blowing highlights.
    """
    try:
        from config.settings import ANIMEGAN_SCENE_CLAHE, ANIMEGAN_SCENE_GAMMA

        if clahe_clip is None:
            clahe_clip = float(ANIMEGAN_SCENE_CLAHE)
        if gamma is None:
            gamma = float(ANIMEGAN_SCENE_GAMMA)
    except Exception:
        if clahe_clip is None:
            clahe_clip = 2.0
        if gamma is None:
            gamma = 1.15

    out = bgr
    if clahe_clip is not None and float(clahe_clip) > 0:
        global _scene_clahe_clip, _scene_clahe
        clip = float(clahe_clip)
        if _scene_clahe is None or _scene_clahe_clip != clip:
            _scene_clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
            _scene_clahe_clip = clip
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = _scene_clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    g = float(gamma or 1.0)
    if abs(g - 1.0) > 0.02:
        inv = 1.0 / max(0.05, g)
        table = np.array(
            [((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8
        )
        out = cv2.LUT(out, table)
    return out


def stylize_full_frame(
'''

ANIME_NEW = '''def _prepare_frame_for_animegan_scene(
    bgr: np.ndarray,
    *,
    clahe_clip: float | None = None,
    gamma: float | None = None,
) -> np.ndarray:
    """Mild global lighting + optional face-region shadow lift before paprika.

    Heavy full-frame CLAHE washes walls while cheek shadows stay harsh.
    Prefer FACE_REGION_PRELIFT for faces; keep scene CLAHE low.
    """
    try:
        from config.settings import ANIMEGAN_SCENE_CLAHE, ANIMEGAN_SCENE_GAMMA

        if clahe_clip is None:
            clahe_clip = float(ANIMEGAN_SCENE_CLAHE)
        if gamma is None:
            gamma = float(ANIMEGAN_SCENE_GAMMA)
    except Exception:
        if clahe_clip is None:
            clahe_clip = 0.9
        if gamma is None:
            gamma = 1.05

    out = bgr
    if clahe_clip is not None and float(clahe_clip) > 0:
        global _scene_clahe_clip, _scene_clahe
        clip = float(clahe_clip)
        if _scene_clahe is None or _scene_clahe_clip != clip:
            _scene_clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
            _scene_clahe_clip = clip
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = _scene_clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    g = float(gamma or 1.0)
    if abs(g - 1.0) > 0.02:
        inv = 1.0 / max(0.05, g)
        table = np.array(
            [((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8
        )
        out = cv2.LUT(out, table)

    try:
        from config.settings import FACE_REGION_PRELIFT

        if FACE_REGION_PRELIFT:
            out = _prelift_face_regions(out)
    except Exception:
        pass
    return out


def _prelift_face_regions(bgr: np.ndarray) -> np.ndarray:
    """Apply fix_face_lighting inside soft face ovals on the full frame."""
    try:
        from workers.face_cartoon_overlay import _face_oval_mask, detect_all_faces
        from workers.face_restore import fix_face_lighting
    except Exception:
        return bgr

    faces = detect_all_faces(bgr)
    if not faces:
        return bgr

    h, w = bgr.shape[:2]
    out = bgr.copy()
    for lm in faces:
        soft, hard = _face_oval_mask(h, w, lm, expand=1.12)
        if hard.max() == 0:
            continue
        ys, xs = np.where(hard > 0)
        if len(xs) < 40:
            continue
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        pad_x = int((x2 - x1) * 0.12)
        pad_y = int((y2 - y1) * 0.15)
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = out[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        lifted = fix_face_lighting(crop)
        mask = soft[y1:y2, x1:x2].astype(np.float32) / 255.0
        if mask.shape[:2] != lifted.shape[:2]:
            continue
        a3 = mask[..., None]
        blended = (
            crop.astype(np.float32) * (1.0 - a3)
            + lifted.astype(np.float32) * a3
        )
        out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def stylize_full_frame(
'''

OVAL_OLD = '''def _face_oval_mask(
    h: int, w: int, lm: dict[int, tuple[int, int]], expand: float = 1.08
) -> tuple[np.ndarray, np.ndarray]:
    oval = _face_oval_points(lm)
    hard = np.zeros((h, w), dtype=np.uint8)
    soft = np.zeros((h, w), dtype=np.uint8)
    if oval is None:
        return soft, hard
    cx = int(oval[:, 0].mean())
    cy = int(oval[:, 1].mean())
    scaled = oval.copy().astype(np.float32)
    scaled[:, 0] = cx + (scaled[:, 0] - cx) * expand
    scaled[:, 1] = cy + (scaled[:, 1] - cy) * expand
    cv2.fillConvexPoly(hard, scaled.astype(np.int32), 255)
    soft = cv2.GaussianBlur(hard, (0, 0), 4.0)
    return soft, hard
'''

OVAL_NEW = '''def _face_oval_mask(
    h: int, w: int, lm: dict[int, tuple[int, int]], expand: float = 1.08
) -> tuple[np.ndarray, np.ndarray]:
    """Landmark oval with side-profile bias toward the back of the head."""
    oval = _face_oval_points(lm)
    hard = np.zeros((h, w), dtype=np.uint8)
    soft = np.zeros((h, w), dtype=np.uint8)
    if oval is None:
        return soft, hard
    cx = float(oval[:, 0].mean())
    cy = float(oval[:, 1].mean())

    try:
        from config.settings import FACE_PROFILE_EXPAND

        profile_expand = float(FACE_PROFILE_EXPAND)
    except Exception:
        profile_expand = 0.22

    nose = lm.get(4) or lm.get(1)
    l_ear, r_ear = lm.get(234), lm.get(454)
    if nose and l_ear and r_ear and profile_expand > 0:
        left_dist = abs(float(nose[0]) - float(l_ear[0]))
        right_dist = abs(float(nose[0]) - float(r_ear[0]))
        face_w = max(float(oval[:, 0].max() - oval[:, 0].min()), 1.0)
        if left_dist / (right_dist + 1e-6) > 2.2:
            # Looking right -> expand left (back of head / ear / headphones)
            cx -= face_w * profile_expand * 0.55
            expand = float(expand) + profile_expand * 0.35
        elif right_dist / (left_dist + 1e-6) > 2.2:
            cx += face_w * profile_expand * 0.55
            expand = float(expand) + profile_expand * 0.35

    scaled = oval.copy().astype(np.float32)
    scaled[:, 0] = cx + (scaled[:, 0] - cx) * expand
    scaled[:, 1] = cy + (scaled[:, 1] - cy) * expand
    face_h = float(oval[:, 1].max() - oval[:, 1].min())
    scaled[:, 1] = np.where(
        scaled[:, 1] < cy,
        scaled[:, 1] - face_h * 0.08,
        scaled[:, 1] + face_h * 0.04,
    )
    pts = np.clip(scaled, [0, 0], [w - 1, h - 1]).astype(np.int32)
    cv2.fillConvexPoly(hard, pts, 255)
    soft = cv2.GaussianBlur(hard, (0, 0), 4.0)
    return soft, hard
'''

ENV_SNIP = '''# Lift dark podcast shadows before AnimeGAN (full-frame). CLAHE=0 disables.
ANIMEGAN_SCENE_CLAHE=2.0
ANIMEGAN_SCENE_GAMMA=1.15
'''

ENV_NEW = '''# Mild global scene lift (heavy CLAHE washes walls). Face lift is separate.
ANIMEGAN_SCENE_CLAHE=0.9
ANIMEGAN_SCENE_GAMMA=1.05
FACE_REGION_PRELIFT=true
'''


def patch(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new.strip()[:80] in text and old not in text:
        print(f"[skip] {label} already patched")
        return
    if old not in text:
        raise SystemExit(f"[fail] {label}: old block not found in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok] {label}")


def main() -> None:
    patch(ROOT / "workers" / "animegan_engine.py", ANIME_OLD, ANIME_NEW, "animegan scene prep")
    patch(ROOT / "workers" / "face_cartoon_overlay.py", OVAL_OLD, OVAL_NEW, "oval profile expand")
    env = ROOT / ".env.example"
    if env.exists():
        t = env.read_text(encoding="utf-8")
        if "FACE_REGION_PRELIFT" not in t and ENV_SNIP in t:
            env.write_text(t.replace(ENV_SNIP, ENV_NEW, 1), encoding="utf-8")
            print("[ok] .env.example lighting defaults")
        elif "FACE_SHADOW_LIFT" not in t:
            # append missing knobs near face lighting section
            extra = (
                "\nFACE_SHADOW_LIFT=true\n"
                "FACE_SHADOW_THRESH=70\n"
                "FACE_PROFILE_EXPAND=0.22\n"
                "FACE_REGION_PRELIFT=true\n"
                "FACE_LIGHTING_CLAHE=3.5\n"
                "FACE_LIGHTING_GAMMA=1.25\n"
            )
            if "FACE_LIGHTING_FIX=true" in t and "FACE_SHADOW_LIFT" not in t:
                t = t.replace(
                    "FACE_LIGHTING_CLAHE=2.0\nFACE_LIGHTING_GAMMA=1.2\n",
                    "FACE_LIGHTING_CLAHE=3.5\nFACE_LIGHTING_GAMMA=1.25\n"
                    "FACE_SHADOW_LIFT=true\nFACE_SHADOW_THRESH=70\n"
                    "FACE_PROFILE_EXPAND=0.22\n",
                )
                if "FACE_REGION_PRELIFT" not in t:
                    t = t.replace(
                        "ANIMEGAN_SCENE_CLAHE=2.0\nANIMEGAN_SCENE_GAMMA=1.15\n",
                        ENV_NEW,
                    )
                env.write_text(t, encoding="utf-8")
                print("[ok] .env.example face knobs")
            else:
                print("[info] .env.example left as-is")
        else:
            print("[skip] .env.example already has new knobs")
    print("done")


if __name__ == "__main__":
    main()
