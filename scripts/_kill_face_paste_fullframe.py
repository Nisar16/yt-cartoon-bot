"""Kill face paste/white-mask path; lock animegan2 to pure full-frame cartoon."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch_file(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        if new[:80] in text:
            print(f"[skip] {label}")
            return
        raise SystemExit(f"[fail] {label}: needle missing in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok] {label}")


def main() -> None:
    # --- settings: no paste by default; milder scene lighting ---
    settings = ROOT / "config" / "settings.py"
    t = settings.read_text(encoding="utf-8")

    replacements = [
        (
            'FACE_ENHANCE_ENABLED = os.getenv("FACE_ENHANCE_ENABLED", "true").lower() in ("1", "true", "yes")',
            'FACE_ENHANCE_ENABLED = os.getenv("FACE_ENHANCE_ENABLED", "false").lower() in ("1", "true", "yes")',
            "FACE_ENHANCE default false",
        ),
        (
            'ANIMEGAN_SCENE_CLAHE = float(os.getenv("ANIMEGAN_SCENE_CLAHE", "2.0"))\n'
            'ANIMEGAN_SCENE_GAMMA = float(os.getenv("ANIMEGAN_SCENE_GAMMA", "1.15"))',
            'ANIMEGAN_SCENE_CLAHE = float(os.getenv("ANIMEGAN_SCENE_CLAHE", "0.9"))\n'
            'ANIMEGAN_SCENE_GAMMA = float(os.getenv("ANIMEGAN_SCENE_GAMMA", "1.05"))',
            "milder scene CLAHE/gamma",
        ),
        (
            'FACE_SIDE_PROFILE_ENABLED = os.getenv("FACE_SIDE_PROFILE_ENABLED", "true").lower() in (\n'
            '    "1",\n'
            '    "true",\n'
            '    "yes",\n'
            ')\n',
            'FACE_SIDE_PROFILE_ENABLED = os.getenv("FACE_SIDE_PROFILE_ENABLED", "false").lower() in (\n'
            '    "1",\n'
            '    "true",\n'
            '    "yes",\n'
            ')\n',
            "side paste fixture off",
        ),
    ]
    for old, new, label in replacements:
        if old not in t:
            print(f"[warn] missing for {label}")
            continue
        t = t.replace(old, new, 1)
        print(f"[ok] {label}")

    # Force-document full-frame mode
    if "FULL_FRAME_CARTOON_ONLY" not in t:
        needle = (
            "# animegan2: full-frame paprika owns the face; crop paste is opt-in only.\n"
            "ANIMEGAN2_FACE_CROP_ENABLED = os.getenv(\"ANIMEGAN2_FACE_CROP_ENABLED\", \"false\").lower() in (\n"
        )
        insert = (
            "# PURE full-frame cartoon (no face oval paste). White hovering masks came from\n"
            "# crop-paste / restore layers — keep these false for a single animated look.\n"
            "FULL_FRAME_CARTOON_ONLY = os.getenv(\"FULL_FRAME_CARTOON_ONLY\", \"true\").lower() in (\n"
            "    \"1\",\n"
            "    \"true\",\n"
            "    \"yes\",\n"
            ")\n"
            "# animegan2: full-frame paprika owns the face; crop paste is opt-in only.\n"
            "ANIMEGAN2_FACE_CROP_ENABLED = os.getenv(\"ANIMEGAN2_FACE_CROP_ENABLED\", \"false\").lower() in (\n"
        )
        if needle in t:
            t = t.replace(needle, insert, 1)
            print("[ok] FULL_FRAME_CARTOON_ONLY")
        else:
            print("[warn] FULL_FRAME_CARTOON_ONLY needle missing")

    settings.write_text(t, encoding="utf-8")

    # --- face_enhance: honor full-frame-only hard gate ---
    fe = ROOT / "workers" / "face_enhance.py"
    ft = fe.read_text(encoding="utf-8")
    old_gate = """    if not FACE_ENHANCE_ENABLED:
        return canvas

    _ensure_side_profile_hooks()

    backend_key = (backend or "").strip().lower()
    animegan2_crop = True
    if backend_key == "animegan2":
        try:
            from config.settings import ANIMEGAN2_FACE_CROP_ENABLED

            animegan2_crop = bool(ANIMEGAN2_FACE_CROP_ENABLED)
        except Exception:
            animegan2_crop = False
"""
    new_gate = """    if not FACE_ENHANCE_ENABLED:
        return canvas

    # Hard gate: one full-frame cartoon for the whole person — never a second
    # oval/face layer (root cause of the white hovering mask).
    try:
        from config.settings import FULL_FRAME_CARTOON_ONLY

        if FULL_FRAME_CARTOON_ONLY:
            _announce_engine("full-frame-only")
            return canvas
    except Exception:
        pass

    _ensure_side_profile_hooks()

    backend_key = (backend or "").strip().lower()
    animegan2_crop = True
    if backend_key == "animegan2":
        try:
            from config.settings import ANIMEGAN2_FACE_CROP_ENABLED

            animegan2_crop = bool(ANIMEGAN2_FACE_CROP_ENABLED)
        except Exception:
            animegan2_crop = False
        # Never paste on animegan2 unless crop is explicitly enabled AND
        # full-frame-only is off (handled above).
        if not animegan2_crop:
            _announce_engine("animegan-scene-skip")
            return canvas
"""
    if old_gate in ft:
        ft = ft.replace(old_gate, new_gate, 1)
        print("[ok] face_enhance full-frame hard gate")
    else:
        print("[warn] face_enhance gate block missing — trying simpler insert")
        simple_old = "    if not FACE_ENHANCE_ENABLED:\n        return canvas\n"
        simple_new = (
            "    if not FACE_ENHANCE_ENABLED:\n"
            "        return canvas\n\n"
            "    try:\n"
            "        from config.settings import FULL_FRAME_CARTOON_ONLY\n\n"
            "        if FULL_FRAME_CARTOON_ONLY:\n"
            "            _announce_engine(\"full-frame-only\")\n"
            "            return canvas\n"
            "    except Exception:\n"
            "        pass\n"
        )
        if simple_old in ft:
            ft = ft.replace(simple_old, simple_new, 1)
            print("[ok] face_enhance simple full-frame gate")

    # Remove side_only paste when crop off — that path created masks too.
    old_side = """    # animegan2 with crop off: still run the global side-profile fixture;
    # frontals stay on full-frame paprika (avoids grey sticker pastes).
    side_only = backend_key == "animegan2" and not animegan2_crop
    if side_only:
        faces = [lm for lm in faces if _is_side_profile_yaw(_face_yaw_deg(lm))]
        if not faces:
            _announce_engine("animegan-scene-skip")
            return canvas

    params = _BACKEND_PARAMS.get((backend or "").strip().lower(), _BACKEND_PARAMS["toon"])
"""
    new_side = """    side_only = False

    params = _BACKEND_PARAMS.get((backend or "").strip().lower(), _BACKEND_PARAMS["toon"])
"""
    if old_side in ft:
        ft = ft.replace(old_side, new_side, 1)
        print("[ok] removed side-only paste bypass")
    else:
        print("[warn] side_only block not found (may already be gone)")

    fe.write_text(ft, encoding="utf-8")

    # --- animegan: use higher scene res when faces present (no paste) ---
    ae = ROOT / "workers" / "animegan_engine.py"
    at = ae.read_text(encoding="utf-8")
    if "_scene_max_side_for_frame" not in at:
        # inject helper + use in stylize
        helper = '''
def _scene_max_side_for_frame(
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
        marker = "def stylize_full_frame(\n"
        if marker in at:
            at = at.replace(marker, helper + marker, 1)
            print("[ok] injected _scene_max_side_for_frame")
        else:
            print("[warn] stylize_full_frame marker missing")

    # Patch FrameStylist.stylize to detect faces lightly and pick max_side
    old_stylize = """    def stylize(self, bgr: np.ndarray, *, apply_face_enhance: bool = True) -> np.ndarray:
"""
    # Find the method body start - read current
    if "max_side = _scene_max_side_for_frame" not in at:
        # Replace cached call pattern inside stylize
        old_cached = "            out = stylize_full_frame_cached(bgr, self.model, self.device)\n"
        new_cached = (
            "            try:\n"
            "                from workers.face_cartoon_overlay import begin_frame, detect_all_faces\n\n"
            "                begin_frame(bgr)\n"
            "                faces = detect_all_faces(bgr)\n"
            "            except Exception:\n"
            "                faces = []\n"
            "            max_side = _scene_max_side_for_frame(bgr, faces)\n"
            "            out = stylize_full_frame_cached(bgr, self.model, self.device, max_side=max_side)\n"
        )
        if old_cached in at:
            at = at.replace(old_cached, new_cached, 1)
            print("[ok] stylize uses face-aware max_side")
        else:
            # try without extra spaces
            print("[warn] cached stylize line not found exactly")
            # show nearby
            idx = at.find("stylize_full_frame_cached(bgr")
            print("idx", idx)

    ae.write_text(at, encoding="utf-8")

    # --- .env.example: lock no-paste defaults ---
    env = ROOT / ".env.example"
    et = env.read_text(encoding="utf-8")
    et2 = et
    swaps = {
        "FACE_RESTORE_ENABLED=true": "FACE_RESTORE_ENABLED=false",
        "ANIMEGAN2_FACE_CROP_ENABLED=true": "ANIMEGAN2_FACE_CROP_ENABLED=false",
        "FACE_SIDE_PROFILE_ENABLED=true": "FACE_SIDE_PROFILE_ENABLED=false",
    }
    for a, b in swaps.items():
        if a in et2:
            et2 = et2.replace(a, b)
            print(f"[ok] env {b}")
    if "FULL_FRAME_CARTOON_ONLY=" not in et2:
        et2 = et2.replace(
            "ANIMEGAN2_FACE_CROP_ENABLED=false\n",
            "FULL_FRAME_CARTOON_ONLY=true\nANIMEGAN2_FACE_CROP_ENABLED=false\nFACE_ENHANCE_ENABLED=false\n",
            1,
        )
        print("[ok] env FULL_FRAME_CARTOON_ONLY")
    if "FACE_ENHANCE_ENABLED=" not in et and "FACE_ENHANCE_ENABLED=" not in et2:
        pass
    env.write_text(et2, encoding="utf-8")

    # Force-disable paste in any local .env without printing secrets
    local_env = ROOT / ".env"
    if local_env.is_file():
        raw = local_env.read_text(encoding="utf-8", errors="replace")
        changed = False
        lines = []
        keys = {
            "FACE_ENHANCE_ENABLED": "false",
            "ANIMEGAN2_FACE_CROP_ENABLED": "false",
            "FACE_RESTORE_ENABLED": "false",
            "FACE_SIDE_PROFILE_ENABLED": "false",
            "FULL_FRAME_CARTOON_ONLY": "true",
        }
        seen = set()
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                lines.append(line)
                continue
            key = stripped.split("=", 1)[0].strip()
            if key in keys:
                lines.append(f"{key}={keys[key]}")
                seen.add(key)
                changed = True
            else:
                lines.append(line)
        for key, val in keys.items():
            if key not in seen:
                lines.append(f"{key}={val}")
                changed = True
        if changed:
            local_env.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print("[ok] updated local .env paste flags (values only, no secrets printed)")
        else:
            print("[skip] local .env already ok")
    else:
        print("[skip] no local .env")

    print("done")


if __name__ == "__main__":
    main()
