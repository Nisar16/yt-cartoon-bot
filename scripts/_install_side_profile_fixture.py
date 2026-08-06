"""Install global side-profile face fixture (content-agnostic, yaw-based)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _replace(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise SystemExit(f"[fail] {label}: needle missing in {path.name}")
    if new.strip() in text and old not in text:
        print(f"[skip] {label}")
        return
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok] {label}")


def patch_settings() -> None:
    path = ROOT / "config" / "settings.py"
    text = path.read_text(encoding="utf-8")
    if "FACE_SIDE_PROFILE_ENABLED" in text and "FACE_PROFILE_EXPAND" in text:
        print("[skip] settings side-profile knobs")
        return
    needle = "FACE_REGION_PRELIFT = os.getenv(\"FACE_REGION_PRELIFT\", \"true\").lower() in (\n    \"1\",\n    \"true\",\n    \"yes\",\n)\n"
    insert = needle + (
        "# Side-profile oval bias (ear/back-of-head) — landmark-geometry only.\n"
        "FACE_PROFILE_EXPAND = float(os.getenv(\"FACE_PROFILE_EXPAND\", \"0.22\"))\n"
        "# Global side-profile fixture: safe paprika path for angled heads\n"
        "# (no frontal restore / DCT-Net / face_paint). Off disables the path.\n"
        "FACE_SIDE_PROFILE_ENABLED = os.getenv(\"FACE_SIDE_PROFILE_ENABLED\", \"true\").lower() in (\n"
        "    \"1\",\n"
        "    \"true\",\n"
        "    \"yes\",\n"
        ")\n"
        "# Yaw bands (degrees): side path between MIN..MAX; beyond MAX skip enhance.\n"
        "FACE_SIDE_MIN_YAW = float(os.getenv(\"FACE_SIDE_MIN_YAW\", \"28\"))\n"
        "FACE_SIDE_MAX_YAW = float(os.getenv(\"FACE_SIDE_MAX_YAW\", \"56\"))\n"
        "FACE_SIDE_STRENGTH = float(os.getenv(\"FACE_SIDE_STRENGTH\", \"0.78\"))\n"
    )
    if needle not in text:
        raise SystemExit("settings needle missing")
    path.write_text(text.replace(needle, insert, 1), encoding="utf-8")
    print("[ok] settings side-profile knobs")


def patch_face_enhance_constants() -> None:
    path = ROOT / "workers" / "face_enhance.py"
    old = """# Audience forensic: crop-paste on far / strong side faces reads as muddy
# stickers. Prefer full-frame scene stylize below these gates.
_FACE_ENHANCE_MIN_SCALE = 0.17
_FACE_ENHANCE_MAX_YAW = 40.0
_FACE_RESTORE_MAX_YAW = 28.0
_FACE_GROUP_WIDE_SCALE = 0.28
"""
    new = """# Audience forensic gates (geometry only — not content-specific).
# Far faces stay on scene stylize. Side profiles use a dedicated safe path
# up to FACE_SIDE_MAX_YAW; extreme profiles beyond that still skip.
_FACE_ENHANCE_MIN_SCALE = 0.17
_FACE_SIDE_MIN_YAW = 28.0
_FACE_ENHANCE_MAX_YAW = 56.0
_FACE_RESTORE_MAX_YAW = 28.0
_FACE_GROUP_WIDE_SCALE = 0.28
_FACE_SIDE_STRENGTH = 0.78
_SIDE_PROFILE_HOOKS_READY = False
"""
    _replace(path, old, new, "face_enhance constants")


def patch_face_enhance_side_fn() -> None:
    path = ROOT / "workers" / "face_enhance.py"
    text = path.read_text(encoding="utf-8")
    if "_stylize_side_profile_face" in text:
        print("[skip] side profile fn")
        return
    marker = "def _stylize_face_paprika_scene_unified(\n"
    if marker not in text:
        raise SystemExit("paprika marker missing")
    fn = '''def _side_profile_settings() -> tuple[bool, float, float, float]:
    """Load global side-profile knobs; fall back to geometry defaults."""
    try:
        from config.settings import (
            FACE_SIDE_MAX_YAW,
            FACE_SIDE_MIN_YAW,
            FACE_SIDE_PROFILE_ENABLED,
            FACE_SIDE_STRENGTH,
        )

        return (
            bool(FACE_SIDE_PROFILE_ENABLED),
            float(FACE_SIDE_MIN_YAW),
            float(FACE_SIDE_MAX_YAW),
            float(np.clip(FACE_SIDE_STRENGTH, 0.35, 1.0)),
        )
    except Exception:
        return True, _FACE_SIDE_MIN_YAW, _FACE_ENHANCE_MAX_YAW, _FACE_SIDE_STRENGTH


def _ensure_side_profile_hooks() -> None:
    """Install profile-aware oval + prelift once for every cartoon backend."""
    global _SIDE_PROFILE_HOOKS_READY
    if _SIDE_PROFILE_HOOKS_READY:
        return
    try:
        from workers.face_prelift import install_pipeline_hooks

        install_pipeline_hooks()
    except Exception as exc:
        print(f"  [WARN] side-profile hooks skipped ({str(exc)[:100]})")
    _SIDE_PROFILE_HOOKS_READY = True


def _is_side_profile_yaw(yaw_deg: float) -> bool:
    enabled, y_min, y_max, _strength = _side_profile_settings()
    if not enabled:
        return False
    a = abs(float(yaw_deg))
    return y_min <= a <= y_max


def _stylize_side_profile_face(
    canvas: np.ndarray,
    source: np.ndarray,
    lm: dict[int, tuple[int, int]],
    *,
    face_slot: int,
    source_is_scene_prep: bool = False,
    feather_sigma: float = 6.5,
) -> np.ndarray:
    """
    Global side-profile fixture (yaw/landmark geometry only).

    Avoids frontal tools that warp profiles (DCT-Net align, face_paint,
    CodeFormer/GFPGAN). Uses paprika scene-matched crop + profile-aware oval
    + lighting flatten + softer blend so angled heads stay readable on any
    talking-head / interview / stage clip.
    """
    _ensure_side_profile_hooks()
    h, w = canvas.shape[:2]
    yaw = _face_yaw_deg(lm)
    motion = _head_motion_speed(face_slot, lm)
    _, _ymin, _ymax, strength = _side_profile_settings()

    # Prefer profile-aware oval from face_prelift when available.
    try:
        from workers.face_prelift import profile_aware_oval_mask

        soft, face_hard = profile_aware_oval_mask(h, w, lm, expand=1.10)
    except Exception:
        soft, face_hard = _face_oval_mask(h, w, lm, expand=1.10)
    if face_hard.max() == 0:
        return canvas

    # Do not use selfie segmentation on strong yaw — it clips the visible jaw.
    pad = _yaw_adaptive_crop_pad(0.42, yaw, motion)
    x1, y1, x2, y2 = _face_square_crop(lm, h, w, pad=pad)
    # Bias crop toward the visible face side (nose direction).
    if abs(yaw) > 8.0:
        shift = int((x2 - x1) * 0.08 * (1.0 if yaw > 0 else -1.0))
        x1 = int(np.clip(x1 + shift, 0, w - 2))
        x2 = int(np.clip(x2 + shift, x1 + 2, w))

    canvas_crop = canvas[y1:y2, x1:x2]
    src_crop = source[y1:y2, x1:x2]
    if canvas_crop.size == 0 or src_crop.size == 0:
        return canvas

    face_mask_crop = face_hard[y1:y2, x1:x2]
    soft_crop = soft[y1:y2, x1:x2]
    if (face_mask_crop > 127).sum() < 30:
        return canvas

    # Lighting only — never blind restore on profiles.
    try:
        from config.settings import FACE_LIGHTING_FIX
        from workers.face_restore import fix_face_lighting

        if FACE_LIGHTING_FIX and not source_is_scene_prep:
            src_crop = fix_face_lighting(src_crop)
    except Exception:
        pass

    model, device, stylize_patch = _get_scene_paprika_model()
    if model is None:
        model, device, stylize_patch = _get_face_paint_model()
        if model is None:
            return canvas
        # Last resort: never run raw face_paint on profiles — lift canvas mud only.
        return _lift_side_profile_canvas_mud(canvas, face_hard, soft)

    out_size = (x2 - x1, y2 - y1)
    raw = _paprika_face_crop_scene_matched(
        face_slot,
        src_crop,
        face_mask_crop,
        stylize_patch,
        model,
        device,
        lm,
        out_size,
        scene_prep=source_is_scene_prep,
    )
    if raw is None:
        feed = _prepare_paprika_face_feed(
            src_crop, face_mask_crop, skip_clahe=source_is_scene_prep
        )
        raw = stylize_patch(feed, model, device, ANIMEGAN_FACE_INFER_SIZE)
        if raw.shape[:2] != out_size:
            raw = cv2.resize(raw, (out_size[0], out_size[1]), interpolation=cv2.INTER_LANCZOS4)

    raw = _harmonize_face_to_canvas_ring(raw, canvas_crop, face_mask_crop, amount=0.88)
    if _face_crop_is_heatmap_failure(raw, face_mask_crop):
        return _lift_side_profile_canvas_mud(canvas, face_hard, soft)
    if _face_crop_too_pale(raw, canvas_crop, face_mask_crop, delta_l=16.0):
        return _lift_side_profile_canvas_mud(canvas, face_hard, soft)
    if _face_crop_style_mismatch(raw, canvas_crop, face_mask_crop):
        return _lift_side_profile_canvas_mud(canvas, face_hard, soft)

    # Soft composite — lower strength + wider feather hides jaw seams on yaw.
    blend_mask = soft if soft.max() > 0 else face_hard
    blended = _blend_face_onto_canvas(
        canvas,
        raw,
        y1,
        y2,
        x1,
        x2,
        blend_mask,
        sigma=max(3.5, float(feather_sigma) * 0.75),
        hf_sigma=1.6,
        hf_gain=0.40,
    )
    # Apply side strength as a second lerp vs original canvas inside soft oval.
    a = (blend_mask.astype(np.float32) / 255.0) * float(strength)
    a3 = a[..., None]
    out = canvas.astype(np.float32) * (1.0 - a3) + blended.astype(np.float32) * a3
    return np.clip(out, 0, 255).astype(np.uint8)


def _lift_side_profile_canvas_mud(
    canvas: np.ndarray,
    face_hard: np.ndarray,
    soft: np.ndarray,
) -> np.ndarray:
    """Fallback when crop stylize fails: lift charcoal mud inside profile oval."""
    sel = face_hard > 127
    if int(sel.sum()) < 40:
        return canvas
    lab = cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    face_L = L[sel]
    p40 = float(np.percentile(face_L, 40))
    p70 = float(np.percentile(face_L, 70))
    if p70 - p40 < 4.0 and p40 < 95.0:
        # Flat dark cheek — gentle lift toward midtones
        target = min(118.0, p40 + 18.0)
        lift = np.clip(target - L, 0, 28)
        alpha = (soft.astype(np.float32) / 255.0) * 0.55
        L = L + lift * alpha
        lab[:, :, 0] = np.clip(L, 0, 255)
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return canvas


'''
    path.write_text(text.replace(marker, fn + marker, 1), encoding="utf-8")
    print("[ok] side profile fn")


def patch_enhance_loop() -> None:
    path = ROOT / "workers" / "face_enhance.py"
    old = '''    if not FACE_ENHANCE_ENABLED:
        return canvas
    backend_key = (backend or "").strip().lower()
    if backend_key == "animegan2":
        try:
            from config.settings import ANIMEGAN2_FACE_CROP_ENABLED
        except Exception:
            ANIMEGAN2_FACE_CROP_ENABLED = False
        if not ANIMEGAN2_FACE_CROP_ENABLED:
            # Full-frame paprika already owns the face. Do not paste/tone-shift
            # a second oval — that recreated grey circular "stickers".
            _announce_engine("animegan-scene-skip")
            return canvas

    # Respect FACE_DETECT_INTERVAL / begin_frame priming. Forcing detect every
    # animegan2 frame re-ran MediaPipe + segmentation (~2x slower) even though
    # smoothed slots already track nods between detection ticks.
    faces = detect_all_faces(source, force=force)
    if not faces:
        return canvas
    cx1, _, cx2, _ = _content_bbox(source)
    faces = _filter_trackable_faces(
        faces, source.shape[1], content_w=max(1, cx2 - cx1)
    )
    if not faces:
        return canvas
    faces = _suppress_nested_faces(faces, source)
    if not faces:
        return canvas

    try:
        from config.settings import MAX_TRACKED_FACES

        max_faces = max(1, min(int(MAX_TRACKED_FACES), 2))
    except Exception:
        max_faces = 2
    # Reliability first: only large, non-audience faces. Better a soft scene
    # face than a grey floating sticker from a false-positive detection.
    faces = _select_enhanceable_faces(faces, source, max_faces=max_faces)
    if not faces:
        return canvas

    params = _BACKEND_PARAMS.get((backend or "").strip().lower(), _BACKEND_PARAMS["toon"])

    try:
        from config.settings import ANIMEGAN_FACE_TRY_DCTNET, DCTNET_ENABLED
    except Exception:
        ANIMEGAN_FACE_TRY_DCTNET = True
        DCTNET_ENABLED = False

    out = canvas
    for slot, lm in enumerate(faces):
        backend_key = (backend or "").strip().lower()
        yaw = _face_yaw_deg(lm)
        face_scale = _face_scale_in_frame(lm, source)
        # Strong side / far faces → skip crop paste; scene stylize is more
        # stable for an audience (no warped eye/nose, no grey stickers).
        if abs(yaw) > _FACE_ENHANCE_MAX_YAW:
            continue
        if face_scale < _FACE_ENHANCE_MIN_SCALE:
            continue

        try:
            if backend_key == "animegan2":
                if DCTNET_ENABLED and ANIMEGAN_FACE_TRY_DCTNET:
                    dctnet_out = _stylize_face_dctnet(
                        out, source, lm, strength=params["strength"]
                    )
                    if dctnet_out is not None:
                        _announce_engine("dctnet")
                        out = dctnet_out
                        continue
                _announce_engine("animegan-scene")
                out = _stylize_face_animegan(
                    out,
                    source,
                    lm,
                    face_slot=slot,
                    source_is_scene_prep=source_is_scene_prep,
                    animegan2=True,
                    **params,
                )
                continue

            dctnet_out = _stylize_face_dctnet(out, source, lm, strength=params["strength"])
            if dctnet_out is not None:
                _announce_engine("dctnet")
                out = dctnet_out
                continue
            _announce_engine("animegan")
            out = _stylize_face_animegan(out, source, lm, face_slot=slot, **params)
        except Exception as exc:
            print(f"  [WARN] face_enhance slot {slot} failed ({str(exc)[:120]}); keeping canvas.")
    return out
'''
    new = '''    if not FACE_ENHANCE_ENABLED:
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

    # Respect FACE_DETECT_INTERVAL / begin_frame priming. Forcing detect every
    # animegan2 frame re-ran MediaPipe + segmentation (~2x slower) even though
    # smoothed slots already track nods between detection ticks.
    faces = detect_all_faces(source, force=force)
    if not faces:
        return canvas
    cx1, _, cx2, _ = _content_bbox(source)
    faces = _filter_trackable_faces(
        faces, source.shape[1], content_w=max(1, cx2 - cx1)
    )
    if not faces:
        return canvas
    faces = _suppress_nested_faces(faces, source)
    if not faces:
        return canvas

    try:
        from config.settings import MAX_TRACKED_FACES

        max_faces = max(1, min(int(MAX_TRACKED_FACES), 2))
    except Exception:
        max_faces = 2
    # Reliability first: only large, non-audience faces. Better a soft scene
    # face than a grey floating sticker from a false-positive detection.
    faces = _select_enhanceable_faces(faces, source, max_faces=max_faces)
    if not faces:
        return canvas

    # animegan2 with crop off: still run the global side-profile fixture;
    # frontals stay on full-frame paprika (avoids grey sticker pastes).
    side_only = backend_key == "animegan2" and not animegan2_crop
    if side_only:
        faces = [lm for lm in faces if _is_side_profile_yaw(_face_yaw_deg(lm))]
        if not faces:
            _announce_engine("animegan-scene-skip")
            return canvas

    params = _BACKEND_PARAMS.get((backend or "").strip().lower(), _BACKEND_PARAMS["toon"])

    try:
        from config.settings import ANIMEGAN_FACE_TRY_DCTNET, DCTNET_ENABLED
    except Exception:
        ANIMEGAN_FACE_TRY_DCTNET = True
        DCTNET_ENABLED = False

    _enabled, _ymin, yaw_max, _strength = _side_profile_settings()

    out = canvas
    for slot, lm in enumerate(faces):
        backend_key = (backend or "").strip().lower()
        yaw = _face_yaw_deg(lm)
        face_scale = _face_scale_in_frame(lm, source)
        # Extreme profile or far face → leave scene stylize alone.
        if abs(yaw) > yaw_max:
            continue
        if face_scale < _FACE_ENHANCE_MIN_SCALE:
            continue

        try:
            # Global side-profile path (any backend / any video).
            if _is_side_profile_yaw(yaw):
                _announce_engine("side-profile")
                out = _stylize_side_profile_face(
                    out,
                    source,
                    lm,
                    face_slot=slot,
                    source_is_scene_prep=source_is_scene_prep,
                    feather_sigma=max(float(params.get("feather_sigma", 6.0)), 6.0),
                )
                continue

            if side_only:
                continue

            if backend_key == "animegan2":
                if DCTNET_ENABLED and ANIMEGAN_FACE_TRY_DCTNET:
                    dctnet_out = _stylize_face_dctnet(
                        out, source, lm, strength=params["strength"]
                    )
                    if dctnet_out is not None:
                        _announce_engine("dctnet")
                        out = dctnet_out
                        continue
                _announce_engine("animegan-scene")
                out = _stylize_face_animegan(
                    out,
                    source,
                    lm,
                    face_slot=slot,
                    source_is_scene_prep=source_is_scene_prep,
                    animegan2=True,
                    **params,
                )
                continue

            # Never DCT-Net / face_paint-align on residual three-quarter cases
            # near the side band — paprika scene path is safer.
            if abs(yaw) > (_ymin - 6.0):
                _announce_engine("animegan")
                out = _stylize_face_animegan(out, source, lm, face_slot=slot, **params)
                continue

            dctnet_out = _stylize_face_dctnet(out, source, lm, strength=params["strength"])
            if dctnet_out is not None:
                _announce_engine("dctnet")
                out = dctnet_out
                continue
            _announce_engine("animegan")
            out = _stylize_face_animegan(out, source, lm, face_slot=slot, **params)
        except Exception as exc:
            print(f"  [WARN] face_enhance slot {slot} failed ({str(exc)[:120]}); keeping canvas.")
    return out
'''
    _replace(path, old, new, "enhance_cartoon_face loop")


def patch_animegan_aligned_side() -> None:
    path = ROOT / "workers" / "face_enhance.py"
    old = """    harsh = _face_has_harsh_lighting(source, face_hard)
    charcoal = _canvas_face_is_charcoal(canvas, face_hard)
    if harsh or charcoal:
        return _stylize_face_animegan_face_paint_square(
"""
    new = """    # Near side-profile: never face_paint (frontal prior). Paprika only.
    if abs(yaw) >= _FACE_SIDE_MIN_YAW:
        return _stylize_face_paprika_scene_unified(
            canvas,
            source,
            lm,
            face_hard,
            face_slot=face_slot,
            feather_sigma=max(float(feather_sigma), 6.0),
            crop_pad=_yaw_adaptive_crop_pad(0.40, yaw, motion),
            source_is_scene_prep=source_is_scene_prep,
        )

    harsh = _face_has_harsh_lighting(source, face_hard)
    charcoal = _canvas_face_is_charcoal(canvas, face_hard)
    if harsh or charcoal:
        return _stylize_face_animegan_face_paint_square(
"""
    _replace(path, old, new, "aligned path skip face_paint on yaw")


def patch_cartoonify() -> None:
    path = ROOT / "workers" / "cartoonify.py"
    old = """    backend = os.getenv("CARTOON_BACKEND_OVERRIDE", CARTOON_BACKEND or "toon").strip().lower()
    print(f"Cartoon backend: {backend}")

    if backend in ("pro", "whitebox", "hybrid", "animegan2"):
"""
    new = """    backend = os.getenv("CARTOON_BACKEND_OVERRIDE", CARTOON_BACKEND or "toon").strip().lower()
    print(f"Cartoon backend: {backend}")

    try:
        from workers.face_prelift import install_pipeline_hooks

        install_pipeline_hooks()
    except Exception as exc:
        print(f"  [WARN] face side-profile hooks skipped ({str(exc)[:100]})")

    if backend in ("pro", "whitebox", "hybrid", "animegan2"):
"""
    _replace(path, old, new, "cartoonify hooks")


def patch_ml_bootstrap() -> None:
    path = ROOT / "utils" / "ml_bootstrap.py"
    text = path.read_text(encoding="utf-8")
    if "install_pipeline_hooks" in text:
        print("[skip] ml_bootstrap hooks")
        return
    needle = "    print(f\"\\nPre-loading cartoon models ({backend})...\")\n    log_torch_device()\n"
    insert = (
        needle
        + "\n    try:\n"
        + "        from workers.face_prelift import install_pipeline_hooks\n\n"
        + "        install_pipeline_hooks()\n"
        + "    except Exception as exc:\n"
        + "        print(f\"  [WARN] face side-profile hooks skipped ({str(exc)[:100]})\")\n"
    )
    if needle not in text:
        raise SystemExit("ml_bootstrap needle missing")
    path.write_text(text.replace(needle, insert, 1), encoding="utf-8")
    print("[ok] ml_bootstrap hooks")


def patch_env_example() -> None:
    path = ROOT / ".env.example"
    text = path.read_text(encoding="utf-8")
    if "FACE_SIDE_PROFILE_ENABLED" in text:
        print("[skip] .env.example side knobs")
        return
    needle = "FACE_REGION_PRELIFT=true\n"
    insert = (
        "FACE_REGION_PRELIFT=true\n"
        "FACE_PROFILE_EXPAND=0.22\n"
        "FACE_SIDE_PROFILE_ENABLED=true\n"
        "FACE_SIDE_MIN_YAW=28\n"
        "FACE_SIDE_MAX_YAW=56\n"
        "FACE_SIDE_STRENGTH=0.78\n"
    )
    if needle not in text:
        raise SystemExit(".env.example needle missing")
    path.write_text(text.replace(needle, insert, 1), encoding="utf-8")
    print("[ok] .env.example side knobs")


def main() -> None:
    patch_settings()
    patch_face_enhance_constants()
    patch_face_enhance_side_fn()
    patch_enhance_loop()
    patch_animegan_aligned_side()
    patch_cartoonify()
    patch_ml_bootstrap()
    patch_env_example()
    print("done")


if __name__ == "__main__":
    main()
