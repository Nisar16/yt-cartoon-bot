"""Patch face_enhance.py: skip muddy side/far/group crop-pastes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = ROOT / "workers" / "face_enhance.py"
t = p.read_text(encoding="utf-8")
orig = t

old1 = """_FACE_SCALE_MICRO = 0.08   # panel / distant: keep enhance, tighter mask
_FACE_SCALE_WIDE = 0.42    # reserved; podcast faces must NOT skip paste by scale
"""
new1 = """_FACE_SCALE_MICRO = 0.08   # panel / distant: keep enhance, tighter mask
_FACE_SCALE_WIDE = 0.42    # reserved; podcast faces must NOT skip paste by scale
# Audience forensic: crop-paste on far / strong side faces reads as muddy
# stickers. Prefer full-frame scene stylize below these gates.
_FACE_ENHANCE_MIN_SCALE = 0.17
_FACE_ENHANCE_MAX_YAW = 40.0
_FACE_RESTORE_MAX_YAW = 28.0
_FACE_GROUP_WIDE_SCALE = 0.28
"""
if old1 not in t:
    raise SystemExit("old1 missing")
t = t.replace(old1, new1, 1)

old2 = """    # Clarity upgrade: lighting + optional restore *before* stylize so
    # face_paint gets crisp eyes/teeth instead of a soft downscaled source.
    lighting_done = False
    try:
        from workers.face_restore import restore_face_crop
        from config.settings import FACE_LIGHTING_FIX

        restored = restore_face_crop(src_crop)
        if restored is not None and restored.size:
            if restored.shape[:2] != src_crop.shape[:2]:
                restored = cv2.resize(
                    restored,
                    (src_crop.shape[1], src_crop.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            src_crop = restored
        lighting_done = bool(FACE_LIGHTING_FIX)
    except Exception as exc:
        print(f"  [WARN] face_restore skipped ({str(exc)[:100]})")
"""
new2 = """    # Clarity upgrade: lighting + optional restore *before* stylize so
    # face_paint gets crisp eyes/teeth instead of a soft downscaled source.
    # Skip restore on angled heads — CodeFormer/GFPGAN assume near-frontal
    # and warp eyes/nose on side profiles into blotchy mud.
    lighting_done = False
    if abs(yaw) <= _FACE_RESTORE_MAX_YAW:
        try:
            from workers.face_restore import restore_face_crop
            from config.settings import FACE_LIGHTING_FIX

            restored = restore_face_crop(src_crop)
            if restored is not None and restored.size:
                if restored.shape[:2] != src_crop.shape[:2]:
                    restored = cv2.resize(
                        restored,
                        (src_crop.shape[1], src_crop.shape[0]),
                        interpolation=cv2.INTER_AREA,
                    )
                src_crop = restored
            lighting_done = bool(FACE_LIGHTING_FIX)
        except Exception as exc:
            print(f"  [WARN] face_restore skipped ({str(exc)[:100]})")
    else:
        try:
            from config.settings import FACE_LIGHTING_FIX
            from workers.face_restore import fix_face_lighting

            if FACE_LIGHTING_FIX:
                src_crop = fix_face_lighting(src_crop)
                lighting_done = True
        except Exception:
            pass
"""
if old2 not in t:
    raise SystemExit("old2 missing")
t = t.replace(old2, new2, 1)

old3 = """        if side < max(36.0, cmin * 0.085):
            continue
        scale = side / cmin
        if scale < 0.095:
            continue
"""
new3 = """        if side < max(48.0, cmin * 0.14):
            continue
        scale = side / cmin
        # Far / audience / multi-seat desk faces: scene paprika is safer than
        # a muddy crop paste (forensic on video_1_short_1 ~40s group shot).
        if scale < _FACE_ENHANCE_MIN_SCALE:
            continue
"""
if old3 not in t:
    raise SystemExit("old3 missing")
t = t.replace(old3, new3, 1)

old4 = """    if not scored:
        return []

    scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    primary_scale, _pa, primary_density, primary = scored[0]

    # If primary is sparse Haar junk and nothing better exists, still allow it
    # only when reasonably large — otherwise skip enhance (scene face is safer).
    if primary_density < 120 and primary_scale < 0.16:
        return []

    kept = [primary]
    for scale, area, density, lm in scored[1:]:
        if len(kept) >= max(1, int(max_faces)):
            break
        # Secondaries must be clearly another person, not a false positive
        if scale < primary_scale * 0.55:
            continue
        if density < 120 and primary_density >= 200:
            continue
        if scale < 0.14:
            continue
        kept.append(lm)
    return kept
"""
new4 = """    if not scored:
        return []

    scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    primary_scale, _pa, primary_density, primary = scored[0]

    # If primary is sparse Haar junk and nothing better exists, still allow it
    # only when reasonably large — otherwise skip enhance (scene face is safer).
    if primary_density < 120 and primary_scale < 0.16:
        return []

    # Wide group shot (3+ mid/far faces): enhancing 1–2 of N creates a
    # two-quality look. Leave everyone on the scene stylize.
    if len(scored) >= 3 and primary_scale < _FACE_GROUP_WIDE_SCALE:
        return []
    if len(scored) >= 2 and primary_scale < (_FACE_ENHANCE_MIN_SCALE + 0.04):
        return []

    kept = [primary]
    for scale, area, density, lm in scored[1:]:
        if len(kept) >= max(1, int(max_faces)):
            break
        # Secondaries must be clearly another person, not a false positive
        if scale < primary_scale * 0.55:
            continue
        if density < 120 and primary_density >= 200:
            continue
        if scale < max(0.20, _FACE_ENHANCE_MIN_SCALE):
            continue
        kept.append(lm)
    return kept
"""
if old4 not in t:
    raise SystemExit("old4 missing")
t = t.replace(old4, new4, 1)

old5 = """        yaw = _face_yaw_deg(lm)
        # Extreme profile → skip; scene stylize is more stable
        if abs(yaw) > 62:
            continue
"""
new5 = """        yaw = _face_yaw_deg(lm)
        face_scale = _face_scale_in_frame(lm, source)
        # Strong side / far faces → skip crop paste; scene stylize is more
        # stable for an audience (no warped eye/nose, no grey stickers).
        if abs(yaw) > _FACE_ENHANCE_MAX_YAW:
            continue
        if face_scale < _FACE_ENHANCE_MIN_SCALE:
            continue
"""
if old5 not in t:
    raise SystemExit("old5 missing")
t = t.replace(old5, new5, 1)

if t == orig:
    raise SystemExit("no changes")

tmp = p.with_suffix(".py.tmp_patch")
tmp.write_text(t, encoding="utf-8")
tmp.replace(p)
print(f"[ok] patched {p.name} ({p.stat().st_size} bytes)")
