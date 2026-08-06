"""
Unified face enhancement — every cartoon backend gets the same, seam-free
face treatment.

Primary engine: DCT-Net (workers/dctnet_face_engine.py) — a geometry-aware
anime-portrait network trained specifically on *aligned* face crops, so it
renders eyes/mouth/nose crisply instead of washing them out the way a
generic full-frame style filter (AnimeGAN/White-box) does. The face is
aligned (rotation/scale-normalized via 5 landmark points, same convention
DCT-Net was trained on), stylized, and warped back using the model's own
soft head mask.

Fallback engine: if DCT-Net is unavailable for any reason (not installed,
no internet on first run, worker crashed) every call transparently falls
back to AnimeGAN's face_paint_512_v2 checkpoint run on a simple centered
square crop, composited with a landmark face-oval mask. This keeps the
pipeline working even without the optional DCT-Net dependency.

Why not flat K-means color clustering (the previous approach): a
lighting-driven color split on real, unevenly-lit video has no concept of
"this is an eye" or "this is a soft cheek gradient" — it just draws a hard
line wherever the source lighting happens to change, which is exactly what
produced the earlier "sticker"/hard-shadow/marker-scribble artifacts.
"""

from __future__ import annotations

import cv2
import numpy as np

from config.settings import ANIMEGAN_FACE_INFER_SIZE, FACE_ENHANCE_ENABLED, FACE_PAINT_MODEL
from workers.face_cartoon_overlay import (
    _dominant_skin_cel,
    _face_oval_mask,
    _face_oval_points,
    detect_all_faces,
    get_cached_segmentation_mask,
    reset_face_overlay_tracker,
)
from workers.mediapipe_face import (
    _LEFT_BROW,
    _LEFT_EYE,
    _LOWER_LIP,
    _RIGHT_BROW,
    _RIGHT_EYE,
    _UPPER_LIP,
)

_NOSE_TIP = [1, 2, 98, 327]
# Bridge + tip + nostril wings — enough spread to bound the whole nose,
# same landmark set works for any face shape since it's proportional.
_NOSE_REGION = [168, 6, 197, 195, 5, 4, 19, 94, 1, 2, 98, 327, 129, 358, 49, 279]
# Inner mouth aperture (the gap between the lips) — distinct from
# mediapipe_face's _UPPER_LIP/_LOWER_LIP, which trace the *outer* lip
# contour (the lip flesh itself). Reconstructing the open-mouth interior
# must be bounded to this inner ring, not the outer one, or it paints
# over the whole lips instead of just the visible mouth opening.
_INNER_UPPER_LIP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
_INNER_LOWER_LIP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
# Iris center + eye-corner pair (for scale) — MediaPipe's attention-mesh
# iris points, present in the same 478-point output we already use.
_EYES_IRIS = ((468, 33, 133), (473, 263, 362))  # (iris center, outer corner, inner corner)

_face_model = None
_face_device = None
_stylize_patch_fn = None
_model_load_failed = False

# Scene paprika — same weights as full-frame pass so face HF matches body style.
_scene_model = None
_scene_device = None
_scene_stylize_patch_fn = None

# Per-face-slot cache for the AnimeGAN face crop pass. Keyed by face slot
# index so multi-face frames (interviews) each get their own cache.
# The cache stores the last styled crop and a tiny thumbnail of the source
# crop used to generate it. If the source crop looks nearly identical on
# the next frame (face hasn't moved, expression hasn't changed), the cached
# styled result is reused, skipping the ~250 ms GPU call.
# A tighter motion threshold than the scene cache (4.0 vs 7.0) ensures lip
# movements and blink events — which produce 5-10 unit changes in the crop
# thumbnail — always trigger a fresh render.
# Mean-absolute-pixel-difference on the 32×32 face thumbnail below which the
# previous styled crop is reused instead of re-running AnimeGAN.  4.0 was too
# conservative — on a static talking-head podcast where the speaker barely
# moves between frames at 25fps, almost every frame exceeded the threshold and
# the cache never helped.  6.0 still catches significant head movement, cuts,
# and expression changes (smile → neutral) while reusing the styled face for
# genuinely identical-looking frames, which is most of the time on this footage.
_FACE_CROP_MOTION_THRESHOLD = 8.0   # raised from 6.0: hold good cached frames longer
# Alternate CLAHE strengths for paprika face-crop retry when the default
# prep produces blotchy/red mud (podcast directional lighting).
_PAPRIKA_FACE_CLAHE_DEFAULT = 2.2
_PAPRIKA_FACE_CLAHE_RETRIES = (1.4, 3.0)
# to reduce frequency of fresh AnimeGAN GPU calls, each of which risks the
# periodic "ink-heavy dark face" failure mode on podcast lighting conditions.

# CLAHE for face-crop lighting normalization (created once, reused every frame)
# clipLimit=3.0 strongly compresses extreme bright/dark gradients from
# directional studio lighting without flattening cartoon details.
_face_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
_face_clahe_strong = cv2.createCLAHE(clipLimit=4.5, tileGridSize=(4, 4))

# Disabled: aligned portrait paste (AnimeGANv3-style) replaces the aggressive
# square-crop cel replacement that caused floating-mask flicker on podcast footage.
_PURE_TOON_PRIMARY_SLOT = -1

# AnimeGAN face_paint alignment — same 5-point warp convention as DCT-Net /
# AnimeGANv3 Portrait Inference (RetinaFace landmarks → affine warp → 512 crop).
_ANIMEGAN_ALIGN_RATIO = 1.2
_MIN_EYE_DIST_PX = 18.0
_MIN_EYE_DIST_FRAC = 0.022
# Content-relative face scale (letterbox-aware). Used only to *tune* the
# podcast Face.txt path — never to skip face_paint on talking-heads.
_FACE_SCALE_MICRO = 0.08   # panel / distant: keep enhance, tighter mask
_FACE_SCALE_WIDE = 0.42    # reserved; podcast faces must NOT skip paste by scale
# Audience forensic gates (geometry only — not content-specific).
# Far faces stay on scene stylize. Side profiles use a dedicated safe path
# up to FACE_SIDE_MAX_YAW; extreme profiles beyond that still skip.
_FACE_ENHANCE_MIN_SCALE = 0.17
_FACE_SIDE_MIN_YAW = 28.0
_FACE_ENHANCE_MAX_YAW = 56.0
_FACE_RESTORE_MAX_YAW = 28.0
_FACE_GROUP_WIDE_SCALE = 0.28
_FACE_SIDE_STRENGTH = 0.78
_SIDE_PROFILE_HOOKS_READY = False

# ── Level-1 cache ─────────────────────────────────────────────────────────
# Raw AnimeGAN output, keyed by face slot.  A cache hit skips the ~250 ms
# GPU forward pass when the source crop hasn't changed enough to warrant it.
_face_crop_cache: dict[int, tuple[np.ndarray, np.ndarray, int | None]] = {}  # slot -> (animegan_out, small_ref, lm_sig)

# ── Level-2 cache ─────────────────────────────────────────────────────────
# FULLY processed face (AnimeGAN + every post-processing step: cel-shading,
# eyebrows, eyes, lips, …), keyed by slot.  Cache entry is valid only when
# BOTH the pixel content of the source crop AND the landmark positions are
# stable.  This is the root fix for the "floating eyebrows / eyes / teeth"
# temporal jitter bug: when level-2 hits, zero landmark-dependent drawing
# code runs, so features cannot shift relative to the face between frames.
#
# Without this second layer the behaviour was:
#   Frame N:   AnimeGAN cache MISS → bake eyebrows at landmark pos A
#   Frame N+1: AnimeGAN cache HIT  → reuse baked face, THEN re-draw
#              eyebrows at slightly-smoothed pos B on top of already-baked A
#   → double-drawn, drifting eyebrows every non-miss frame
_face_full_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
# slot -> (styled_crop, small_ref)
#
# ONLY the face texture (AnimeGAN output + post-processing) is cached.
# Crop position (x1,y1,x2,y2) and the compositing mask (face_hard) are
# NEVER cached — they are always recomputed from the current frame's
# landmarks so the cartoon face paste position tracks the real face
# position every single frame.
#
# The previous version cached positions alongside the texture.  When the
# face moved even 2-3 px between frames (normal head motion during speech),
# the cached texture was pasted at the OLD position while the real face had
# moved → the cartoon face appeared as a floating/drifting patch that
# didn't align with the speaker's actual head.  This was the root cause of
# the "black mask appears and disappears" artifact.

# Per-slot temporally-smoothed face texture — prevents identity pops when
# the L1/L2 cache invalidates and face_paint returns a wildly different result
# on the next GPU call (observed as dark-muddy face ↔ pale-white mask flips
# within the same shot, e.g. burst frames 8.0s vs 8.08s in video_1_short_1).
_face_texture_ema: dict[int, np.ndarray] = {}
_FACE_TEXTURE_EMA_ALPHA = 0.85   # was 0.72: stronger hold on stable face texture

# Per-slot pose signature + nose position — motion-aware paste for animegan2.
_face_paint_pose_sig: dict[int, int] = {}
_prev_nose_px: dict[int, tuple[int, int]] = {}

# EMA on post-feature-pass crop (pure-toon cel bands) — stops mosaic flicker.
_face_feature_ema: dict[int, np.ndarray] = {}
_FACE_FEATURE_EMA_ALPHA = 0.82


def _lm_sig(lm: dict[int, tuple[int, int]]) -> int:
    """Compact integer signature of key landmark positions, quantised to
    4 px so sub-pixel jitter from MediaPipe's smoothing does not invalidate
    the cache on every single frame.  Covers eyebrows, eyes, nose, and
    mouth corners — the only regions that level-2 processing draws into."""
    key_pts = [33, 133, 263, 362,   # eye corners
               105, 107, 334, 336,  # brow mid-points
               1, 61, 291, 13, 14]  # nose tip, mouth corners, lip gap
    vals: list[int] = []
    for idx in key_pts:
        pt = lm.get(idx)
        if pt:
            vals.append(pt[0] >> 2)   # quantise x to 4-px grid
            vals.append(pt[1] >> 2)   # quantise y to 4-px grid
    return hash(tuple(vals))


def _head_motion_speed(slot: int, lm: dict[int, tuple[int, int]]) -> float:
    """Nose-tip px/frame — used to widen the paste mask when the head moves."""
    nose = lm.get(1)
    if nose is None:
        return 0.0
    prev = _prev_nose_px.get(slot)
    _prev_nose_px[slot] = nose
    if prev is None:
        return 0.0
    return float(np.hypot(nose[0] - prev[0], nose[1] - prev[1]))


def _motion_aware_paste_mask(
    face_hard: np.ndarray, *, yaw_deg: float, motion_px: float
) -> np.ndarray:
    """Widen the paste mask on head turns and nods so charcoal canvas cannot peek through."""
    dil = int(min(abs(yaw_deg) * 0.18, 18) + min(motion_px * 0.85, 14))
    if dil < 3:
        return face_hard
    k = dil | 1
    return cv2.dilate(face_hard, np.ones((k, k), np.uint8), iterations=1)


def _yaw_adaptive_crop_pad(base_pad: float, yaw_deg: float, motion_px: float) -> float:
    return float(
        base_pad
        + min(abs(yaw_deg), 50.0) * 0.004
        + min(motion_px, 24.0) * 0.0018
    )


def _get_cached_face_crop(
    slot: int,
    crop: np.ndarray,
    stylize_fn,
    model,
    device,
    infer_size: int,
    *,
    motion_sig: int | None = None,
) -> np.ndarray:
    """Level-1 cache: return AnimeGAN-styled crop, skipping the GPU call
    when the source crop hasn't changed.  GPU failures fall back to the
    source crop so the render never crashes."""
    small = cv2.resize(
        cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (32, 32)
    ).astype(np.float32)

    if slot in _face_crop_cache:
        cached_styled, cached_small, cached_sig = _face_crop_cache[slot]
        sig_ok = motion_sig is None or cached_sig == motion_sig
        diff = float(np.mean(np.abs(small - cached_small)))
        if (
            sig_ok
            and diff < _FACE_CROP_MOTION_THRESHOLD
            and cached_styled.shape[:2] == crop.shape[:2]
        ):
            return cached_styled

    try:
        styled = stylize_fn(crop, model, device, infer_size)
    except Exception as exc:
        print(f"  [WARN] Face crop stylization failed ({str(exc)[:120]}); "
              f"using source crop for this frame.")
        return crop

    _face_crop_cache[slot] = (styled, small, motion_sig)
    return styled


def _temporal_blend_face_texture(slot: int, raw: np.ndarray) -> np.ndarray:
    """EMA-smooth face_paint output so cache refreshes don't flip identity."""
    prev = _face_texture_ema.get(slot)
    if prev is not None and prev.shape == raw.shape:
        a = _FACE_TEXTURE_EMA_ALPHA
        blended = (a * raw.astype(np.float32) + (1.0 - a) * prev.astype(np.float32))
        raw = np.clip(blended, 0, 255).astype(np.uint8)
    _face_texture_ema[slot] = raw.copy()
    return raw


def _temporal_blend_feature_output(
    slot: int, raw: np.ndarray, *, pure_toon: bool
) -> np.ndarray:
    """EMA-smooth cel-shaded feature pass so bands don't jump every frame."""
    if not pure_toon:
        return raw
    prev = _face_feature_ema.get(slot)
    if prev is not None and prev.shape == raw.shape:
        a = _FACE_FEATURE_EMA_ALPHA
        raw = np.clip(
            a * raw.astype(np.float32) + (1.0 - a) * prev.astype(np.float32),
            0, 255,
        ).astype(np.uint8)
    _face_feature_ema[slot] = raw.copy()
    return raw


def reset_face_enhance_tracker() -> None:
    global _face_crop_cache, _face_full_cache, _face_texture_ema, _face_feature_ema
    global _face_paint_pose_sig, _prev_nose_px
    _face_crop_cache = {}
    _face_full_cache = {}
    _face_texture_ema = {}
    _face_feature_ema = {}
    _face_paint_pose_sig = {}
    _prev_nose_px = {}
    reset_face_overlay_tracker()


_active_engine: str | None = None
_engine_announced: set[str] = set()


def active_face_engine() -> str | None:
    """'dctnet', 'animegan', or None (no face enhanced yet) — for
    diagnostics/preview scripts that want to report which engine ran."""
    return _active_engine


def _announce_engine(name: str) -> None:
    global _active_engine
    _active_engine = name
    if name not in _engine_announced:
        _engine_announced.add(name)
        label = {
            "dctnet": "DCT-Net (geometry-aware)",
            "animegan": "AnimeGAN face_paint (fallback)",
            "animegan-scene": "paprika face crop + freq blend",
            "animegan-scene-skip": "full-frame paprika face (no crop paste)",
        }.get(name, name)
        print(f"  [face_enhance] using {label}")


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


def _boost_sat_val(bgr: np.ndarray, sat: float, val: float) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * val, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _declutter(styled: np.ndarray, skin: tuple[int, int, int], *, strip_padding: bool = False) -> np.ndarray:
    """Sharpen and lightly lift saturation. Shared cleanup pass for both
    face engines.

    `strip_padding=True` (DCT-Net only) additionally patches solid
    dark/white *padding* blobs — DCT-Net's aligned crop is warped from the
    source frame and gets padded with solid black or white wherever the
    alignment reaches outside the original image, which the head model
    doesn't always fully repaint. We only patch blobs that (a) are large
    and (b) touch the crop border, since real facial detail (pupils,
    eyebrows, eyelid creases, catchlights) is small and interior — a flat
    luminance threshold with no size/location check used to wipe out eyes
    and eyebrows on *every* face, which is what made faces look muddy and
    "not clear" instead of cartoonic.
    """
    out = styled.copy()
    if strip_padding:
        gray = cv2.cvtColor(styled, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        min_blob_area = max(120, int(0.02 * h * w))

        def _patch_border_blobs(mask: np.ndarray) -> None:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                x, y, bw, bh, area = stats[i]
                touches_border = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
                if area >= min_blob_area and touches_border:
                    out[labels == i] = skin

        _patch_border_blobs(gray < 40)
        _patch_border_blobs(gray > 248)
    # Reduced unsharp factor from 1.4/-0.4 to 1.25/-0.25: the stronger value
    # amplified any dark pixels already in the AnimeGAN output, making the
    # "dark face" failure mode look even blacker.  1.25 still sharpens edges
    # (eyelids, jawline) noticeably without risk of crushing dark areas.
    out = cv2.addWeighted(out, 1.25, cv2.GaussianBlur(out, (0, 0), 1.0), -0.25, 0)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return _boost_sat_val(out, 1.10, 1.04)


def _normalize_blend_ring(canvas: np.ndarray, soft_mask: np.ndarray, skin: tuple[int, int, int]) -> np.ndarray:
    """
    Safety net for the alpha-blend edge only: replace extreme near-black or
    blown-white stray pixels in the transition ring with skin tone so they
    don't show as a dark/bright halo artifact.

    Deliberately conservative — only catches R+G+B < 90 (near-black) and
    > 705 (near-white blown highlight).  Real hair, eyelashes, shadowed
    skin all survive.  An earlier 'inner-zone' variant that used
    skin_lum * 0.60 as the threshold was replaced with flat skin tone
    inside the face oval, overwriting natural face shadows and creating a
    literal painted-oval 'mask' artifact that the user reported as
    'something like mask or shadow over the faces'.
    """
    out = canvas.copy()
    zone = soft_mask > 8
    if not zone.any():
        return out
    lum = out[:, :, 0].astype(np.int32) + out[:, :, 1] + out[:, :, 2]
    bad = zone & ((lum < 90) | (lum > 705))
    if bad.any():
        out[bad] = skin
    return out


def _center_of(indices: list[int], lm: dict[int, tuple[int, int]]) -> tuple[float, float] | None:
    pts = [lm[i] for i in indices if i in lm]
    if not pts:
        return None
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def _five_point_landmarks(lm: dict[int, tuple[int, int]]) -> np.ndarray | None:
    """
    Reduce our MediaPipe landmark dict to the 5 points DCT-Net's alignment
    expects: left eye, right eye, nose, left mouth corner, right mouth
    corner — "left"/"right" meaning image-x order (smaller x first), which
    is the convention its reference facial-point layout uses.
    """
    left_eye = _center_of(_LEFT_EYE, lm)
    right_eye = _center_of(_RIGHT_EYE, lm)
    nose = _center_of(_NOSE_TIP, lm)
    mouth_a, mouth_b = lm.get(61), lm.get(291)
    if None in (left_eye, right_eye, nose, mouth_a, mouth_b):
        return None
    eyes = sorted([left_eye, right_eye], key=lambda p: p[0])
    mouths = sorted([mouth_a, mouth_b], key=lambda p: p[0])
    return np.array([eyes[0], eyes[1], nose, mouths[0], mouths[1]], dtype=np.float64)


def _eye_distance_f5p(f5p: np.ndarray) -> float:
    return float(np.linalg.norm(f5p[0] - f5p[1]))


def _landmarks_to_aligned(
    lm: dict[int, tuple[int, int]], tfm_inv: np.ndarray
) -> dict[int, tuple[int, int]]:
    """Map full-frame MediaPipe landmarks into aligned-crop coordinates."""
    tfm_fwd = cv2.invertAffineTransform(tfm_inv)
    aligned_lm: dict[int, tuple[int, int]] = {}
    for idx, (x, y) in lm.items():
        pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
        warped = cv2.transform(pt, tfm_fwd)[0, 0]
        aligned_lm[idx] = (int(round(warped[0])), int(round(warped[1])))
    return aligned_lm


def _flatten_feed_for_face_paint(
    feed: np.ndarray, face_mask: np.ndarray, *, aggressive: bool = False
) -> np.ndarray:
    """
    Crush directional studio lighting *before* face_paint.

    Podcast faces often have L≈200 lit cheek vs L≈50 shadow cheek.  face_paint
    amplifies that split into charcoal blocks.  Pull shadow-side L toward the
    lit-side median so the network sees one even skin tone to stylize.
    """
    in_face = face_mask > 127
    if not in_face.any():
        return feed
    lab = cv2.cvtColor(feed, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    lit_pct = 50.0 if aggressive else 58.0
    lit = in_face & (L >= float(np.percentile(L[in_face], lit_pct)))
    if lit.sum() < 30:
        lit = in_face
    target_l = float(np.median(L[lit]))
    target_a = float(np.median(lab[:, :, 1][lit]))
    target_b = float(np.median(lab[:, :, 2][lit]))
    lo, hi = (118.0, 170.0) if aggressive else (110.0, 165.0)
    target_l = float(np.clip(target_l, lo, hi))

    shadow_w = np.clip((target_l - 8.0 - L) / max(target_l - 38.0, 1.0), 0.0, 1.0)
    shadow_w *= in_face.astype(np.float32)
    shadow_w = cv2.GaussianBlur(shadow_w, (0, 0), 12.0 if aggressive else 14.0)

    pull = shadow_w * (1.0 if aggressive else 0.97)
    lab[:, :, 0] = np.clip(L * (1.0 - pull) + target_l * pull, 0, 255)
    chroma_pull = 0.55 if aggressive else 0.35
    for c, tv in ((1, target_a), (2, target_b)):
        lab[:, :, c] = np.clip(
            lab[:, :, c] * (1.0 - shadow_w * chroma_pull) + tv * shadow_w * chroma_pull,
            0, 255,
        )
    flat = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    clahe = cv2.createCLAHE(clipLimit=3.6 if aggressive else 2.8, tileGridSize=(6, 6))
    flat_lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)
    flat_lab[:, :, 0] = clahe.apply(flat_lab[:, :, 0])
    return cv2.cvtColor(flat_lab, cv2.COLOR_LAB2BGR)


def _face_has_harsh_lighting(
    bgr: np.ndarray, face_hard: np.ndarray, *, spread_min: float = 80.0
) -> bool:
    """True when directional key light splits the face (L p90 − p10 is large)."""
    in_face = face_hard > 127
    if int(in_face.sum()) < 200:
        return False
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0][in_face]
    return float(np.percentile(L, 90) - np.percentile(L, 10)) >= spread_min


def _canvas_face_mean_l(canvas: np.ndarray, face_hard: np.ndarray) -> float:
    in_face = face_hard > 127
    if not in_face.any():
        return 255.0
    L = cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB)[:, :, 0][in_face]
    return float(L.mean())


def _canvas_face_is_charcoal(
    canvas: np.ndarray, face_hard: np.ndarray, *, threshold: float = 118.0
) -> bool:
    """Full-frame paprika often muds side-lit cheeks to L≈104 before face enhance."""
    return _canvas_face_mean_l(canvas, face_hard) < threshold


def _paprika_crop_needs_cleanup(styled: np.ndarray, face_mask: np.ndarray) -> bool:
    """Detect blotchy / charcoal paprika face crops before compositing."""
    in_face = face_mask > 127
    if not in_face.any():
        return False
    lab = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0][in_face]
    a = lab[:, :, 1][in_face].astype(np.float32) - 128.0
    dark_frac = float((L < 95).sum()) / float(max(in_face.sum(), 1))
    red_frac = float((a > 16).sum()) / float(max(in_face.sum(), 1))
    return dark_frac > 0.11 or (red_frac > 0.28 and float(L.std()) > 22.0) or float(L.std()) > 34.0


def _paprika_crop_too_damaged(styled: np.ndarray, face_mask: np.ndarray) -> bool:
    """Skip compositing when the crop is mostly charcoal — enhancement makes it worse."""
    in_face = face_mask > 127
    if not in_face.any():
        return True
    L = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB)[:, :, 0]
    dark_frac = float((in_face & (L < 78)).sum()) / float(max(in_face.sum(), 1))
    return dark_frac > 0.34


def _prepare_paprika_face_feed(
    src_crop: np.ndarray,
    face_mask_crop: np.ndarray,
    *,
    clahe_clip: float = _PAPRIKA_FACE_CLAHE_DEFAULT,
    skip_clahe: bool = False,
) -> np.ndarray:
    """Scene-matched feed with soft bg fill so paprika never sees a hard square."""
    from workers.animegan_engine import _prepare_frame_for_animegan_scene

    if skip_clahe:
        feed = src_crop.copy()
    else:
        # Prefer face lighting fix (side-lit podcasts); fall back to scene CLAHE.
        try:
            from config.settings import FACE_LIGHTING_FIX
            from workers.face_restore import fix_face_lighting

            if FACE_LIGHTING_FIX:
                feed = fix_face_lighting(src_crop)
            else:
                feed = _prepare_frame_for_animegan_scene(
                    src_crop, clahe_clip=clahe_clip
                )
        except Exception:
            feed = _prepare_frame_for_animegan_scene(
                src_crop, clahe_clip=clahe_clip
            )
    in_face = face_mask_crop > 127
    if not in_face.any():
        return feed
    bg_fill = np.clip(feed[in_face].mean(axis=0), 0, 255).astype(np.uint8)
    mask_soft = cv2.GaussianBlur(face_mask_crop.astype(np.float32), (0, 0), 14.0) / 255.0
    mask3 = np.stack([mask_soft, mask_soft, mask_soft], axis=-1)
    bg3 = bg_fill.astype(np.float32)
    return np.clip(feed.astype(np.float32) * mask3 + bg3 * (1.0 - mask3), 0, 255).astype(np.uint8)


def _infer_paprika_face_crop(
    face_slot: int,
    feed: np.ndarray,
    stylize_patch,
    model,
    device,
    infer_size: int,
    motion_sig: int,
    *,
    use_cache: bool,
) -> np.ndarray:
    if use_cache:
        return _get_cached_face_crop(
            face_slot,
            feed,
            stylize_patch,
            model,
            device,
            infer_size,
            motion_sig=motion_sig,
        )
    return stylize_patch(feed, model, device, infer_size)


def _paprika_crop_quality_score(styled: np.ndarray, face_mask: np.ndarray) -> float:
    """Lower is better.  Used to pick the least-bad CLAHE retry."""
    in_face = face_mask > 127
    if not in_face.any():
        return float("inf")
    lab = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0][in_face]
    a = lab[:, :, 1][in_face].astype(np.float32) - 128.0
    dark_frac = float((L < 95).sum()) / float(max(in_face.sum(), 1))
    red_frac = float((a > 16).sum()) / float(max(in_face.sum(), 1))
    return dark_frac * 2.2 + red_frac * 0.85 + float(L.std()) * 0.018


def _best_paprika_face_crop(
    face_slot: int,
    src_crop: np.ndarray,
    face_mask_crop: np.ndarray,
    stylize_patch,
    model,
    device,
    lm: dict[int, tuple[int, int]],
    out_size: tuple[int, int],
) -> np.ndarray | None:
    """
    Run paprika on a face crop; retry with alternate CLAHE when the first
    result is blotchy.  Returns None when every attempt is unusable.
    """
    motion_sig = _lm_sig(lm)
    clips = (_PAPRIKA_FACE_CLAHE_DEFAULT, *_PAPRIKA_FACE_CLAHE_RETRIES)
    best: np.ndarray | None = None
    best_score = float("inf")

    for i, clip in enumerate(clips):
        feed = _prepare_paprika_face_feed(src_crop, face_mask_crop, clahe_clip=clip)
        raw = _infer_paprika_face_crop(
            face_slot,
            feed,
            stylize_patch,
            model,
            device,
            ANIMEGAN_FACE_INFER_SIZE,
            motion_sig,
            use_cache=(i == 0),
        )
        if raw.shape[:2] != out_size:
            raw = cv2.resize(raw, (out_size[0], out_size[1]), interpolation=cv2.INTER_LANCZOS4)

        if _paprika_crop_too_damaged(raw, face_mask_crop):
            continue

        if not _paprika_crop_needs_cleanup(raw, face_mask_crop):
            return raw

        score = _paprika_crop_quality_score(raw, face_mask_crop)
        if score < best_score:
            best_score = score
            best = raw

    # Only use a fallback retry when it is clearly usable — marginal crops
    # composite as cracked mud (228s podcast footage).
    if best is not None and best_score < 0.42 and not _paprika_crop_too_damaged(best, face_mask_crop):
        return best
    return None


def _paprika_face_crop_scene_matched(
    face_slot: int,
    src_crop: np.ndarray,
    face_mask_crop: np.ndarray,
    stylize_patch,
    model,
    device,
    lm: dict[int, tuple[int, int]],
    out_size: tuple[int, int],
    *,
    scene_prep: bool,
) -> np.ndarray | None:
    """
    Single paprika inference on a face crop.  When scene_prep=True the crop
    comes from the same CLAHE-flattened frame as the body pass.
    """
    feed = _prepare_paprika_face_feed(
        src_crop, face_mask_crop, skip_clahe=scene_prep
    )
    raw = _infer_paprika_face_crop(
        face_slot,
        feed,
        stylize_patch,
        model,
        device,
        ANIMEGAN_FACE_INFER_SIZE,
        _lm_sig(lm),
        use_cache=True,
    )
    if raw.shape[:2] != out_size:
        raw = cv2.resize(raw, (out_size[0], out_size[1]), interpolation=cv2.INTER_LANCZOS4)
    if _paprika_crop_too_damaged(raw, face_mask_crop):
        return None
    return raw


def _head_silhouette_mask(face_hard: np.ndarray) -> np.ndarray:
    """Generous head region covering temple/jaw mud outside the blend oval."""
    return cv2.dilate(face_hard, np.ones((29, 29), np.uint8), iterations=2)


def _feature_region_mask(
    h: int, w: int, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """Soft mask over eyes, brows, lips, and nose — never mud-fill these."""
    feat = np.zeros((h, w), dtype=np.float32)
    for indices in (
        _LEFT_EYE,
        _RIGHT_EYE,
        _LEFT_BROW,
        _RIGHT_BROW,
        _UPPER_LIP,
        _LOWER_LIP,
        _INNER_UPPER_LIP,
    ):
        pts = _local_points(indices, lm, ox, oy)
        if pts is not None:
            cv2.fillConvexPoly(feat, pts, 1.0)
    nose = lm.get(1)
    if nose is not None:
        nx, ny = nose[0] - ox, nose[1] - oy
        if 0 <= nx < w and 0 <= ny < h:
            cv2.circle(feat, (int(nx), int(ny)), max(10, int(min(h, w) * 0.05)), 1.0, -1)
    return cv2.GaussianBlur(feat, (0, 0), 5.0)


def _inject_crop_hf_in_features(
    canvas_crop: np.ndarray,
    raw_crop: np.ndarray,
    lm: dict[int, tuple[int, int]],
    ox: int,
    oy: int,
    *,
    gain: float = 0.92,
) -> np.ndarray:
    """Re-add paprika ink detail inside eyes/lips after skin mud recovery."""
    h, w = canvas_crop.shape[:2]
    feat = _feature_region_mask(h, w, lm, ox, oy)
    if feat.max() < 0.05:
        return canvas_crop

    hs = 2.0
    c_f = canvas_crop.astype(np.float32)
    r_f = raw_crop.astype(np.float32)
    c_lf = cv2.GaussianBlur(c_f.astype(np.uint8), (0, 0), hs).astype(np.float32)
    r_lf = cv2.GaussianBlur(raw_crop, (0, 0), hs).astype(np.float32)
    delta = (r_f - r_lf) - (c_f - c_lf)
    f3 = feat[..., None] * float(np.clip(gain, 0.0, 1.5))
    return np.clip(c_f + delta * f3, 0, 255).astype(np.uint8)


def _apply_feature_restore_pass(
    canvas: np.ndarray,
    source: np.ndarray,
    lm: dict[int, tuple[int, int]],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    raw_crop: np.ndarray | None = None,
) -> np.ndarray:
    """Landmark-driven eyes/brows/lips after skin-tone recovery."""
    crop = canvas[y1:y2, x1:x2].copy()
    src_crop = source[y1:y2, x1:x2]
    if crop.size == 0:
        return canvas

    crop = _refine_cheek_tones(crop, lm, x1, y1)
    crop = _decharcoal_eye_sockets(crop, lm, x1, y1)

    if raw_crop is not None and raw_crop.shape[:2] == crop.shape[:2]:
        crop = _inject_crop_hf_in_features(crop, raw_crop, lm, x1, y1)

    crop = _darken_eyebrows(crop, lm, x1, y1)
    crop = _enhance_eyes(crop, lm, x1, y1)
    crop = _define_cartoon_iris(crop, lm, x1, y1, pure_toon=False)
    crop = _add_eye_sparkle(crop, lm, x1, y1)
    crop = _flatten_lips(crop, src_crop, lm, x1, y1)
    crop = _refine_mouth(crop, src_crop, lm, x1, y1)
    crop = _soften_nose_highlight(crop, lm, x1, y1)
    crop = _finalize_cartoon_shadows(crop, lm, x1, y1)

    out = canvas.copy()
    out[y1:y2, x1:x2] = crop
    return out


def _recover_charcoal_head_tone(
    canvas: np.ndarray,
    source: np.ndarray,
    face_hard: np.ndarray,
    *,
    lm: dict[int, tuple[int, int]] | None = None,
    ox: int = 0,
    oy: int = 0,
    pre_crop: np.ndarray | None = None,
) -> np.ndarray:
    """
    Replace paprika charcoal LF on flat CHEEK skin only — eyes/lips keep
    pre-recovery pixels so features are not washed out.
    """
    head = _head_silhouette_mask(face_hard)
    ys, xs = np.where(head > 127)
    if len(ys) == 0:
        return canvas

    pad = 18
    fh, fw = canvas.shape[:2]
    y1, y2 = max(0, int(ys.min()) - pad), min(fh, int(ys.max()) + pad)
    x1, x2 = max(0, int(xs.min()) - pad), min(fw, int(xs.max()) + pad)

    c_crop = canvas[y1:y2, x1:x2].astype(np.float32)
    s_crop = source[y1:y2, x1:x2].astype(np.float32)
    ch, cw = c_crop.shape[:2]
    m = head[y1:y2, x1:x2].astype(np.float32) / 255.0
    if m.max() < 0.05:
        return canvas

    skin_f = (
        _skin_mask_excluding_features(ch, cw, lm, ox, oy)
        if lm is not None
        else m.copy()
    )
    feat_protect = (
        _feature_region_mask(ch, cw, lm, ox, oy) if lm is not None else np.zeros((ch, cw), np.float32)
    )

    lab = cv2.cvtColor(c_crop.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    canvas_l = lab[:, :, 0]
    mud_w = np.clip((108.0 - canvas_l) / 32.0, 0.0, 1.0) * skin_f
    red_mud = (lab[:, :, 1] > 136.0) & (canvas_l < 108.0) & (skin_f > 0.2)
    mud_w = np.maximum(mud_w, red_mud.astype(np.float32) * 0.75)
    deep_char = (canvas_l < 78.0) & (skin_f > 0.15)
    mud_w = np.where(deep_char, np.maximum(mud_w, 0.82 * skin_f), mud_w)
    mud_w = cv2.GaussianBlur(mud_w, (0, 0), 14.0)

    if float(mud_w.max()) < 0.04:
        return canvas

    hs = 11.0
    c_lf = cv2.GaussianBlur(c_crop.astype(np.uint8), (0, 0), hs).astype(np.float32)
    c_hf = c_crop - c_lf
    s_lf = cv2.GaussianBlur(s_crop.astype(np.uint8), (0, 0), hs).astype(np.float32)

    s_lab = cv2.cvtColor(s_lf.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    s_l = s_lab[:, :, 0]
    lit_s = (skin_f > 0.25) & (s_l > 95.0)
    if lit_s.any():
        lit_ref = float(np.percentile(s_l[lit_s], 58))
        shadow_ref = float(np.clip(lit_ref * 0.66, 96.0, 118.0))
        src_pull = np.clip((105.0 - s_l) / 38.0, 0.0, 1.0) * skin_f
        src_pull = cv2.GaussianBlur(src_pull, (0, 0), 12.0)
        s_lab[:, :, 0] = np.clip(
            s_l * (1.0 - src_pull) + shadow_ref * src_pull, 0, 255
        )
        s_lf = cv2.cvtColor(s_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

    lit = (skin_f > 0.25) & (canvas_l > 118.0)
    if lit.any():
        for ch_i in range(3):
            delta = float(c_lf[:, :, ch_i][lit].mean() - s_lf[:, :, ch_i][lit].mean())
            s_lf[:, :, ch_i] = np.clip(s_lf[:, :, ch_i] + delta * 0.88, 0, 255)

    w3 = mud_w[..., None]
    base = c_lf * (1.0 - w3) + s_lf * w3
    hf_keep = 1.0 - mud_w[..., None] * 0.28
    repaired = np.clip(base + c_hf * hf_keep, 0, 255).astype(np.uint8)

    lift_mask = _shadow_lift_region_mask(
        (head[y1:y2, x1:x2]).astype(np.uint8), c_crop.astype(np.uint8)
    )
    repaired = _apply_face_shadow_lift(repaired, c_crop.astype(np.uint8), lift_mask)

    if pre_crop is not None and pre_crop.shape[:2] == (ch, cw):
        fp = feat_protect[..., None]
        repaired = np.clip(
            pre_crop.astype(np.float32) * fp + repaired.astype(np.float32) * (1.0 - fp),
            0,
            255,
        ).astype(np.uint8)

    skin_blend = cv2.GaussianBlur(skin_f, (0, 0), 6.0)[..., None]
    out = canvas.copy()
    orig = canvas[y1:y2, x1:x2].astype(np.float32)
    out[y1:y2, x1:x2] = np.clip(
        orig * (1.0 - skin_blend) + repaired.astype(np.float32) * skin_blend,
        0,
        255,
    ).astype(np.uint8)
    return out


def _repair_canvas_charcoal_face(
    canvas_crop: np.ndarray,
    canvas_crop_ref: np.ndarray,
    face_mask_crop: np.ndarray,
    lm: dict[int, tuple[int, int]],
    ox: int,
    oy: int,
) -> np.ndarray:
    """
    When every paprika face crop is unusable, repair the charcoal canvas
    inside the oval instead of pasting muddy crop LF.
    """
    lift_mask = _shadow_lift_region_mask(face_mask_crop, canvas_crop_ref)
    out = _apply_face_shadow_lift(canvas_crop.copy(), canvas_crop_ref, lift_mask)
    return _apply_face_shadow_lift(out, canvas_crop_ref, lift_mask)


def _shadow_lift_region_mask(
    face_mask_crop: np.ndarray,
    canvas_crop: np.ndarray,
) -> np.ndarray:
    """
    Shadow mud on side-lit podcast frames often spills outside the tight
    landmark oval.  Lift any dark canvas pixel near the face, not only the
    eroded oval interior used for HF blending.
    """
    dilated = cv2.dilate(face_mask_crop, np.ones((17, 17), np.uint8), iterations=2)
    canvas_l = cv2.cvtColor(canvas_crop.astype(np.uint8), cv2.COLOR_BGR2LAB)[:, :, 0]
    mud = (dilated > 127) & (canvas_l < 125.0)
    lift_mask = mud.astype(np.uint8) * 255
    if int((lift_mask > 127).sum()) < 40:
        lift_mask = cv2.dilate(face_mask_crop, np.ones((9, 9), np.uint8), iterations=1)
    return lift_mask


def _face_paint_looks_charcoal(styled: np.ndarray, face_mask: np.ndarray) -> bool:
    """True when face_paint turned shadow cheeks into near-black mud."""
    in_face = face_mask > 127
    if not in_face.any():
        return False
    L = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB)[:, :, 0]
    dark_frac = float((in_face & (L < 92)).sum()) / float(max(in_face.sum(), 1))
    return dark_frac > 0.12


def _gentle_lift_charcoal_skin(styled: np.ndarray, face_mask: np.ndarray) -> np.ndarray:
    """
    Lift only the charcoal shadow blocks face_paint occasionally emits.
    Does NOT posterize or cel-quantize — keeps the network's line art intact.
    """
    in_face = face_mask > 127
    if not in_face.any():
        return styled
    lab = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    target_l = float(np.percentile(L[in_face], 58))
    target_l = float(np.clip(target_l, 105.0, 145.0))
    mud = in_face & (L < 100.0)
    if not mud.any():
        return styled
    depth = np.clip((104.0 - L) / 55.0, 0.0, 1.0) * in_face.astype(np.float32)
    depth = cv2.GaussianBlur(depth, (0, 0), 8.0)
    pull = depth * 0.82
    lab[:, :, 0] = np.clip(L * (1.0 - pull) + target_l * pull, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _cartoonize_face_skin(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """
    Post face_paint: replace charcoal shadow skin with readable cel bands.

    Runs on the aligned 512 crop after face_paint — kills the red-brown /
    near-black mud blocks while keeping eyes/lips (masked out).
    """
    h, w = styled.shape[:2]
    skin_f = _skin_mask_excluding_features(h, w, lm, ox, oy)
    if skin_f.max() < 0.05:
        return styled

    lab = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    lit = skin_f > 0.3
    lit_ref = float(np.percentile(L[lit], 72)) if lit.any() else 128.0
    shadow_floor = float(np.clip(lit_ref * 0.62, 98.0, 128.0))

    cel = _cel_shade_skin(styled)
    cel_lab = cv2.cvtColor(cel, cv2.COLOR_BGR2LAB).astype(np.float32)
    cel_lab[:, :, 0] = np.maximum(cel_lab[:, :, 0], shadow_floor)
    cel = cv2.cvtColor(cel_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    shadow_skin = (skin_f > 0.2) & (L < shadow_floor + 8.0)
    wt = skin_f * np.clip((shadow_floor + 18.0 - L) / 50.0, 0.0, 1.0)
    wt3 = wt[..., None]
    out = styled.astype(np.float32) * (1.0 - wt3 * 0.88) + cel.astype(np.float32) * wt3 * 0.88

    # Desaturate red-brown mud in deep shadow cheeks.
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    mud = (skin_f > 0.2) & (L < 95.0)
    hsv[:, :, 1] = np.where(mud, hsv[:, :, 1] * 0.72, hsv[:, :, 1])
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def _lift_pasted_face_shadows(
    out: np.ndarray,
    canvas: np.ndarray,
    face_hard: np.ndarray,
) -> np.ndarray:
    """
    After warp-back paste: the full-frame AnimeGAN canvas is often near-black
    on the shadow cheek.  Even a soft mask leaves muddy canvas bleeding in.
    Lift output L inside the face oval wherever the canvas was dark.
    """
    in_face = face_hard > 127
    if not in_face.any():
        return out
    canvas_l = cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    out_lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    lit = in_face & (canvas_l > 118.0)
    if lit.any():
        target_l = float(np.percentile(out_lab[:, :, 0][lit], 55)) * 0.78
    else:
        target_l = 112.0
    target_l = float(np.clip(target_l, 100.0, 135.0))

    shadow = in_face & (canvas_l < 102.0)
    need_lift = shadow & (out_lab[:, :, 0] < target_l)
    if not need_lift.any():
        return out

    depth = np.clip((102.0 - canvas_l) / 55.0, 0.0, 1.0) * in_face.astype(np.float32)
    pull = depth * 0.88
    out_lab[:, :, 0] = np.clip(
        out_lab[:, :, 0] * (1.0 - pull) + target_l * pull,
        0, 255,
    )
    # Kill canvas mud saturation in lifted zones.
    hsv = cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(hsv, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.where(need_lift, hsv[:, :, 1] * 0.78, hsv[:, :, 1])
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def _aligned_portrait_soft_mask(size: int) -> np.ndarray:
    """
    Soft head mask for warping face_paint back onto the frame — mirrors the
    double-Gaussian feather used in AnimeGANv3's facerestorehelper paste path
    (parsing model not bundled here; ellipse + heavy blur is a close substitute).
    """
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (size // 2, size // 2),
        (int(size * 0.36), int(size * 0.44)),
        0,
        0,
        360,
        255,
        -1,
    )
    k = max(3, (size // 5) | 1)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (k, k), size * 0.022)
    soft = cv2.GaussianBlur(soft, (k, k), size * 0.018)
    border = max(8, size // 64)
    soft[:border, :] = 0
    soft[-border:, :] = 0
    soft[:, :border] = 0
    soft[:, -border:] = 0
    return np.clip(soft / 255.0, 0.0, 1.0).astype(np.float32)


def _hf_refine_on_canvas(
    canvas: np.ndarray,
    refined_full: np.ndarray,
    face_hard: np.ndarray,
    *,
    hf_sigma: float = 3.5,
    hf_gain: float = 0.78,
) -> np.ndarray:
    """
    Inject only high-frequency structure from a refined face onto the canvas.

    The canvas keeps its own tone, colour quantization, and outlines — the
    same paprika pass that stylized the body.  Only ink edges, iris detail,
    and lip contours are borrowed from the higher-resolution face re-pass.
    No alpha paste → no floating mask, ghost face, or colour seam.
    """
    if refined_full.shape[:2] != canvas.shape[:2]:
        return canvas
    ref_f = refined_full.astype(np.float32)
    ref_lf = cv2.GaussianBlur(refined_full, (0, 0), hf_sigma).astype(np.float32)
    hf = ref_f - ref_lf
    eroded = cv2.erode(face_hard, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.GaussianBlur(eroded.astype(np.float32) / 255.0, (0, 0), hf_sigma)
    mask3 = np.stack([mask * hf_gain] * 3, axis=-1)
    return np.clip(canvas.astype(np.float32) + hf * mask3, 0, 255).astype(np.uint8)


def _paste_aligned_portrait(
    canvas: np.ndarray,
    styled_aligned: np.ndarray,
    tfm_inv: np.ndarray,
    alpha_mask: np.ndarray,
    *,
    strength: float,
    border_fill: tuple[int, int, int] | None = None,
) -> np.ndarray:
    h, w = canvas.shape[:2]
    if border_fill is None:
        border_fill = (135, 133, 132)
    tfm = tfm_inv.copy()
    tfm[:, 2] += 0.5
    face_full = cv2.warpAffine(styled_aligned, tfm, (w, h), borderValue=border_fill)
    mask_u8 = np.clip(alpha_mask * 255.0, 0, 255).astype(np.uint8)
    mask_full = cv2.warpAffine(mask_u8, tfm, (w, h), borderValue=0)
    mask_full = cv2.GaussianBlur(mask_full, (0, 0), 6.0)
    mask_full = cv2.erode(mask_full, np.ones((5, 5), np.uint8), iterations=1)

    # Poisson seamless clone hides the face_paint vs paprika colour seam.
    moments = cv2.moments(mask_full)
    if moments["m00"] > 500:
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
        margin = 12
        if margin <= cx < w - margin and margin <= cy < h - margin:
            try:
                return cv2.seamlessClone(
                    face_full, canvas, mask_full, (cx, cy), cv2.MIXED_CLONE
                )
            except cv2.error:
                pass

    mask_f = mask_full.astype(np.float32) / 255.0
    core_al = cv2.erode(mask_u8, np.ones((17, 17), np.uint8), iterations=1)
    core_full = cv2.warpAffine(core_al, tfm, (w, h), borderValue=0).astype(np.float32) / 255.0
    core_full = cv2.GaussianBlur(core_full, (0, 0), 4.0)
    mask_f = np.maximum(mask_f, core_full)
    mask_f = np.clip(mask_f * float(np.clip(strength, 0.0, 1.0)), 0.0, 1.0)
    a3 = mask_f[..., None]
    out = canvas.astype(np.float32) * (1.0 - a3) + face_full.astype(np.float32) * a3
    return np.clip(out, 0, 255).astype(np.uint8)


def _filter_trackable_faces(
    faces: list[dict[int, tuple[int, int]]],
    frame_w: int,
    *,
    content_w: int | None = None,
) -> list[dict[int, tuple[int, int]]]:
    """
    Drop side-profile micro-detections and split-screen false positives.
    AnimeGANv3 skips faces whose inter-eye distance is below a few pixels.
    ``content_w`` (letterbox-aware) keeps panel faces alive on padded Shorts.
    """
    if not faces:
        return faces
    ref_w = int(content_w) if content_w and content_w > 0 else frame_w
    min_eye = max(_MIN_EYE_DIST_PX, ref_w * _MIN_EYE_DIST_FRAC)
    # 360p / Haar-fallback faces often lack a perfect 5-point set — still
    # keep them if the bbox is large enough for the square face_paint path.
    min_area = max(28.0 * 28.0, (ref_w * 0.06) ** 2)
    scored: list[tuple[float, dict[int, tuple[int, int]]]] = []
    for lm in faces:
        area = _face_bbox_area(lm)
        f5p = _five_point_landmarks(lm)
        if f5p is None:
            if area >= min_area:
                scored.append((area, lm))
            continue
        eye_dist = _eye_distance_f5p(f5p)
        if eye_dist < min_eye and area < min_area:
            continue
        scored.append((area, lm))
    if not scored:
        return []
    scored.sort(key=lambda x: x[0], reverse=True)
    f5p_main = _five_point_landmarks(scored[0][1])
    primary_eye = _eye_distance_f5p(f5p_main) if f5p_main is not None else 0.0
    kept: list[dict[int, tuple[int, int]]] = []
    for area, lm in scored:
        f5p = _five_point_landmarks(lm)
        if f5p is None:
            continue
        eye_dist = _eye_distance_f5p(f5p)
        if len(kept) > 0 and eye_dist < primary_eye * 0.42:
            continue
        if area < scored[0][0] * 0.12 and len(kept) > 0:
            continue
        kept.append(lm)
    return kept


def _cel_quantize_lab_bands(bgr: np.ndarray, n_levels: int = 3, mix: float = 0.72) -> np.ndarray:
    """Quantize L into flat cel bands — artistic flattening, not exposure correction."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    step = 255.0 / float(n_levels)
    L_q = np.floor(L / step) * step + step * 0.5
    lab[:, :, 0] = np.clip(L * (1.0 - mix) + L_q * mix, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _blend_region(
    base: np.ndarray, overlay: np.ndarray, mask_f: np.ndarray, amount: float
) -> np.ndarray:
    m3 = np.clip(mask_f[..., None] * float(amount), 0.0, 1.0)
    return np.clip(
        base.astype(np.float32) * (1.0 - m3) + overlay.astype(np.float32) * m3,
        0,
        255,
    ).astype(np.uint8)


def _cel_flatten_skin(
    styled: np.ndarray, skin_f: np.ndarray, *, n_levels: int = 3
) -> np.ndarray:
    """Remove micro texture and collapse skin into hard cel bands."""
    skin = skin_f > 0.22
    if not skin.any():
        return styled

    smooth = cv2.bilateralFilter(styled, 9, 58, 58)
    denoise = _blend_region(styled, smooth, skin_f, 0.78)
    cel = _cel_quantize_lab_bands(denoise, n_levels=n_levels, mix=0.94)
    cel = cv2.bilateralFilter(cel, 7, 48, 48)
    return _blend_region(denoise, cel, skin_f, 0.86)


def _cel_flatten_neck_band(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int, skin_f: np.ndarray
) -> np.ndarray:
    """Flatten neck shadow below the chin into a clean cel shape."""
    h, w = styled.shape[:2]
    chin_y = None
    for idx in (152, 175, 148):
        pt = lm.get(idx)
        if pt is not None:
            chin_y = pt[1] - oy
            break
    if chin_y is None:
        return styled
    band = np.zeros((h, w), dtype=np.float32)
    y0 = int(np.clip(chin_y + 2, 0, h - 1))
    band[y0:, :] = 1.0
    band *= skin_f
    band = cv2.GaussianBlur(band, (0, 0), 8.0)
    smooth = cv2.bilateralFilter(styled, 11, 65, 65)
    cel = _cel_quantize_lab_bands(smooth, n_levels=2, mix=0.92)
    return _blend_region(styled, cel, band, 0.82)


def _cel_simplify_hair(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """Collapse hair above the brows into larger flat color masses."""
    h, w = styled.shape[:2]
    brow_ys = [lm[i][1] - oy for i in (*_LEFT_BROW, *_RIGHT_BROW) if i in lm]
    if not brow_ys:
        return styled
    brow_y = int(np.median(brow_ys))
    hair = np.zeros((h, w), dtype=np.uint8)
    hair[: max(0, brow_y - 2), :] = 255
    oval = _face_oval_points(lm)
    if oval is not None:
        local = oval.copy()
        local[:, 0] -= ox
        local[:, 1] -= oy
        oval_m = np.zeros((h, w), dtype=np.uint8)
        if len(local) >= 8:
            cv2.fillPoly(oval_m, [local.astype(np.int32)], 255)
        hair = cv2.bitwise_and(hair, oval_m)
    hair_f = cv2.GaussianBlur(hair.astype(np.float32), (0, 0), 6.0) / 255.0
    if hair_f.max() < 0.05:
        return styled
    smooth = cv2.bilateralFilter(styled, 11, 68, 68)
    cel = _cel_quantize_lab_bands(smooth, n_levels=2, mix=0.88)
    return _blend_region(styled, cel, hair_f, 0.78)


def _ink_stroke_polylines(
    out: np.ndarray,
    pts: np.ndarray | None,
    *,
    closed: bool,
    width: int,
    strength: float = 0.62,
) -> np.ndarray:
    if pts is None or len(pts) < 2:
        return out
    h, w = out.shape[:2]
    overlay = out.copy()
    ink_bgr = (26, 22, 20)
    cv2.polylines(overlay, [pts.astype(np.int32)], closed, ink_bgr, width, cv2.LINE_AA)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.polylines(mask, [pts.astype(np.int32)], closed, 255, width + 1, cv2.LINE_AA)
    mask_f = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.7) / 255.0
    return _blend_region(out, overlay, mask_f, strength)


def _adaptive_cel_outlines(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """Landmark-guided ink for jaw, lids, nose, and lips — no photo edge halos."""
    h, w = styled.shape[:2]
    lw = max(1, int(min(h, w) * 0.0048))
    out = styled

    jaw_ids = [378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93]
    jaw_pts = _local_points(jaw_ids, lm, ox, oy)
    out = _ink_stroke_polylines(out, jaw_pts, closed=False, width=lw, strength=0.48)

    for brow_ids in (_LEFT_BROW, _RIGHT_BROW):
        pts = _local_points(brow_ids, lm, ox, oy)
        out = _ink_stroke_polylines(out, pts, closed=False, width=max(1, lw - 1), strength=0.42)

    for eye_ids in (_LEFT_EYE, _RIGHT_EYE):
        pts = _local_points(eye_ids, lm, ox, oy)
        out = _ink_stroke_polylines(out, pts, closed=True, width=max(1, lw - 1), strength=0.45)

    nose_ids = [168, 6, 197, 195, 5, 4, 1, 2]
    nose_pts = _local_points(nose_ids, lm, ox, oy)
    out = _ink_stroke_polylines(out, nose_pts, closed=False, width=max(1, lw - 1), strength=0.38)

    for lip_ids in (_UPPER_LIP, _LOWER_LIP):
        pts = _local_points(lip_ids, lm, ox, oy)
        out = _ink_stroke_polylines(out, pts, closed=True, width=max(1, lw - 1), strength=0.42)

    return out



def _soften_face_highlight_blowouts(
    styled: np.ndarray, face_mask_crop: np.ndarray
) -> np.ndarray:
    """Pull chalk-white cheek/forehead blobs back toward natural face highlights."""
    sel = face_mask_crop > 127
    if int(sel.sum()) < 40:
        return styled
    lab = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    p88 = float(np.percentile(L[sel], 88))
    cap = float(np.clip(max(p88, 155.0), 155.0, 188.0))
    hot = sel & (L > cap)
    if hot.any():
        L[hot] = L[hot] * 0.45 + cap * 0.55
    lab[:, :, 0] = np.clip(L, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)



def _cel_art_animegan2_face_crop(
    styled: np.ndarray,
    source_crop: np.ndarray,
    lm: dict[int, tuple[int, int]],
    ox: int,
    oy: int,
) -> np.ndarray:
    """
    Light cleanup on face_paint — keep network texture/linework.

    Heavy cel bands + landmark ink were turning podcast faces muddy
    (charcoal cheeks, chalk patches, dirty outlines). Eyes/brows/lips only.
    """
    out = _decharcoal_eye_sockets(styled, lm, ox, oy)
    out = _darken_eyebrows(out, lm, ox, oy)
    out = _enhance_eyes(out, lm, ox, oy, pure_toon=False)
    out = _flatten_lips(out, source_crop, lm, ox, oy)
    out = _refine_mouth(out, source_crop, lm, ox, oy)
    out = _define_cartoon_iris(out, lm, ox, oy, pure_toon=False)
    return out


def _stylize_face_animegan_face_paint_square(
    canvas: np.ndarray,
    source: np.ndarray,
    lm: dict[int, tuple[int, int]],
    face_hard: np.ndarray,
    *,
    face_slot: int,
    feather_sigma: float,
    crop_pad: float,
    source_is_scene_prep: bool,
    yaw_deg: float | None = None,
    motion_px: float | None = None,
) -> np.ndarray:
    """face_paint on a lighting-flattened square crop — stable on yawed podcast heads."""
    h, w = canvas.shape[:2]
    face_scale = _face_scale_in_frame(lm, source)
    yaw = yaw_deg if yaw_deg is not None else _face_yaw_deg(lm)
    motion = motion_px if motion_px is not None else _head_motion_speed(face_slot, lm)
    # Micro faces need a touch more context; extreme lean-ins do not.
    pad_base = crop_pad + (0.06 if face_scale < _FACE_SCALE_MICRO else 0.0)
    pad = _yaw_adaptive_crop_pad(pad_base, yaw, motion)
    x1, y1, x2, y2 = _face_square_crop(lm, h, w, pad=pad)
    canvas_crop = canvas[y1:y2, x1:x2]
    src_crop = source[y1:y2, x1:x2]
    if canvas_crop.size == 0 or src_crop.size == 0:
        return canvas

    face_mask_crop = face_hard[y1:y2, x1:x2]
    if (face_mask_crop > 127).sum() < 30:
        return canvas

    model, device, stylize_patch = _get_face_paint_model()
    if model is None:
        return canvas

    # Clarity upgrade: lighting + optional restore *before* stylize so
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

    # Avoid double CLAHE/gamma when restore_face_crop already ran lighting fix.
    if not source_is_scene_prep and not lighting_done:
        from workers.animegan_engine import _prepare_frame_for_animegan_scene

        src_crop = _prepare_frame_for_animegan_scene(src_crop)

    # Mild flatten: aggressive crush was producing charcoal cheek blotches.
    flat = _flatten_feed_for_face_paint(src_crop, face_mask_crop, aggressive=False)
    out_size = (x2 - x1, y2 - y1)
    pose_sig = _lm_sig(lm)
    # L1 GPU cache: talking-head crops are near-static — skip face_paint forward
    # on hits. Cel-art + paste still run every frame so landmarks stay locked.
    styled = _get_cached_face_crop(
        face_slot,
        flat,
        stylize_patch,
        model,
        device,
        ANIMEGAN_FACE_INFER_SIZE,
        motion_sig=None,
    )
    if styled.shape[:2] != (out_size[1], out_size[0]):
        styled = cv2.resize(styled, out_size, interpolation=cv2.INTER_LANCZOS4)

    # Skip paste on broken grey / chalk crops — scene AnimeGAN face is safer.
    if _face_crop_is_heatmap_failure(styled, face_mask_crop):
        _face_crop_cache.pop(face_slot, None)
        return canvas

    if _face_paint_pose_sig.get(face_slot) == pose_sig and motion < 5.0:
        styled = _temporal_blend_face_texture(face_slot, styled)
    else:
        _face_texture_ema[face_slot] = styled.copy()
    _face_paint_pose_sig[face_slot] = pose_sig

    styled = _cel_art_animegan2_face_crop(styled, src_crop, lm, x1, y1)
    # Kill chalk cheek/forehead blowouts, then match neck-ring tone to the scene.
    styled = _soften_face_highlight_blowouts(styled, face_mask_crop)
    styled = _harmonize_face_to_canvas_ring(
        styled, canvas_crop, face_mask_crop, amount=0.72, lit_only=False
    )

    # Never alpha-replace the oval: that is exactly the grey circular sticker.
    # Pale / style-mismatched / chalk crops → keep the scene paprika face.
    if _face_crop_too_pale(styled, canvas_crop, face_mask_crop, delta_l=18.0):
        _face_crop_cache.pop(face_slot, None)
        return canvas
    if _face_crop_style_mismatch(styled, canvas_crop, face_mask_crop):
        _face_crop_cache.pop(face_slot, None)
        return canvas
    if _face_crop_is_heatmap_failure(styled, face_mask_crop):
        _face_crop_cache.pop(face_slot, None)
        return canvas

    # Multi-band / freq / alpha — see FACE_BLEND_MODE (default laplacian).
    return _blend_face_onto_canvas(
        canvas,
        styled,
        y1,
        y2,
        x1,
        x2,
        face_hard,
        sigma=max(2.5, float(feather_sigma) * 0.55),
        hf_sigma=2.0,
        hf_gain=0.75,
    )


def _stylize_face_animegan_face_paint_aligned(
    canvas: np.ndarray,
    source: np.ndarray,
    lm: dict[int, tuple[int, int]],
    *,
    strength: float,
    source_is_scene_prep: bool,
) -> np.ndarray | None:
    """
    Aligned face_paint for side-lit / charcoal-scene frames.

    Paprika full-frame muds shadow cheeks; face_paint on a lighting-flattened
    512 warp gives readable eyes/lips and Poisson paste hides the body seam.
    """
    f5p = _five_point_landmarks(lm)
    if f5p is None:
        return None

    from workers.dctnet_align import warp_and_crop_face

    feed_src = source
    align_size = ANIMEGAN_FACE_INFER_SIZE
    aligned, tfm_inv = warp_and_crop_face(
        feed_src, f5p, ratio=_ANIMEGAN_ALIGN_RATIO, crop_size=(align_size, align_size)
    )
    if not source_is_scene_prep:
        try:
            from config.settings import FACE_LIGHTING_FIX
            from workers.face_restore import fix_face_lighting

            if FACE_LIGHTING_FIX:
                aligned = fix_face_lighting(aligned)
            else:
                from workers.animegan_engine import _prepare_frame_for_animegan_scene

                aligned = _prepare_frame_for_animegan_scene(aligned)
        except Exception:
            from workers.animegan_engine import _prepare_frame_for_animegan_scene

            aligned = _prepare_frame_for_animegan_scene(aligned)
    alpha = _aligned_portrait_soft_mask(align_size)
    flat = _flatten_feed_for_face_paint(
        aligned, (alpha * 255.0).astype(np.uint8), aggressive=False
    )

    model, device, stylize_patch = _get_face_paint_model()
    if model is None:
        return None

    styled = stylize_patch(flat, model, device, align_size)
    if styled.shape[:2] != (align_size, align_size):
        styled = cv2.resize(styled, (align_size, align_size), interpolation=cv2.INTER_LANCZOS4)

    return _paste_aligned_portrait(
        canvas, styled, tfm_inv, alpha, strength=float(np.clip(strength, 0.0, 1.0))
    )


def _side_profile_settings() -> tuple[bool, float, float, float]:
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

    # Soft composite — scale oval by side strength so jaw seams stay gentle.
    blend_mask = soft if soft.max() > 0 else face_hard
    blend_mask = np.clip(
        blend_mask.astype(np.float32) * float(strength), 0, 255
    ).astype(np.uint8)
    return _blend_face_onto_canvas(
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


def _stylize_face_paprika_scene_unified(
    canvas: np.ndarray,
    source: np.ndarray,
    lm: dict[int, tuple[int, int]],
    face_hard: np.ndarray,
    *,
    face_slot: int,
    feather_sigma: float,
    crop_pad: float,
    source_is_scene_prep: bool = False,
) -> np.ndarray:
    """
    Minimal animegan2 face path — two stages only:
      1. Ring harmonize paprika face crop to canvas neck/hair tone
      2. Blend composite (laplacian / freq / alpha via FACE_BLEND_MODE)
    """
    h, w = canvas.shape[:2]
    x1, y1, x2, y2 = _face_square_crop(lm, h, w, pad=crop_pad)
    canvas_crop = canvas[y1:y2, x1:x2]
    src_crop = source[y1:y2, x1:x2]
    if canvas_crop.size == 0 or src_crop.size == 0:
        return canvas

    face_mask_crop = face_hard[y1:y2, x1:x2]
    if (face_mask_crop > 127).sum() < 30:
        return canvas

    model, device, stylize_patch = _get_scene_paprika_model()
    if model is None:
        return canvas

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

    raw = _harmonize_face_to_canvas_ring(raw, canvas_crop, face_mask_crop, amount=0.82)
    if _face_crop_is_heatmap_failure(raw, face_mask_crop):
        return canvas
    if _face_crop_style_mismatch(raw, canvas_crop, face_mask_crop):
        return canvas

    return _blend_face_onto_canvas(
        canvas,
        raw,
        y1,
        y2,
        x1,
        x2,
        face_hard,
        sigma=max(2.5, float(feather_sigma) * 0.55),
        hf_sigma=2.0,
        hf_gain=0.55,
    )


def _stylize_face_animegan_aligned(
    canvas: np.ndarray,
    source: np.ndarray,
    lm: dict[int, tuple[int, int]],
    *,
    strength: float,
    harmonize_amount: float,
    feather_sigma: float,
    face_slot: int,
    pure_toon: bool,
    source_is_scene_prep: bool = False,
    animegan2: bool = False,
) -> np.ndarray | None:
    """
    Scene-unified paprika crop: same model and prep as the body, sharper
    face inference scale, ring-harmonized frequency blend onto the canvas.
    """
    f5p = _five_point_landmarks(lm)
    if f5p is None:
        return None
    h, w = source.shape[:2]
    if _eye_distance_f5p(f5p) < max(_MIN_EYE_DIST_PX, w * _MIN_EYE_DIST_FRAC):
        return None

    # Tight oval for animegan2 — larger expand + seg refine made circular helmets.
    oval_expand = 1.02 if animegan2 else 1.08
    _, face_hard = _face_oval_mask(h, w, lm, expand=oval_expand)
    if face_hard.max() == 0:
        return None
    yaw = _face_yaw_deg(lm)
    motion = _head_motion_speed(face_slot, lm)
    if not animegan2:
        refined_mask = _segmentation_refined_mask(face_hard)
        if refined_mask is not None and abs(yaw) < 32 and motion < 10.0:
            face_hard = refined_mask

    # animegan2 scene is paprika — face must use the SAME weights. face_paint_512
    # is a different style and was the root of grey circular "stickers".
    if animegan2:
        return _stylize_face_paprika_scene_unified(
            canvas,
            source,
            lm,
            face_hard,
            face_slot=face_slot,
            feather_sigma=min(float(feather_sigma), 4.5),
            crop_pad=0.36,
            source_is_scene_prep=source_is_scene_prep,
        )

    # Near side-profile: never face_paint (frontal prior). Paprika only.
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
            canvas,
            source,
            lm,
            face_hard,
            face_slot=face_slot,
            feather_sigma=feather_sigma,
            crop_pad=0.38,
            source_is_scene_prep=source_is_scene_prep,
            yaw_deg=yaw,
            motion_px=motion,
        )

    return _stylize_face_paprika_scene_unified(
        canvas,
        source,
        lm,
        face_hard,
        face_slot=face_slot,
        feather_sigma=feather_sigma,
        crop_pad=0.38,
        source_is_scene_prep=source_is_scene_prep,
    )


# --------------------------------------------------------------------------
# Primary engine: DCT-Net (geometry-aware, aligned crop)
# --------------------------------------------------------------------------


def _stylize_face_dctnet(
    canvas: np.ndarray, source: np.ndarray, lm: dict[int, tuple[int, int]], *, strength: float
) -> np.ndarray | None:
    f5p = _five_point_landmarks(lm)
    if f5p is None:
        return None

    from workers.dctnet_align import warp_and_crop_face
    from workers.dctnet_face_engine import BOX_WIDTH, HEAD_RATIO, get_alpha_mask, stylize_aligned_crop

    h, w = canvas.shape[:2]
    aligned, tfm_inv = warp_and_crop_face(source, f5p, ratio=HEAD_RATIO, crop_size=(BOX_WIDTH, BOX_WIDTH))

    styled = stylize_aligned_crop(aligned)
    if styled is None:
        return None
    if styled.shape[:2] != (BOX_WIDTH, BOX_WIDTH):
        styled = cv2.resize(styled, (BOX_WIDTH, BOX_WIDTH), interpolation=cv2.INTER_LANCZOS4)

    skin = _dominant_skin_cel(styled, np.full(styled.shape[:2], 255, dtype=np.uint8))
    styled = _declutter(styled, skin, strip_padding=True)

    alpha_mask = get_alpha_mask()
    if alpha_mask is None:
        return None

    # DCT-Net's raw output can be noticeably paler/cooler than the real
    # source face (it's a stylization net, not a color-preserving filter) —
    # pull it back toward the actual source skin tone, sampled only inside
    # the model's own head mask, so the composite doesn't show a bright
    # "porcelain mask" mismatch at the blend edge.
    mask_u8 = np.clip(alpha_mask * 255.0, 0, 255).astype(np.uint8)
    styled = _harmonize(styled, aligned, mask_u8, amount=0.6)

    head_full = cv2.warpAffine(styled, tfm_inv, (w, h), borderValue=(0, 0, 0))
    mask_full = cv2.warpAffine(alpha_mask, tfm_inv, (w, h), borderValue=(0, 0, 0))
    mask_full = np.clip(mask_full, 0.0, 1.0)

    skin_full = _dominant_skin_cel(styled, mask_u8)
    canvas_clean = _normalize_blend_ring(canvas, (mask_full * 255).astype(np.uint8), skin_full)

    a3 = (mask_full * float(np.clip(strength, 0.0, 1.0)))[..., None]
    out = canvas_clean.astype(np.float32) * (1.0 - a3) + head_full.astype(np.float32) * a3
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Fallback engine: AnimeGAN face_paint_512_v2 (simple square crop)
# --------------------------------------------------------------------------


def _get_scene_paprika_model():
    """Same paprika checkpoint as the full-frame scene pass."""
    global _scene_model, _scene_device, _scene_stylize_patch_fn
    if _scene_model is None:
        try:
            from config.settings import ANIMEGAN_PRETRAINED
            from workers.animegan_engine import get_device, load_generator, stylize_patch

            _scene_device = get_device()
            _scene_model = load_generator(ANIMEGAN_PRETRAINED)
            _scene_stylize_patch_fn = stylize_patch
        except Exception as exc:
            print(f"[WARN] face_enhance: scene paprika unavailable ({exc}); faces left as-is.")
            return None, None, None
    return _scene_model, _scene_device, _scene_stylize_patch_fn


def _get_face_paint_model():
    global _face_model, _face_device, _stylize_patch_fn, _model_load_failed
    if _model_load_failed:
        return None, None, None
    if _face_model is None:
        try:
            from workers.animegan_engine import get_device, load_generator, stylize_patch

            _face_device = get_device()
            _face_model = load_generator(FACE_PAINT_MODEL)
            _stylize_patch_fn = stylize_patch
        except Exception as exc:  # pragma: no cover - defensive, e.g. no network on first run
            print(f"[WARN] face_enhance: could not load '{FACE_PAINT_MODEL}' ({exc}); faces left as-is.")
            _model_load_failed = True
            return None, None, None
    return _face_model, _face_device, _stylize_patch_fn


def _face_square_crop(
    lm: dict[int, tuple[int, int]], h: int, w: int, *, pad: float = 0.45
) -> tuple[int, int, int, int]:
    oval = _face_oval_points(lm)
    if oval is None:
        return 0, 0, w, h
    x, y, bw, bh = cv2.boundingRect(oval)
    cx, cy = x + bw // 2, y + bh // 2
    side = max(int(max(bw, bh) * (1.0 + pad * 2.0)), 48)
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)
    x1 = max(0, x2 - side)
    y1 = max(0, y2 - side)
    return x1, y1, x2, y2


def _harmonize(face: np.ndarray, reference: np.ndarray, mask: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0 or face.size == 0 or reference.size == 0:
        return face
    face_lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = mask > 127
    use_mask = sel.sum() > 300
    out = face_lab.copy()
    for c in range(3):
        fp = face_lab[:, :, c]
        rp = ref_lab[:, :, c]
        fv = fp[sel] if use_mask else fp
        rv = rp[sel] if use_mask else rp
        f_mean, f_std = float(fv.mean()), float(fv.std()) + 1e-3
        r_mean, r_std = float(rv.mean()), float(rv.std()) + 1e-3
        matched = (fp - f_mean) * (r_std / f_std) + r_mean
        out[:, :, c] = fp * (1.0 - amount) + matched * amount
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _harmonize_face_to_canvas_ring(
    face: np.ndarray,
    canvas_crop: np.ndarray,
    face_mask_crop: np.ndarray,
    *,
    amount: float = 0.90,
    lit_only: bool = False,
) -> np.ndarray:
    """
    Pull the paprika face crop toward the canvas neck/hair ring so LF colour
    matches before frequency blending.  Mean-shift only (preserves local ink).
    """
    if face.size == 0 or canvas_crop.size == 0:
        return face

    dil = cv2.dilate(face_mask_crop, np.ones((13, 13), np.uint8), iterations=1)
    inner = cv2.erode(face_mask_crop, np.ones((5, 5), np.uint8), iterations=1)
    ring = cv2.subtract(dil, inner)
    ring_sel = ring > 127
    oval_sel = inner > 127
    ref_sel = ring_sel if ring_sel.sum() > 40 else oval_sel
    if lit_only:
        canvas_l = cv2.cvtColor(canvas_crop.astype(np.uint8), cv2.COLOR_BGR2LAB)[:, :, 0]
        lit_ring = ref_sel & (canvas_l > 112.0)
        if lit_ring.sum() > 24:
            ref_sel = lit_ring
    if not ref_sel.any():
        return face

    inner_sel = inner > 127
    if inner_sel.any():
        canvas_l_mean = float(
            cv2.cvtColor(canvas_crop.astype(np.uint8), cv2.COLOR_BGR2LAB)[:, :, 0][inner_sel].mean()
        )
        if canvas_l_mean < 118.0:
            return face

    face_lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    canvas_lab = cv2.cvtColor(canvas_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    out_lab = face_lab.copy()
    for c in range(3):
        delta = (
            float(canvas_lab[:, :, c][ref_sel].mean())
            - float(face_lab[:, :, c][ref_sel].mean())
        )
        out_lab[:, :, c] = np.clip(face_lab[:, :, c] + delta * amount, 0, 255)
    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _local_points(
    indices: list[int], lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray | None:
    pts = [(lm[i][0] - ox, lm[i][1] - oy) for i in indices if i in lm]
    return np.array(pts, dtype=np.int32) if len(pts) >= 3 else None


def _soften_nose_highlight(styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int) -> np.ndarray:
    """
    face_paint tends to render the nose bridge/tip as a hard bright wedge
    instead of a soft cartoon shade. Purely local (bounded to the nose
    landmarks) and threshold-relative to the nose's own local brightness
    — not a fixed global value — so it adapts to any face, lighting, or
    skin tone instead of just this one video.
    """
    pts = _local_points(_NOSE_REGION, lm, ox, oy)
    if pts is None:
        return styled
    x, y, bw, bh = cv2.boundingRect(pts)
    pad = max(4, int(max(bw, bh) * 0.4))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1c, y1c = min(styled.shape[1], x + bw + pad), min(styled.shape[0], y + bh + pad)
    if x1c <= x0 or y1c <= y0:
        return styled
    region = styled[y0:y1c, x0:x1c]
    if region.size == 0:
        return styled
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float32)
    local_med = float(np.median(gray))
    hot = np.clip((gray - (local_med + 26.0)) / 45.0, 0.0, 1.0)
    if hot.max() <= 0:
        return styled
    softened = cv2.GaussianBlur(region, (0, 0), 2.5)
    # Reduced from 0.8 to 0.35 — the original high opacity was over-blurring
    # the whole nose zone, making it undefined. 0.35 only takes the sharp
    # specular peak off without smearing the nose structure.
    a = (hot * 0.35)[..., None]
    out_region = region.astype(np.float32) * (1 - a) + softened.astype(np.float32) * a
    out = styled.copy()
    out[y0:y1c, x0:x1c] = np.clip(out_region, 0, 255).astype(np.uint8)
    return out


_OPEN_MOUTH_RATIO = 0.12


def _mouth_openness(lm: dict[int, tuple[int, int]]) -> float:
    """Inner-lip gap as a fraction of mouth width — proportional, so it
    means the same thing on a close-up face crop or a wide shot."""
    top, bot = lm.get(13), lm.get(14)
    left, right = lm.get(61), lm.get(291)
    if None in (top, bot, left, right):
        return 0.0
    gap = ((top[0] - bot[0]) ** 2 + (top[1] - bot[1]) ** 2) ** 0.5
    width = ((left[0] - right[0]) ** 2 + (left[1] - right[1]) ** 2) ** 0.5
    return gap / width if width > 1 else 0.0


def _reconstruct_open_mouth(
    styled: np.ndarray, source_crop: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """
    Rebuild the inner mouth aperture (teeth/tongue/cavity) from the
    *source* photo's real brightness pattern, not the network's own
    render there — face_paint's mouth interior on a talking, mid-speech
    shot is its weakest spot (same root cause `_flatten_lips` fixes for
    the lips), often collapsing to a flat dark hole even when the real
    speaker is clearly mid-smile with teeth visible.

    Classified per pixel, not a fixed "teeth are up top" band: each
    source pixel inside the aperture is bright (teeth) or dark (cavity/
    tongue-shadow) relative to *that aperture's own* range, so whatever
    the real photo shows — a full smile, one visible tooth row, or no
    teeth at all — carries over in the same place and shape rather than
    being guessed. If the source aperture has too little of its own
    contrast to tell teeth from cavity (very small or near-closed gap),
    we leave the network's render untouched rather than invent teeth.
    """
    upper_local = _local_points(_INNER_UPPER_LIP, lm, ox, oy)
    lower_local = _local_points(_INNER_LOWER_LIP, lm, ox, oy)
    if upper_local is None or lower_local is None:
        return styled
    if source_crop.shape[:2] != styled.shape[:2]:
        return styled
    poly = np.vstack([upper_local, lower_local[::-1]]).astype(np.int32)
    mask = np.zeros(styled.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    if mask.sum() < 30 * 255:
        return styled

    gray_full = cv2.cvtColor(source_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    zone = mask > 0
    region_gray = gray_full[zone]
    lo = float(np.percentile(region_gray, 20))
    hi = float(np.percentile(region_gray, 80))
    if hi - lo < 8:
        return styled

    bright_zone = zone & (gray_full >= (lo + (hi - lo) * 0.6))
    dark_zone = zone & ~bright_zone

    src_f = source_crop.astype(np.float32)
    cavity = src_f[dark_zone].mean(axis=0) if dark_zone.any() else src_f[zone].mean(axis=0)
    # Warm/deepen slightly so it reads as a mouth interior rather than a
    # flat black cutout, without losing the real tone (open mouths often
    # show a reddish tongue/throat tint, not pure black).
    cavity = np.clip(cavity * 1.15 + np.array([0.0, 0.0, 10.0], dtype=np.float32), 0, 255)

    fill = styled.astype(np.float32).copy()
    fill[dark_zone] = cavity
    if bright_zone.any():
        # Blend toward cartoon tooth-white rather than hard-replacing it.
        # A full 100% white fill over AnimeGAN's own tooth rendering often
        # created a "pasted sticker teeth" look, especially when the landmark
        # polygon didn't perfectly match the stylized tooth boundary.
        # 70% blend keeps the flat cel-white look while retaining some of the
        # AnimeGAN contour underneath, so the teeth feel part of the face.
        existing = styled.astype(np.float32)[bright_zone]
        tooth_white = np.array([238.0, 240.0, 245.0], dtype=np.float32)
        fill[bright_zone] = existing * 0.30 + tooth_white * 0.70
    fill = cv2.GaussianBlur(fill, (0, 0), 1.1)

    mask_soft = cv2.GaussianBlur(mask, (0, 0), 1.2).astype(np.float32) / 255.0
    # Cap composite alpha at 0.75 — same motivation as the tooth-white blend:
    # a full hard paste (1.0) could look detached from the face; 0.75 lets
    # enough of the styled base show through that the mouth reads as integrated.
    a = mask_soft[..., None] * 0.75
    out = styled.astype(np.float32) * (1 - a) + fill * a
    return np.clip(out, 0, 255).astype(np.uint8)


def _flatten_lips(
    styled: np.ndarray, source_crop: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """
    face_paint's weakest spot after the open-mouth interior is the lip
    *flesh* itself (the vermillion band between the outer lip edge and
    the inner mouth aperture) — on a talking, mid-speech mouth it often
    collapses that band into a muddy near-black smudge with none of the
    clean, flat color a cartoon mouth should have. `_refine_mouth` only
    draws a thin contour line on top of whatever's already there, so a
    bad base fill stayed bad no matter how good the line looked.

    Fix: sample the *real* lip color from the original source photo
    (always has more usable color than the collapsed network output),
    cel-ify it (push saturation/value up a touch, the way every flat-cel
    cartoon renders lips brighter than a real photo would), and lay it
    down as a clean two-tone fill — upper lip a touch deeper, lower lip
    a touch fuller/brighter — before the line-art pass goes on top. This
    only ever fixes the lip band itself; the inner mouth aperture (teeth/
    cavity) is untouched here and still handled by `_reconstruct_open_mouth`.
    """
    outer_upper = _local_points(_UPPER_LIP, lm, ox, oy)
    outer_lower = _local_points(_LOWER_LIP, lm, ox, oy)
    inner_upper = _local_points(_INNER_UPPER_LIP, lm, ox, oy)
    inner_lower = _local_points(_INNER_LOWER_LIP, lm, ox, oy)
    if outer_upper is None or outer_lower is None or inner_upper is None or inner_lower is None:
        return styled
    if source_crop.shape[:2] != styled.shape[:2]:
        return styled

    h, w = styled.shape[:2]

    def _band_mask(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
        poly = np.vstack([outer, inner[::-1]]).astype(np.int32)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [poly], 255)
        return m

    upper_band = _band_mask(outer_upper, inner_upper)
    lower_band = _band_mask(outer_lower, inner_lower)
    lip_band = cv2.bitwise_or(upper_band, lower_band)
    if lip_band.sum() < 20 * 255:
        return styled

    def _cel_tone(mask: np.ndarray) -> np.ndarray | None:
        px = source_crop[mask > 0].astype(np.float32)
        if len(px) < 6:
            return None
        base = np.median(px, axis=0)
        hsv = cv2.cvtColor(np.uint8([[base]]), cv2.COLOR_BGR2HSV)[0, 0].astype(np.float32)
        hsv[1] = np.clip(hsv[1] * 1.35 + 18, 0, 255)
        hsv[2] = np.clip(hsv[2] * 1.12 + 12, 0, 255)
        return cv2.cvtColor(np.uint8([[hsv.astype(np.uint8)]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)

    upper_color = _cel_tone(upper_band)
    lower_color = _cel_tone(lower_band)
    if upper_color is None and lower_color is None:
        return styled
    upper_color = upper_color if upper_color is not None else lower_color
    lower_color = lower_color if lower_color is not None else upper_color

    fill = styled.astype(np.float32).copy()
    # Completely flat cel fill — no gradient, no blur on the fill itself.
    # Cel cartoon lips are solid flat color (upper slightly darker,
    # lower slightly brighter/warmer) with only the drawn lip-line on top.
    fill[upper_band > 0] = upper_color * 0.86
    fill[lower_band > 0] = np.clip(lower_color * 1.14 + 10.0, 0, 255)

    # 1.2σ feather: tighter than the original 1.3σ that left a realistic halo,
    # but softer than 0.6σ which created a hard edge that read as a drawn border.
    mask_soft = cv2.GaussianBlur(lip_band, (0, 0), 1.2).astype(np.float32) / 255.0
    a = mask_soft[..., None]
    out = styled.astype(np.float32) * (1 - a) + fill * a
    return np.clip(out, 0, 255).astype(np.uint8)


def _refine_mouth(
    styled: np.ndarray, source_crop: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """
    Handle the open-mouth interior only (teeth / cavity reconstruction).

    The drawn lip-line polylines that used to live here have been removed:
    after _flatten_lips fills the lip bands with a flat cel color, sampling
    that same color and drawing 50%-darkened polylines on top of it produced
    a near-black ring around the lips — exactly the "dark border" artifact.
    The flat fill from _flatten_lips already gives the lips a clean edge;
    no additional line is needed or helpful.
    """
    if _mouth_openness(lm) > _OPEN_MOUTH_RATIO:
        return _reconstruct_open_mouth(styled, source_crop, lm, ox, oy)
    return styled


def _cel_shade_skin(styled: np.ndarray) -> np.ndarray:
    """
    Convert AnimeGAN's smooth photographic skin gradient to discrete
    cel-shading tonal bands — the flat-color look of hand-drawn animation.

    Key tuning rationale:
    - 4 levels (not 5): with 5 levels the shadow step centroid landed at
      ~25 LAB-L, turning any naturally-shadowed face area (under the brow
      ridge, side-lit cheeks) into near-black blobs.  4 levels gives a wider
      shadow band centred higher (~32 L) so dark skin tones and natural face
      shadows still read as "dark" but not "black".
    - 50% quantized / 50% original (was 70/30): a softer mix that still
      reads as discrete tonal bands but doesn't collapse the full shadow-to-
      highlight range onto 4 absolute values.  The 70% version was fine on
      light skin but created harsh dark patches on medium-to-dark complexions.
    - Unsharp factor 1.35 (was 1.55): still sharpens feature edges (eyelid
      borders, nose bridge) but doesn't amplify the shadow-band edges into
      visible dark halos around naturally-lit facial contours.
    """
    lab = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    n_levels = 4                # shadow / midtone / light / highlight
    step = 255.0 / n_levels
    L_q = np.floor(L / step) * step + step * 0.5
    lab[:, :, 0] = np.clip(L * 0.50 + L_q * 0.50, 0, 255)
    quantized = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(quantized, (0, 0), 1.2)
    sharpened = np.clip(
        quantized.astype(np.float32) * 1.35 - blur.astype(np.float32) * 0.35,
        0, 255,
    ).astype(np.uint8)
    return sharpened


def _cel_shade_skin_aggressive(styled: np.ndarray) -> np.ndarray:
    """Cel bands for the primary speaker — 3 levels, softer than v19 mosaic."""
    lab = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    n_levels = 3
    step = 255.0 / n_levels
    L_q = np.floor(L / step) * step + step * 0.5
    L_q = np.maximum(L_q, 55.0)
    lab[:, :, 0] = np.clip(L * 0.45 + L_q * 0.55, 0, 255)
    quantized = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(quantized, (0, 0), 1.2)
    return np.clip(
        quantized.astype(np.float32) * 1.25 - blur.astype(np.float32) * 0.25,
        0, 255,
    ).astype(np.uint8)


def _toonify_skin_cel_only(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """Flat cel skin bands — no saturation boost or shadow-floor lift."""
    h, w = styled.shape[:2]
    skin_f = _skin_mask_excluding_features(h, w, lm, ox, oy)
    if skin_f.max() < 0.05:
        return styled

    smooth = cv2.bilateralFilter(styled, 9, 58, 58)
    cel = _cel_shade_skin_aggressive(smooth)
    mixed = smooth.astype(np.float32) * 0.22 + cel.astype(np.float32) * 0.78
    wt = skin_f[..., None]
    return np.clip(
        styled.astype(np.float32) * (1.0 - wt * 0.72) + mixed * wt * 0.72,
        0,
        255,
    ).astype(np.uint8)


def _toonify_entire_face(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """
    Push the full face skin toward flat cel-shaded cartoon tones.
    Used for the primary speaker so the face reads as pure animation,
    not a photo filter pasted over the AnimeGAN canvas.
    """
    h, w = styled.shape[:2]
    skin_f = _skin_mask_excluding_features(h, w, lm, ox, oy)
    if skin_f.max() < 0.05:
        return styled

    cel = _cel_shade_skin_aggressive(styled)
    smooth = cv2.bilateralFilter(styled, 7, 50, 50)
    wt = skin_f[..., None]
    out = (
        styled.astype(np.float32) * (1.0 - wt * 0.55)
        + cel.astype(np.float32) * wt * 0.40
        + smooth.astype(np.float32) * wt * 0.15
    )
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + skin_f * 0.10), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    shadow = (skin_f > 0.2) & (lab[:, :, 0] < 88.0)
    lab[:, :, 0] = np.where(shadow, np.maximum(lab[:, :, 0], 76.0), lab[:, :, 0])
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _skin_mask_excluding_features(
    h: int, w: int, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """Soft skin mask over the crop oval, with eyes/brows/lips punched out."""
    skin = np.zeros((h, w), dtype=np.uint8)
    oval = _face_oval_points(lm)
    if oval is None:
        return skin.astype(np.float32)
    local = oval.copy()
    local[:, 0] -= ox
    local[:, 1] -= oy
    local = local[(local[:, 0] >= 0) & (local[:, 0] < w) & (local[:, 1] >= 0) & (local[:, 1] < h)]
    if len(local) < 8:
        return skin.astype(np.float32)
    cv2.fillPoly(skin, [local.astype(np.int32)], 255)
    for indices in (_LEFT_EYE, _RIGHT_EYE, _LEFT_BROW, _RIGHT_BROW, _UPPER_LIP, _LOWER_LIP):
        pts = _local_points(indices, lm, ox, oy)
        if pts is not None:
            cv2.fillPoly(skin, [pts], 0)
    return cv2.GaussianBlur(skin.astype(np.float32), (0, 0), 8.0) / 255.0


def _refine_cheek_tones(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """
    Smooth and lift muddy cheek/eye-socket shadows on the face_paint crop.

    v16 t07–15s: shadow-side cheeks collapse to flat charcoal blobs because
    face_paint + canvas both posterize broad dark regions.  Bilateral smooth
    kills the mud; a soft cel-shade mix on midtones gives cheeks readable
    cartoon bands without touching eyes/lips (they are masked out).
    """
    h, w = styled.shape[:2]
    skin_f = _skin_mask_excluding_features(h, w, lm, ox, oy)
    if skin_f.max() < 0.05:
        return styled

    lab = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    smooth = cv2.bilateralFilter(styled, 9, 55, 55)
    cel = _cel_shade_skin(styled)

    out = styled.astype(np.float32)
    shadow_cheek = (skin_f > 0.25) & (L < 108.0)
    if shadow_cheek.any():
        sm = smooth.astype(np.float32)
        lab_s = cv2.cvtColor(sm.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        lit_ref = float(np.percentile(L[skin_f > 0.3], 62)) if (skin_f > 0.3).any() else 128.0
        floor = float(np.clip(lit_ref * 0.62, 102.0, 122.0))
        lab_s[:, :, 0] = np.clip(np.maximum(lab_s[:, :, 0], floor), 0, 255)
        sm = cv2.cvtColor(lab_s.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        wt = skin_f * np.clip((108.0 - L) / 48.0, 0.0, 1.0)
        wt3 = wt[..., None]
        out = out * (1.0 - wt3 * 0.62) + sm * wt3 * 0.62

    midtone = (skin_f > 0.25) & (L >= 102.0) & (L < 178.0)
    if midtone.any():
        wt = skin_f * 0.16
        wt3 = wt[..., None]
        out = out * (1.0 - wt3) + cel.astype(np.float32) * wt3

    return np.clip(out, 0, 255).astype(np.uint8)


def _finalize_cartoon_shadows(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """
    Last pass: turn blotchy paprika shadow cheeks into smooth warm cel bands.
    Runs after eyes/lips so features stay crisp; only flat skin is touched.
    """
    h, w = styled.shape[:2]
    skin_f = _skin_mask_excluding_features(h, w, lm, ox, oy)
    if skin_f.max() < 0.05:
        return styled

    lab = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    lit = skin_f > 0.28
    lit_px = lit & (L > 112.0)
    if lit_px.any():
        lit_ref = float(np.percentile(L[lit_px], 58))
    elif lit.any():
        lit_ref = float(np.percentile(L[lit], 62))
    else:
        lit_ref = 132.0
    shadow_band = float(np.clip(lit_ref * 0.64, 104.0, 124.0))

    smooth = cv2.bilateralFilter(styled, 11, 62, 62)
    smooth_lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    smooth_lab[:, :, 0] = np.clip(
        smooth_lab[:, :, 0] * 0.35 + shadow_band * 0.65, 0, 255
    )
    smooth = cv2.cvtColor(smooth_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    mud = (skin_f > 0.22) & (L < shadow_band + 10.0)
    wt = skin_f * np.clip((shadow_band + 14.0 - L) / 42.0, 0.0, 1.0)
    wt = cv2.GaussianBlur(wt, (0, 0), 10.0)
    wt3 = wt[..., None]

    out = styled.astype(np.float32) * (1.0 - wt3 * 0.78) + smooth.astype(np.float32) * wt3 * 0.78
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
    red_mud = mud & (lab[:, :, 1] > 134.0)
    sat = hsv[:, :, 1].copy()
    sat[red_mud] = np.clip(sat[red_mud] * 0.68, 0, 255)
    sat[mud] = np.clip(sat[mud] * 0.82, 0, 255)
    hsv[:, :, 1] = sat
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _decharcoal_eye_sockets(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """Lift near-black paprika mud inside eye polygons before eye enhancement."""
    out = styled.copy()
    gray = cv2.cvtColor(styled, cv2.COLOR_BGR2GRAY)
    h, w = styled.shape[:2]

    for eye_indices in (_LEFT_EYE, _RIGHT_EYE):
        pts = _local_points(eye_indices, lm, ox, oy)
        if pts is None:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, pts, 255)
        if mask.sum() < 20 * 255:
            continue
        zone = mask > 0
        if float(np.median(gray[zone])) > 74.0:
            continue
        smooth = cv2.bilateralFilter(styled, 9, 52, 52)
        slab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
        slab[:, :, 0] = np.clip(np.maximum(slab[:, :, 0], 92.0), 0, 255)
        smooth = cv2.cvtColor(slab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3.5)[..., None]
        out = np.clip(
            out.astype(np.float32) * (1.0 - m * 0.55) + smooth.astype(np.float32) * m * 0.55,
            0,
            255,
        ).astype(np.uint8)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    return out


def _darken_eyebrows(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int
) -> np.ndarray:
    """
    Gently darken the brow region so AnimeGAN's own brow rendering reads
    more crisply without fighting it.  Key design decisions:
    - Feathered gaussian mask (σ = 2.5) instead of a hard filled polygon so
      the darkening fades at the polygon edges and never creates a hard
      sticker boundary against the surrounding forehead skin.
    - ×0.72 darkening (28% down) instead of the previous ×0.50 (50% down).
      The stronger value was overriding AnimeGAN's own brow entirely and
      creating a painted-on dark blob; 0.72 just pushes the tone down enough
      to be distinctly "darker than skin" without looking like an overlay.
    - No dilation — the polygon already covers the brow outline; dilating it
      spills outside the brow into clean forehead skin.
    """
    out = styled.copy()
    h, w = out.shape[:2]
    for brow_indices in (_LEFT_BROW, _RIGHT_BROW):
        pts = _local_points(brow_indices, lm, ox, oy)
        if pts is None:
            continue
        hard = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(hard, [pts], 255)
        # Feather edges so darkening blends into forehead gradually
        mask_f = cv2.GaussianBlur(hard, (0, 0), 2.5).astype(np.float32) / 255.0
        if mask_f.max() < 0.01:
            continue
        f = out.astype(np.float32)
        # Blend: darkened = original × 0.72; alpha=mask_f controls how much
        darkened = f * 0.72
        f = f * (1.0 - mask_f[..., None]) + darkened * mask_f[..., None]
        out = np.clip(f, 0, 255).astype(np.uint8)
    return out


def _enhance_eyes(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int,
    *, pure_toon: bool = False,
) -> np.ndarray:
    """
    Four-pass eye rendering pipeline that makes the eyes the visual
    anchor of the face — more prominent than the eyebrows.

    Pass 1 — CLAHE local contrast inside each eye polygon, SKIPPED when
              the eye region is already in shadow (median L < 72).  CLAHE
              on a shadow-side eye amplifies noise into muddy dark blobs —
              the main regression seen in the 10:31 PM render.
    Pass 2 — Contrast split: sclera whites → brighter, iris/lash darks
              → slightly deeper.  Iris multiplier raised to ×0.82 (from
              ×0.70) so podcast shadow-side eyes don't collapse to black.
    Pass 4 — Unsharp mask inside eye polygon, factor reduced to 1.6
              (from 2.2) to avoid muddy halos around the eye socket.
    """
    out = styled.copy()
    h, w = out.shape[:2]
    gray = cv2.cvtColor(styled, cv2.COLOR_BGR2GRAY).astype(np.float32)

    for eye_indices in (_LEFT_EYE, _RIGHT_EYE):
        pts = _local_points(eye_indices, lm, ox, oy)
        if pts is None:
            continue
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        if mask.sum() < 15 * 255:
            continue
        zone = mask > 0
        pix_vals = gray[zone]
        if pix_vals.size < 10:
            continue

        eye_median = float(np.median(pix_vals))
        in_shadow = eye_median < 72.0

        # Primary-speaker pure toon: always stretch eye contrast so iris/sclera
        # read clearly even under podcast directional lighting.
        if pure_toon or in_shadow:
            g_zone = gray[zone]
            lo = float(np.percentile(g_zone, 6 if pure_toon else 8))
            hi = float(np.percentile(g_zone, 94 if pure_toon else 92))
            if hi - lo > 8.0:
                stretch_hi = 158.0 if pure_toon else 148.0
                stretch_lo = 62.0 if pure_toon else 58.0
                stretched = np.clip((gray - lo) / (hi - lo) * stretch_hi + stretch_lo, 0, 255)
                eye_mask_f = mask.astype(np.float32) / 255.0
                mix = 0.78 if pure_toon else 0.68
                st3 = np.stack([stretched, stretched, stretched], axis=-1)
                out = np.clip(
                    out.astype(np.float32) * (1.0 - eye_mask_f[..., None] * mix)
                    + st3 * eye_mask_f[..., None] * mix,
                    0, 255,
                ).astype(np.uint8)
                gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
                zone = mask > 0

        if in_shadow or pure_toon:
            x_bb, y_bb, bw_bb, bh_bb = cv2.boundingRect(pts)
            pad_bb = max(3, int(max(bw_bb, bh_bb) * 0.35))
            rx0, ry0 = max(0, x_bb - pad_bb), max(0, y_bb - pad_bb)
            rx1, ry1 = min(w, x_bb + bw_bb + pad_bb), min(h, y_bb + bh_bb + pad_bb)
            eye_region = out[ry0:ry1, rx0:rx1].copy()
            eye_lab = cv2.cvtColor(eye_region, cv2.COLOR_BGR2LAB)
            clahe_soft = cv2.createCLAHE(
                clipLimit=2.4 if pure_toon else 1.8, tileGridSize=(4, 4)
            )
            eye_lab[:, :, 0] = clahe_soft.apply(eye_lab[:, :, 0])
            clahe_out = cv2.cvtColor(eye_lab, cv2.COLOR_LAB2BGR)
            local_mask = mask[ry0:ry1, rx0:rx1].astype(np.float32) / 255.0
            clahe_mix = 0.55 if pure_toon else 0.45
            a3_local = local_mask[..., None] * clahe_mix
            out[ry0:ry1, rx0:rx1] = np.clip(
                eye_region.astype(np.float32) * (1.0 - a3_local)
                + clahe_out.astype(np.float32) * a3_local,
                0, 255,
            ).astype(np.uint8)
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
            zone = mask > 0

        elif not in_shadow:
            x_bb, y_bb, bw_bb, bh_bb = cv2.boundingRect(pts)
            pad_bb = max(4, int(max(bw_bb, bh_bb) * 0.4))
            rx0, ry0 = max(0, x_bb - pad_bb), max(0, y_bb - pad_bb)
            rx1, ry1 = min(w, x_bb + bw_bb + pad_bb), min(h, y_bb + bh_bb + pad_bb)
            eye_region = out[ry0:ry1, rx0:rx1].copy()
            eye_lab = cv2.cvtColor(eye_region, cv2.COLOR_BGR2LAB)
            clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(3, 3))
            eye_lab[:, :, 0] = clahe.apply(eye_lab[:, :, 0])
            clahe_out = cv2.cvtColor(eye_lab, cv2.COLOR_LAB2BGR)
            local_mask = mask[ry0:ry1, rx0:rx1].astype(np.float32) / 255.0
            a3_local = local_mask[..., None]
            out[ry0:ry1, rx0:rx1] = np.clip(
                eye_region.astype(np.float32) * (1.0 - a3_local)
                + clahe_out.astype(np.float32) * a3_local,
                0, 255,
            ).astype(np.uint8)
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Pass 2 — contrast split: sclera bright, iris/lash slightly darker.
        # ×0.82 (was ×0.70): keeps iris/lash definition without black blobs
        # on shadow-side eyes under directional podcast lighting.
        thresh = float(np.percentile(gray[zone], 40))
        sclera    = zone & (gray > thresh)
        iris_lash = zone & (gray <= thresh)
        f = out.astype(np.float32)
        sclera_gain = 1.26 if pure_toon else (1.20 if in_shadow else 1.22)
        sclera_lift = 24.0 if pure_toon else (20.0 if in_shadow else 18.0)
        if sclera.any():
            f[sclera] = np.clip(f[sclera] * sclera_gain + sclera_lift, 0, 255)
        if iris_lash.any() and not in_shadow and not pure_toon:
            # Shadow-side eyes: any darkening collapses the iris into a muddy
            # blob under directional podcast lighting.  Lit-side only.
            f[iris_lash] = np.clip(f[iris_lash] * 0.82, 0, 255)
        out = np.clip(f, 0, 255).astype(np.uint8)

        # Pass 3 — upper eyelid dark line was removed.
        # Drawing a hard polyline on top of the AnimeGAN-rendered eyelid
        # created a "drawn-on sticker" artifact that looked like the eye was
        # detached from the face.  AnimeGAN already renders its own eyelid
        # contour; we enhance it via the CLAHE + contrast split above rather
        # than overriding it with a manually-placed black line.

        # Pass 4 — unsharp mask inside eye polygon only (softer in shadow)
        eye_mask_f = mask.astype(np.float32) / 255.0
        blurred = cv2.GaussianBlur(out, (0, 0), 0.8)
        us_f, us_b = (1.2, 0.25) if in_shadow else (1.6, 0.6)
        sharp = np.clip(
            out.astype(np.float32) * us_f - blurred.astype(np.float32) * us_b,
            0, 255,
        ).astype(np.uint8)
        a3 = eye_mask_f[..., None]
        out = np.clip(
            out.astype(np.float32) * (1.0 - a3) + sharp.astype(np.float32) * a3,
            0, 255,
        ).astype(np.uint8)

    return out


def _add_eye_sparkle(styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int) -> np.ndarray:
    """
    A single small catchlight per eye — the standard technique every 2D
    cartoon/anime artist uses to make eyes read as alive rather than flat,
    since face_paint's own render rarely has one crisp enough to survive
    downscaling. Kept deliberately tiny and low-opacity (blended, not a
    hard-drawn shape) and skipped if that spot is already bright, so it
    can't tip back into the "sticker eyes" look from earlier iterations —
    this is an accent, not a redraw.
    """
    out = styled
    h, w = out.shape[:2]
    for center_idx, outer_idx, inner_idx in _EYES_IRIS:
        c, oc, ic = lm.get(center_idx), lm.get(outer_idx), lm.get(inner_idx)
        if c is None or oc is None or ic is None:
            continue
        eye_w = ((oc[0] - ic[0]) ** 2 + (oc[1] - ic[1]) ** 2) ** 0.5
        if eye_w < 4:
            continue
        r = max(1, int(eye_w * 0.11))
        cx, cy = int(c[0] - ox), int(c[1] - oy)
        px = cx - max(1, int(eye_w * 0.12))
        py = cy - max(1, int(eye_w * 0.12))
        if not (r < px < w - r and r < py < h - r):
            continue
        patch = out[py - r : py + r + 1, px - r : px + r + 1]
        if patch.size == 0:
            continue
        mean_val = float(np.mean(patch))
        if mean_val > 180:
            continue
        alpha = 0.25 if mean_val < 100 else 0.18
        overlay = out.copy()
        cv2.circle(overlay, (px, py), r, (255, 255, 255), -1, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)
    return out


def _define_cartoon_iris(
    styled: np.ndarray, lm: dict[int, tuple[int, int]], ox: int, oy: int,
    *, pure_toon: bool = False,
) -> np.ndarray:
    """
    Soft iris/pupil anchor inside each eye polygon so shadow-side eyes read
    as eyes rather than flat mud (v17 t07–19s).  Feathered ellipses only —
    no hard sticker lines.
    """
    out = styled.copy()
    h, w = out.shape[:2]
    for center_idx, outer_idx, inner_idx in _EYES_IRIS:
        c, oc, ic = lm.get(center_idx), lm.get(outer_idx), lm.get(inner_idx)
        if c is None or oc is None or ic is None:
            continue
        eye_w = ((oc[0] - ic[0]) ** 2 + (oc[1] - ic[1]) ** 2) ** 0.5
        if eye_w < 5:
            continue
        cx, cy = int(c[0] - ox), int(c[1] - oy)
        if not (2 < cx < w - 2 and 2 < cy < h - 2):
            continue
        iris_rx = max(2, int(eye_w * (0.24 if pure_toon else 0.19)))
        iris_ry = max(2, int(eye_w * (0.17 if pure_toon else 0.14)))
        pupil_rx = max(1, int(eye_w * (0.10 if pure_toon else 0.08)))
        pupil_ry = max(1, int(eye_w * (0.09 if pure_toon else 0.07)))
        iris_col = (58, 46, 36) if pure_toon else (48, 42, 38)

        overlay = out.copy()
        cv2.ellipse(
            overlay, (cx, cy), (iris_rx, iris_ry), 0, 0, 360,
            iris_col, -1, cv2.LINE_AA,
        )
        cv2.ellipse(
            overlay, (cx, cy), (pupil_rx, pupil_ry), 0, 0, 360,
            (18, 16, 14), -1, cv2.LINE_AA,
        )
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (cx, cy), (iris_rx + 2, iris_ry + 2), 0, 0, 360, 255, -1)
        mask_f = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.6) / 255.0
        a3 = mask_f[..., None] * (0.48 if pure_toon else 0.42)
        out = np.clip(
            out.astype(np.float32) * (1.0 - a3) + overlay.astype(np.float32) * a3,
            0, 255,
        ).astype(np.uint8)
    return out


def _lift_face_vibrancy(styled: np.ndarray, face_hard_patch: np.ndarray) -> np.ndarray:
    """
    A small, face-only saturation lift so the face reads with the same
    color punch as the rest of a flat-cel cartoon scene instead of the
    comparatively muted tone `_harmonize` leaves it at (harmonize matches
    the face to the real source lighting for a seamless blend, which is
    correct, but real footage is always less saturated than a cartoon
    palette). Modest and uniform — this is a finishing touch, not a
    replacement for the color-matching harmonize already did.
    """
    hsv = cv2.cvtColor(styled, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.10, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.03, 0, 255)
    boosted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    mask = (face_hard_patch > 0)[..., None]
    return np.where(mask, boosted, styled)


def _composite_harmonized_face(
    canvas: np.ndarray,
    face_crop: np.ndarray,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
    face_hard: np.ndarray,
    sigma: float = 4.0,
    motion_px: float = 0.0,
) -> np.ndarray:
    """
    Single compositor: soft-paste ring-harmonized paprika crop onto the scene
    canvas.  Canvas LF inside the oval is replaced by the crop (which already
    matches the neck ring from harmonize) — avoids keeping charcoal scene LF.
    """
    hard_crop = face_hard[y1:y2, x1:x2]
    face_eroded = cv2.erode(hard_crop, np.ones((3, 3), np.uint8), iterations=1)
    mask_feathered = cv2.GaussianBlur(
        face_eroded.astype(np.float32) / 255.0, (0, 0), sigma
    )
    core_k = 9 if motion_px >= 5.0 else 7
    core = cv2.erode(hard_crop, np.ones((core_k, core_k), np.uint8), iterations=1)
    core_f = core.astype(np.float32) / 255.0
    mask_feathered = np.maximum(mask_feathered, core_f)
    mask3 = np.stack([mask_feathered, mask_feathered, mask_feathered], axis=-1)

    canvas_crop = canvas[y1:y2, x1:x2].astype(np.float32)
    face_f = face_crop.astype(np.float32)
    blended = np.clip(canvas_crop * (1.0 - mask3) + face_f * mask3, 0, 255).astype(np.uint8)

    out = canvas.copy()
    out[y1:y2, x1:x2] = blended
    return out


def _freq_blend_face_onto_canvas(
    canvas: np.ndarray,
    raw: np.ndarray,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
    face_hard: np.ndarray,
    sigma: float = 4.0,
    *,
    hf_sigma: float | None = None,
    hf_gain: float = 1.0,
) -> np.ndarray:
    """
    Composite: canvas LF (scene tone) + incremental paprika crop HF inside oval.
    No alpha paste, no shadow lift, no LF replacement — canvas owns colour.
    """
    canvas_crop = canvas[y1:y2, x1:x2].astype(np.float32)
    raw_f = raw.astype(np.float32)

    hs = hf_sigma if hf_sigma is not None else min(2.5, max(1.5, sigma * 0.4))
    canvas_lf = cv2.GaussianBlur(canvas_crop.astype(np.uint8), (0, 0), hs).astype(np.float32)
    canvas_hf = canvas_crop - canvas_lf
    raw_lf = cv2.GaussianBlur(raw, (0, 0), hs).astype(np.float32)
    crop_hf = raw_f - raw_lf
    delta_hf = (crop_hf - canvas_hf) * float(np.clip(hf_gain, 0.0, 1.5))

    hard_crop = face_hard[y1:y2, x1:x2]
    face_eroded = cv2.erode(hard_crop, np.ones((3, 3), np.uint8), iterations=1)
    mask_feathered = cv2.GaussianBlur(
        face_eroded.astype(np.float32) / 255.0, (0, 0), sigma
    )
    mask3 = np.stack([mask_feathered, mask_feathered, mask_feathered], axis=-1)

    blended = np.clip(canvas_crop + delta_hf * mask3, 0, 255).astype(np.uint8)

    out = canvas.copy()
    out[y1:y2, x1:x2] = blended
    return out


def _laplacian_blend_face_onto_canvas(
    canvas: np.ndarray,
    raw: np.ndarray,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
    face_hard: np.ndarray,
    sigma: float = 4.0,
    *,
    levels: int = 4,
) -> np.ndarray:
    """
    Multi-band (Laplacian pyramid) blend — sharp face detail into soft scene tone.

    Better than a single Gaussian feather for jaw/side-profile seams: low
    frequencies (skin tone / neck) come from the scene; high frequencies
    (eyes, mouth edges) come from the face crop.
    """
    canvas_crop = canvas[y1:y2, x1:x2]
    face = raw
    if face.shape[:2] != canvas_crop.shape[:2]:
        face = cv2.resize(
            face,
            (canvas_crop.shape[1], canvas_crop.shape[0]),
            interpolation=cv2.INTER_LANCZOS4,
        )
    hard_crop = face_hard[y1:y2, x1:x2]
    if hard_crop.shape[:2] != canvas_crop.shape[:2]:
        hard_crop = cv2.resize(
            hard_crop,
            (canvas_crop.shape[1], canvas_crop.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    mask = cv2.GaussianBlur(
        cv2.erode(hard_crop, np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)
        / 255.0,
        (0, 0),
        max(1.5, float(sigma)),
    )

    # Pad to even sizes for pyramid
    h, w = canvas_crop.shape[:2]
    ph = h + (h % 2)
    pw = w + (w % 2)
    if ph != h or pw != w:
        canvas_p = cv2.copyMakeBorder(canvas_crop, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT)
        face_p = cv2.copyMakeBorder(face, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT)
        mask_p = cv2.copyMakeBorder(mask, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT)
    else:
        canvas_p, face_p, mask_p = canvas_crop, face, mask

    def _gauss_pyr(img: np.ndarray, n: int) -> list[np.ndarray]:
        g = [img.astype(np.float32)]
        for _ in range(n - 1):
            g.append(cv2.pyrDown(g[-1]))
        return g

    def _lap_pyr(gauss: list[np.ndarray]) -> list[np.ndarray]:
        laps: list[np.ndarray] = []
        for i in range(len(gauss) - 1):
            size = (gauss[i].shape[1], gauss[i].shape[0])
            up = cv2.pyrUp(gauss[i + 1], dstsize=size)
            laps.append(gauss[i] - up)
        laps.append(gauss[-1])
        return laps

    n = max(2, min(int(levels), 5))
    # Shrink n if crop is tiny
    min_side = min(canvas_p.shape[:2])
    while n > 2 and (min_side >> (n - 1)) < 8:
        n -= 1

    gp_a = _gauss_pyr(face_p, n)
    gp_b = _gauss_pyr(canvas_p, n)
    gp_m = _gauss_pyr(mask_p, n)
    lp_a = _lap_pyr(gp_a)
    lp_b = _lap_pyr(gp_b)

    lp_blend: list[np.ndarray] = []
    for la, lb, gm in zip(lp_a, lp_b, gp_m):
        if gm.ndim == 2:
            gm3 = gm[..., None]
        else:
            gm3 = gm
        if la.ndim == 3 and gm3.shape[2] == 1:
            gm3 = np.repeat(gm3, la.shape[2], axis=2)
        lp_blend.append(la * gm3 + lb * (1.0 - gm3))

    out_f = lp_blend[-1]
    for i in range(len(lp_blend) - 2, -1, -1):
        size = (lp_blend[i].shape[1], lp_blend[i].shape[0])
        out_f = cv2.pyrUp(out_f, dstsize=size) + lp_blend[i]
    blended = np.clip(out_f[:h, :w], 0, 255).astype(np.uint8)

    result = canvas.copy()
    result[y1:y2, x1:x2] = blended
    return result


def _blend_face_onto_canvas(
    canvas: np.ndarray,
    raw: np.ndarray,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
    face_hard: np.ndarray,
    sigma: float = 4.0,
    *,
    hf_sigma: float | None = None,
    hf_gain: float = 1.0,
) -> np.ndarray:
    """Dispatch paste mode from FACE_BLEND_MODE (laplacian | freq | alpha)."""
    try:
        from config.settings import FACE_BLEND_MODE

        mode = (FACE_BLEND_MODE or "laplacian").strip().lower()
    except Exception:
        mode = "laplacian"
    if mode in ("freq", "frequency"):
        return _freq_blend_face_onto_canvas(
            canvas, raw, y1, y2, x1, x2, face_hard,
            sigma=sigma, hf_sigma=hf_sigma, hf_gain=hf_gain,
        )
    if mode in ("alpha", "tone", "soft"):
        return _tone_matched_alpha_blend(
            canvas, raw, y1, y2, x1, x2, face_hard, sigma=sigma,
        )
    # Default: Laplacian multi-band
    try:
        return _laplacian_blend_face_onto_canvas(
            canvas, raw, y1, y2, x1, x2, face_hard, sigma=sigma,
        )
    except Exception:
        return _freq_blend_face_onto_canvas(
            canvas, raw, y1, y2, x1, x2, face_hard,
            sigma=sigma, hf_sigma=hf_sigma, hf_gain=hf_gain,
        )


def _apply_cartoon_feature_pass(
    styled: np.ndarray,
    source_crop: np.ndarray,
    lm: dict[int, tuple[int, int]],
    ox: int,
    oy: int,
    *,
    pure_toon: bool = False,
) -> np.ndarray:
    """
    Landmark-driven cartoon feature cleanup on the face_paint crop.

    Called EVERY frame (cache hit or miss) so eyes, brows, and lips track
    the current landmark positions.  Only the raw face_paint texture is
    cached — these passes are cheap CPU work (~2 ms) and must not be baked
    into the cache or features would drift relative to the face on the
    frames between GPU refreshes.
    """
    if styled.size == 0 or source_crop.shape[:2] != styled.shape[:2]:
        return styled
    if pure_toon:
        out = _toonify_entire_face(styled, lm, ox, oy)
    else:
        out = styled
    out = _darken_eyebrows(out, lm, ox, oy)
    if not pure_toon:
        out = _refine_cheek_tones(out, lm, ox, oy)
    out = _enhance_eyes(out, lm, ox, oy, pure_toon=pure_toon)
    out = _define_cartoon_iris(out, lm, ox, oy, pure_toon=pure_toon)
    out = _add_eye_sparkle(out, lm, ox, oy)
    out = _flatten_lips(out, source_crop, lm, ox, oy)
    out = _refine_mouth(out, source_crop, lm, ox, oy)
    out = _soften_nose_highlight(out, lm, ox, oy)
    return out


def _apply_face_shadow_lift(
    blended_crop: np.ndarray,
    canvas_crop: np.ndarray,
    face_eroded: np.ndarray,
) -> np.ndarray:
    """
    Lift muddy shadow regions inside the face oval after compositing.

    shadow_gate prevents face_paint from darkening already-shadowed canvas
    pixels, but the full-frame AnimeGAN canvas often renders shadow-side
    cheeks and eye sockets as near-black mud (v12–v13 t05–19s).  Raise L
    where the canvas was already dark and roll off blown highlights on the
    lit side so the face oval doesn't read as a pale floating mask.
    """
    in_face = face_eroded > 127
    if not in_face.any():
        return blended_crop

    canvas_l = cv2.cvtColor(
        canvas_crop.astype(np.uint8), cv2.COLOR_BGR2LAB
    )[:, :, 0].astype(np.float32)
    shadow_depth = np.clip((92.0 - canvas_l) / 60.0, 0.0, 1.0)
    shadow_depth *= in_face.astype(np.float32)

    lab = cv2.cvtColor(blended_crop.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    blended_l = lab[:, :, 0]
    lit_mask = in_face & (canvas_l > 118.0)
    if lit_mask.any():
        target_l = float(np.percentile(canvas_l[lit_mask], 50)) * 0.70
        target_a = float(np.median(lab[:, :, 1][lit_mask]))
        target_b = float(np.median(lab[:, :, 2][lit_mask]))
    else:
        target_l = 102.0
        target_a = 128.0
        target_b = 128.0
    target_l = float(np.clip(target_l, 88.0, 132.0))

    # Pull deep shadow toward a warm midtone derived from the lit cheek,
    # not toward near-black canvas mud (v14 t09/t15 still collapsed).
    pull = shadow_depth * 0.88
    lab[:, :, 0] = np.clip(lab[:, :, 0] * (1.0 - pull) + target_l * pull, 0, 255)
    lab[:, :, 1] = np.clip(lab[:, :, 1] * (1.0 - pull * 0.55) + target_a * pull * 0.55, 0, 255)
    lab[:, :, 2] = np.clip(lab[:, :, 2] * (1.0 - pull * 0.55) + target_b * pull * 0.55, 0, 255)
    deep_shadow = (shadow_depth > 0.35) & in_face
    lab[:, :, 0] = np.where(deep_shadow, np.maximum(lab[:, :, 0], 104.0), lab[:, :, 0])

    # Compositing can still leave pixels darker than the canvas shadow side.
    residual_mud = in_face & (blended_l < np.maximum(canvas_l - 6.0, 82.0)) & (canvas_l < 122.0)
    if residual_mud.any():
        extra = np.clip((target_l - blended_l) / 38.0, 0.0, 1.0) * residual_mud.astype(np.float32)
        lab[:, :, 0] = np.clip(lab[:, :, 0] * (1.0 - extra * 0.62) + target_l * extra * 0.62, 0, 255)

    # Lit-side highlight roll-off: extreme L on the canvas reads as a white
    # oval mask against the warmer neck (v13 burst 7.2s, t07s).
    highlight = np.clip((canvas_l - 178.0) / 42.0, 0.0, 1.0) * in_face.astype(np.float32)
    lab[:, :, 0] = np.clip(lab[:, :, 0] - highlight * 22.0, 0, 255)

    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    # Kill red-brown AnimeGAN mud in deep shadow without touching lit skin.
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_cut = 1.0 - shadow_depth * 0.48
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_cut, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Smooth posterized mud in shadow cheeks while preserving lit-side detail.
    smooth = cv2.bilateralFilter(out, 9, 48, 48)
    blend_w = (shadow_depth * 0.32)[..., None]
    out = np.clip(
        out.astype(np.float32) * (1.0 - blend_w) + smooth.astype(np.float32) * blend_w,
        0, 255,
    ).astype(np.uint8)
    return out


def _full_toon_face_composite(
    canvas: np.ndarray,
    raw: np.ndarray,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
    face_hard: np.ndarray,
    sigma: float = 5.0,
) -> np.ndarray:
    """
    Full cel face replacement for the primary speaker.

    The partial edge-aware blend kept the AnimeGAN canvas dominant on flat
    skin → muddy cheeks, black eye sockets, and a visible floating mask.
    This path lets face_paint + cel shading own ~90% of the face oval and
    only tone-matches to the neck ring so the head connects to the body.
    """
    canvas_crop = canvas[y1:y2, x1:x2].astype(np.float32)
    raw_f = raw.astype(np.float32)
    hard_crop = face_hard[y1:y2, x1:x2]
    if hard_crop.max() == 0:
        return canvas

    face_eroded = cv2.erode(hard_crop, np.ones((3, 3), np.uint8), iterations=1)
    mask_feathered = cv2.GaussianBlur(
        face_eroded.astype(np.float32) / 255.0, (0, 0), sigma
    )

    dil = cv2.dilate(hard_crop, np.ones((13, 13), np.uint8), iterations=1)
    inner = cv2.erode(hard_crop, np.ones((5, 5), np.uint8), iterations=1)
    ring = cv2.subtract(dil, inner)
    ring_sel = ring > 127
    oval_sel = face_eroded > 127

    raw_lab = cv2.cvtColor(raw_f.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    canvas_lab = cv2.cvtColor(canvas_crop.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_sel = ring_sel if ring_sel.sum() > 40 else oval_sel

    for c in range(3):
        delta = (
            float(canvas_lab[:, :, c][ref_sel].mean())
            - float(raw_lab[:, :, c][ref_sel].mean())
        )
        raw_lab[:, :, c] = np.clip(raw_lab[:, :, c] + delta * 0.78, 0, 255)

    raw_matched = cv2.cvtColor(
        raw_lab.astype(np.uint8), cv2.COLOR_LAB2BGR
    ).astype(np.float32)

    blend = np.clip(mask_feathered * 0.93, 0.0, 0.96)
    mask3 = np.stack([blend, blend, blend], axis=-1)
    blended = np.clip(
        (1.0 - mask3) * canvas_crop + mask3 * raw_matched,
        0, 255,
    ).astype(np.uint8)

    out = canvas.copy()
    out[y1:y2, x1:x2] = blended
    return out


def _tone_matched_alpha_blend(
    canvas: np.ndarray,
    raw: np.ndarray,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
    face_hard: np.ndarray,
    sigma: float = 5.0,
) -> np.ndarray:
    """
    Composite face_paint onto canvas via tone-matched alpha blending.

    WHY _freq_blend_face_onto_canvas FAILED
    ----------------------------------------
    The frequency blend formula:
        result = canvas + (face_paint - blur(face_paint, sigma)) * mask

    The shadow half of a face under directional studio lighting appears as
    a BROAD dark region in face_paint (50-150 px wide).  With sigma=3 the
    blur only captures ≤9 px; everything wider bleeds into the HF term.
    That negative HF actively subtracts from the (brighter) canvas inside
    the oval → a dark oval patch every frame the face is side-lit.

    WHY THIS APPROACH WORKS
    ------------------------
    1.  Compute the per-channel LAB mean of face_paint inside the face oval.
    2.  Shift face_paint's LAB mean to exactly match the canvas LAB mean.
        → Skin in face_paint now has the same overall brightness and colour
          as the canvas skin.  Zero net darkening or brightening.
    3.  Alpha-blend:  (1-mask)*canvas + mask*tone_matched_face_paint
        → At the oval boundary mask→0 → result = canvas (seamless edge).
        → Inside the oval, tone-matched face_paint provides the crisp
          cartoon features (ink lines, defined eyes, lips).

    Ink lines survive because they are LOCAL deviations from the mean tone,
    not the mean tone itself.  Adjusting the mean does not erase them.
    """
    canvas_crop = canvas[y1:y2, x1:x2].astype(np.float32)
    raw_f       = raw.astype(np.float32)

    # Build the erode-then-feather mask (same as freq blend to stay consistent)
    hard_crop    = face_hard[y1:y2, x1:x2]
    face_eroded  = cv2.erode(hard_crop, np.ones((3, 3), np.uint8), iterations=1)
    mask_feathered = cv2.GaussianBlur(
        face_eroded.astype(np.float32) / 255.0, (0, 0), sigma
    )
    sel = face_eroded > 127       # pixels inside the oval for statistics

    if sel.sum() < 30:
        return canvas

    # ── Match face_paint LAB mean to canvas LAB mean ─────────────────────
    # This is a global mean-shift (not per-pixel), so it corrects the overall
    # lighting/colour difference without changing any local detail.
    raw_lab    = cv2.cvtColor(raw_f.astype(np.uint8),
                              cv2.COLOR_BGR2LAB).astype(np.float32)
    canvas_lab = cv2.cvtColor(canvas_crop.astype(np.uint8),
                              cv2.COLOR_BGR2LAB).astype(np.float32)

    for c in range(3):           # L (brightness), a (red-green), b (warm-cool)
        delta = (float(canvas_lab[:, :, c][sel].mean()) -
                 float(raw_lab[:, :, c][sel].mean()))
        raw_lab[:, :, c] = np.clip(raw_lab[:, :, c] + delta, 0, 255)

    raw_matched = cv2.cvtColor(
        raw_lab.astype(np.uint8), cv2.COLOR_LAB2BGR
    ).astype(np.float32)

    # Shadow-specific tone match: CLAHE face_paint has usable local structure
    # but matching to canvas mean keeps it near-black in shadow (v15 t09/t19).
    # Re-target L to a lit-cheek-derived midtone instead.
    lit_sel = sel & (canvas_lab[:, :, 0] > 115.0)
    if lit_sel.any():
        shadow_target_l = float(np.percentile(canvas_lab[:, :, 0][lit_sel], 50)) * 0.70
    else:
        shadow_target_l = 102.0
    shadow_target_l = float(np.clip(shadow_target_l, 88.0, 132.0))
    raw_shadow_lab = cv2.cvtColor(raw_f.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        if c == 0:
            delta = shadow_target_l - float(raw_shadow_lab[:, :, 0][sel].mean())
        else:
            delta = (float(canvas_lab[:, :, c][sel].mean()) -
                     float(raw_shadow_lab[:, :, c][sel].mean()))
        raw_shadow_lab[:, :, c] = np.clip(raw_shadow_lab[:, :, c] + delta, 0, 255)
    raw_shadow_matched = cv2.cvtColor(
        raw_shadow_lab.astype(np.uint8), cv2.COLOR_LAB2BGR
    ).astype(np.float32)

    # ── Edge-aware partial composite (NOT full face replacement) ────────
    # Pipeline evidence (dbg_frames/pipeline f200_01_canvas vs f200_03_face_paint
    # vs f200_05_composite): tone-matched full alpha replace swaps the entire
    # oval for face_paint texture.  face_paint has different local structure
    # (muddy blobs, pale patches, heavy ink) even when global LAB means match
    # → visible "floating mask" oval in the rendered short (burst 8.0–8.4s).
    #
    # Fix: keep the full-frame canvas dominant on flat skin (it already matches
    # the body/background).  Inject face_paint only at high-gradient regions
    # (eyes, lips, nose contour, ink lines) where it adds detail the downscaled
    # full-frame pass cannot provide.
    gray = cv2.cvtColor(raw_matched.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 2.0)
    edge_in = edge_mag.copy()
    edge_in[face_eroded == 0] = 0.0
    emax = float(edge_in.max())
    edge_norm = np.clip(edge_in / emax, 0.0, 1.0) if emax > 1.0 else edge_in * 0.0

    # Flat skin ≈18% face_paint (canvas owns the tone).  Ink edges ≈72%.
    # Shadow gate: directional studio lighting creates a high-gradient
    # lit/shadow boundary on the cheek.  Edge-aware blend was injecting up
    # to 72% muddy face_paint along that boundary (v8 burst 8.0–8.4s still
    # shows a dark cheek patch).  Suppress the blend where the canvas is
    # already in shadow so face_paint cannot darken those regions further.
    canvas_l = cv2.cvtColor(
        canvas_crop.astype(np.uint8), cv2.COLOR_BGR2LAB
    )[:, :, 0].astype(np.float32) / 255.0
    shadow_gate = np.clip((canvas_l - 0.30) / 0.25, 0.0, 1.0)
    shadow_mix = np.clip((0.42 - canvas_l) / 0.18, 0.0, 1.0)
    combined_raw = (
        raw_matched * (1.0 - shadow_mix[..., None])
        + raw_shadow_matched * shadow_mix[..., None]
    )
    structure_blend = shadow_mix * mask_feathered * 0.16

    blend_strength = np.clip(
        mask_feathered * (0.20 + 0.52 * edge_norm) * shadow_gate + structure_blend,
        0.0, 0.72,
    )
    mask3 = np.stack([blend_strength, blend_strength, blend_strength], axis=-1)
    blended = np.clip(
        (1.0 - mask3) * canvas_crop + mask3 * combined_raw,
        0, 255,
    ).astype(np.uint8)
    blended = _apply_face_shadow_lift(blended, canvas_crop, face_eroded)

    out = canvas.copy()
    out[y1:y2, x1:x2] = blended
    return out


def _segmentation_refined_mask(face_hard: np.ndarray) -> np.ndarray | None:
    """
    Tighten the landmark-oval mask to the real head silhouette using the
    cached face/hair segmentation (see workers/face_segmentation.py),
    restricted to a generous dilation of the oval we already trust — so
    an unrelated segmentation blob elsewhere in frame (another person,
    a hair-colored jacket, a dark background patch) can never leak into
    this face's mask. Segmentation only ever refines an edge we already
    detected via landmarks, never replaces the detection itself.

    Always unioned with a safely-eroded copy of the original oval, so the
    result can only get *more* accurate at the edge, never lose the core
    interior the rest of the pipeline already relies on.
    """
    try:
        seg = get_cached_segmentation_mask()
    except Exception:
        return None
    if seg is None or seg.shape != face_hard.shape:
        return None

    trust_zone = cv2.dilate(face_hard, np.ones((25, 25), np.uint8), iterations=1)
    seg_u8 = (np.clip(seg, 0.0, 1.0) * 255).astype(np.uint8)
    combined = cv2.bitwise_and(seg_u8, trust_zone)
    combined = cv2.bitwise_or(combined, cv2.erode(face_hard, np.ones((5, 5), np.uint8)))
    if combined.max() == 0:
        return None
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return combined


def _stylize_face_animegan(
    canvas: np.ndarray,
    source: np.ndarray,
    lm: dict[int, tuple[int, int]],
    *,
    strength: float,
    harmonize_amount: float,
    feather_sigma: float,
    mask_expand: float,
    crop_pad: float,
    face_slot: int = 0,
    source_is_scene_prep: bool = False,
    animegan2: bool = False,
) -> np.ndarray:
    h, w = canvas.shape[:2]
    pure_toon = face_slot == _PURE_TOON_PRIMARY_SLOT

    aligned_out = _stylize_face_animegan_aligned(
        canvas,
        source,
        lm,
        strength=strength,
        harmonize_amount=harmonize_amount,
        feather_sigma=feather_sigma,
        face_slot=face_slot,
        pure_toon=pure_toon,
        source_is_scene_prep=source_is_scene_prep,
        animegan2=animegan2,
    )
    if aligned_out is not None:
        return aligned_out

    # ── Fallback: square crop (landmarks missing or face too small to align) ─
    sparse = len(lm) < 120
    expand = 1.04 if sparse else mask_expand
    face_soft, face_hard = _face_oval_mask(h, w, lm, expand=expand)
    if face_hard.max() == 0:
        return canvas
    if not pure_toon and not sparse:
        refined = _segmentation_refined_mask(face_hard)
        if refined is not None:
            face_hard = refined

    if animegan2:
        # Same paprika model as the full-frame scene (never face_paint here).
        return _stylize_face_paprika_scene_unified(
            canvas,
            source,
            lm,
            face_hard,
            face_slot=face_slot,
            feather_sigma=3.5 if sparse else min(float(feather_sigma), 4.5),
            crop_pad=0.32 if sparse else min(float(crop_pad), 0.36),
            source_is_scene_prep=source_is_scene_prep,
        )

    model, device, stylize_patch = _get_scene_paprika_model()
    if model is None:
        return canvas

    return _stylize_face_paprika_scene_unified(
        canvas,
        source,
        lm,
        face_hard,
        face_slot=face_slot,
        feather_sigma=feather_sigma,
        crop_pad=crop_pad,
        source_is_scene_prep=source_is_scene_prep,
    )


# --------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------

# Per-backend composite tuning only — the underlying face engines and
# cleanup logic above are shared so there is exactly one path to debug per
# engine. `strength` applies to both engines; the rest only affect the
# AnimeGAN fallback's composite (DCT-Net uses its own trained head mask).
# harmonize_amount: how much the styled face is pulled back toward the
# original source photo after AnimeGAN runs.  Previous values (0.28-0.45)
# were chosen to prevent a "floating head" mismatch but over-corrected —
# they were undoing most of the cartoon effect, leaving a semi-realistic
# face blended into a cartoon scene.  For a proper cel look the cartoon
# output should dominate (≥88%); a tiny 8-12% pull keeps the skin tone
# warm and consistent with the scene lighting without fighting the stylization.
# The two-new helpers (_flatten_skin_cel + _enhance_eyes) handle the rest.
# feather_sigma: the compositing mask is now eroded by 1px before this
# Gaussian is applied, so effective edge softness is feather_sigma - ~1.5.
# Reduced from 5.0/6.5 to 3.5/4.5 to keep the blend tight and prevent the
# halo that a wide feather creates at the face silhouette boundary.
_BACKEND_PARAMS: dict[str, dict[str, float]] = {
    # feather_sigma 3.0/3.5: soft enough to blend cleanly at the jaw and
    # hairline without leaving a hard-edged circle visible on the face.
    # harmonize_amount 0.05: minimal scene-colour matching — small enough that
    # frame-to-frame canvas variation doesn't cause perceptible colour flicker.
    # mask_expand: the segmentation refinement (_segmentation_refined_mask)
    # clips the mask to actual face/hair pixels — so the expand value only
    # needs to be large enough to fully CONTAIN the visible face area before
    # segmentation prunes it.  Too small (1.02) left outer cheek/forehead
    # regions unenhanced on angled faces, creating a visible two-quality-zone
    # split.  Restored to 1.08-1.12: segmentation handles the precise
    # boundary; the background-fill pre-processing handles the face_paint
    # input so the oval extending slightly past the face is harmless.
    # feather_sigma now controls ONLY the alpha-blend mask width (not the
    # HF extraction sigma which is gone).  Widened from 3.0→5.0 / 3.5→6.0:
    # a wider feather ensures the mask reaches 0 well inside the visible
    # oval edge, preventing any step-edge artifact at the boundary.
    "toon":      dict(strength=1.0, harmonize_amount=0.05, feather_sigma=5.0, mask_expand=1.08, crop_pad=0.45),
    "clean":     dict(strength=1.0, harmonize_amount=0.05, feather_sigma=5.0, mask_expand=1.08, crop_pad=0.45),
    "opencv":    dict(strength=1.0, harmonize_amount=0.05, feather_sigma=5.0, mask_expand=1.08, crop_pad=0.45),
    "whitebox":  dict(strength=1.0, harmonize_amount=0.05, feather_sigma=6.0, mask_expand=1.10, crop_pad=0.42),
    "pro":       dict(strength=1.0, harmonize_amount=0.05, feather_sigma=6.0, mask_expand=1.10, crop_pad=0.42),
    "hybrid":    dict(strength=1.0, harmonize_amount=0.05, feather_sigma=6.0, mask_expand=1.10, crop_pad=0.42),
    "animegan2": dict(strength=1.0, harmonize_amount=0.0, feather_sigma=6.0, mask_expand=1.12, crop_pad=0.45),
}


def _face_yaw_deg(lm: dict[int, tuple[int, int]]) -> float:
    """Estimate horizontal head rotation in degrees from nose-tip and ear
    landmarks.  Returns 0 when facing the camera, positive when turned right,
    negative when turned left.  Values beyond ±40° indicate a heavily-angled
    face where the oval mask no longer fits the visible face boundary well."""
    nose   = lm.get(1)
    l_ear  = lm.get(234)   # left ear tragion
    r_ear  = lm.get(454)   # right ear tragion
    if None in (nose, l_ear, r_ear):
        return 0.0
    face_w = abs(r_ear[0] - l_ear[0])
    if face_w < 1:
        return 0.0
    # Nose offset from face midline, normalised to half-face-width → [-1, 1]
    mid_x  = (l_ear[0] + r_ear[0]) / 2.0
    ratio  = (nose[0] - mid_x) / (face_w / 2.0)
    # arcsin gives a rough yaw angle from the nose displacement
    import math
    return math.degrees(math.asin(max(-1.0, min(1.0, ratio))))


def _face_bbox_area(lm: dict[int, tuple[int, int]]) -> float:
    xs = [p[0] for p in lm.values()]
    ys = [p[1] for p in lm.values()]
    if not xs:
        return 0.0
    return float(max(xs) - min(xs)) * float(max(ys) - min(ys))


def _face_bbox_side(lm: dict[int, tuple[int, int]]) -> float:
    xs = [p[0] for p in lm.values()]
    ys = [p[1] for p in lm.values()]
    if not xs:
        return 0.0
    return float(max(max(xs) - min(xs), max(ys) - min(ys)))


def _content_bbox(frame: np.ndarray) -> tuple[int, int, int, int]:
    """Visible picture rect, ignoring letterbox bars (and title/caption bands)."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    row_energy = gray.astype(np.float32).mean(axis=1)
    col_energy = gray.astype(np.float32).mean(axis=0)
    if h >= int(w * 1.25):
        target_h = int(np.clip(round(w * 9.0 / 16.0), int(h * 0.28), int(h * 0.72)))
        kernel = np.ones(target_h, dtype=np.float32) / float(target_h)
        smooth = np.convolve(row_energy, kernel, mode="valid")
        if smooth.size > 0:
            y1 = int(np.argmax(smooth))
            y2 = min(h, y1 + target_h)
            band = gray[y1:y2]
            cols = np.flatnonzero(band.max(axis=0) > 14)
            if cols.size >= 8:
                x1, x2 = int(cols[0]), int(cols[-1]) + 1
            else:
                x1, x2 = 0, w
            if (y2 - y1) >= h * 0.22 and (x2 - x1) >= w * 0.40:
                return x1, y1, x2, y2
    rows = np.flatnonzero(row_energy > 14)
    cols = np.flatnonzero(col_energy > 14)
    if rows.size < 8 or cols.size < 8:
        return 0, 0, w, h
    y1, y2 = int(rows[0]), int(rows[-1]) + 1
    x1, x2 = int(cols[0]), int(cols[-1]) + 1
    if (y2 - y1) < h * 0.25 or (x2 - x1) < w * 0.25:
        return 0, 0, w, h
    return x1, y1, x2, y2


def _face_scale_in_frame(
    lm: dict[int, tuple[int, int]], frame: np.ndarray
) -> float:
    """Relative face size inside the visible picture (stable across aspect ratios)."""
    x1, y1, x2, y2 = _content_bbox(frame)
    cw, ch = max(1, x2 - x1), max(1, y2 - y1)
    cmin = float(min(cw, ch))
    side_scale = _face_bbox_side(lm) / cmin if cmin > 1 else 0.0
    f5p = _five_point_landmarks(lm)
    eye_scale = 0.0
    if f5p is not None:
        eye_scale = _eye_distance_f5p(f5p) / max(cmin * 0.22, 1.0)
    area_scale = (_face_bbox_area(lm) / float(max(cw * ch, 1))) ** 0.5
    return float(max(side_scale, eye_scale * 0.85, area_scale))


def _suppress_nested_faces(
    faces: list[dict[int, tuple[int, int]]],
    frame: np.ndarray,
) -> list[dict[int, tuple[int, int]]]:
    """Drop false second faces that sit on eyes/mouth/mic of a larger primary."""
    if len(faces) <= 1:
        return faces
    h, w = frame.shape[:2]
    faces = sorted(faces, key=_face_bbox_area, reverse=True)
    primary = faces[0]
    primary_scale = _face_scale_in_frame(primary, frame)
    _, primary_hard = _face_oval_mask(h, w, primary, expand=1.12)
    primary_area = float(max((primary_hard > 0).sum(), 1))
    kept = [primary]
    for lm in faces[1:]:
        area = _face_bbox_area(lm)
        if area < _face_bbox_area(primary) * 0.28:
            continue
        _, hard = _face_oval_mask(h, w, lm, expand=1.05)
        overlap = float(((primary_hard > 0) & (hard > 0)).sum())
        if overlap > 0.12 * primary_area or overlap > 0.35 * float(max((hard > 0).sum(), 1)):
            continue
        # Lean-in: only keep a clearly separate second person.
        if primary_scale >= _FACE_SCALE_WIDE and area < _face_bbox_area(primary) * 0.55:
            continue
        kept.append(lm)
    return kept



def _face_crop_too_pale(
    styled: np.ndarray, canvas_crop: np.ndarray, face_mask_crop: np.ndarray, *, delta_l: float = 18.0
) -> bool:
    """True when face_paint/cel crop is much brighter than the scene face (white sticker)."""
    sel = face_mask_crop > 127
    if int(sel.sum()) < 40:
        return False
    s_l = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)[sel].mean()
    c_l = cv2.cvtColor(canvas_crop, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)[sel].mean()
    return float(s_l) > float(c_l) + float(delta_l)


def _face_crop_is_heatmap_failure(
    styled: np.ndarray,
    face_mask_crop: np.ndarray,
) -> bool:
    """True for grey / chalk / featureless face_paint failures — do not paste."""
    sel = face_mask_crop > 127
    if int(sel.sum()) < 40:
        return True
    hsv = cv2.cvtColor(styled, cv2.COLOR_BGR2HSV)
    sat = float(hsv[:, :, 1][sel].mean())
    lab_l = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)[sel]
    l_std = float(lab_l.std())
    l_mean = float(lab_l.mean())
    # Classic washed grey blob
    if sat < 28.0 and l_std < 22.0:
        return True
    # Pale chalk helmet (high L, almost no chroma) — seen with GFPGAN→face_paint
    if sat < 40.0 and l_mean > 135.0 and l_std < 32.0:
        return True
    # Nearly flat grey plate
    if sat < 24.0 and l_std < 28.0:
        return True
    # Large dead-grey plateau inside the oval (circular sticker fill)
    low_sat = (hsv[:, :, 1][sel] < 28).mean() if sel.any() else 0.0
    if float(low_sat) > 0.55 and sat < 45.0:
        return True
    return False


def _face_crop_style_mismatch(
    styled: np.ndarray,
    canvas_crop: np.ndarray,
    face_mask_crop: np.ndarray,
) -> bool:
    """Reject pastes that would read as a grey sticker on a warm cartoon scene."""
    sel = face_mask_crop > 127
    if int(sel.sum()) < 40:
        return True
    s_hsv = cv2.cvtColor(styled, cv2.COLOR_BGR2HSV).astype(np.float32)
    c_hsv = cv2.cvtColor(canvas_crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    s_sat = float(s_hsv[:, :, 1][sel].mean())
    c_sat = float(c_hsv[:, :, 1][sel].mean())
    s_l = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)[sel].mean()
    c_l = cv2.cvtColor(canvas_crop, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)[sel].mean()
    # Face far greyer than scene skin/hair
    if c_sat > 28.0 and s_sat < c_sat * 0.55:
        return True
    if c_sat > 40.0 and s_sat < 38.0:
        return True
    # Face much brighter chalk than scene
    if s_l > c_l + 28.0 and s_sat < 48.0:
        return True
    # Cool grey vs warm body (a*/b* drift)
    s_lab = cv2.cvtColor(styled, cv2.COLOR_BGR2LAB).astype(np.float32)
    c_lab = cv2.cvtColor(canvas_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    s_ab = float(np.hypot(s_lab[:, :, 1][sel].mean() - 128.0, s_lab[:, :, 2][sel].mean() - 128.0))
    c_ab = float(np.hypot(c_lab[:, :, 1][sel].mean() - 128.0, c_lab[:, :, 2][sel].mean() - 128.0))
    if c_ab > 18.0 and s_ab < c_ab * 0.45:
        return True
    return False


def _select_enhanceable_faces(
    faces: list[dict[int, tuple[int, int]]],
    frame: np.ndarray,
    *,
    max_faces: int = 2,
) -> list[dict[int, tuple[int, int]]]:
    """
    Keep only reliable, large, on-stage faces.

    Drops audience micro-faces, shelf false-positives, and sparse Haar
    junk when a real MediaPipe face exists. Works across talking-head,
    stage comedy, interviews, and group shots without content-specific hacks.
    """
    if not faces:
        return []
    h, w = frame.shape[:2]
    cx1, cy1, cx2, cy2 = _content_bbox(frame)
    cw, ch = max(1, cx2 - cx1), max(1, cy2 - cy1)
    cmin = float(min(cw, ch))

    scored: list[tuple[float, float, int, dict[int, tuple[int, int]]]] = []
    for lm in faces:
        area = _face_bbox_area(lm)
        side = _face_bbox_side(lm)
        if side < max(48.0, cmin * 0.14):
            continue
        scale = side / cmin
        # Far / audience / multi-seat desk faces: scene paprika is safer than
        # a muddy crop paste (forensic on video_1_short_1 ~40s group shot).
        if scale < _FACE_ENHANCE_MIN_SCALE:
            continue
        xs = [p[0] for p in lm.values()]
        ys = [p[1] for p in lm.values()]
        fx1, fy1 = max(0, min(xs)), max(0, min(ys))
        fx2, fy2 = min(w, max(xs) + 1), min(h, max(ys) + 1)
        if fx2 - fx1 < 12 or fy2 - fy1 < 12:
            continue
        # Reject tiny faces glued to the bottom edge (typical audience heads)
        cy = 0.5 * (fy1 + fy2)
        rel_y = (cy - cy1) / float(ch)
        if rel_y > 0.82 and scale < 0.18:
            continue
        # Near-black / underexposed patches → false positives & grey stickers
        patch = frame[fy1:fy2, fx1:fx2]
        if patch.size == 0:
            continue
        mean_l = float(cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)[:, :, 0].mean())
        if mean_l < 28.0:
            continue
        if mean_l < 42.0 and scale < 0.16:
            continue
        # Prefer dense MediaPipe meshes over sparse Haar synthetics
        density = len(lm)
        scored.append((scale, area, density, lm))

    if not scored:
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



def build_face_protect_mask(
    faces: list[dict[int, tuple[int, int]]],
    h: int,
    w: int,
    *,
    expand: float = 1.14,
) -> np.ndarray:
    """Soft float32 [0,1] union of face ovals — used by style_harmonizer."""
    protect = np.zeros((h, w), dtype=np.float32)
    for lm in faces or []:
        soft, _hard = _face_oval_mask(h, w, lm, expand=expand)
        protect = np.maximum(protect, soft.astype(np.float32) / 255.0)
    return protect




def enhance_cartoon_face(
    canvas: np.ndarray,
    source: np.ndarray,
    backend: str,
    *,
    force: bool = False,
    source_is_scene_prep: bool = False,
) -> np.ndarray:
    """
    Replace every face region in `canvas` with an anime-portrait
    stylization of the matching real face from `source`. Tries DCT-Net
    first (sharp, geometry-aware); falls back to AnimeGAN face_paint if
    DCT-Net is unavailable. Every backend routes through this one function
    — only composite parameters differ per backend (see `_BACKEND_PARAMS`).

    Handles any number of faces on screen (talking-head podcasts, co-host
    interviews, group vlogs, reaction cams, or none at all — b-roll,
    screen recordings) since each tracked face is stylized and composited
    independently onto the same canvas.
    """
    if not FACE_ENHANCE_ENABLED:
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

    side_only = False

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
