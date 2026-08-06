import os
import subprocess
import json

# TensorFlow env must be set before any ML worker import (Windows Smart App Control).
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_dotenv() -> None:
    """Load KEY=value pairs from project .env (does not override existing env)."""
    path = os.path.join(_BASE_DIR, ".env")
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)


_load_dotenv()

# ==========================================
# LLM / METADATA API KEYS
# ==========================================
# Used by workers/metadata_generator.py (title, description, hashtags, hook).
# Chain: Groq -> OpenRouter -> Gemini -> OpenAI -> local fallback.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct"
)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ==========================================
# BASE PROJECT PATH
# ==========================================

BASE_DIR = _BASE_DIR

# ==========================================
# STORAGE PATHS
# ==========================================

STORAGE_DIR = os.path.join(BASE_DIR, "storage")
DOWNLOADS_DIR = os.path.join(STORAGE_DIR, "downloads")
CLIPS_DIR = os.path.join(STORAGE_DIR, "clips")
TEMP_CLIPS_DIR = os.path.join(STORAGE_DIR, "temp_clips")
SHORTS_OUTPUT_DIR = os.path.join(STORAGE_DIR, "shorts_output")
# Cached Whisper results (workers/transcriber.py) — re-running the bot on
# a video that's already been transcribed reuses the saved transcript
# instead of redoing one of the slowest steps in the pipeline from scratch.
TRANSCRIPTS_DIR = os.path.join(STORAGE_DIR, "transcripts")
UPLOADS_DIR = os.path.join(STORAGE_DIR, "uploads")
UPLOAD_HISTORY_FILE = os.path.join(UPLOADS_DIR, "uploaded_history.json")
UPLOAD_DAILY_QUOTA_FILE = os.path.join(UPLOADS_DIR, "daily_upload_quota.json")
UPLOAD_SESSION_FILE = os.path.join(UPLOADS_DIR, "upload_session.json")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
UPLOAD_LOG_FILE = os.path.join(LOGS_DIR, "uploads.log")

# ==========================================
# QUEUE PATH
# ==========================================

QUEUE_FILE = os.path.join(BASE_DIR, "queue", "tasks.txt")

# ==========================================
# DOWNLOAD SETTINGS
# ==========================================

DOWNLOAD_QUALITY = "best[height<=720]"

# ==========================================
# DEFAULT SHORT SETTINGS
# ==========================================

MIN_SHORT_LENGTH = 40
MAX_SHORT_LENGTH = 60

SHORT_RESOLUTION = (1080, 1920)

# ==========================================
# CARTOON / ML BACKEND
# ==========================================
# toon      — flat LAB cel colors + separate line art (DEFAULT — Tom & Jerry style)
# clean     — cel-shaded scene + cel face (podcast tuned)
# animegan2 — AnimeGAN full frame
# pro       — White-box body + ink polish
# whitebox  — White-box only
# hybrid    — White-box scene blend
# opencv    — fast OpenCV cartoon for the scene
# Every backend's FACE is stylized the same way regardless of the above —
# see workers/face_enhance.py (AnimeGAN face_paint_512_v2 portrait model by
# default; DCT-Net available as an opt-in experiment, see DCTNET_ENABLED). 
CARTOON_BACKEND = os.getenv("CARTOON_BACKEND", "hybrid")

# Cel cartoon — flat LAB K-means + separate line art (DEFAULT, Tom & Jerry style)
TOON_COLORS = int(os.getenv("TOON_COLORS", "8"))
TOON_SAT_BOOST = float(os.getenv("TOON_SAT_BOOST", "1.38"))
TOON_VAL_BOOST = float(os.getenv("TOON_VAL_BOOST", "1.16"))
TOON_CANNY_LOW = int(os.getenv("TOON_CANNY_LOW", "88"))
TOON_CANNY_HIGH = int(os.getenv("TOON_CANNY_HIGH", "168"))
TOON_TEMPORAL_ALPHA = float(os.getenv("TOON_TEMPORAL_ALPHA", "0.55"))
TOON_KMEANS_INTERVAL = int(os.getenv("TOON_KMEANS_INTERVAL", "8"))
TOON_MAX_SIDE = int(os.getenv("TOON_MAX_SIDE", "896"))
# Legacy aliases (ignored by new pipeline)
TOON_BODY_COLORS = TOON_COLORS
TOON_FACE_COLORS = TOON_COLORS
TOON_INK_STRENGTH = 0.0
TOON_SHARP = 1.0

# Face enhancement — every backend gets the same treatment: the real source
# face is re-drawn by a dedicated anime-portrait network, geometry-aligned
# (rotation/scale-normalized via 5 landmark points) rather than just
# center-cropped, then composited back with a soft mask (see
# workers/face_enhance.py). Primary engine is DCT-Net (see
# workers/dctnet_face_engine.py, settings below); if that's unavailable it
# falls back to AnimeGAN face_paint_512_v2 on an *aligned* 512 crop (AnimeGANv3
# portrait convention: 5-point warp + soft mask paste), then square crop if
# alignment is not possible. Flat
# K-means color clustering was tried first but a lighting-driven color
# split is what produced the "sticker"/hard-shadow look — a trained
# network renders shading, eyes and mouth far more naturally.
# Not limited to single-host talking-head footage: every face on screen is
# detected and tracked independently (see MAX_TRACKED_FACES below) and gets
# this same treatment, and frames with zero faces (b-roll, screen capture,
# outdoor footage) simply skip face enhancement rather than erroring.
FACE_ENHANCE_ENABLED = os.getenv("FACE_ENHANCE_ENABLED", "false").lower() in ("1", "true", "yes")
FACE_OVERLAY_ENABLED = FACE_ENHANCE_ENABLED  # legacy alias
FACE_PAINT_MODEL = os.getenv("FACE_PAINT_MODEL", "face_paint_512_v2")
# Legacy — no longer used by the face_paint-based pipeline, kept only so old
# env files / callers referencing these names don't break.
FACE_CEL_COLORS = int(os.getenv("FACE_CEL_COLORS", "7"))
FACE_CEL_SAT_BOOST = float(os.getenv("FACE_CEL_SAT_BOOST", "1.16"))
FACE_CEL_VAL_BOOST = float(os.getenv("FACE_CEL_VAL_BOOST", "1.06"))

# Pro cartoon scene (body) ink/finish tuning — the face itself is handled by
# the shared face_enhance cel path above, not a separate AnimeGAN model.
PRO_CARTOON_INK_STRENGTH = float(os.getenv("PRO_CARTOON_INK_STRENGTH", "0.22"))

# Upscale clips before cartoon — 1280 gives ML full detail from 720p source
CLIP_UPSCALE_WIDTH = int(os.getenv("CLIP_UPSCALE_WIDTH", "720"))
# Cap frame width for ML passes (MediaPipe, AnimeGAN, face enhance). Final
# short is still exported at SHORT_RESOLUTION — this only speeds cartoonify.
# 720 ≈ 2× faster than 1280 on CPU face work; 640 matches test-clip speed.
CARTOON_PROCESS_MAX_WIDTH = int(os.getenv("CARTOON_PROCESS_MAX_WIDTH", "720"))

# Vertical short layout — fit = show entire frame with letterbox (no edge crop)
SHORT_LAYOUT = os.getenv("SHORT_LAYOUT", "fit")
SHORT_PAD_COLOR = os.getenv("SHORT_PAD_COLOR", "black")

# Legacy tall-foreground overlay height (only used if SHORT_LAYOUT=overlay)
SHORT_FG_HEIGHT = int(os.getenv("SHORT_FG_HEIGHT", "1500"))

# AnimeGANv2 (when CARTOON_BACKEND=animegan2)
# full_frame    — whole frame, no paste seams (recommended for animegan)
# center_square — centred square crop (face_paint style)
ANIMEGAN_MODE = os.getenv("ANIMEGAN_MODE", "full_frame")
ANIMEGAN_PRETRAINED = os.getenv("ANIMEGAN_PRETRAINED", "paprika")
# AnimeGAN full-frame resolution. The paprika/face_paint networks were
# trained at 512px. Running them at 768px adds GPU cost quadratically
# while delivering minimal quality improvement over 512px — and on an
# integrated APU with ~512MB shared VRAM it actively makes the per-frame
# time worse. 512px matches training resolution and is the sweet spot for
# speed vs. quality on this hardware.
ANIMEGAN_MAX_SIDE = int(os.getenv("ANIMEGAN_MAX_SIDE", "512"))
# Higher scene resolution when a large face is on screen — paprika at 512px
# charcoal-muds cheeks; 640px on a 640×360 talking-head barely costs more
# GPU time but keeps the base canvas cleaner so face enhance does less work.
# Threshold 0.025: 640×360 podcast heads are often ~0.030 area fraction.
ANIMEGAN_SCENE_MAX_SIDE_FACE = int(os.getenv("ANIMEGAN_SCENE_MAX_SIDE_FACE", "704"))
# Min face-bbox area / frame area to trigger the higher scene resolution.
# 640×360 podcast frames often land ~0.030; 0.035 never triggered 640px scene.
ANIMEGAN_FACE_HEAVY_FRAC = float(os.getenv("ANIMEGAN_FACE_HEAVY_FRAC", "0.025"))
# Face crop inference — face_paint_512_v2 was trained at exactly 512px.
# Overscaling it hurts both speed and quality.
ANIMEGAN_FACE_INFER_SIZE = int(os.getenv("ANIMEGAN_FACE_INFER_SIZE", "512"))
# Batch size for full-frame AnimeGAN. Batch_size=1 means one GPU kernel
# launch per frame — no pipelining. Even batch=2 roughly halves wall-clock
# time on GPU (two frames fused into one dispatch) with no extra VRAM cost
# on this frame size.
ANIMEGAN_BATCH_SIZE = int(os.getenv("ANIMEGAN_BATCH_SIZE", "2"))
# Pre-stylize lighting: lift dark podcast shadows so paprika doesn't ink them black.
# CLAHE on L channel + mild gamma (>1 brightens midtones). Set CLAHE=0 to disable.
ANIMEGAN_SCENE_CLAHE = float(os.getenv("ANIMEGAN_SCENE_CLAHE", "0.9"))
ANIMEGAN_SCENE_GAMMA = float(os.getenv("ANIMEGAN_SCENE_GAMMA", "1.05"))

WHITEBOX_MAX_SIDE = int(os.getenv("WHITEBOX_MAX_SIDE", "896"))
# Resolution cap used specifically by the pro backend's White-box scene pass.
# WHITEBOX_MAX_SIDE governs the whitebox-only backend (standalone) and the
# hybrid backend. The pro backend uses this separate, lower cap because it
# runs White-box AND AnimeGAN face in the same pipeline — lower scene
# resolution barely affects visual quality (White-box edge art is most
# visible on large structural shapes: jacket, chair, background), but
# the time scales roughly with the square of the edge length, so 512 vs
# 720 is ~2x faster for White-box alone. Combined with WHITEBOX_SCENE_INTERVAL
# this makes the scene pass negligible vs the face pass (the real bottleneck).
PRO_WHITEBOX_MAX_SIDE = int(os.getenv("PRO_WHITEBOX_MAX_SIDE", "512"))
WHITEBOX_MODEL_DIR = os.path.join(STORAGE_DIR, "models", "whitebox")

# DCT-Net (Alibaba DAMO) — geometry-aware face engine (see
# workers/dctnet_face_engine.py). DEFAULT OFF: its 5-point alignment has
# produced a washed-out/"hollow" face on real test footage that a color
# harmonization pass didn't fix, pointing at a deeper alignment/crop-framing
# issue rather than just color. Needs debugging with actual execution
# access before it's trustworthy as the default. Opt in with
# DCTNET_ENABLED=true once that's done — everything else in the face
# pipeline (fallback, per-backend tuning) is already wired to support it.
DCTNET_ENABLED = os.getenv("DCTNET_ENABLED", "false").lower() in ("1", "true", "yes")
DCTNET_MODEL_DIR = os.path.join(STORAGE_DIR, "models", "dctnet")

# Legacy — hybrid's face is now handled by the shared cel face_enhance path
# (see workers/face_enhance.py), which no longer takes a blend-strength knob.
CARTOON_HYBRID_FACE_BLEND = float(os.getenv("CARTOON_HYBRID_FACE_BLEND", "0.88"))

# ==========================================
# PERFORMANCE (same output quality, less wasted work)
# ==========================================
# Keep ML models loaded between shorts in one run (big speedup for multi-clip videos)
REUSE_CARTOON_MODELS = os.getenv("REUSE_CARTOON_MODELS", "true").lower() in ("1", "true", "yes")

# Face bbox refresh interval — mask smoothing hides occasional skips
FACE_DETECT_INTERVAL = int(os.getenv("FACE_DETECT_INTERVAL", "2"))

# Cartoonize every face on screen, not just one — needed for interviews,
# co-hosted podcasts, group vlogs, reaction cams, etc. (any content that
# isn't a single talking head). Each tracked face gets its own independent
# stylization pass and its own frame-to-frame smoothing slot.
MAX_TRACKED_FACES = int(os.getenv("MAX_TRACKED_FACES", "4"))

# Pixel-accurate face/hair segmentation (MediaPipe multiclass selfie
# segmenter, see workers/face_segmentation.py) refines the landmark-oval
# face mask to the real hairline/jaw silhouette instead of an ellipse
# approximation — this is what a fixed-expand oval structurally can't do,
# and is the root of the halo/hair-boundary artifacts chased through many
# rounds of color-based tuning. Refreshed on the same cadence as face
# detection (FACE_DETECT_INTERVAL), not every frame, since it's a heavier
# model; degrades gracefully to oval-only masks if it fails to load.
FACE_SEGMENTATION_ENABLED = os.getenv("FACE_SEGMENTATION_ENABLED", "true").lower() in ("1", "true", "yes")

# Blind face restore BEFORE face_paint / DCT-Net (off by default — can grey faces).
FACE_RESTORE_ENABLED = os.getenv("FACE_RESTORE_ENABLED", "false").lower() in (
    "1",
    "true",
    "yes",
)
# gfpgan | codeformer | opencv | realesrgan | auto
# Prefer codeformer for side profiles when restore is enabled (less front-facing warp).
FACE_RESTORE_METHOD = os.getenv("FACE_RESTORE_METHOD", "codeformer").strip().lower()
FACE_RESTORE_STRENGTH = float(os.getenv("FACE_RESTORE_STRENGTH", "0.65"))
FACE_RESTORE_SIZE = int(os.getenv("FACE_RESTORE_SIZE", "512"))
# CLAHE+gamma on face crops (helps side-lit podcast faces). Safe; on by default.
FACE_LIGHTING_FIX = os.getenv("FACE_LIGHTING_FIX", "true").lower() in (
    "1",
    "true",
    "yes",
)
FACE_LIGHTING_CLAHE = float(os.getenv("FACE_LIGHTING_CLAHE", "2.0"))
FACE_LIGHTING_GAMMA = float(os.getenv("FACE_LIGHTING_GAMMA", "1.2"))
# Soft CLAHE+gamma inside face ovals before full-frame paprika (helps side-lit
# cheeks without washing the whole studio wall).
FACE_REGION_PRELIFT = os.getenv("FACE_REGION_PRELIFT", "false").lower() in (
    "1",
    "true",
    "yes",
)
# Side-profile oval bias (ear/back-of-head) — landmark-geometry only.
FACE_PROFILE_EXPAND = float(os.getenv("FACE_PROFILE_EXPAND", "0.22"))
# Global side-profile fixture: safe paprika path for angled heads
# (no frontal restore / DCT-Net / face_paint). Off disables the path.
FACE_SIDE_PROFILE_ENABLED = os.getenv("FACE_SIDE_PROFILE_ENABLED", "false").lower() in (
    "1",
    "true",
    "yes",
)
# No-paste side-profile repair inside full-frame paprika (chalk/mud only).
FACE_SIDE_FULLFRAME_FIX = os.getenv("FACE_SIDE_FULLFRAME_FIX", "true").lower() in (
    "1",
    "true",
    "yes",
)
# After full-frame paprika: in-place chalk/mud/clarity by shot type
# (solo / side / far / group). Never pastes a second face layer.
FACE_FULLFRAME_CLARITY = os.getenv("FACE_FULLFRAME_CLARITY", "true").lower() in (
    "1",
    "true",
    "yes",
)
ANIMEGAN_SCENE_MAX_SIDE_GROUP = int(os.getenv("ANIMEGAN_SCENE_MAX_SIDE_GROUP", "768"))
# Yaw bands (degrees): side path between MIN..MAX; beyond MAX skip enhance.
FACE_SIDE_MIN_YAW = float(os.getenv("FACE_SIDE_MIN_YAW", "28"))
FACE_SIDE_MAX_YAW = float(os.getenv("FACE_SIDE_MAX_YAW", "56"))
FACE_SIDE_STRENGTH = float(os.getenv("FACE_SIDE_STRENGTH", "0.78"))
# Crop paste blend: laplacian (seamless) | freq | alpha
FACE_BLEND_MODE = os.getenv("FACE_BLEND_MODE", "laplacian").strip().lower()

# PURE full-frame cartoon (no face oval paste). White hovering masks came from
# crop-paste / restore layers — keep these false for a single animated look.
FULL_FRAME_CARTOON_ONLY = os.getenv("FULL_FRAME_CARTOON_ONLY", "true").lower() in (
    "1",
    "true",
    "yes",
)
# animegan2: full-frame paprika owns the face; crop paste is opt-in only.
ANIMEGAN2_FACE_CROP_ENABLED = os.getenv("ANIMEGAN2_FACE_CROP_ENABLED", "false").lower() in (
    "1",
    "true",
    "yes",
)
# When DCTNET_ENABLED, also try DCT-Net on the animegan2 face path before face_paint
ANIMEGAN_FACE_TRY_DCTNET = os.getenv("ANIMEGAN_FACE_TRY_DCTNET", "true").lower() in (
    "1",
    "true",
    "yes",
)

# Post face-enhance illustrated polish (workers/style_harmonizer.py) — off by default
STYLE_HARMONIZER_ENABLED = os.getenv("STYLE_HARMONIZER_ENABLED", "false").lower() in (
    "1",
    "true",
    "yes",
)

# Cap inference size to source resolution (avoid upscaling work inside ML)
ADAPTIVE_ML_MAX_SIDE = os.getenv("ADAPTIVE_ML_MAX_SIDE", "true").lower() in ("1", "true", "yes")

# White-box (TensorFlow) has no GPU path on native Windows regardless of
# what GPU is installed — TF >= 2.11 dropped native-Windows CUDA support
# entirely, and unlike PyTorch (which gets DirectML acceleration here via
# torch-directml), there is no equivalent drop-in for this TF version. A
# full CNN forward pass at WHITEBOX_MAX_SIDE on CPU is therefore the single
# most expensive step per frame in the pro/whitebox/hybrid backends.
# Podcast/talking-head footage has a near-static camera and background, so
# reusing the last stylized scene for a couple of frames instead of
# rerunning the network every single frame is imperceptible — the face
# (what actually visibly moves frame to frame) is still restylized fresh
# every single frame regardless, completely independent of this cache (see
# workers/face_enhance.py). Automatically overridden back to every-frame
# the instant real motion or a scene cut is detected (see
# workers/whitebox_engine.py:stylize_frame_whitebox_cached), so panning,
# handheld footage, or fast-cut b-roll isn't affected. Set to 1 to disable
# (always fresh, slowest/safest).
# Raised from 3 to 5: at 25fps, 5-frame reuse = max 0.2s of frozen background,
# completely imperceptible on a talking-head where the camera and scene are
# static. Motion detection still forces an immediate fresh pass on any real
# movement (pan, cut, speaker shift) so this only ever skips genuinely
# identical or near-identical frames.
WHITEBOX_SCENE_INTERVAL = int(os.getenv("WHITEBOX_SCENE_INTERVAL", "5"))

# AnimeGAN full-frame pass motion-aware caching — same idea as
# WHITEBOX_SCENE_INTERVAL but for the animegan2 / toon full-frame GPU
# pass. On a talking-head podcast at 25fps, consecutive frames are
# near-identical; running a ~460ms GPU forward pass on every single frame
# is the dominant cost. Reusing the last result for up to this many frames
# when motion is below threshold gives a direct N× speedup on static
# footage, and automatically falls back to per-frame rendering the moment
# real camera motion or a cut is detected. Set to 1 to always render
# every frame (slowest, maximum quality).
# 5 @ 25fps ≈ 0.2s max frozen background on static podcast cameras — same
# quality-neutral default as WHITEBOX_SCENE_INTERVAL.
ANIMEGAN_SCENE_INTERVAL = int(os.getenv("ANIMEGAN_SCENE_INTERVAL", "5"))

# White-box CAN run via ONNX Runtime's DirectML execution provider on the
# GPU (see workers/whitebox_engine.py), but that means sharing the GPU
# with the AnimeGAN face model (PyTorch-DirectML) — two independent
# DirectML runtimes with two independent memory pools on the same device.
# On integrated/shared-VRAM GPUs (e.g. ~512MB reported) this has proven
# unreliable in practice — both a clean out-of-memory and a full GPU
# device-hang/reset were observed in real renders even after capping
# resolution and tuning memory arenas. The pipeline recovers from either
# (falls back to CPU automatically, never crashes the render), but
# recovering from an unstable GPU is strictly worse than not destabilizing
# it in the first place. Default is therefore OFF: White-box runs on CPU
# TensorFlow (still sped up by WHITEBOX_SCENE_INTERVAL above), and
# AnimeGAN keeps sole, stable use of the GPU for the face. Set to "true"
# to opt back in — worth trying on a discrete GPU with real VRAM headroom
# (several GB free), where the two runtimes are far less likely to
# collide.
WHITEBOX_ONNX_GPU_ENABLED = os.getenv("WHITEBOX_ONNX_GPU_ENABLED", "false").lower() in ("1", "true", "yes")

# Resolution used ONLY when White-box is actually running on the GPU via
# ONNX Runtime/DirectML — independent from WHITEBOX_MAX_SIDE, which still
# governs the CPU TensorFlow path (used whenever the GPU path is disabled
# or has fallen back). Integrated/APU GPUs report very little dedicated
# VRAM (e.g. ~512MB), and a CNN's memory use scales roughly with the
# square of resolution, so this needs to be meaningfully smaller than the
# CPU default (896) to leave headroom for AnimeGAN's face model sharing
# the same GPU. Lower this further (e.g. 512) if OOM warnings persist.
WHITEBOX_GPU_MAX_SIDE = int(os.getenv("WHITEBOX_GPU_MAX_SIDE", "640"))

# High-quality temp clip (CRF 0 is lossless but very slow; 10 is visually identical for ML input)
TEMP_CLIP_CRF = int(os.getenv("TEMP_CLIP_CRF", "10"))

# Whisper — best_of>1 re-runs decode N times with no benefit for highlight detection
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_BEST_OF = int(os.getenv("WHISPER_BEST_OF", "1"))
# Caption / metadata language policy:
#   hi,ur (etc.) → English captions + English SEO
#   everything else → keep the video's spoken language for subs + hook + metadata
# Set CAPTION_FORCE_ENGLISH_LANGS= (empty) to never force English.
CAPTION_FORCE_ENGLISH_LANGS = os.getenv("CAPTION_FORCE_ENGLISH_LANGS", "hi,ur")
CAPTION_POLICY = os.getenv("CAPTION_POLICY", "native_except_hi_ur_v1")

# FFmpeg encode settings
FFMPEG_PRESET = os.getenv("FFMPEG_PRESET", "medium")
FINAL_CRF = int(os.getenv("FINAL_CRF", "15"))
CARTOON_ENCODE_CRF = int(os.getenv("CARTOON_ENCODE_CRF", "14"))
CARTOON_ENCODE_PRESET = os.getenv("CARTOON_ENCODE_PRESET", "medium")


def effective_ml_max_side(width: int, height: int, configured_max: int) -> int:
    """Don't infer above source longest edge — saves GPU/CPU with no detail loss."""
    if not ADAPTIVE_ML_MAX_SIDE or width <= 0 or height <= 0:
        return configured_max
    longest = max(width, height)
    capped = min(configured_max, longest)
    return max(256, (capped // 8) * 8)

# ==========================================
# INTELLIGENCE SETTINGS (NEW)
# ==========================================

# Manual intro/outro skip (seconds) — set in .env per channel/video style
INTRO_SKIP_SECONDS = int(os.getenv("INTRO_SKIP_SECONDS", "0"))
OUTRO_SKIP_SECONDS = int(os.getenv("OUTRO_SKIP_SECONDS", "0"))

# Highlight detection mode:
#   sequential — fixed windows, sentence-aligned
#   smart      — rule-based topic/Q&A blocks
#   ai         — LLM picks viral complete-conversation clips from transcript
#   manual     — you define start/end + hook_hint in storage/manual_clips/{video_id}.json
HIGHLIGHT_MODE = os.getenv("HIGHLIGHT_MODE", "ai").strip().lower()

MANUAL_CLIPS_DIR = os.path.join(STORAGE_DIR, "manual_clips")
# Optional override path (relative to project root or absolute)
MANUAL_CLIPS_FILE = os.getenv("MANUAL_CLIPS_FILE", "").strip()
# Optional inline JSON, e.g. [{"start":0,"end":51,"hook_hint":"MEGA SLOT DISEASE"}]
MANUAL_CLIPS_JSON = os.getenv("MANUAL_CLIPS_JSON", "").strip()

# AI highlight bounds (variable length — not fixed 40–60s)
AI_HIGHLIGHT_MIN_SECONDS = float(os.getenv("AI_HIGHLIGHT_MIN_SECONDS", "35"))
AI_HIGHLIGHT_MAX_SECONDS = float(os.getenv("AI_HIGHLIGHT_MAX_SECONDS", "180"))
AI_HIGHLIGHT_MIN_VIRAL_SCORE = float(os.getenv("AI_HIGHLIGHT_MIN_VIRAL_SCORE", "0.55"))
AI_HIGHLIGHT_MAX_CLIPS = int(os.getenv("AI_HIGHLIGHT_MAX_CLIPS", "0"))  # 0 = auto from duration

# ==========================================
# SYSTEM SETTINGS
# ==========================================

DELETE_SOURCE_AFTER_PROCESSING = True
MAX_CLIPS_PER_VIDEO = 10


# ==========================================================
# VIDEO ANALYSIS UTILITIES
# ==========================================================

def get_video_info(video_path):

    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        video_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(result.stdout)

    duration = float(data["format"]["duration"])

    width, height = None, None

    for stream in data["streams"]:
        if stream["codec_type"] == "video":
            width = stream.get("width")
            height = stream.get("height")
            break

    return {
        "duration": duration,
        "width": width,
        "height": height
    }


# ==========================================================
# DYNAMIC SETTINGS
# ==========================================================

def get_clip_limits(video_duration):

    if video_duration < 600:
        return 5
    elif video_duration < 1200:
        return 8
    elif video_duration < 2400:
        return 10
    else:
        return 15


def get_short_length(video_duration):

    if video_duration < 600:
        return (40, 58)
    elif video_duration < 1800:
        return (50, 58)
    else:
        return (60, 58)


def get_resolution(video_height):

    if video_height is None:
        return SHORT_RESOLUTION

    if video_height >= 1080:
        return (1080, 1920)
    elif video_height >= 720:
        return (900, 1600)
    else:
        return (720, 1280)


# ==========================================================
# VOICE TRANSFORM (Content-ID speech disguise)
# ==========================================================
# transform — sync-first fingerprint FX (same voice, tempo locked at 1.0)
# redub     — Edge-TTS new voice (breaks lip-sync; avoid if sync is priority)
# off       — keep original audio
VOICE_MODE = os.getenv("VOICE_MODE", "transform").strip().lower()
VOICE_TRANSFORM_ENABLED = VOICE_MODE not in ("off", "0", "false", "no", "")
VOICE_TRANSFORM_PRESET = os.getenv("VOICE_TRANSFORM_PRESET", "sync").strip().lower()
# Optional overrides (None = use preset). Examples: 2.5, -3, 1.04
_v_pitch = os.getenv("VOICE_PITCH_SEMITONES", "").strip()
VOICE_PITCH_SEMITONES = float(_v_pitch) if _v_pitch else None
_v_tempo = os.getenv("VOICE_TEMPO", "").strip()
VOICE_TEMPO = float(_v_tempo) if _v_tempo else None
VOICE_CHARACTER = os.getenv("VOICE_CHARACTER", "").strip().lower() or None
# Edge-TTS voice for VOICE_MODE=redub — list: edge-tts --list-voices
VOICE_TTS_VOICE = os.getenv("VOICE_TTS_VOICE", "en-US-GuyNeural").strip()

# auto = Demucs (+ RVC if installed) + sync DSP  |  dsp = FFmpeg only  |  rvc = force RVC path
VOICE_ENGINE = os.getenv("VOICE_ENGINE", "auto").strip().lower()
VOICE_USE_DEMUCS = os.getenv("VOICE_USE_DEMUCS", "true").strip().lower() in (
    "1", "true", "yes", "on",
)
VOICE_USE_RVC = os.getenv("VOICE_USE_RVC", "true").strip().lower() in (
    "1", "true", "yes", "on",
)
VOICE_DEMUCS_MODEL = os.getenv("VOICE_DEMUCS_MODEL", "htdemucs").strip()
# 0.0 = drop BGM (safest vs music Content ID); 0.15–0.30 keeps light ambience
VOICE_INSTRUMENTAL_GAIN = float(os.getenv("VOICE_INSTRUMENTAL_GAIN", "0.18"))
VOICE_RVC_MODELS_DIR = os.getenv(
    "VOICE_RVC_MODELS_DIR",
    os.path.join(BASE_DIR, "models", "rvc"),
)
VOICE_RVC_MODEL = os.getenv("VOICE_RVC_MODEL", "vctk_p226/Mp226.pth").strip()
VOICE_RVC_DEVICE = os.getenv("VOICE_RVC_DEVICE", "cpu").strip()
VOICE_RVC_F0_UP_KEY = int(os.getenv("VOICE_RVC_F0_UP_KEY", "0"))
VOICE_RVC_INDEX_RATE = float(os.getenv("VOICE_RVC_INDEX_RATE", "0.5"))

# Adaptive routing (scene/gender/energy -> RVC model, DSP, gain, loudness)
VOICE_ADAPTIVE = os.getenv("VOICE_ADAPTIVE", "true").strip().lower() in (
    "1", "true", "yes", "on",
)
VOICE_USE_ENHANCE = os.getenv("VOICE_USE_ENHANCE", "true").strip().lower() in (
    "1", "true", "yes", "on",
)
VOICE_RVC_MODEL_MALE = os.getenv("VOICE_RVC_MODEL_MALE", "vctk_p226/Mp226.pth").strip()
VOICE_RVC_MODEL_FEMALE = os.getenv("VOICE_RVC_MODEL_FEMALE", "vctk_p231/Fp231.pth").strip()
VOICE_PRESERVE_NONSPEECH = os.getenv("VOICE_PRESERVE_NONSPEECH", "true").strip().lower() in (
    "1", "true", "yes", "on",
)


# ==========================================================
# MAIN PIPELINE SETTINGS
# ==========================================================


# ==========================================
# YOUTUBE UPLOAD (uploader.py / workers/uploader)
# ==========================================
YOUTUBE_ENABLED = os.getenv("YOUTUBE_ENABLED", "true").lower() in ("1", "true", "yes")
AUTO_UPLOAD = os.getenv("AUTO_UPLOAD", "false").lower() in ("1", "true", "yes")
AUTO_THUMBNAIL = os.getenv("AUTO_THUMBNAIL", "true").lower() in ("1", "true", "yes")
AUTO_METADATA = os.getenv("AUTO_METADATA", "true").lower() in ("1", "true", "yes")
AUTO_RETRY = os.getenv("AUTO_RETRY", "true").lower() in ("1", "true", "yes")
UPLOAD_MAX_RETRIES = int(os.getenv("UPLOAD_MAX_RETRIES", "5"))
# Max successful uploads per calendar day (local time). 0 = unlimited.
YOUTUBE_DAILY_UPLOAD_LIMIT = int(os.getenv("YOUTUBE_DAILY_UPLOAD_LIMIT", "0"))
INSTAGRAM_DAILY_UPLOAD_LIMIT = int(os.getenv("INSTAGRAM_DAILY_UPLOAD_LIMIT", "0"))

YOUTUBE_CLIENT_SECRET = os.getenv(
    "YOUTUBE_CLIENT_SECRET",
    os.path.join(BASE_DIR, "client_secret.json"),
)
YOUTUBE_TOKEN_FILE = os.getenv(
    "YOUTUBE_TOKEN_FILE",
    os.path.join(BASE_DIR, "token.json"),
)
YOUTUBE_PICKLE_TOKEN = os.getenv(
    "YOUTUBE_PICKLE_TOKEN",
    os.path.join(BASE_DIR, "token.pickle"),
)
YOUTUBE_PRIVACY = os.getenv("YOUTUBE_PRIVACY", "private").lower()
YOUTUBE_VISIBILITY = os.getenv(
    "YOUTUBE_VISIBILITY", os.getenv("YOUTUBE_PRIVACY", "private")
).lower()
YOUTUBE_CATEGORY_ID = os.getenv("YOUTUBE_CATEGORY_ID", "23")
YOUTUBE_DEFAULT_LANGUAGE = os.getenv("YOUTUBE_DEFAULT_LANGUAGE", "en")
YOUTUBE_MADE_FOR_KIDS = os.getenv("YOUTUBE_MADE_FOR_KIDS", "false").lower() in (
    "1",
    "true",
    "yes",
)
YOUTUBE_PLAYLIST = os.getenv("YOUTUBE_PLAYLIST", "").strip()
YOUTUBE_PUBLISH_AT = os.getenv("YOUTUBE_PUBLISH_AT", "").strip()
YOUTUBE_ASK_CHANNEL = os.getenv("YOUTUBE_ASK_CHANNEL", "true").lower() in (
    "1",
    "true",
    "yes",
)
YOUTUBE_CHANNELS_FILE = os.path.join(UPLOADS_DIR, "youtube_channels.json")

# ==========================================
# INSTAGRAM REELS (instagram_uploader.py)
# ==========================================
INSTAGRAM_ENABLED = os.getenv("INSTAGRAM_ENABLED", "true").lower() in ("1", "true", "yes")
AUTO_UPLOAD_INSTAGRAM = os.getenv("AUTO_UPLOAD_INSTAGRAM", "false").lower() in (
    "1",
    "true",
    "yes",
)
INSTAGRAM_ASK_ACCOUNT = os.getenv("INSTAGRAM_ASK_ACCOUNT", "true").lower() in (
    "1",
    "true",
    "yes",
)
INSTAGRAM_SHARE_TO_FEED = os.getenv("INSTAGRAM_SHARE_TO_FEED", "true").lower() in (
    "1",
    "true",
    "yes",
)
INSTAGRAM_GRAPH_VERSION = os.getenv("INSTAGRAM_GRAPH_VERSION", "v21.0").strip()
INSTAGRAM_ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN", "").strip()
INSTAGRAM_USER_ID = os.getenv("INSTAGRAM_USER_ID", "").strip()
META_APP_ID = os.getenv("META_APP_ID", "").strip()
META_APP_SECRET = os.getenv("META_APP_SECRET", "").strip()


def generate_video_settings(video_path):

    info = get_video_info(video_path)

    duration = info["duration"]
    height = info["height"]

    min_short, max_short = get_short_length(duration)
    mode = HIGHLIGHT_MODE
    if mode == "ai":
        min_short = AI_HIGHLIGHT_MIN_SECONDS
        max_short = AI_HIGHLIGHT_MAX_SECONDS

    max_clips = get_clip_limits(duration)
    if mode == "ai" and AI_HIGHLIGHT_MAX_CLIPS > 0:
        max_clips = AI_HIGHLIGHT_MAX_CLIPS
    if mode == "manual":
        try:
            from workers.manual_highlight_detector import load_manual_clip_defs
            max_clips = len(load_manual_clip_defs(video_path))
        except Exception:
            pass

    return {
        "duration": duration,
        "max_clips": max_clips,
        "min_short_length": min_short,
        "max_short_length": max_short,
        "resolution": get_resolution(height),

        "intro_skip": INTRO_SKIP_SECONDS,
        "outro_skip": OUTRO_SKIP_SECONDS,
        "mode": mode,
        "ai_min_viral_score": AI_HIGHLIGHT_MIN_VIRAL_SCORE,
    }