"""
Adaptive voice analysis — cheap audio features → VoicePlan for the pipeline.

Mirrors the video side: instead of one static preset, route RVC model, DSP,
loudness, and instrumental gain from detected scene / gender / energy.

No heavy DNN required for v1 — uses librosa + heuristics (CPU-friendly).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class VoicePlan:
    scene: str = "podcast"  # podcast|comedy|movie|narration|gaming|interview
    gender: str = "unknown"  # male|female|unknown
    energy: str = "normal"  # calm|normal|excited
    rvc_model_rel: str | None = None
    dsp_preset: str = "sync"
    dsp_character: str = "fingerprint"
    other_gain: float = 0.18
    loudnorm_i: float = -16.0
    enhance: bool = True
    music_heavy: bool = False

    def summary(self) -> str:
        return (
            f"scene={self.scene} gender={self.gender} energy={self.energy} "
            f"gain={self.other_gain:.2f} LUFS={self.loudnorm_i:.0f} "
            f"rvc={self.rvc_model_rel or 'default'} dsp={self.dsp_preset}/{self.dsp_character}"
        )


# Scene → (other_gain, loudnorm_I, dsp_preset, dsp_character)
_SCENE_TABLE: dict[str, tuple[float, float, str, str]] = {
    "podcast": (0.00, -16.0, "sync", "fingerprint"),
    "interview": (0.08, -16.0, "sync", "fingerprint"),
    "movie": (0.10, -18.0, "subtle", "fingerprint"),
    "narration": (0.05, -17.0, "deep", "warm"),
    "comedy": (0.22, -15.0, "comedy", "bright"),
    "gaming": (0.25, -14.0, "bright", "bright"),
}


def _load_mono(path: str, sr: int = 16000) -> tuple[np.ndarray, int]:
    import librosa

    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32), sr


def _estimate_f0_hz(y: np.ndarray, sr: int) -> float | None:
    """Median voiced F0 — used for gender routing."""
    try:
        import librosa

        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C5"),
            sr=sr,
        )
        if f0 is None:
            return None
        voiced = f0[np.isfinite(f0)]
        if voiced_flag is not None and len(voiced_flag) == len(f0):
            voiced = f0[voiced_flag & np.isfinite(f0)]
        if voiced.size < 8:
            return None
        return float(np.median(voiced))
    except Exception:
        return None


def _spectral_stats(y: np.ndarray, sr: int) -> dict[str, float]:
    import librosa

    rms = float(np.sqrt(np.mean(y**2) + 1e-12))
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    flat = librosa.feature.spectral_flatness(y=y)
    zcr = librosa.feature.zero_crossing_rate(y)
    # Rough speech-rate proxy: onset density
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, units="time")
    dur = max(len(y) / sr, 1e-3)
    return {
        "rms": rms,
        "centroid": float(np.median(cent)),
        "flatness": float(np.median(flat)),
        "zcr": float(np.median(zcr)),
        "onset_rate": float(len(onsets) / dur),
    }


def _gender_from_f0(f0: float | None) -> str:
    if f0 is None:
        return "unknown"
    # Typical adult speech F0 bands (overlap → unknown)
    if f0 < 160:
        return "male"
    if f0 > 185:
        return "female"
    return "unknown"


def _energy_band(rms: float, onset_rate: float, centroid: float) -> str:
    if rms < 0.04 and onset_rate < 1.5:
        return "calm"
    if rms > 0.12 or onset_rate > 4.0 or centroid > 2800:
        return "excited"
    return "normal"


def _infer_scene(
    *,
    energy: str,
    stats: dict[str, float],
    other_stats: dict[str, float] | None,
    music_heavy: bool,
) -> str:
    """
    Heuristic scene label from audio only (no transcript required).
    Good enough to drive gain/DSP/loudness routing.
    """
    other_rms = (other_stats or {}).get("rms", 0.0)
    other_flat = (other_stats or {}).get("flatness", 0.0)
    onset = stats.get("onset_rate", 0.0)
    cent = stats.get("centroid", 0.0)

    # Strong bed + high flatness/onsets → gaming / energetic content
    if music_heavy and energy == "excited" and onset > 3.5:
        return "gaming"
    # Excited speech + some bed → comedy / stage
    if energy == "excited" and (other_rms > 0.02 or onset > 3.0):
        return "comedy"
    # Music-heavy but calmer speech → movie / drama bed
    if music_heavy and energy in ("calm", "normal"):
        return "movie"
    # Very dry vocals, low bed → podcast / interview
    if other_rms < 0.015 and not music_heavy:
        return "interview" if onset > 2.2 else "podcast"
    # Warm/low centroid calm → narration / documentary
    if energy == "calm" and cent < 1600:
        return "narration"
    if other_flat > 0.15 and other_rms > 0.03:
        return "gaming"
    return "podcast"


def _resolve_rvc_model(gender: str) -> str | None:
    from config.settings import (
        VOICE_RVC_MODEL,
        VOICE_RVC_MODEL_FEMALE,
        VOICE_RVC_MODEL_MALE,
        VOICE_RVC_MODELS_DIR,
    )

    root = Path(VOICE_RVC_MODELS_DIR)
    male = (VOICE_RVC_MODEL_MALE or VOICE_RVC_MODEL or "vctk_p226/Mp226.pth").strip()
    female = (VOICE_RVC_MODEL_FEMALE or "vctk_p231/Fp231.pth").strip()

    def _exists(rel: str) -> bool:
        p = Path(rel)
        if not p.is_file():
            p = root / rel
        return p.is_file()

    if gender == "female" and _exists(female):
        return female
    if gender == "male" and _exists(male):
        return male
    # Fallbacks
    if _exists(male):
        return male
    if _exists(female):
        return female
    return VOICE_RVC_MODEL or None


def analyze_voice(
    vocals_path: str,
    *,
    other_path: str | None = None,
) -> VoicePlan:
    """
    Build an adaptive VoicePlan from vocal (+ optional accompaniment) stems.
    """
    from config.settings import VOICE_ADAPTIVE, VOICE_INSTRUMENTAL_GAIN

    plan = VoicePlan(other_gain=float(VOICE_INSTRUMENTAL_GAIN))
    if not VOICE_ADAPTIVE:
        plan.rvc_model_rel = _resolve_rvc_model("unknown")
        return plan

    try:
        y, sr = _load_mono(vocals_path)
    except Exception as exc:
        print(f"  [WARN] voice analyze failed: {exc}")
        plan.rvc_model_rel = _resolve_rvc_model("unknown")
        return plan

    if y.size < sr // 4:
        plan.rvc_model_rel = _resolve_rvc_model("unknown")
        return plan

    # Cap analysis length for speed (first ~20s is enough)
    max_n = sr * 20
    y_a = y[:max_n]

    f0 = _estimate_f0_hz(y_a, sr)
    stats = _spectral_stats(y_a, sr)
    gender = _gender_from_f0(f0)
    energy = _energy_band(stats["rms"], stats["onset_rate"], stats["centroid"])

    other_stats = None
    music_heavy = False
    if other_path and Path(other_path).is_file():
        try:
            yo, _ = _load_mono(other_path, sr=sr)
            yo = yo[:max_n]
            other_stats = _spectral_stats(yo, sr)
            # Harmonic/musical beds: decent energy + not ultra-noisy flat
            music_heavy = other_stats["rms"] > 0.04 and other_stats["flatness"] < 0.35
        except Exception:
            pass

    scene = _infer_scene(
        energy=energy,
        stats=stats,
        other_stats=other_stats,
        music_heavy=music_heavy,
    )
    gain, lufs, preset, character = _SCENE_TABLE.get(
        scene, _SCENE_TABLE["podcast"]
    )

    # Excited speech → slightly brighter character even on dry scenes
    if energy == "excited" and character == "fingerprint":
        character = "bright"
        preset = "subtle" if preset == "sync" else preset

    # Music-heavy beds: duck a bit more than the scene default
    if music_heavy:
        gain = min(gain, 0.12) if scene in ("movie", "podcast", "interview") else gain
        gain = min(gain, 0.18)

    plan.scene = scene
    plan.gender = gender
    plan.energy = energy
    plan.other_gain = float(gain)
    plan.loudnorm_i = float(lufs)
    plan.dsp_preset = preset
    plan.dsp_character = character
    plan.music_heavy = music_heavy
    plan.enhance = True
    plan.rvc_model_rel = _resolve_rvc_model(gender)

    f0_s = f"{f0:.0f}Hz" if f0 else "n/a"
    print(f"  [voice-adapt] f0={f0_s} {plan.summary()}")
    return plan
