"""
Sync-safe audio polish hooks (timeline locked — sample count preserved).

Implements quality-capped versions of advanced recommendations:
  1. Fractal / chaos micro-jitter (OLA grains) — replaces predictable sine vibrato
  2. Unvoiced spectral shuffle — consonants only; NO time-shift (lip-sync safe)
  3. Ultrasonic HF softening — masks harsh RVC HF trails (in DSP filter helper)
  4. Bed spectral phase scramble — Demucs "other" stem only

Rejected as written in the recommendation dump:
  - librosa.effects.pitch_shift(..., n_steps=<array>)  # invalid API; desync risk
  - Time-shifting plosive onsets  # breaks perceived lip sync
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np


def _run_ffmpeg(cmd: list[str]) -> bool:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "")[-500:]
        print(f"  [WARN] voice_forensics ffmpeg: {err}")
        return False
    return True


def _load_mono(path: str, sr: int = 22050) -> tuple[np.ndarray, int]:
    import librosa

    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32), sr


def _save_wav(path: str, y: np.ndarray, sr: int) -> bool:
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y = y * (0.99 / peak)
    sf.write(path, y.astype(np.float32), sr)
    return os.path.isfile(path)


def scramble_formants(
    input_wav: str,
    output_wav: str,
    *,
    gender: str = "unknown",
) -> bool:
    """Praat formant shift with duration_factor=1.0 (lip-sync safe)."""
    if not input_wav or not os.path.isfile(input_wav):
        return False

    try:
        import parselmouth
        from parselmouth.praat import call
    except ImportError:
        print("  [WARN] parselmouth missing - formant scramble skipped")
        return False

    g = (gender or "unknown").lower()
    if g == "female":
        scale = float(os.getenv("VOICE_FORMANT_FEMALE", "0.96"))
    elif g == "male":
        scale = float(os.getenv("VOICE_FORMANT_MALE", "1.05"))
    else:
        scale = 1.03

    scale = max(0.94, min(1.08, scale))

    try:
        sound = parselmouth.Sound(input_wav)
        out = call(sound, "Change gender", 75.0, 600.0, scale, 0.0, 1.0, 1.0)
        Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
        out.save(output_wav, "WAV")
        print(f"  [voice] formant scramble scale={scale:.3f} gender={g}")
        return os.path.isfile(output_wav)
    except Exception as exc:
        print(f"  [WARN] formant scramble failed: {exc}")
        return False


def _smooth_chaos_lfo(n_frames: int, max_st: float, seed: int) -> np.ndarray:
    """Non-periodic micro pitch control (integrated noise → fractal-ish)."""
    rng = np.random.RandomState(seed & 0x7FFFFFFF)
    white = rng.normal(0.0, 1.0, size=n_frames + 16)
    # Brownian / 1/f-ish
    brown = np.cumsum(white)
    brown = brown - np.mean(brown)
    brown = brown / (np.max(np.abs(brown)) + 1e-9)
    try:
        from scipy.ndimage import gaussian_filter1d

        brown = gaussian_filter1d(brown, sigma=2.5)
    except Exception:
        k = 7
        pad = np.pad(brown, (k // 2, k // 2), mode="edge")
        brown = np.convolve(pad, np.ones(k) / k, mode="valid")
    return (brown[:n_frames] * float(max_st)).astype(np.float32)


def fractal_micro_jitter(input_audio: str, output_audio: str) -> bool:
    """
    Chaos micro-pitch via overlap-add grains (each grain uses a SCALAR pitch_shift).
    Output length == input length → lip-sync safe.

    Replaces predictable FFmpeg sine vibrato when VOICE_FRACTAL_JITTER=true.
    """
    import librosa

    if not input_audio or not os.path.isfile(input_audio):
        return False

    max_st = float(os.getenv("VOICE_JITTER_ST", "0.04"))
    max_st = max(0.0, min(0.08, max_st))
    if max_st < 1e-4:
        return False

    try:
        y, sr = _load_mono(input_audio, sr=22050)
    except Exception as exc:
        print(f"  [WARN] fractal jitter load failed: {exc}")
        return False

    win = 2048
    hop = 512
    if len(y) < win + hop:
        return False

    n_frames = 1 + (len(y) - win) // hop
    seed = abs(hash(os.path.basename(input_audio))) % (2**31 - 1)
    ctrl = _smooth_chaos_lfo(n_frames, max_st, seed)

    out = np.zeros(len(y), dtype=np.float64)
    weight = np.zeros(len(y), dtype=np.float64)
    window = np.hanning(win).astype(np.float64)

    for i in range(n_frames):
        start = i * hop
        grain = y[start : start + win].astype(np.float64) * window
        st = float(ctrl[i])
        if abs(st) < 1e-4:
            shifted = grain
        else:
            try:
                shifted = librosa.effects.pitch_shift(
                    grain.astype(np.float32), sr=sr, n_steps=st
                ).astype(np.float64)
            except Exception:
                shifted = grain
            if len(shifted) > win:
                shifted = shifted[:win]
            elif len(shifted) < win:
                shifted = np.pad(shifted, (0, win - len(shifted)))
            shifted = shifted * window
        out[start : start + win] += shifted
        weight[start : start + win] += window

    weight = np.maximum(weight, 1e-6)
    y_out = (out / weight).astype(np.float32)
    if len(y_out) < len(y):
        y_out = np.pad(y_out, (0, len(y) - len(y_out)))
    else:
        y_out = y_out[: len(y)]

    ok = _save_wav(output_audio, y_out, sr)
    if ok:
        print(f"  [voice] fractal jitter max_st={max_st:.3f} (OLA, len-locked)")
    return ok


def micro_vibrato(input_audio: str, output_audio: str) -> bool:
    """
    Fallback: FFmpeg sine vibrato (predictable but sync-safe).
    Prefer fractal_micro_jitter when enabled.
    """
    depth = float(max(0.0, min(0.02, float(os.getenv("VOICE_VIBRATO_DEPTH", "0.006")))))
    hz = float(max(0.05, min(1.0, float(os.getenv("VOICE_VIBRATO_HZ", "0.30")))))
    if depth < 1e-5:
        return False

    af = f"vibrato=f={hz:.3f}:d={depth:.4f}"
    ok = _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-i", input_audio,
            "-vn",
            "-af", af,
            "-c:a", "pcm_s16le",
            output_audio,
        ]
    )
    if ok:
        print(f"  [voice] micro-vibrato f={hz:.2f}Hz d={depth:.4f}")
    return ok


def shuffle_unvoiced_spectrum(input_audio: str, output_audio: str) -> bool:
    """
    Transient / consonant polish: mild mid-band phase wiggle on high-ZCR frames only.
    Does NOT move onsets in time → keeps lip sync.
    """
    import librosa

    if not input_audio or not os.path.isfile(input_audio):
        return False
    if os.getenv("VOICE_TRANSIENT_SHUFFLE", "true").strip().lower() not in (
        "1", "true", "yes", "on",
    ):
        return False

    try:
        y, sr = _load_mono(input_audio, sr=22050)
    except Exception as exc:
        print(f"  [WARN] transient shuffle load failed: {exc}")
        return False

    win = 1024
    hop = 256
    n_frames = 1 + max(0, (len(y) - win) // hop)
    if n_frames < 4:
        return False

    rng = np.random.RandomState((abs(hash(os.path.basename(input_audio))) + 17) % (2**31 - 1))
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=win, hop_length=hop)[0]
    # Align
    zcr = zcr[:n_frames]
    z_thr = float(np.percentile(zcr, 65))

    out = np.zeros(len(y), dtype=np.float64)
    weight = np.zeros(len(y), dtype=np.float64)
    window = np.hanning(win).astype(np.float64)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)

    for i in range(n_frames):
        start = i * hop
        grain = y[start : start + win].astype(np.float64)
        if len(grain) < win:
            break
        gwin = grain * window
        if zcr[i] >= z_thr:
            spec = np.fft.rfft(gwin)
            mag = np.abs(spec)
            phase = np.angle(spec)
            # Only shuffle ~1.5–7 kHz (consonant energy), leave lows/HF mostly alone
            band = (freqs >= 1500.0) & (freqs <= 7000.0)
            delta = rng.uniform(-0.15, 0.15, size=phase.shape)
            phase = phase + delta * band
            gwin = np.fft.irfft(mag * np.exp(1j * phase), n=win).real * window
        else:
            gwin = gwin
        out[start : start + win] += gwin
        weight[start : start + win] += window

    y_out = (out / np.maximum(weight, 1e-6)).astype(np.float32)
    y_out = y_out[: len(y)] if len(y_out) >= len(y) else np.pad(y_out, (0, len(y) - len(y_out)))
    ok = _save_wav(output_audio, y_out, sr)
    if ok:
        print("  [voice] unvoiced spectral shuffle on (no time-shift)")
    return ok


def ultrasonic_dsp_fragment() -> str:
    """
    FFmpeg filter fragment: soften / blur RVC HF trails above ~16 kHz.
    Sync-safe (filter only).
    """
    if os.getenv("VOICE_ULTRASONIC_BLUR", "true").strip().lower() not in (
        "1", "true", "yes", "on",
    ):
        return ""
    # High-shelf cut + gentle HF phase wiggle (audible band mostly untouched)
    return (
        "highshelf=f=16500:t=q:w=0.7:g=-9,"
        "equalizer=f=18000:t=h:w=2500:g=-6,"
        "aphaser=in_gain=0.25:out_gain=0.85:delay=1.2:decay=0.25:speed=0.15:type=t"
    )


def scramble_bed_stem(
    other,
    sr: int,
    *,
    carrier_hz: float = 12.0,
    carrier_amp: float = 0.0005,
):
    """
    Background-only: polarity + inaudible carrier + mild spectral phase scramble.
    Vocals never touched → lip sync unchanged.
    """
    o = np.asarray(other, dtype=np.float64)
    if o.size == 0:
        return other

    o = -o  # polarity

    n = o.shape[0]
    t = np.arange(n, dtype=np.float64) / float(sr)
    carrier = carrier_amp * np.sin(2.0 * np.pi * float(carrier_hz) * t)

    # Spectral phase scramble (per channel), keep magnitudes
    rng = np.random.RandomState(91)

    def _phase_scramble_1d(x: np.ndarray) -> np.ndarray:
        # Process in chunks to limit RAM on long clips
        chunk = 65536
        y = np.empty_like(x)
        for i in range(0, len(x), chunk):
            seg = x[i : i + chunk]
            if len(seg) < 64:
                y[i : i + len(seg)] = seg
                continue
            # hann-ola tiny frames inside chunk for less metallic sound
            spec = np.fft.rfft(seg)
            mag = np.abs(spec)
            phase = np.angle(spec)
            phase = phase + rng.uniform(-0.12, 0.12, size=phase.shape)
            # Keep DC / very low bin phases stabler
            if len(phase) > 4:
                phase[:3] = np.angle(spec[:3])
            y[i : i + len(seg)] = np.fft.irfft(mag * np.exp(1j * phase), n=len(seg)).real
        return y

    if o.ndim == 2:
        for c in range(o.shape[1]):
            o[:, c] = _phase_scramble_1d(o[:, c])
        o = o + carrier[:, None]
    else:
        o = _phase_scramble_1d(o)
        o = o + carrier

    peak = float(np.max(np.abs(o))) if o.size else 0.0
    if peak > 0.99:
        o *= 0.99 / peak
    return o.astype(np.float32)
