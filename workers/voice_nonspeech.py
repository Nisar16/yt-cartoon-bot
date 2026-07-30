"""
Preserve laughter / applause / breaths: don't leave RVC's weird conversion on them.

RVC is trained for speech. Audience laughs become metallic / robotic if converted.
We build a soft speech mask and blend:
  out = speech_mask * rvc + (1 - speech_mask) * original_vocals
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def _load(path: str, sr: int = 16000):
    import librosa

    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32), sr


def _speech_mask(
    y: np.ndarray,
    sr: int,
    *,
    comedy_bias: bool = False,
) -> np.ndarray:
    """
    Per-sample soft mask in [0, 1]: 1 = treat as speech (use RVC),
    0 = non-speech / laugh / noise (keep original).
    """
    import librosa

    hop = 512
    n_fft = 2048
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    flat = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop)[0]
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)[0]

    # Voicing via pyin (slow on long clips — use first pass subsample if needed)
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C5"),
            sr=sr,
            hop_length=hop,
        )
        if voiced_flag is None or f0 is None:
            voiced = np.zeros_like(rms, dtype=np.float32)
        else:
            # Align lengths
            n = min(len(rms), len(voiced_flag), len(f0))
            voiced = voiced_flag[:n].astype(np.float32)
            rms, flat, cent, zcr = rms[:n], flat[:n], cent[:n], zcr[:n]
    except Exception:
        voiced = np.zeros_like(rms, dtype=np.float32)

    rms_n = rms / (np.percentile(rms, 95) + 1e-9)
    flat_n = np.clip(flat, 0, 1)
    zcr_n = np.clip(zcr / 0.25, 0, 1)

    # Speech: voiced + moderate flatness + not extreme ZCR
    # Laughter: high energy, high flatness, weak voicing, often high ZCR
    speech = voiced * (1.0 - 0.75 * flat_n) * (1.0 - 0.35 * zcr_n)
    # Unvoiced consonants still speech if low flatness and some energy
    speech = np.maximum(speech, (rms_n > 0.12).astype(np.float32) * (1.0 - flat_n) * 0.55)

    # Explicit laugh-like: energy + flat + weak voice
    laugh = (rms_n > 0.18).astype(np.float32) * flat_n * (1.0 - voiced) * (0.5 + 0.5 * zcr_n)
    if comedy_bias:
        # Stand-up: be aggressive — protect audience reactions
        speech = speech * (1.0 - 0.85 * laugh)
        speech = np.clip(speech - 0.25 * laugh, 0, 1)
    else:
        speech = speech * (1.0 - 0.65 * laugh)

    # Silence → don't care (keep original quieter)
    speech = speech * np.clip(rms_n * 3.0, 0, 1)

    # Smooth mask (avoid chatter at boundaries)
    try:
        from scipy.ndimage import gaussian_filter1d

        speech = gaussian_filter1d(speech.astype(np.float64), sigma=4.0).astype(np.float32)
    except Exception:
        # Simple moving average
        k = 9
        pad = np.pad(speech, (k // 2, k // 2), mode="edge")
        speech = np.convolve(pad, np.ones(k) / k, mode="valid").astype(np.float32)

    speech = np.clip(speech, 0.0, 1.0)

    # Upsample frames → samples
    mask = np.repeat(speech, hop)
    if len(mask) < len(y):
        mask = np.pad(mask, (0, len(y) - len(mask)), mode="edge")
    else:
        mask = mask[: len(y)]

    # Extra temporal smooth in sample domain (~30ms)
    win = max(3, int(0.03 * sr) | 1)
    pad = win // 2
    mpad = np.pad(mask, (pad, pad), mode="edge")
    kernel = np.hanning(win).astype(np.float32)
    kernel /= kernel.sum()
    mask = np.convolve(mpad, kernel, mode="valid")[: len(y)]
    return np.clip(mask.astype(np.float32), 0.0, 1.0)


def blend_preserve_nonspeech(
    original_path: str,
    converted_path: str,
    output_path: str,
    *,
    comedy_bias: bool = False,
) -> bool:
    """
    Soft-blend RVC speech with original vocals on laugh/applause/breath regions.
    Sync-safe: same length, no time stretch.
    """
    import soundfile as sf

    if not os.path.isfile(original_path) or not os.path.isfile(converted_path):
        return False

    try:
        orig, sr = _load(original_path, sr=16000)
        conv, _ = _load(converted_path, sr=sr)
    except Exception as exc:
        print(f"  [WARN] nonspeech blend load failed: {exc}")
        return False

    n = min(len(orig), len(conv))
    if n < sr // 4:
        return False
    orig, conv = orig[:n], conv[:n]

    mask = _speech_mask(orig, sr, comedy_bias=comedy_bias)
    # Match converted loudness roughly on speech regions to avoid jumps
    speech_w = mask > 0.5
    if np.any(speech_w):
        o_rms = float(np.sqrt(np.mean(orig[speech_w] ** 2) + 1e-12))
        c_rms = float(np.sqrt(np.mean(conv[speech_w] ** 2) + 1e-12))
        if c_rms > 1e-6:
            conv = conv * (o_rms / c_rms)

    out = mask * conv + (1.0 - mask) * orig
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out *= 0.99 / peak

    speech_pct = float(np.mean(mask)) * 100.0
    print(
        f"  [voice] preserve nonspeech "
        f"(speech_mask~{speech_pct:.0f}%{' comedy' if comedy_bias else ''})"
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, out, sr)
    return os.path.isfile(output_path)
