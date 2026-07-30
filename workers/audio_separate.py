"""
Meta Demucs vocal stem isolation.

Splits a mix into vocals + accompaniment so Content ID music beds can be
ducked/removed while speech timing (lip-sync) stays intact.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

_MODEL = None
_MODEL_NAME: str | None = None


def _torch_device():
    import torch

    # Project forces CUDA_VISIBLE_DEVICES=-1 for TF; keep voice path on CPU
    # unless a real CUDA torch build is present and env allows it.
    if torch.cuda.is_available() and os.getenv("VOICE_FORCE_CPU", "").lower() not in (
        "1",
        "true",
        "yes",
    ):
        return "cuda"
    return "cpu"


def _get_model(name: str = "htdemucs"):
    global _MODEL, _MODEL_NAME
    if _MODEL is not None and _MODEL_NAME == name:
        return _MODEL

    from demucs.pretrained import get_model

    model = get_model(name)
    model.eval()
    device = _torch_device()
    model.to(device)
    _MODEL = model
    _MODEL_NAME = name
    print(f"  [demucs] loaded {name} on {device}")
    return model


def ensure_pcm_wav(input_audio: str, output_wav: str) -> bool:
    """
    Decode any container (AAC/MP3/M4A/…) to PCM WAV for Demucs/librosa.
    If input is already WAV, copies/re-encodes to a clean PCM file.
    """
    import subprocess

    if not input_audio or not os.path.isfile(input_audio):
        return False
    Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", input_audio,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        output_wav,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        err = (r.stderr or "")[-400:]
        print(f"  [WARN] ensure_pcm_wav failed: {err}")
        return False
    return os.path.isfile(output_wav) and os.path.getsize(output_wav) > 1000


def separate_vocals(
    input_audio: str,
    vocals_path: str,
    other_path: str,
    *,
    model_name: str | None = None,
) -> bool:
    """
    Write mono/stereo WAVs: ``vocals_path`` and residual ``other_path``.
    Durations match the input (same sample rate as the Demucs model).
    """
    import tempfile

    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.audio import convert_audio, save_audio

    if not input_audio or not os.path.isfile(input_audio):
        return False

    from config.settings import VOICE_DEMUCS_MODEL

    name = (model_name or VOICE_DEMUCS_MODEL or "htdemucs").strip()
    model = _get_model(name)
    device = next(model.parameters()).device

    # Torchaudio cannot open AAC reliably on Windows — decode to PCM first.
    tmp_wav = None
    load_path = input_audio
    ext = Path(input_audio).suffix.lower()
    if ext not in (".wav", ".wave", ".flac"):
        fd, tmp_wav = tempfile.mkstemp(suffix=".wav", prefix="demucs_in_")
        os.close(fd)
        if not ensure_pcm_wav(input_audio, tmp_wav):
            if tmp_wav and os.path.exists(tmp_wav):
                os.remove(tmp_wav)
            return False
        load_path = tmp_wav

    try:
        wav, sr = torchaudio.load(load_path)
    except Exception as exc:
        # Last resort: force ffmpeg decode even for "wav" that isn't PCM
        if tmp_wav is None:
            fd, tmp_wav = tempfile.mkstemp(suffix=".wav", prefix="demucs_in_")
            os.close(fd)
            if not ensure_pcm_wav(input_audio, tmp_wav):
                print(f"  [WARN] demucs load failed: {exc}")
                return False
            load_path = tmp_wav
            try:
                wav, sr = torchaudio.load(load_path)
            except Exception as exc2:
                print(f"  [WARN] demucs load failed: {exc2}")
                return False
        else:
            print(f"  [WARN] demucs load failed: {exc}")
            return False
    finally:
        pass

    try:
        wav = convert_audio(wav, sr, model.samplerate, model.audio_channels)
        wav = wav.to(device)

        with torch.no_grad():
            sources = apply_model(model, wav[None], device=device, progress=False)[0]

        source_names = list(model.sources)
        try:
            v_idx = source_names.index("vocals")
        except ValueError:
            v_idx = len(source_names) - 1

        vocals = sources[v_idx].cpu()
        other = (sources.sum(0) - sources[v_idx]).cpu()

        Path(vocals_path).parent.mkdir(parents=True, exist_ok=True)
        Path(other_path).parent.mkdir(parents=True, exist_ok=True)
        save_audio(vocals, vocals_path, model.samplerate)
        save_audio(other, other_path, model.samplerate)
        print(f"  [demucs] stems -> vocals + other ({name})")
        return True
    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass


def remix_stems(
    vocals_path: str,
    other_path: str,
    output_path: str,
    *,
    other_gain: float = 0.25,
    target_duration_sec: float | None = None,
) -> bool:
    """
    Mix converted vocals with accompaniment.
    ``other_gain`` 0.0 removes BGM (best vs music Content ID); 0.2–0.35 keeps ambience.
    """
    import soundfile as sf

    if not os.path.isfile(vocals_path):
        return False

    v, sr_v = sf.read(vocals_path, always_2d=True)
    if os.path.isfile(other_path) and other_gain > 1e-6:
        o, sr_o = sf.read(other_path, always_2d=True)
        if sr_o != sr_v:
            # Resample other to vocals rate via linear (short clips)
            import librosa

            o = np.stack(
                [
                    librosa.resample(o[:, c], orig_sr=sr_o, target_sr=sr_v)
                    for c in range(o.shape[1])
                ],
                axis=1,
            )
        try:
            import os as _os

            from workers.voice_forensics import scramble_bed_stem

            if _os.getenv("VOICE_BED_SCRAMBLE", "true").strip().lower() in (
                "1", "true", "yes", "on",
            ):
                o = scramble_bed_stem(o, sr_v)
                print("  [voice] bed scramble on (other stem)")
        except Exception as exc:
            print(f"  [WARN] bed scramble skipped: {exc}")
        n = min(len(v), len(o))
        mix = v[:n] + float(other_gain) * o[:n]
    else:
        mix = v
        n = len(mix)

    if target_duration_sec is not None and target_duration_sec > 0:
        target_n = int(round(target_duration_sec * sr_v))
        if target_n > n:
            pad = np.zeros((target_n - n, mix.shape[1]), dtype=mix.dtype)
            mix = np.concatenate([mix, pad], axis=0)
        else:
            mix = mix[:target_n]

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.99:
        mix = mix * (0.99 / peak)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    ext = Path(output_path).suffix.lower()
    if ext in (".wav", ".wave"):
        sf.write(output_path, mix, sr_v)
        return True

    # Write temp wav then encode AAC for pipeline compatibility
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = tmp.name
    try:
        sf.write(tmp_wav, mix, sr_v)
        r = subprocess.run(
            [
                "ffmpeg", "-y", "-i", tmp_wav,
                "-c:a", "aac", "-b:a", "192k",
                output_path,
            ],
            capture_output=True,
            text=True,
        )
        return r.returncode == 0
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass
