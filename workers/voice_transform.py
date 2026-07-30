"""
Voice pipeline for Shorts — lip-sync first, then adaptive copyright-risk reduction.

Dream path (implemented adaptively)
-----------------------------------
Demucs → analyze (scene/gender/energy) → speech enhance → RVC (model routing)
→ adaptive DSP/loudness → smart instrumental remix → AAC → mux

Modes
-----
transform  — full adaptive pipeline; tempo locked at 1.0
redub      — Edge-TTS (breaks lip-sync — avoid)
off        — original audio
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
from pathlib import Path


def _run_ffmpeg(cmd: list[str]) -> bool:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "")[-800:]
        print(f"  [WARN] voice_transform ffmpeg failed: {err}")
        return False
    return True


_RUBBERBAND: bool | None = None


def _has_rubberband() -> bool:
    global _RUBBERBAND
    if _RUBBERBAND is None:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
        )
        _RUBBERBAND = "rubberband" in (r.stdout or "")
    return bool(_RUBBERBAND)


def np_clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _split_atempo(factor: float) -> list[float]:
    factor = np_clip(factor, 0.5 ** 3, 2.0 ** 3)
    out: list[float] = []
    while factor > 2.0:
        out.append(2.0)
        factor /= 2.0
    while factor < 0.5:
        out.append(0.5)
        factor /= 0.5
    out.append(factor)
    return out


def _pitch_chain(semitones: float, tempo: float) -> str | None:
    """
    Optional pitch/tempo chain. Returns None when both are identity
    (avoids rubberband latency that can soft-desync lips).
    """
    tempo = float(np_clip(tempo, 0.97, 1.03))  # hard cap — sync priority
    semitones = float(np_clip(semitones, -2.0, 2.0))
    if abs(semitones) < 0.05 and abs(tempo - 1.0) < 0.002:
        return None

    rate = 2.0 ** (semitones / 12.0)

    if _has_rubberband():
        return (
            f"rubberband=pitch={rate:.6f}:tempo={tempo:.4f}:"
            f"formant=preserved:channels=together"
        )

    # asetrate changes pitch+speed; atempo restores duration.
    restore = 1.0 / rate
    parts = [f"asetrate=44100*{rate:.6f}", "aresample=44100"]
    for factor in _split_atempo(restore * tempo):
        parts.append(f"atempo={factor:.5f}")
    return ",".join(parts)


# Presets — default is sync (same voice, locked timing).
_PRESETS: dict[str, dict[str, float | str]] = {
    # DEFAULT: same voice + perfect tempo; fingerprint via EQ/dynamics/phase only
    "sync": dict(semitones=0.0, tempo=1.0, character="fingerprint"),
    # Tiny formant-preserved nudge if Content ID still hits hard
    "subtle": dict(semitones=0.35, tempo=1.0, character="fingerprint"),
    # Stronger disguise (changes voice character — not sync-priority default)
    "podcast": dict(semitones=1.5, tempo=1.0, character="bright"),
    "comedy": dict(semitones=2.0, tempo=1.0, character="bright"),
    "deep": dict(semitones=-1.5, tempo=1.0, character="warm"),
    "bright": dict(semitones=1.2, tempo=1.0, character="bright"),
}


def _character_eq(character: str) -> str:
    c = (character or "fingerprint").lower()
    if c == "fingerprint":
        # Mild spectral reshape — enough to move MFCC / print, not a new persona
        return (
            "highpass=f=65,"
            "lowpass=f=14500,"
            "equalizer=f=220:t=q:w=1.1:g=-1.4,"
            "equalizer=f=1400:t=q:w=1.0:g=1.1,"
            "equalizer=f=3200:t=q:w=1.1:g=-1.0,"
            "equalizer=f=5800:t=q:w=1.0:g=0.8"
        )
    if c == "bright":
        return (
            "highpass=f=90,"
            "lowpass=f=10500,"
            "equalizer=f=320:t=q:w=1.0:g=-2.0,"
            "equalizer=f=2800:t=q:w=1.1:g=2.5,"
            "equalizer=f=5500:t=q:w=1.0:g=1.2"
        )
    if c == "warm":
        return (
            "highpass=f=70,"
            "lowpass=f=9000,"
            "equalizer=f=180:t=q:w=0.9:g=2.0,"
            "equalizer=f=3500:t=q:w=1.0:g=-1.2"
        )
    return (
        "highpass=f=80,"
        "lowpass=f=12000,"
        "equalizer=f=1000:t=q:w=1.0:g=0.8"
    )


def build_voice_filter(
    *,
    semitones: float,
    tempo: float,
    character: str = "fingerprint",
    loudnorm_i: float = -16.0,
) -> str:
    """
    Sync-first filter graph:
    - tempo forced near 1.0
    - no echo (smears timing)
    - mild EQ + light compress + tiny chorus/phase (fingerprint)
    - scene-adaptive loudnorm
    """
    tempo = 1.0 if abs(float(tempo) - 1.0) < 0.01 else float(np_clip(tempo, 0.99, 1.01))
    lufs = float(np_clip(loudnorm_i, -24.0, -12.0))

    parts: list[str] = []
    pitch = _pitch_chain(semitones, tempo)
    if pitch:
        parts.append(pitch)

    parts.append(_character_eq(character))
    parts.append(
        "acompressor=threshold=-20dB:ratio=2.0:attack=15:release=120:makeup=1.2"
    )
    # Soft odd-harmonic saturation (sync-safe) — mild tanh clip
    import os as _os

    if _os.getenv("VOICE_SATURATION", "true").strip().lower() in ("1", "true", "yes", "on"):
        parts.append("asoftclip=type=tanh:threshold=0.92")
    try:
        from workers.voice_forensics import ultrasonic_dsp_fragment

        ultra = ultrasonic_dsp_fragment()
        if ultra:
            parts.append(ultra)
    except Exception:
        pass
    parts.append("aphaser=in_gain=0.35:out_gain=0.78:delay=2.5:decay=0.35:speed=0.4:type=t")
    parts.append("chorus=0.45:0.55:18:0.22:0.18:1.2")
    parts.append(f"loudnorm=I={lufs:.1f}:TP=-1.5:LRA=11")
    return ",".join(parts)


def enhance_speech_file(input_audio: str, output_audio: str) -> bool:
    """
    Light denoise / de-reverb-ish cleanup before RVC (sync-safe, no tempo change).
    Uses FFmpeg afftdn — DeepFilterNet can replace this later if installed.
    """
    af = (
        "highpass=f=70,"
        "lowpass=f=12000,"
        "afftdn=nf=-25:nt=w:nr=8,"
        "acompressor=threshold=-22dB:ratio=1.8:attack=10:release=100:makeup=1"
    )
    return _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-i", input_audio,
            "-vn",
            "-af", af,
            "-c:a", "pcm_s16le",
            output_audio,
        ]
    )


def _dsp_transform_file(
    input_audio: str,
    output_audio: str,
    *,
    preset: str | None = None,
    semitones: float | None = None,
    tempo: float | None = None,
    character: str | None = None,
    loudnorm_i: float | None = None,
) -> bool:
    """Sync-safe FFmpeg DSP only (no Demucs/RVC)."""
    from config.settings import (
        VOICE_CHARACTER,
        VOICE_PITCH_SEMITONES,
        VOICE_TEMPO,
        VOICE_TRANSFORM_PRESET,
    )

    name = (preset or VOICE_TRANSFORM_PRESET or "sync").strip().lower()
    cfg = dict(_PRESETS.get(name, _PRESETS["sync"]))
    if semitones is not None:
        cfg["semitones"] = semitones
    elif VOICE_PITCH_SEMITONES is not None:
        cfg["semitones"] = VOICE_PITCH_SEMITONES
    if tempo is not None:
        cfg["tempo"] = tempo
    elif VOICE_TEMPO is not None:
        cfg["tempo"] = VOICE_TEMPO
    if character:
        cfg["character"] = character
    elif VOICE_CHARACTER:
        cfg["character"] = VOICE_CHARACTER

    cfg["tempo"] = 1.0
    lufs = -16.0 if loudnorm_i is None else float(loudnorm_i)
    af = build_voice_filter(
        semitones=float(cfg["semitones"]),
        tempo=1.0,
        character=str(cfg["character"]),
        loudnorm_i=lufs,
    )
    ext = Path(output_audio).suffix.lower()
    if ext in (".wav", ".wave"):
        acodec = ["-c:a", "pcm_s16le"]
    else:
        acodec = ["-c:a", "aac", "-b:a", "192k"]

    ok = _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-i", input_audio,
            "-vn",
            "-af", af,
            *acodec,
            output_audio,
        ]
    )
    if ok:
        print(
            f"  [voice] dsp preset={name} "
            f"pitch={float(cfg['semitones']):+.2f}st tempo=1.000 LUFS={lufs:.0f}"
        )
    return ok


def _probe_duration(path: str) -> float | None:
    r = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        capture_output=True,
        text=True,
    )
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def transform_audio_file(
    input_audio: str,
    output_audio: str,
    *,
    preset: str | None = None,
    semitones: float | None = None,
    tempo: float | None = None,
    character: str | None = None,
) -> bool:
    """
    Adaptive sync-safe pipeline:
      Demucs → analyze → enhance → RVC (gender model) → adaptive DSP → smart remix.
    Falls back gracefully at each stage. Duration locked to the source.
    """
    from config.settings import (
        VOICE_ADAPTIVE,
        VOICE_ENGINE,
        VOICE_INSTRUMENTAL_GAIN,
        VOICE_USE_DEMUCS,
        VOICE_USE_ENHANCE,
        VOICE_USE_RVC,
    )
    from workers.voice_analyzer import VoicePlan, analyze_voice

    if not input_audio or not os.path.isfile(input_audio):
        return False

    engine = (VOICE_ENGINE or "auto").strip().lower()
    use_demucs = bool(VOICE_USE_DEMUCS) and engine in ("auto", "demucs", "rvc", "full")
    use_rvc = bool(VOICE_USE_RVC) and engine in ("auto", "rvc", "full")
    duration = _probe_duration(input_audio)

    # Fast path: DSP-only
    if engine in ("dsp", "sync") or (not use_demucs and not use_rvc):
        return _dsp_transform_file(
            input_audio,
            output_audio,
            preset=preset,
            semitones=semitones,
            tempo=tempo,
            character=character,
        )

    plan = VoicePlan(other_gain=float(VOICE_INSTRUMENTAL_GAIN))

    with tempfile.TemporaryDirectory(prefix="voice_pipe_") as td:
        vocals = os.path.join(td, "vocals.wav")
        other = os.path.join(td, "other.wav")
        vocals_fx = os.path.join(td, "vocals_fx.wav")
        work_in = input_audio

        # Keep a copy of Demucs vocals for laughter/applause preserve-blend
        vocals_for_preserve = None

        if use_demucs:
            try:
                from workers.audio_separate import separate_vocals

                print("  [demucs] separating stems (CPU can take several minutes)...")
                if separate_vocals(input_audio, vocals, other):
                    work_in = vocals
                    vocals_for_preserve = vocals
                    try:
                        plan = analyze_voice(
                            vocals,
                            other_path=other if os.path.isfile(other) else None,
                        )
                    except Exception as exc:
                        print(f"  [WARN] voice-adapt skipped: {exc}")
                else:
                    print("  [WARN] demucs failed - processing full mix")
                    use_demucs = False
            except Exception as exc:
                print(f"  [WARN] demucs skipped: {exc}")
                use_demucs = False

        if not use_demucs:
            try:
                plan = analyze_voice(work_in, other_path=None)
            except Exception:
                pass
            vocals_for_preserve = work_in

        # Speech enhance before RVC (cleaner features → better conversion)
        if plan.enhance and VOICE_USE_ENHANCE:
            enh = os.path.join(td, "vocals_enh.wav")
            if enhance_speech_file(work_in, enh) and os.path.isfile(enh):
                work_in = enh
                print("  [voice] speech enhance on")
            else:
                print("  [WARN] speech enhance failed - continuing")

        # Adaptive overrides (caller kwargs still win)
        use_preset = preset or (plan.dsp_preset if VOICE_ADAPTIVE else None)
        use_character = character or (plan.dsp_character if VOICE_ADAPTIVE else None)
        use_gain = float(plan.other_gain if VOICE_ADAPTIVE else VOICE_INSTRUMENTAL_GAIN)
        use_lufs = float(plan.loudnorm_i) if VOICE_ADAPTIVE else -16.0
        # Sync priority: adaptive path never pitch-shifts unless caller overrides
        use_semitones = semitones if semitones is not None else (0.0 if VOICE_ADAPTIVE else None)

        # RVC timbre conversion (gender-routed model when adaptive)
        rvc_ok = False
        if use_rvc:
            try:
                from workers.rvc_convert import convert_voice, rvc_available

                if rvc_available():
                    rvc_out = os.path.join(td, "vocals_rvc.wav")
                    rvc_ok = convert_voice(
                        work_in,
                        rvc_out,
                        model_path=plan.rvc_model_rel,
                    )
                    if rvc_ok:
                        # Don't RVC-mangle laughs/applause — blend original back
                        blended = os.path.join(td, "vocals_rvc_blend.wav")
                        try:
                            from config.settings import VOICE_PRESERVE_NONSPEECH
                            from workers.voice_nonspeech import blend_preserve_nonspeech

                            preserve_src = vocals_for_preserve or work_in
                            comedy = (plan.scene or "").lower() == "comedy"
                            if VOICE_PRESERVE_NONSPEECH and blend_preserve_nonspeech(
                                preserve_src,
                                rvc_out,
                                blended,
                                comedy_bias=comedy,
                            ):
                                work_in = blended
                            else:
                                work_in = rvc_out
                        except Exception as exc:
                            print(f"  [WARN] nonspeech preserve skipped: {exc}")
                            work_in = rvc_out
                else:
                    print(
                        "  [voice] RVC not ready - place a .pth under models/rvc "
                        "and pip install rvc-python (see scripts/download_voice_models.py)"
                    )
            except Exception as exc:
                print(f"  [WARN] RVC skipped: {exc}")

        # --- Duration-locked polish hooks ---
        try:
            import os as _os

            from workers.voice_forensics import (
                fractal_micro_jitter,
                micro_vibrato,
                scramble_formants,
                shuffle_unvoiced_spectrum,
            )

            if _os.getenv("VOICE_FORMANT_SCRAMBLE", "true").strip().lower() in (
                "1", "true", "yes", "on",
            ):
                formant_out = os.path.join(td, "vocals_formant.wav")
                if scramble_formants(work_in, formant_out, gender=plan.gender):
                    work_in = formant_out

            # Prefer chaos jitter; fall back to sine vibrato
            jitter_out = os.path.join(td, "vocals_jitter.wav")
            used_jitter = False
            if _os.getenv("VOICE_FRACTAL_JITTER", "true").strip().lower() in (
                "1", "true", "yes", "on",
            ):
                used_jitter = fractal_micro_jitter(work_in, jitter_out)
                if used_jitter:
                    work_in = jitter_out
            if (not used_jitter) and _os.getenv("VOICE_MICRO_VIBRATO", "true").strip().lower() in (
                "1", "true", "yes", "on",
            ):
                vib_out = os.path.join(td, "vocals_vibrato.wav")
                if micro_vibrato(work_in, vib_out):
                    work_in = vib_out

            shuffle_out = os.path.join(td, "vocals_shuffle.wav")
            if shuffle_unvoiced_spectrum(work_in, shuffle_out):
                work_in = shuffle_out
        except Exception as exc:
            print(f"  [WARN] polish hooks skipped: {exc}")

        if not _dsp_transform_file(
            work_in,
            vocals_fx,
            preset=use_preset,
            semitones=use_semitones,
            tempo=1.0,
            character=use_character,
            loudnorm_i=use_lufs,
        ):
            return False

        if use_demucs and os.path.isfile(other):
            try:
                from workers.audio_separate import remix_stems

                ok = remix_stems(
                    vocals_fx,
                    other,
                    output_audio,
                    other_gain=use_gain,
                    target_duration_sec=duration,
                )
                if ok:
                    print(
                        f"  [voice] pipeline demucs=on rvc={'on' if rvc_ok else 'off'} "
                        f"other_gain={use_gain:.2f} adaptive={'on' if VOICE_ADAPTIVE else 'off'}"
                    )
                    return True
                print("  [WARN] remix failed - exporting vocals-only FX")
            except Exception as exc:
                print(f"  [WARN] remix skipped: {exc}")

        ext = Path(output_audio).suffix.lower()
        if ext in (".wav", ".wave") and vocals_fx.endswith(".wav"):
            os.replace(vocals_fx, output_audio)
            return True
        return _run_ffmpeg(
            [
                "ffmpeg", "-y", "-i", vocals_fx,
                "-c:a", "aac", "-b:a", "192k",
                *(["-t", f"{duration:.3f}"] if duration else []),
                output_audio,
            ]
        )


def transform_audio_inplace(audio_path: str, **kwargs) -> bool:
    """Transform a file in place (temp sidecar then replace)."""
    if not audio_path or not os.path.isfile(audio_path):
        return False
    root, _ext = os.path.splitext(audio_path)
    tmp = root + ".voice_tmp.wav"
    try:
        if not transform_audio_file(audio_path, tmp, **kwargs):
            return False
        os.replace(tmp, audio_path)
        return True
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


async def _edge_tts_save(text: str, out_mp3: str, voice: str) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice=voice)
    await communicate.save(out_mp3)


def redub_audio_from_text(
    text: str,
    duration_sec: float,
    output_audio: str,
    *,
    voice: str | None = None,
) -> bool:
    """
    TTS redub — breaks lip-sync. Not used when sync is the priority.
    """
    from config.settings import VOICE_TTS_VOICE

    clean = " ".join((text or "").split())
    if len(clean) < 8:
        print("  [WARN] voice redub skipped - text too short")
        return False

    voice_id = voice or VOICE_TTS_VOICE
    duration_sec = max(1.0, float(duration_sec))

    try:
        import edge_tts  # noqa: F401
    except ImportError:
        print("  [WARN] edge-tts not installed - pip install edge-tts for redub mode")
        return False

    with tempfile.TemporaryDirectory(prefix="voice_redub_") as td:
        raw_mp3 = os.path.join(td, "tts.mp3")
        try:
            asyncio.run(_edge_tts_save(clean, raw_mp3, voice_id))
        except Exception as exc:
            print(f"  [WARN] edge-tts failed: {exc}")
            return False

        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                raw_mp3,
            ],
            capture_output=True,
            text=True,
        )
        try:
            tts_dur = float(probe.stdout.strip())
        except ValueError:
            tts_dur = duration_sec

        tempo = np_clip(tts_dur / duration_sec, 0.70, 1.35) if tts_dur > 0.2 else 1.0
        atempo_parts = ",".join(f"atempo={f:.5f}" for f in _split_atempo(tempo))
        af = (
            f"{atempo_parts},loudnorm=I=-16:TP=-1.5:LRA=11"
            if atempo_parts
            else "loudnorm=I=-16:TP=-1.5:LRA=11"
        )

        ok = _run_ffmpeg(
            [
                "ffmpeg", "-y",
                "-i", raw_mp3,
                "-af", af,
                "-t", f"{duration_sec:.3f}",
                "-c:a", "aac", "-b:a", "192k",
                output_audio,
            ]
        )
        if ok:
            print(f"  [voice] redub voice={voice_id} fit={duration_sec:.1f}s tempo={tempo:.3f}")
        return ok
