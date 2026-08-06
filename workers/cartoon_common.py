"""Shared helpers for all cartoon backends (audio merge, reliable video I/O)."""

from __future__ import annotations

import os
import subprocess

import cv2


def probe_duration(path: str) -> float | None:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def extract_audio(input_video: str, audio_path: str) -> bool:
    """
    Extract PCM WAV for Demucs/librosa/torchaudio.
    AAC intermediates fail on Windows with "Format not recognised".
    """
    cmd = [
        "ffmpeg", "-y", "-i", input_video,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        audio_path,
    ]
    result = subprocess.run(
    cmd,
    capture_output=True,
    text=True,
)

    if result.returncode != 0:
        print("========== AUDIO EXTRACTION FAILED ==========")
        print(result.stderr)
        print("=============================================")
        return False

    print(f"Audio extracted -> {audio_path}")

    return True


def merge_audio(video_path: str, audio_path: str, output_path: str) -> bool:
    """Mux video + audio; trim to the shorter stream so lengths stay aligned."""
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", audio_path,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        output_path,
    ]
    result = subprocess.run(
    cmd,
    capture_output=True,
    text=True,
    )

    if result.returncode != 0:
        print(result.stderr)

    return result.returncode == 0


def finalize_video(
    input_video: str,
    silent_path: str,
    audio_path: str,
    output_video: str,
    has_audio: bool,
) -> None:
    if has_audio and os.path.exists(audio_path):
        try:
            from config.settings import VOICE_MODE, VOICE_TRANSFORM_ENABLED
            from workers.voice_transform import transform_audio_inplace

            if VOICE_TRANSFORM_ENABLED and VOICE_MODE == "transform":
                if not transform_audio_inplace(audio_path):
                    print("  [WARN] voice transform failed — muxing original audio")
        except Exception as exc:
            print(f"  [WARN] voice transform skipped: {exc}")

        ok = merge_audio(silent_path, audio_path, output_video)
        for p in (silent_path, audio_path):
            if os.path.exists(p):
                os.remove(p)
        if not ok and os.path.exists(silent_path):
            os.rename(silent_path, output_video)
    else:
        if os.path.exists(silent_path):
            os.rename(silent_path, output_video)
        if os.path.exists(audio_path):
            os.remove(audio_path)


class FfmpegFrameWriter:
    """
    Pipe raw BGR frames to FFmpeg — avoids OpenCV mp4v frame drops and bad timestamps.
    """

    def __init__(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: float,
        *,
        crf: int = 18,
        preset: str = "veryfast",
    ) -> None:
        self._frame_count = 0
        self._width = width
        self._height = height
        fps_str = f"{fps:.3f}".rstrip("0").rstrip(".") or "30"

        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", fps_str,
            "-i", "pipe:0",
            "-an",
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-vsync", "cfr",
            "-movflags", "+faststart",
            output_path,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame) -> None:
        h, w = frame.shape[:2]
        if w != self._width or h != self._height:
            interp = (
                cv2.INTER_AREA
                if w > self._width or h > self._height
                else cv2.INTER_LANCZOS4
            )
            frame = cv2.resize(frame, (self._width, self._height), interpolation=interp)
        self._proc.stdin.write(frame.tobytes())
        self._frame_count += 1

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def release(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        stderr = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
        rc = self._proc.wait()
        if rc != 0:
            raise OSError(f"FFmpeg frame writer failed (code {rc}):\n{stderr[-800:]}")


def open_video_writer(
    input_video: str,
    silent_path: str,
    *,
    crf: int = 18,
    preset: str = "veryfast",
):
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise OSError(f"Cannot open: {input_video}")

    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = FfmpegFrameWriter(
        silent_path, width, height, fps, crf=crf, preset=preset
    )

    if silent_path.endswith("_silent.mp4"):
        audio_path = silent_path.replace("_silent.mp4", "_audio.wav")
    else:
        audio_path = os.path.splitext(silent_path)[0] + "_audio.wav"

    return cap, writer, fps, width, height, total, audio_path


def round_to_multiple(n: int, base: int = 8) -> int:
    return max(base, (n // base) * base)
