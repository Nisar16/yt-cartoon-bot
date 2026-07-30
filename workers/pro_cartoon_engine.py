"""
Pro cartoon â€” White-box scene (inked + flat-finished) + cel-shaded face.

White-box renders the full scene; the face is then handled centrally by
workers.face_enhance.enhance_cartoon_face, which converts the real source
face directly into a flat cel cartoon masked to the landmark face oval â€” no
second AI model, no square/circle paste mask, so there is no halo seam.
"""

from __future__ import annotations

import os
import queue
import threading
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

from config.settings import (
    CARTOON_ENCODE_CRF,
    CARTOON_ENCODE_PRESET,
    PRO_CARTOON_INK_STRENGTH,
    PRO_WHITEBOX_MAX_SIDE,
    REUSE_CARTOON_MODELS,
    effective_ml_max_side,
)
from workers.cartoon_common import extract_audio, finalize_video, open_video_writer
from workers.cartoon_finish import apply_cartoon_finish
from workers.face_cartoon_overlay import begin_frame, end_frame, reset_face_overlay_tracker
from workers.face_detect import reset_face_detect_tracker
from workers.face_enhance import enhance_cartoon_face, reset_face_enhance_tracker
from workers.whitebox_engine import (
    load_whitebox,
    reset_whitebox_scene_cache,
    stylize_frame_whitebox_cached,
)


def reset_pro_tracker() -> None:
    reset_face_detect_tracker()
    reset_face_enhance_tracker()
    reset_face_overlay_tracker()
    reset_whitebox_scene_cache()


def _face_protect_mask(bgr: np.ndarray, bbox: tuple | None, h: int, w: int) -> np.ndarray:
    """
    Interior face zone(s) kept free of ink darkening (avoids black halos on
    features). Prefers the landmark face oval â€” which follows the actual
    jaw/hairline â€” over a bbox ellipse, so the protected zone's edge can't
    trace a visible geometric circle once the surrounding scene gets inked.
    Unioned across every face on screen so co-hosted/interview footage
    protects all speakers, not just one.
    """
    from workers.face_cartoon_overlay import _face_oval_mask, detect_all_faces

    faces = detect_all_faces(bgr)
    if faces:
        combined = np.zeros((h, w), dtype=np.float32)
        any_hard = False
        for lm in faces:
            _soft, hard = _face_oval_mask(h, w, lm, expand=1.12)
            if hard.max() > 0:
                any_hard = True
                wide = cv2.GaussianBlur(hard, (0, 0), 12.0)
                combined = np.maximum(combined, wide.astype(np.float32) / 255.0)
        if any_hard:
            return np.clip(combined, 0.0, 1.0)

    if bbox is None:
        return np.zeros((h, w), dtype=np.float32)
    fx, fy, fw, fh = bbox
    cx = fx + fw // 2
    cy = fy + int(fh * 0.42)
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        mask,
        (cx, cy),
        (max(int(fw * 0.72), 1), max(int(fh * 1.05), 1)),
        0, 0, 360, 1.0, -1,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), 14)
    return np.clip(mask, 0.0, 1.0)


class ProCartoonStylizer:
    def __init__(self) -> None:
        print("  Pro cartoon: White-box scene + cel-shaded face...")
        self.wb = load_whitebox()
        self._wb_max = PRO_WHITEBOX_MAX_SIDE
        print(f"  Ready wb={self._wb_max}px")

    def set_source_size(self, width: int, height: int) -> None:
        self._wb_max = effective_ml_max_side(width, height, PRO_WHITEBOX_MAX_SIDE)

    def _ink_body(self, img: np.ndarray, face_protect: np.ndarray, strength: float) -> np.ndarray:
        """
        Cartoon ink on scene edges â€” face zone skips the edge-line pattern
        (so no ink stroke can cross an eye/mouth before face_enhance even
        runs) but still gets the same baseline dimming as the rest of the
        scene.

        Previously the fully-protected zone was left at 1.0x (completely
        undimmed) while everywhere else got dimmed to `1 - strength` â€” a
        flat brightness island sitting in a slightly darker scene, which
        is exactly what a soft Gaussian-blurred edge reads as: a glowing
        halo around the head. Blending toward the same baseline dimming
        instead of full brightness keeps the protected zone tonally
        consistent with its surroundings, so there's no discontinuity to
        read as a halo, regardless of how bright or dark the source scene
        is (no fixed brightness value involved).
        """
        if strength <= 0:
            return img
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 55, 125)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), 1)
        inv = (255 - edges).astype(np.float32) / 255.0
        ink = 1.0 - inv * strength
        baseline = 1.0 - strength
        ink3 = np.stack([ink, ink, ink], axis=-1)
        protect = np.stack([face_protect, face_protect, face_protect], axis=-1)
        factor = protect * baseline + (1.0 - protect) * ink3
        return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    def stylize(self, bgr: np.ndarray) -> np.ndarray:
        h, w  = bgr.shape[:2]
        body  = stylize_frame_whitebox_cached(bgr, self.wb, self._wb_max)
        begin_frame(bgr)
        try:
            protect  = _face_protect_mask(bgr, None, h, w)
            strength = PRO_CARTOON_INK_STRENGTH if protect.max() > 0.05 else PRO_CARTOON_INK_STRENGTH * 0.35
            out      = self._ink_body(body, protect, strength)
            out      = apply_cartoon_finish(
                out, face_protect=protect, flat_strength=0.32, edge_strength=0.12, sat_boost=1.15
            )
            return enhance_cartoon_face(out, bgr, "pro")
        finally:
            end_frame()


_stylizer: ProCartoonStylizer | None = None


def _get_stylizer() -> ProCartoonStylizer:
    global _stylizer
    if _stylizer is None:
        _stylizer = ProCartoonStylizer()
    return _stylizer


def release_pro_stylizer() -> None:
    global _stylizer
    _stylizer = None


def _load_stylizer_with_retry():
    from utils.ml_bootstrap import warmup_cartoon_models

    last_exc: Exception | None = None
    for attempt in range(1, 3):
        try:
            return _get_stylizer()
        except Exception as exc:
            last_exc = exc
            release_pro_stylizer()
            if attempt < 2:
                print(f"  Pro cartoon load failed, retrying ({str(exc)[:140]})...")
                warmup_cartoon_models(force=True)
            else:
                raise last_exc from exc
    raise RuntimeError("Pro cartoon stylizer failed to load.") from last_exc


def cartoonify_video_pro(input_video: str, output_video: str) -> str | None:
    reset_pro_tracker()

    if not REUSE_CARTOON_MODELS:
        release_pro_stylizer()

    try:
        sty = _load_stylizer_with_retry()
    except Exception as exc:
        print(f"[ERROR] Pro cartoon load failed: {exc}")
        return None

    base        = os.path.splitext(output_video)[0]
    silent_path = base + "_silent.mp4"
    audio_path  = base + "_audio.wav"

    has_audio = extract_audio(input_video, audio_path)

    try:
        cap, writer, fps, width, height, total, _ = open_video_writer(
            input_video,
            silent_path,
            crf=CARTOON_ENCODE_CRF,
            preset=CARTOON_ENCODE_PRESET,
        )
    except OSError as exc:
        print(f"[ERROR] {exc}")
        return None

    sty.set_source_size(width, height)
    print(
        f"Pro cartoon {width}x{height} @ {fps:.1f}fps | ~{total} frames | "
        f"wb={sty._wb_max}px"
    )

    # â”€â”€ Producer-consumer pipeline â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # White-box runs on the CPU; AnimeGAN face runs on the GPU. In the old
    # sequential loop they strictly alternated: CPU finishes â†’ GPU starts â†’
    # CPU starts again. Each processor spent half its time idle waiting for
    # the other. A two-thread pipeline lets them overlap:
    #
    #   Producer thread (CPU): read frame â†’ run White-box â†’ put into queue
    #   Consumer / main thread (GPU): take from queue â†’ run face pass â†’ write
    #
    # The queue has a small maximum size (QUEUE_DEPTH) so the CPU never reads
    # too far ahead and wastes memory. The net effect: instead of paying
    # CPU_time + GPU_time per frame, we pay max(CPU_time, GPU_time) once the
    # pipeline is primed â€” a real ~1.3Ã— speedup on this hardware as profiled.
    #
    # Sentinel value signals the consumer that the producer is done.
    QUEUE_DEPTH = 4   # frames buffered between the two stages
    _DONE       = object()
    wb_queue: queue.Queue = queue.Queue(maxsize=QUEUE_DEPTH)

    def _wb_producer() -> None:
        """Read frames and run White-box inference (CPU thread)."""
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                try:
                    scene = stylize_frame_whitebox_cached(frame, sty.wb, sty._wb_max)
                except Exception as exc:
                    print(f"  [WARN] White-box failed on a frame ({str(exc)[:80]}); "
                          f"passing source frame through.")
                    scene = frame
                wb_queue.put((frame, scene))
        finally:
            wb_queue.put(_DONE)

    producer = threading.Thread(target=_wb_producer, name="wb-producer", daemon=True)
    producer.start()

    n        = 0
    _t_start = time.time()

    # Consumer loop runs in the main thread (keeps GPU context on the main thread,
    # which DirectML/PyTorch require on Windows).
    while True:
        item = wb_queue.get()
        if item is _DONE:
            break
        frame, scene = item

        # Prime face detection ONCE for this video frame.  All subsequent
        # calls to detect_all_faces inside _face_protect_mask and
        # enhance_cartoon_face hit the primed cache without re-running
        # MediaPipe or the face segmentation model a second time.
        begin_frame(frame)
        try:
            h, w     = frame.shape[:2]
            protect  = _face_protect_mask(frame, None, h, w)
            strength = (PRO_CARTOON_INK_STRENGTH if protect.max() > 0.05
                        else PRO_CARTOON_INK_STRENGTH * 0.35)
            out = sty._ink_body(scene, protect, strength)
            out = apply_cartoon_finish(
                out, face_protect=protect, flat_strength=0.32, edge_strength=0.12, sat_boost=1.15
            )
            try:
                out = enhance_cartoon_face(out, frame, "pro")
            except Exception as exc:
                print(f"  [WARN] Face enhance failed ({str(exc)[:80]}); using scene frame.")
            writer.write(out)
        finally:
            end_frame()

        n += 1
        if n % 30 == 0:
            pct     = (n / total * 100) if total > 0 else 0.0
            elapsed = time.time() - _t_start
            fps_real = n / elapsed if elapsed > 0 else 0.0
            remaining = (total - n) / fps_real if fps_real > 0 else 0.0
            eta_m, eta_s = divmod(int(remaining), 60)
            print(f"  {n}/{total} ({pct:.0f}%)  "
                  f"{elapsed:.0f}s elapsed  ~{eta_m}m{eta_s:02d}s remaining  "
                  f"({fps_real:.2f} fps)")

    producer.join()
    cap.release()
    writer.release()

    if writer.frame_count != n:
        print(f"  [WARN] Frame count mismatch: read={n} written={writer.frame_count}")

    finalize_video(input_video, silent_path, audio_path, output_video, has_audio)
    print(f"Done -> {output_video} ({n} frames)")
    return output_video
