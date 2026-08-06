"""
Safe TensorFlow / cartoon ML startup on Windows.

Pre-warms models in the correct order (TensorFlow White-box first, then PyTorch
AnimeGAN) so the first short does not fail while later shorts succeed.
"""

from __future__ import annotations

import io
import os
import sys
import threading
import time

import numpy as np

# ---------------------------------------------------------------------------
# MediaPipe clearcut telemetry filter (OS file-descriptor level)
# ---------------------------------------------------------------------------
# MediaPipe's precompiled Windows binary spawns C++ background threads that
# write telemetry errors directly to OS file descriptor 2 (stderr),
# completely bypassing Python's sys.stderr. Wrapping sys.stderr in Python
# has no effect on those writes.
#
# The only reliable fix is to redirect fd 2 itself to a pipe, then run a
# daemon background thread that reads from the pipe, drops lines matching
# known clearcut patterns, and forwards everything else to the original
# stderr fd. This is transparent to all callers — print(), logging, TF
# warnings, and real errors all still appear; only MediaPipe telemetry spam
# is silently discarded.

_CLEARCUT_PATTERNS = (
    b"portable_clearcut_uploader",
    b"Failed to send to clearcut",
    b"Source Location Trace",
    b"playlog/cplusplus",
    b"wireless/android/play",
)

_fd_filter_installed = False


def _install_clearcut_filter() -> None:
    """Redirect OS fd 2 through a background filtering thread, once."""
    global _fd_filter_installed
    if _fd_filter_installed:
        return
    _fd_filter_installed = True

    try:
        # Save a duplicate of the original stderr fd so we can still write to it.
        orig_fd = os.dup(2)
        orig_out = os.fdopen(orig_fd, "wb", buffering=0)

        # Create a pipe; point fd 2 at the write end so all C++ writes go there.
        r_fd, w_fd = os.pipe()
        os.dup2(w_fd, 2)
        os.close(w_fd)

        # Also update sys.stderr so Python-level writes go through the same pipe.
        sys.stderr = io.TextIOWrapper(
            os.fdopen(os.dup(2), "wb", buffering=0),
            encoding="utf-8",
            errors="replace",
            line_buffering=True,
        )

        def _reader() -> None:
            buf = b""
            try:
                with os.fdopen(r_fd, "rb", buffering=0) as pipe:
                    while True:
                        chunk = pipe.read(4096)
                        if not chunk:
                            break
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            if not any(p in line for p in _CLEARCUT_PATTERNS):
                                orig_out.write(line + b"\n")
                                orig_out.flush()
            except Exception:
                pass
            if buf and not any(p in buf for p in _CLEARCUT_PATTERNS):
                try:
                    orig_out.write(buf)
                    orig_out.flush()
                except Exception:
                    pass

        t = threading.Thread(target=_reader, daemon=True, name="clearcut-filter")
        t.start()
    except Exception:
        # Any failure here is non-fatal — the pipeline still works, just
        # with clearcut spam visible again. Never let this crash startup.
        pass

_tf = None
_warmup_done = False


def _install_numba_stub_if_blocked() -> None:
    """
    openai-whisper's word-timestamp module (whisper/timing.py) does a
    hard, unconditional `import numba` at module load — just to
    JIT-compile two small pure-Python helper functions (DTW backtrace for
    word-level alignment) — so numba being unavailable breaks importing
    `whisper` entirely, even for callers who never touch word timestamps.

    On locked-down Windows machines, a corporate Application Control /
    WDAC policy can block numba's compiled `_dispatcher`/`_devicearray`
    native extension from loading even though the pure-Python package
    installed fine (`ImportError: ... blocked this file`). That's an OS
    security policy, not something pip/venv can fix — so instead of
    requiring an IT-managed exception, install a minimal drop-in stub
    before whisper ever imports numba: `numba.jit(...)` just returns the
    function unchanged. This only removes JIT speedup for that one
    alignment routine — results are identical, word-timestamp alignment
    just runs in plain Python instead of compiled code. Real numba (if
    importable) is always preferred and left untouched.
    """
    import sys

    if "numba" in sys.modules:
        return
    try:
        import numba  # noqa: F401

        return
    except Exception as exc:
        print(
            f"  [WARN] numba unavailable ({str(exc)[:160]}); installing a "
            f"pure-Python JIT stub so whisper still imports (word-timestamp "
            f"alignment just runs without numba's native speedup)."
        )

    import types

    def _identity_jit(*jit_args, **jit_kwargs):
        if len(jit_args) == 1 and callable(jit_args[0]) and not jit_kwargs:
            return jit_args[0]
        return lambda fn: fn

    stub = types.ModuleType("numba")
    stub.jit = _identity_jit
    stub.njit = _identity_jit

    config_stub = types.ModuleType("numba.config")
    config_stub.DISABLE_JIT = True
    stub.config = config_stub

    sys.modules["numba"] = stub
    sys.modules["numba.config"] = config_stub


def configure_ml_environment() -> None:
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    # Native Windows TF 2.11+ has no GPU support — avoid pointless init.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    # MediaPipe's C++ core logs via glog/absl (separate from TF's own Python
    # logger above) and includes an internal Google usage-telemetry uploader
    # ("clearcut") that has nothing to do with our pipeline — it just spams
    # `E0000 ... Failed to send to clearcut` on machines where it can't phone
    # home (blocked network, clock skew, offline). Three separate env vars
    # are needed to silence it across all MediaPipe binary versions:
    # GLOG_minloglevel=3 suppresses everything below FATAL in glog,
    # MEDIAPIPE_DISABLE_GPU_SERVICE=1 stops the GPU service that triggers
    # the clearcut telemetry path on Windows, and
    # GRPC_VERBOSITY=NONE kills any residual gRPC-level noise.
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("MEDIAPIPE_DISABLE_GPU_SERVICE", "1")
    os.environ.setdefault("GRPC_VERBOSITY", "NONE")
    os.environ.setdefault("GRPC_TRACE", "")
    _install_clearcut_filter()
    _install_numba_stub_if_blocked()


def import_tensorflow(*, max_attempts: int = 3, delay_sec: float = 2.0):
    """Import TensorFlow with retries (handles intermittent Windows DLL blocks)."""
    global _tf
    if _tf is not None:
        return _tf

    configure_ml_environment()
    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            import tensorflow as tf

            _tf = tf
            return tf
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                print(
                    f"  TensorFlow import attempt {attempt}/{max_attempts} failed "
                    f"({str(exc)[:120]}), retrying..."
                )
                time.sleep(delay_sec * attempt)

    raise RuntimeError(
        f"TensorFlow could not be loaded after {max_attempts} attempts."
    ) from last_exc


def warmup_cartoon_models(*, force: bool = False) -> bool:
    """
    Pre-load cartoon ML weights before the first short.
    TensorFlow White-box loads before PyTorch AnimeGAN to avoid DLL conflicts.
    """
    global _warmup_done
    if _warmup_done and not force:
        return True

    from config.settings import ANIMEGAN_PRETRAINED, CARTOON_BACKEND, FACE_PAINT_MODEL

    from utils.torch_device import log_torch_device

    backend = (CARTOON_BACKEND or "clean").strip().lower()
    print(f"\nPre-loading cartoon models ({backend})...")
    log_torch_device()

    try:
        from workers.face_prelift import install_pipeline_hooks

        install_pipeline_hooks()
    except Exception as exc:
        print(f"  [WARN] face side-profile hooks skipped ({str(exc)[:100]})")

    try:
        # 1) TensorFlow first — must init before PyTorch on Windows
        if backend in ("clean", "pro", "whitebox", "hybrid"):
            from workers.whitebox_engine import load_whitebox

            load_whitebox()

        # 2) PyTorch after TF is ready. The full-frame style model (only used
        # by the animegan2 backend) and the face_paint portrait model (used
        # by every backend's face via workers/face_enhance.py) are separate
        # checkpoints, both cached by name in animegan_engine's model cache.
        if backend == "animegan2":
            from workers.animegan_engine import load_generator

            load_generator(ANIMEGAN_PRETRAINED)

        from workers.animegan_engine import load_generator

        load_generator(FACE_PAINT_MODEL)

        # 3) DCT-Net face engine — isolated subprocess, safe to start
        # regardless of TF/PyTorch state above. Best-effort: if it fails to
        # start (no internet, no `modelscope`), face_enhance.py transparently
        # falls back to the AnimeGAN face_paint model loaded just above.
        try:
            from workers.dctnet_face_engine import get_alpha_mask, stylize_aligned_crop, BOX_WIDTH

            probe = stylize_aligned_crop(np.zeros((BOX_WIDTH, BOX_WIDTH, 3), dtype=np.uint8))
            get_alpha_mask()
            if probe is not None:
                print("  DCT-Net face engine ready.")
        except Exception as exc:
            print(f"[WARN] DCT-Net warmup skipped ({exc}); will use AnimeGAN face fallback.")

        _warmup_done = True
        print("Cartoon models ready.\n")
        return True

    except Exception as exc:
        print(f"[WARN] Cartoon model pre-load failed: {exc}")
        return False


def reset_warmup_state() -> None:
    global _warmup_done
    _warmup_done = False
