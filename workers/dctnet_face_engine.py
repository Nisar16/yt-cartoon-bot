"""
DCT-Net face engine — a geometry-aware anime-portrait model (Alibaba DAMO
Academy's DCT-Net: https://github.com/menyifang/DCT-Net, SIGGRAPH 2022),
run on a landmark-*aligned* face crop instead of a naive square crop.

Why this over a generic style-transfer net (AnimeGAN/White-box): those
apply one filter across the whole image with no notion of "this pixel is
an eye" — fine for backgrounds/clothing, but they wash out small facial
features. DCT-Net's head checkpoint was trained specifically on aligned
face crops (same alignment convention as classic face-recognition
pipelines), which is what keeps eyes/mouth crisp instead of smeared.

Why a subprocess: the published checkpoint is a legacy TF1 frozen graph.
Running it requires `tf.compat.v1.disable_eager_execution()`, a
process-global switch that would break the TF2 `tf.saved_model.load`-based
White-box model used elsewhere in this codebase if both loaded in the same
process. An isolated worker process keeps the two TensorFlow runtimes from
fighting over global state — at the cost of one persistent child process
and a small per-frame IPC round trip (numpy arrays, pickled by
`multiprocessing.Connection`, no manual byte framing).

Fully self-healing: any failure (missing `modelscope`, no internet on
first run, worker crash) permanently disables this engine for the rest of
the process and every public function here returns None, so callers (see
workers/face_enhance.py) transparently fall back to the AnimeGAN
face_paint path instead of crashing the pipeline.
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import threading

import cv2
import numpy as np

from config.settings import DCTNET_ENABLED, DCTNET_MODEL_DIR

_MODEL_ID = "damo/cv_unet_person-image-cartoon_compound-models"
_HEAD_FILE = "cartoon_anime_h.pb"
_ALPHA_FILE = "alpha.jpg"
BOX_WIDTH = 288
HEAD_RATIO = 0.75

_worker_proc = None  # type: mp.Process | None
_parent_conn = None
_engine_broken = not DCTNET_ENABLED
_alpha_mask: np.ndarray | None = None
_lock = threading.Lock()


def _ensure_model_files() -> tuple[str, str] | None:
    head_path = os.path.join(DCTNET_MODEL_DIR, _HEAD_FILE)
    alpha_path = os.path.join(DCTNET_MODEL_DIR, _ALPHA_FILE)
    if os.path.isfile(head_path) and os.path.isfile(alpha_path):
        return head_path, alpha_path

    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError:
        print(
            "[WARN] dctnet: `modelscope` is not installed — run "
            "`pip install modelscope` to enable the DCT-Net face engine. "
            "Falling back to the AnimeGAN face engine."
        )
        return None

    os.makedirs(DCTNET_MODEL_DIR, exist_ok=True)
    print(f"  Downloading DCT-Net face model -> {DCTNET_MODEL_DIR} (one-time, ~15MB)...")
    try:
        try:
            snapshot_download(_MODEL_ID, local_dir=DCTNET_MODEL_DIR, allow_patterns=[_HEAD_FILE, _ALPHA_FILE])
        except TypeError:
            snapshot_download(
                _MODEL_ID, local_dir=DCTNET_MODEL_DIR, allow_file_pattern=[_HEAD_FILE, _ALPHA_FILE]
            )
    except Exception as exc:
        print(f"[WARN] dctnet: model download failed ({exc}). Falling back to the AnimeGAN face engine.")
        return None

    if os.path.isfile(head_path) and os.path.isfile(alpha_path):
        return head_path, alpha_path
    print("[WARN] dctnet: download completed but expected files are missing.")
    return None


def get_alpha_mask() -> np.ndarray | None:
    """BOX_WIDTHxBOX_WIDTH float32 [0,1] soft head mask, in aligned-crop space."""
    global _alpha_mask
    if _alpha_mask is not None:
        return _alpha_mask
    paths = _ensure_model_files()
    if paths is None:
        return None
    _, alpha_path = paths
    mask = cv2.imread(alpha_path)
    if mask is None:
        return None
    mask = cv2.resize(mask, (BOX_WIDTH, BOX_WIDTH), interpolation=cv2.INTER_AREA)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    _alpha_mask = mask
    return mask


def _worker_loop(conn, head_path: str) -> None:
    """Entry point for the isolated DCT-Net subprocess. Never touches the
    parent process's TensorFlow state."""
    try:
        import tensorflow as tf

        tfc = tf.compat.v1 if hasattr(tf, "compat") else tf
        if hasattr(tfc, "disable_eager_execution"):
            tfc.disable_eager_execution()

        config = tfc.ConfigProto(allow_soft_placement=True)
        config.gpu_options.allow_growth = True
        sess = tfc.Session(config=config)
        with tfc.gfile.FastGFile(head_path, "rb") as f:
            graph_def = tfc.GraphDef()
            graph_def.ParseFromString(f.read())
        sess.graph.as_default()
        tfc.import_graph_def(graph_def, name="model_head")
        sess.run(tfc.global_variables_initializer())
        out_tensor = sess.graph.get_tensor_by_name("model_head/output_image:0")
    except Exception as exc:  # noqa: BLE001 - report back to parent, don't crash silently
        try:
            conn.send(("error", repr(exc)))
        except Exception:
            pass
        return

    conn.send(("ready", None))
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break
        if msg is None:
            break
        try:
            result = sess.run(out_tensor, feed_dict={"model_head/input_image:0": msg})
            result = np.squeeze(np.asarray(result))
            result = np.clip(result, 0, 255).astype(np.uint8)
            conn.send(("ok", result))
        except Exception as exc:  # noqa: BLE001
            conn.send(("error", repr(exc)))


def _start_worker() -> bool:
    global _worker_proc, _parent_conn, _engine_broken
    if _engine_broken:
        return False
    if _worker_proc is not None and _worker_proc.is_alive():
        return True

    paths = _ensure_model_files()
    if paths is None:
        _engine_broken = True
        return False
    head_path, _alpha_path = paths

    try:
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        proc = ctx.Process(target=_worker_loop, args=(child_conn, head_path), daemon=True)
        proc.start()

        if not parent_conn.poll(timeout=120):
            print("[WARN] dctnet: worker start timed out. Falling back to the AnimeGAN face engine.")
            proc.terminate()
            _engine_broken = True
            return False

        status, payload = parent_conn.recv()
        if status != "ready":
            print(f"[WARN] dctnet: worker failed to start ({payload}). Falling back to the AnimeGAN face engine.")
            proc.terminate()
            _engine_broken = True
            return False
    except Exception as exc:
        print(f"[WARN] dctnet: could not launch worker process ({exc}). Falling back to the AnimeGAN face engine.")
        _engine_broken = True
        return False

    _worker_proc = proc
    _parent_conn = parent_conn
    print("  DCT-Net face worker ready.")
    return True


def stylize_aligned_crop(bgr_crop: np.ndarray) -> np.ndarray | None:
    """
    Run a pre-aligned BOX_WIDTHxBOX_WIDTH BGR face crop (see
    workers.dctnet_align.warp_and_crop_face) through the DCT-Net head
    model. Returns None (engine unavailable) if anything goes wrong —
    callers must fall back to another face engine in that case.
    """
    global _engine_broken
    if _engine_broken:
        return None
    with _lock:
        if not _start_worker():
            return None
        try:
            _parent_conn.send(bgr_crop)
            if not _parent_conn.poll(timeout=30):
                raise TimeoutError("DCT-Net worker did not respond in time")
            status, payload = _parent_conn.recv()
        except Exception as exc:
            print(f"[WARN] dctnet: worker communication failed ({exc}); disabling DCT-Net face engine for this run.")
            _engine_broken = True
            return None
        if status != "ok":
            print(f"[WARN] dctnet: inference failed ({payload}); disabling DCT-Net face engine for this run.")
            _engine_broken = True
            return None
        return payload


def shutdown_dctnet_worker() -> None:
    global _worker_proc, _parent_conn
    conn, proc = _parent_conn, _worker_proc
    _parent_conn, _worker_proc = None, None
    if conn is not None:
        try:
            conn.send(None)
        except Exception:
            pass
    if proc is not None and proc.is_alive():
        proc.join(timeout=3)
        if proc.is_alive():
            proc.terminate()


atexit.register(shutdown_dctnet_worker)
