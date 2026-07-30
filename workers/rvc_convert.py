"""
Optional RVC v2 voice conversion (timbre swap, pitch/timing preserved -> lip-sync safe).

Setup (already partially automated):
  1. Prebuilt fairseq wheel (Windows) + pip install rvc-python --no-deps
  2. scripts/download_voice_models.py  -> hubert + rmvpe
  3. Place speaker .pth under models/rvc/<name>/  (default: vctk_p226/Mp226.pth)

If RVC is not installed or no model is present, callers fall back to sync DSP.
"""

from __future__ import annotations

import os
from pathlib import Path

_RVC = None
_LOADED_MODEL: str | None = None


def rvc_available() -> bool:
    try:
        import rvc_python  # noqa: F401
        import fairseq  # noqa: F401
    except ImportError:
        return False
    return bool(find_rvc_model())


def find_rvc_model(preferred: str | None = None) -> Path | None:
    from config.settings import VOICE_RVC_MODEL, VOICE_RVC_MODELS_DIR

    root = Path(VOICE_RVC_MODELS_DIR)
    if not root.is_dir():
        return None

    pref = (preferred or VOICE_RVC_MODEL or "").strip()
    if pref:
        p = Path(pref)
        if not p.is_file():
            p = root / pref
        if p.is_file() and p.suffix.lower() == ".pth":
            return p
        if p.is_dir():
            hits = list(p.glob("*.pth"))
            return hits[0] if hits else None

    hits = sorted(root.rglob("*.pth"))
    hits = [
        h
        for h in hits
        if "hubert" not in h.name.lower()
        and "rmvpe" not in h.name.lower()
        and "pretrained" not in str(h).lower()
        and "_wheels" not in str(h)
    ]
    for h in hits:
        if "p226" in h.name.lower() or "vctk_p226" in str(h).lower():
            return h
    return hits[0] if hits else None


def _find_index(model_path: Path) -> str:
    parent = model_path.parent
    idxs = sorted(parent.glob("*.index"))
    return str(idxs[0]) if idxs else ""


def _get_converter(model_path: Path | None = None):
    global _RVC, _LOADED_MODEL
    model_path = model_path or find_rvc_model()
    if model_path is None:
        return None
    model_path = Path(model_path)

    key = str(model_path.resolve())
    if _RVC is not None and _LOADED_MODEL == key:
        return _RVC

    from config.settings import VOICE_RVC_DEVICE, VOICE_RVC_MODELS_DIR

    raw = (VOICE_RVC_DEVICE or "cpu").strip() or "cpu"
    device = raw if ":" in raw else (f"{raw}:0" if raw == "cpu" else raw)
    models_dir = str(Path(VOICE_RVC_MODELS_DIR).resolve())
    index_path = _find_index(model_path)

    try:
        from rvc_python.infer import RVCInference

        rvc = RVCInference(
            models_dir=models_dir,
            device=device,
            model_path=str(model_path),
            index_path=index_path,
            version="v2",
        )
        _RVC = rvc
        _LOADED_MODEL = key
        print(f"  [rvc] loaded {model_path.name} on {device}")
        return _RVC
    except Exception as exc:
        print(f"  [WARN] RVC init failed: {exc}")
        return None


def convert_voice(
    input_audio: str,
    output_audio: str,
    *,
    f0_up_key: int | None = None,
    index_rate: float | None = None,
    model_path: str | Path | None = None,
) -> bool:
    """
    Convert speaker timbre with RVC v2. Keeps F0 contour + duration -> sync-safe.
    Returns False if RVC unavailable (caller should fall back).
    """
    if not input_audio or not os.path.isfile(input_audio):
        return False

    resolved = None
    if model_path:
        resolved = find_rvc_model(str(model_path))
        if resolved is None:
            p = Path(model_path)
            if p.is_file():
                resolved = p
    conv = _get_converter(resolved)
    if conv is None:
        return False

    from config.settings import VOICE_RVC_F0_UP_KEY, VOICE_RVC_INDEX_RATE

    key = int(VOICE_RVC_F0_UP_KEY if f0_up_key is None else f0_up_key)
    ir = float(VOICE_RVC_INDEX_RATE if index_rate is None else index_rate)

    Path(output_audio).parent.mkdir(parents=True, exist_ok=True)

    try:
        if hasattr(conv, "set_params"):
            conv.set_params(
                f0method="harvest",
                f0up_key=key,
                index_rate=ir,
            )
        else:
            conv.f0method = "harvest"
            conv.f0up_key = key
            conv.index_rate = ir
    except Exception:
        conv.f0up_key = key
        conv.index_rate = ir

    try:
        print("  [rvc] converting timbre (CPU can take several minutes — not frozen)...")
        conv.infer_file(input_audio, output_audio)
    except TypeError:
        try:
            conv.infer_file(input_audio, output_audio, f0_up_key=key, index_rate=ir)
        except Exception as exc:
            print(f"  [WARN] RVC convert failed: {exc}")
            return False
    except Exception as exc:
        print(f"  [WARN] RVC convert failed: {exc}")
        return False

    if not os.path.isfile(output_audio) or os.path.getsize(output_audio) < 1000:
        print("  [WARN] RVC produced empty output")
        return False
    print(f"  [rvc] converted timbre f0_key={key:+d} index_rate={ir:.2f}")
    return True
