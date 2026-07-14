"""PyTorch device selection — CUDA (NVIDIA), DirectML (AMD/Intel on Windows), or CPU."""

from __future__ import annotations

import sys

import torch

_directml_checked = False
_directml_available = False
_directml_error: str | None = None


def _probe_directml() -> bool:
    global _directml_checked, _directml_available, _directml_error
    if _directml_checked:
        return _directml_available
    _directml_checked = True
    try:
        import torch_directml

        torch_directml.device()
        _directml_available = True
    except ImportError as exc:
        _directml_error = str(exc)
        if sys.platform == "win32" and sys.version_info >= (3, 13):
            _directml_error = (
                "torch-directml has no wheel for Python 3.13 yet — "
                "use Python 3.10–3.12 for AMD GPU acceleration, or stay on CPU."
            )
    except Exception as exc:
        _directml_error = str(exc)
    return _directml_available


def get_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if _probe_directml():
        import torch_directml

        return torch_directml.device()
    return torch.device("cpu")


def torch_has_accelerator() -> bool:
    return torch.cuda.is_available() or _probe_directml()


def describe_torch_device() -> str:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        return f"CUDA ({name})"
    if _probe_directml():
        try:
            import torch_directml

            idx = torch_directml.default_device()
            return f"DirectML GPU #{idx} (AMD/Intel — AnimeGAN accelerated)"
        except Exception:
            return "DirectML (AMD/Intel GPU)"
    if _directml_error and sys.platform == "win32" and not torch.cuda.is_available():
        return f"CPU ({_directml_error})"
    return "CPU"


def ensure_directml_hint() -> None:
    """Print one-line AMD GPU setup hint when running on CPU."""
    if torch_has_accelerator():
        return
    if sys.platform != "win32":
        return
    if sys.version_info >= (3, 13):
        print(
            "  [GPU] Python 3.13+ — use Python 3.11 venv:  "
            "scripts\\setup_amd_gpu.ps1"
        )
    elif _directml_error and "No module named" in (_directml_error or ""):
        print("  [GPU] Install AMD acceleration:  pip install torch-directml")


def log_torch_device() -> None:
    print(f"  PyTorch device: {describe_torch_device()}")
    ensure_directml_hint()
