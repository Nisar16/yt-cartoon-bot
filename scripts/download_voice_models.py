"""
Download RVC helper weights (HuBERT + RMVPE) into models/rvc/assets.

You still need a speaker .pth (any RVC v2 voice model you own / have rights to use).
Place it at:  models/rvc/<name>/<name>.pth

Usage:
  .\\.venv-amd\\Scripts\\python.exe .\\scripts\\download_voice_models.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "models" / "rvc" / "assets"
HUBERT = ASSETS / "hubert" / "hubert_base.pt"
RMVPE = ASSETS / "rmvpe" / "rmvpe.pt"

# Official RVC project mirrors on Hugging Face
URLS = {
    HUBERT: "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
    RMVPE: "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"skip (exists): {dest}")
        return
    print(f"downloading {dest.name} …")
    urllib.request.urlretrieve(url, dest)
    print(f"  → {dest} ({dest.stat().st_size // 1_000_000} MB)")


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ROOT / "models" / "rvc").mkdir(parents=True, exist_ok=True)
    for dest, url in URLS.items():
        try:
            _download(url, dest)
        except Exception as exc:
            print(f"FAILED {dest.name}: {exc}")
    readme = ROOT / "models" / "rvc" / "README.txt"
    readme.write_text(
        "Put an RVC v2 speaker model here, e.g.\n"
        "  models/rvc/my_voice/my_voice.pth\n"
        "  models/rvc/my_voice/my_voice.index  (optional)\n\n"
        "Then: pip install rvc-python\n"
        "Set VOICE_USE_RVC=true and VOICE_ENGINE=auto\n",
        encoding="utf-8",
    )
    print("done — add your speaker .pth under models/rvc/")


if __name__ == "__main__":
    main()
