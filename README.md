# yt-cartoon-bot

Convert YouTube videos into cartoon-style shorts using deep learning stylization (AnimeGANv2, White-box, Pro cartoon, and more).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For AMD/Intel GPU on Windows (DirectML):

```powershell
.\scripts\setup_amd_gpu.ps1
```

Copy `.env.example` to `.env` and add API keys if you use metadata generation (Groq / OpenRouter).

Place YouTube OAuth credentials as `client_secret.json` locally (not committed to git).

## Run

```bash
python main_controller.py
```

Add video URLs to `shorts.txt` or use the queue in `queue/`.

## Test a short clip

```bash
python scripts/test_short_clip.py --backend animegan2 --seconds 5 --start 228
```

## Project layout

- `workers/` — download, transcribe, highlight detection, cartoon engines, face enhance
- `config/settings.py` — paths and backend options
- `weights/` — AnimeGAN model weights
- `storage/` — downloads, outputs, transcripts (gitignored except structure)
