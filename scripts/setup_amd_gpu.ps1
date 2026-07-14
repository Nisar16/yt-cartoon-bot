# Bootstrap Python 3.11/3.12 venv with torch-directml for AMD Radeon on Windows.
# torch-directml does NOT support Python 3.13+ yet.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Venv = Join-Path $Root ".venv-amd"

Write-Host "Shorts bot - AMD GPU setup (DirectML)" -ForegroundColor Cyan
Write-Host "Project: $Root`n"

$pyFlag = $null
foreach ($ver in @("3.12", "3.11", "3.10")) {
    try {
        $candidate = & py "-$ver" -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $candidate) {
            $pyFlag = "-$ver"
            Write-Host "Using Python $ver : $candidate"
            break
        }
    } catch {}
}

if (-not $pyFlag) {
    Write-Host "ERROR: Python 3.10, 3.11, or 3.12 not found." -ForegroundColor Red
    Write-Host "Install from https://www.python.org/downloads/ then re-run this script."
    exit 1
}

if (Test-Path $Venv) {
    Write-Host "Removing old venv: $Venv"
    Remove-Item -Recurse -Force $Venv
}

Write-Host "Creating venv at $Venv ..."
& py $pyFlag -m venv $Venv
$pip = Join-Path $Venv "Scripts\pip.exe"
$python = Join-Path $Venv "Scripts\python.exe"

& $python -m pip install --upgrade pip
& $pip install torch-directml
& $pip install "opencv-python>=4.8.0,<5.0.0" numpy tensorflow huggingface_hub mediapipe

Write-Host "`nVerifying DirectML ..."
$verifyScript = Join-Path $Root "scripts\_verify_directml.py"
@"
import sys
sys.path.insert(0, r"$Root")
from utils.torch_device import describe_torch_device, get_torch_device
print("Device:", describe_torch_device())
print("Handle:", get_torch_device())
"@ | Set-Content -Path $verifyScript -Encoding UTF8
& $python $verifyScript
Remove-Item $verifyScript -ErrorAction SilentlyContinue

Write-Host "`nDone. Activate and run previews with:" -ForegroundColor Green
Write-Host "  cd `"$Root`""
Write-Host "  .\.venv-amd\Scripts\Activate.ps1"
Write-Host "  python scripts/test_cartoon_preview.py"
