# One-time environment setup for PAKGEO / Gap X3.
#
#   powershell -ExecutionPolicy Bypass -File setup_env.ps1            # create/update .venv
#   powershell -ExecutionPolicy Bypass -File setup_env.ps1 -Recreate  # wipe .venv and start over
#   powershell -ExecutionPolicy Bypass -File setup_env.ps1 -SkipOCR   # skip PaddleOCR (large)
#
# (or just double-click setup_env.bat)
#
# Creates .venv with Python 3.12 (3.11 fallback), installs CPU-only torch first
# (see docs/BUILD_EXE.md -- the CUDA build adds GBs the demo machine can't use),
# then requirements.txt, then runs forensics_engine/check_setup.py.
param([switch]$Recreate, [switch]$SkipOCR)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Step($msg) { Write-Host "`n=== $msg" -ForegroundColor Cyan }

function Invoke-Checked {
    & $args[0] $args[1..($args.Count - 1)]
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit $LASTEXITCODE): $($args -join ' ')" }
}

# --- 1. find a supported interpreter -------------------------------------------
Step "Looking for Python 3.12 / 3.11"
$pyVersion = $null
foreach ($v in "3.12", "3.11") {
    & py "-$v" -c "import sys" 2>$null
    if ($LASTEXITCODE -eq 0) { $pyVersion = $v; break }
}
if (-not $pyVersion) {
    Write-Host "Not found -- installing Python 3.12"
    & py install 3.12 2>$null
    if ($LASTEXITCODE -ne 0) {
        Invoke-Checked winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    }
    $pyVersion = "3.12"
}
Write-Host "Using Python $pyVersion"

# --- 2. virtual environment ------------------------------------------------------
if ($Recreate -and (Test-Path .venv)) {
    Step "Removing existing .venv"
    Remove-Item -Recurse -Force .venv
}
if (-not (Test-Path .venv\Scripts\python.exe)) {
    Step "Creating .venv"
    Invoke-Checked py "-$pyVersion" -m venv .venv
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Step "Upgrading pip"
Invoke-Checked $py -m pip install --upgrade pip wheel

# --- 3. packages -----------------------------------------------------------------
Step "Installing CPU-only torch + torchvision"
Invoke-Checked $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

Step "Installing requirements.txt"
if ($SkipOCR) {
    $req = Get-Content requirements.txt | Where-Object { $_ -notmatch '^\s*paddle' }
    $tmp = Join-Path $env:TEMP "pakgeo_requirements_noocr.txt"
    $req | Set-Content -Encoding utf8 $tmp
    Invoke-Checked $py -m pip install -r $tmp
} else {
    Invoke-Checked $py -m pip install -r requirements.txt
}

# --- 4. verify -------------------------------------------------------------------
Step "Verifying imports"
& $py check_env.py

Step "forensics_engine/check_setup.py"
& $py forensics_engine\check_setup.py

Write-Host "`nDone. Activate with:  .venv\Scripts\activate" -ForegroundColor Green
Write-Host "Then:                 python -m desktop   (or double-click run_app.bat)" -ForegroundColor Green
