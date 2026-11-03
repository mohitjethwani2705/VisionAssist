<#
  VisionAssist - one-time setup for Windows (PowerShell 5.1 or 7)

  Run from this folder:
      Set-ExecutionPolicy -Scope Process Bypass
      .\setup.ps1

  What it does
    1. installs uv (if missing)              - a small Python manager, no admin rights needed
    2. uv python install 3.10                - Python 3.10, side by side with your 3.12/3.13
    3. creates .venv with Python 3.10
    4. clones https://github.com/apple/ml-fastvlm and installs it editable (pip install -e)
    5. installs the pinned dependencies (CPU PyTorch)
    6. downloads the llava-fastvithd_0.5b_stage3 checkpoint (about 1.2 GB) from Apple
    7. writes .env

  Re-running is safe: finished steps are skipped.
#>
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

function Step($t) { Write-Host "`n== $t" -ForegroundColor Cyan }
function Has($c)  { [bool](Get-Command $c -ErrorAction SilentlyContinue) }

# 1. uv ---------------------------------------------------------------------
Step '1/7  uv'
if (-not (Has 'uv')) {
    Write-Host 'Installing uv...'
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
    if (-not (Has 'uv')) { throw 'uv was installed but is not on PATH yet. Close this window, open a new PowerShell and run .\setup.ps1 again.' }
}
uv --version

# 2 + 3. Python 3.10 + venv ---------------------------------------------------
Step '2/7  uv python install 3.10'
uv python install 3.10
Step '3/7  virtual environment (.venv, Python 3.10)'
if (-not (Test-Path '.venv\Scripts\python.exe')) { uv venv --python 3.10 .venv }
$py = (Resolve-Path '.venv\Scripts\python.exe').Path
& $py --version

# 4. ml-fastvlm ---------------------------------------------------------------
Step '4/7  apple/ml-fastvlm'
if (-not (Test-Path 'ml-fastvlm\llava')) {
    if (Has 'git') {
        git clone --depth 1 https://github.com/apple/ml-fastvlm.git ml-fastvlm
    } else {
        Write-Host 'git not found - downloading the repository as a zip instead.'
        Invoke-WebRequest https://github.com/apple/ml-fastvlm/archive/refs/heads/main.zip -OutFile ml-fastvlm.zip
        Expand-Archive ml-fastvlm.zip -DestinationPath . -Force
        Rename-Item 'ml-fastvlm-main' 'ml-fastvlm'
        Remove-Item ml-fastvlm.zip
    }
} else { Write-Host 'already present' }

# 5. dependencies --------------------------------------------------------------
Step '5/7  Python packages (several minutes the first time)'
uv pip install --python $py -r requirements.txt
# --no-deps: ml-fastvlm's own pyproject also pins training/demo extras (gradio, deepspeed,
# coremltools, bitsandbytes) that are not needed for inference and fail to build on Windows.
uv pip install --python $py --no-deps -e ml-fastvlm

# 6. checkpoint ----------------------------------------------------------------
Step '6/7  FastVLM checkpoint'
$ckpt = 'checkpoints\llava-fastvithd_0.5b_stage3'
if (-not (Test-Path "$ckpt\config.json")) {
    New-Item -ItemType Directory -Force checkpoints | Out-Null
    $zip = 'checkpoints\llava-fastvithd_0.5b_stage3.zip'
    Write-Host 'Downloading ~1.2 GB from Apple (ml-site.cdn-apple.com)...'
    Invoke-WebRequest 'https://ml-site.cdn-apple.com/datasets/fastvlm/llava-fastvithd_0.5b_stage3.zip' -OutFile $zip
    Expand-Archive $zip -DestinationPath checkpoints -Force
    Remove-Item $zip
    Remove-Item 'checkpoints\__MACOSX' -Recurse -Force -ErrorAction SilentlyContinue
    if (-not (Test-Path "$ckpt\config.json")) { throw "Checkpoint not found in $ckpt after extraction." }
} else { Write-Host 'already present' }

# 7. .env ---------------------------------------------------------------------
Step '7/7  .env'
if (-not (Test-Path '.env')) { Copy-Item '.env.example' '.env'; Write-Host 'created .env' } else { Write-Host '.env already exists' }

Write-Host "`nSetup finished. Start the app with:  .\run.ps1" -ForegroundColor Green
