<#
  Starts VisionAssist and opens it in your browser.
      Set-ExecutionPolicy -Scope Process Bypass
      .\run.ps1
  Stop with Ctrl+C. The model needs roughly 10-30 seconds to load; the page shows its progress.
#>
param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$py = '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { Write-Host 'Not set up yet - run .\setup.ps1 first.' -ForegroundColor Yellow; exit 1 }

# Read HOST / PORT from .env (defaults 127.0.0.1:8000)
$hostName = '127.0.0.1'; $port = '8000'
if (Test-Path '.env') {
    foreach ($line in Get-Content '.env') {
        if ($line -match '^\s*HOST\s*=\s*(\S+)') { $hostName = $Matches[1] }
        if ($line -match '^\s*PORT\s*=\s*(\d+)') { $port = $Matches[1] }
    }
}
$url = "http://${hostName}:${port}"

if (-not $NoBrowser) {
    # open the browser as soon as the server answers (the model keeps loading in the background)
    Start-Job -ArgumentList $url -ScriptBlock {
        param($u)
        for ($i = 0; $i -lt 120; $i++) {
            try { Invoke-WebRequest "$u/api/status" -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process $u; break }
            catch { Start-Sleep -Milliseconds 500 }
        }
    } | Out-Null
}

Write-Host "VisionAssist -> $url   (Ctrl+C to stop)" -ForegroundColor Green
& $py -m uvicorn app.main:app --host $hostName --port $port
