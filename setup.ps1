param([switch]$SkipInstall)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}
$projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not $SkipInstall) {
    & $projectPython -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
& $projectPython scripts/validate_foundation.py
if ($LASTEXITCODE -ne 0) { throw 'Foundation validation failed.' }
Write-Host 'Foundation ready. See README.md for local OCR and speech model prerequisites.'
