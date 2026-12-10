$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$bundled = Join-Path $PSScriptRoot '.runtime-packages'
if (Test-Path -LiteralPath $bundled) { $env:PYTHONPATH = $bundled }
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot '.runtime'
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $venvPython) { & $venvPython server.py }
else { python server.py }
