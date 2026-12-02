param(
    [string]$Python = "C:\Python314\python.exe"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv-dvc\Scripts\python.exe"
$Requirements = Join-Path $ProjectRoot "requirements-dvc.txt"

if (-not (Test-Path -LiteralPath $Python)) { throw "Python interpreter not found: $Python" }
if (-not (Test-Path -LiteralPath $VenvPython)) {
    & $Python -m venv (Join-Path $ProjectRoot ".venv-dvc")
    if ($LASTEXITCODE -ne 0) { throw "Could not create .venv-dvc" }
}

& $VenvPython -m pip install -r $Requirements
if ($LASTEXITCODE -ne 0) { throw "DVC installation failed" }
& $VenvPython -c "import sys, dvc; print('Python', sys.version.split()[0]); print('DVC', dvc.__version__)"
if ($LASTEXITCODE -ne 0) { throw "DVC environment validation failed" }
