param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$env:MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT = "1"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvRoot = Join-Path $ProjectRoot ".venv-mlflow"
$VenvPython = Join-Path $VenvRoot "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    & $Python -m venv $VenvRoot
    if ($LASTEXITCODE -ne 0) { throw "Não foi possível criar .venv-mlflow." }
}

& $VenvPython -m pip install -r (Join-Path $ProjectRoot "requirements-mlflow.txt")
if ($LASTEXITCODE -ne 0) { throw "Instalação de MLflow falhou." }

# The virtual environment owns MLflow and its dependencies. This .pth exposes
# the already installed user-site Torch/CUDA build without reinstalling or
# modifying it. Its path is discovered from the selected base interpreter.
$TorchSite = (& $Python -c "import site; print(site.getusersitepackages())").Trim()
if ($LASTEXITCODE -ne 0 -or -not $TorchSite) { throw "Não foi possível localizar o site-packages do Python base." }
$SitePackages = Join-Path $VenvRoot "Lib\site-packages"
$PthPath = Join-Path $SitePackages "questforge_existing_pytorch.pth"
$PthLine = "import site; site.addsitedir(r'$TorchSite')"
Set-Content -LiteralPath $PthPath -Value $PthLine -Encoding ascii

& $VenvPython -c "import mlflow, torch; print('MLflow', mlflow.__version__); print('PyTorch', torch.__version__); print('CUDA disponível:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw "Validação do ambiente separado falhou." }
