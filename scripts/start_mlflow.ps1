param([switch]$Foreground)

$ErrorActionPreference = "Stop"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$env:MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT = "1"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv-mlflow\Scripts\python.exe"
$DataRoot = Join-Path $ProjectRoot "mlflow_data"
$ArtifactRoot = Join-Path $DataRoot "artifacts"
New-Item -ItemType Directory -Force -Path $ArtifactRoot | Out-Null
$DbPath = (Join-Path $DataRoot "mlflow.db").Replace("\", "/")
$ArtifactPath = $ArtifactRoot.Replace("\", "/")
$DbUri = "sqlite:///$DbPath"
$ArtifactUri = "file:///$ArtifactPath"
$Arguments = @("-m", "mlflow", "server", "--backend-store-uri", $DbUri,
    "--default-artifact-root", $ArtifactUri, "--host", "127.0.0.1", "--port", "5000", "--workers", "1")

try {
    Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:5000/health" -TimeoutSec 2 | Out-Null
    Write-Output "MLflow UI already running: http://127.0.0.1:5000"
    exit 0
} catch { }

if ($Foreground) {
    & $Python @Arguments
    exit $LASTEXITCODE
}

$Stdout = Join-Path $DataRoot "server.stdout.log"
$Stderr = Join-Path $DataRoot "server.stderr.log"
$Process = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $ProjectRoot `
    -WindowStyle Hidden -PassThru -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
$Healthy = $false
for ($Attempt = 0; $Attempt -lt 30; $Attempt++) {
    Start-Sleep -Seconds 1
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:5000/health" -TimeoutSec 2 | Out-Null
        $Healthy = $true
        break
    } catch {
        if ($Process.HasExited) { break }
    }
}
if (-not $Healthy) { throw "MLflow server did not become healthy. See $Stderr" }
Write-Output "MLflow UI: http://127.0.0.1:5000 (PID $($Process.Id))"
