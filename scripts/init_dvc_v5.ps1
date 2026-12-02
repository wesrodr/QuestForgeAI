$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvDvc = Join-Path $ProjectRoot ".venv-dvc\Scripts\dvc.exe"
$RemotePath = [System.IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $ProjectRoot) "QuestForgeAI_DVC_Remote"))
$BackupPath = [System.IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $ProjectRoot) "QuestForgeAI_Backup_V4"))
$ProjectFull = [System.IO.Path]::GetFullPath($ProjectRoot).TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
$ProjectPrefix = $ProjectFull + [System.IO.Path]::DirectorySeparatorChar
$Branch = (& git -C $ProjectRoot branch --show-current).Trim()

if ($Branch -ne "v5-development") { throw "Run DVC initialization from v5-development, current branch is $Branch" }
$DvcConfig = Join-Path $ProjectRoot ".dvc\config"
$DvcInitialized = Test-Path -LiteralPath $DvcConfig
$SiteCachePath = Join-Path $ProjectRoot ".dvc\site-cache"
$env:DVC_SITE_CACHE_DIR = $SiteCachePath
if ($RemotePath -eq $BackupPath -or $RemotePath.StartsWith($ProjectPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "The DVC remote must be a sibling separate from the V4 backup and project"
}
if (-not (Test-Path -LiteralPath $RemotePath)) { New-Item -ItemType Directory -Path $RemotePath | Out-Null }
if (-not $DvcInitialized -and (Get-ChildItem -LiteralPath $RemotePath -Force | Measure-Object).Count -gt 0) {
    throw "DVC remote is not empty; refusing to use an existing directory: $RemotePath"
}
if (-not (Test-Path -LiteralPath $VenvDvc)) { throw "DVC environment missing; run scripts/prepare_dvc_env.ps1 first" }

if (-not $DvcInitialized) {
    & $VenvDvc --cd $ProjectRoot init
    if ($LASTEXITCODE -ne 0) { throw "DVC init failed" }
}
$ConfiguredSiteCache = (& $VenvDvc --cd $ProjectRoot config core.site_cache_dir 2>$null | Out-String).Trim()
if ($ConfiguredSiteCache -ne ".dvc/site-cache") {
    & $VenvDvc --cd $ProjectRoot config core.site_cache_dir ".dvc/site-cache"
    if ($LASTEXITCODE -ne 0) { throw "Could not set the project-local DVC site cache" }
}
$RemoteList = (& $VenvDvc --cd $ProjectRoot remote list 2>$null | Out-String)
if ($RemoteList -match "(?m)^v5_local\s+") {
    if ($RemoteList -notmatch [regex]::Escape($RemotePath)) { throw "v5_local already points elsewhere; refusing to overwrite it" }
} else {
    & $VenvDvc --cd $ProjectRoot remote add --default v5_local "../QuestForgeAI_DVC_Remote"
    if ($LASTEXITCODE -ne 0) { throw "DVC local remote configuration failed" }
}
& $VenvDvc --cd $ProjectRoot remote list
if ($LASTEXITCODE -ne 0) { throw "Could not read DVC remote configuration" }
Write-Output "DVC initialized on $Branch; local remote: $RemotePath"
