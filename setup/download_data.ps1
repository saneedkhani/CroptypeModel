<#
Get the GeoCrop 2022 dataset (8 files train_aoi1..8.parquet, ~450 MB) into src\data\raw\ and inspect it (Windows).

  powershell -ExecutionPolicy Bypass -File setup\download_data.ps1                          download from Kaggle
  powershell -ExecutionPolicy Bypass -File setup\download_data.ps1 -FromDir E:\geocrop      copy the 8 parquet files instead
  powershell -ExecutionPolicy Bypass -File setup\download_data.ps1 -Dataset owner/slug -Force

Kaggle credentials (never commit them): the file C:\Users\<you>\.kaggle\access_token (new API token) or
C:\Users\<you>\.kaggle\kaggle.json (old key), or KAGGLE_API_TOKEN=... in the repository's .env file (copy .env.example).
#>
param(
  [string]$FromDir = "",
  [string]$Dataset = "",
  [switch]$Force
)
$ErrorActionPreference = "Continue"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$Raw = Join-Path $Repo "src\data\raw"
New-Item -ItemType Directory -Force -Path $Raw, (Join-Path $Repo "outputs\logs\data") | Out-Null
$Log = Join-Path $Repo ("outputs\logs\data\download_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")

function Write-Log([string]$Text) { Write-Host $Text; Add-Content -Path $Log -Value $Text -Encoding UTF8 }
function Invoke-Native {
  $exe = $args[0]; $rest = @(); if ($args.Count -gt 1) { $rest = $args[1..($args.Count - 1)] }
  Write-Log ("> " + $exe + " " + ($rest -join " "))
  & $exe @rest 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append | Out-Host
  if ($LASTEXITCODE -ne 0) { throw ("failed (exit " + $LASTEXITCODE + "): " + $exe) }
}
function Get-RawCount { @(Get-ChildItem -Path $Raw -Recurse -Filter "train_aoi*.parquet" -ErrorAction SilentlyContinue).Count }

$VPy = Join-Path $Repo ".venv\Scripts\python.exe"
if (-not (Test-Path $VPy)) { throw "virtual environment missing - run setup\setup_env.ps1 first" }
if (Test-Path (Join-Path $Repo ".env")) {
  Get-Content (Join-Path $Repo ".env") | ForEach-Object {
    if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$') {
      [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim('"'), "Process")
    }
  }
}
if (-not $Dataset) { if ($env:KAGGLE_DATASET) { $Dataset = $env:KAGGLE_DATASET } else { $Dataset = "saneedullah/geocrop-2022-dataset" } }

if ($FromDir) {
  Write-Log ("copying train_aoi*.parquet from " + $FromDir)
  Get-ChildItem -Path $FromDir -Recurse -Filter "train_aoi*.parquet" | Copy-Item -Destination $Raw -Force
} elseif ((Get-RawCount) -ge 8 -and -not $Force) {
  Write-Log ("the 8 parquet files are already in " + $Raw + " (-Force to download again)")
} else {
  Write-Log ("downloading Kaggle dataset " + $Dataset + " -> " + $Raw)
  $kg = Join-Path $Repo ".venv\Scripts\kaggle.exe"
  if (Test-Path $kg) { Invoke-Native $kg datasets download -d $Dataset -p $Raw --unzip }
  else { Invoke-Native $VPy -c "import sys; from kaggle.cli import main; sys.argv = ['kaggle'] + sys.argv[1:]; main()" datasets download -d $Dataset -p $Raw --unzip }
}
$n = Get-RawCount
Write-Log ("parquet files in " + $Raw + ": " + $n)
if ($n -lt 8) { throw "expected 8 train_aoiN.parquet files" }
Invoke-Native $VPy -m src.data.processing1 inspect
