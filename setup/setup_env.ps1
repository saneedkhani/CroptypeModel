<#
Create the Python environment for GeoCrop crop-type training (Windows PowerShell 5.1 or PowerShell 7).

  powershell -ExecutionPolicy Bypass -File setup\setup_env.ps1                    CUDA build chosen from the driver
  powershell -ExecutionPolicy Bypass -File setup\setup_env.ps1 -TorchCuda cu126   force a wheel (cu118 cu121 cu124 cu126 cu128 cpu)
  powershell -ExecutionPolicy Bypass -File setup\setup_env.ps1 -Python C:\Python312\python.exe
  powershell -ExecutionPolicy Bypass -File setup\setup_env.ps1 -ForceTorch        reinstall PyTorch

Writes outputs\logs\setup\setup_env_<time>.log and outputs\logs\setup\env_report.json. Safe to run again.
#>
param(
  [string]$TorchCuda = "auto",
  [string]$Python = "",
  [string]$VenvDir = "",
  [switch]$ForceTorch
)
$ErrorActionPreference = "Continue"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
New-Item -ItemType Directory -Force -Path (Join-Path $Repo "outputs\logs\setup") | Out-Null
$Log = Join-Path $Repo ("outputs\logs\setup\setup_env_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")

function Write-Log([string]$Text) { Write-Host $Text; Add-Content -Path $Log -Value $Text -Encoding UTF8 }
function Invoke-Native {
  # run a program, show + log its output, stop on a non-zero exit code
  $exe = $args[0]; $rest = @(); if ($args.Count -gt 1) { $rest = $args[1..($args.Count - 1)] }
  Write-Log ("> " + $exe + " " + ($rest -join " "))
  & $exe @rest 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append | Out-Host
  if ($LASTEXITCODE -ne 0) { throw ("failed (exit " + $LASTEXITCODE + "): " + $exe + " " + ($rest -join " ")) }
}
function Test-Python([string[]]$Cmd) {
  $exe = $Cmd[0]; $rest = @(); if ($Cmd.Length -gt 1) { $rest = $Cmd[1..($Cmd.Length - 1)] }
  if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { return $false }
  $global:LASTEXITCODE = 1
  $null = & $exe @rest -c "import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)" 2>&1
  return ($LASTEXITCODE -eq 0)
}

Write-Log ("== GeoCrop crop-type environment setup | repo: " + $Repo + " | log: " + $Log)
$candidates = @()
if ($Python) { $candidates += , @($Python) }
$candidates += , @("py", "-3.12")
$candidates += , @("py", "-3.11")
$candidates += , @("py", "-3.10")
$candidates += , @("python")
$py = $null
foreach ($c in $candidates) { if (Test-Python $c) { $py = $c; break } }
if (-not $py) { throw "Python 3.10-3.13 not found (3.12 recommended). Install it from python.org or pass -Python C:\path\python.exe" }
Write-Log ("python: " + ($py -join " "))
if (-not $VenvDir) { $VenvDir = Join-Path $Repo ".venv" }
if (-not (Test-Path $VenvDir)) {
  $pyExe = $py[0]; $pyArgs = @(); if ($py.Length -gt 1) { $pyArgs = $py[1..($py.Length - 1)] }
  Invoke-Native $pyExe @pyArgs -m venv $VenvDir
  Write-Log ("created virtual environment: " + $VenvDir)
} else { Write-Log ("using existing virtual environment: " + $VenvDir) }
$VPy = Join-Path $VenvDir "Scripts\python.exe"
Invoke-Native $VPy -m pip install --upgrade pip wheel

if ($TorchCuda -eq "auto") { $TorchCuda = ((& $VPy setup\torch_index.py) | Out-String).Trim() }
Write-Log ("PyTorch wheel: " + $TorchCuda)
$haveTorch = $false
try {
  $null = & $VPy -c "import torch, sys; sys.exit(0 if ('$TorchCuda' == 'cpu' or torch.cuda.is_available()) else 1)" 2>&1
  $haveTorch = ($LASTEXITCODE -eq 0)
} catch { $haveTorch = $false }
if ($haveTorch -and -not $ForceTorch) {
  Write-Log ("PyTorch already installed: " + ((& $VPy -c "import torch; print(torch.__version__, 'CUDA', torch.version.cuda)") | Out-String).Trim())
} else {
  $null = & $VPy -m pip uninstall -y torch 2>&1
  Invoke-Native $VPy -m pip install torch --index-url ("https://download.pytorch.org/whl/" + $TorchCuda)
}
Invoke-Native $VPy -m pip install -r requirements.txt
Invoke-Native $VPy setup\check_env.py --write
Write-Log "== setup finished. Activate the environment in new shells with:  .\.venv\Scripts\Activate.ps1"
