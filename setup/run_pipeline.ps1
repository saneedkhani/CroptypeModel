<#
The whole crop-type pipeline on a Windows GPU PC (same steps as setup/run_pipeline.sh). Every step skips or resumes
finished work: after an interruption run the same command again. Keep the PC from sleeping (INSTRUCTIONS.md).

  powershell -ExecutionPolicy Bypass -File setup\run_pipeline.ps1
  powershell -ExecutionPolicy Bypass -File setup\run_pipeline.ps1 -Models ltae,tempcnn
  powershell -ExecutionPolicy Bypass -File setup\run_pipeline.ps1 -SkipHpo -LoaoTop 2 -Rule best
#>
param(
  [string[]]$Models = @("ltae", "inceptiontime", "transformer", "msresnet", "tempcnn", "lstm"),
  [switch]$SkipHpo,
  [int]$LoaoTop = 3,
  [ValidateSet("lightest_tied", "best")][string]$Rule = "lightest_tied",
  [switch]$AllowCpu
)
$ErrorActionPreference = "Continue"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
New-Item -ItemType Directory -Force -Path (Join-Path $Repo "outputs\logs") | Out-Null
$Log = Join-Path $Repo ("outputs\logs\pipeline_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")
$VPy = Join-Path $Repo ".venv\Scripts\python.exe"
if (-not (Test-Path $VPy)) { throw "virtual environment missing - run setup\setup_env.ps1 first" }

function Write-Log([string]$Text) { Write-Host $Text; Add-Content -Path $Log -Value $Text -Encoding UTF8 }
function Invoke-Step {
  Write-Log ("`n===== " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss") + " | python " + ($args -join " "))
  & $VPy @args 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append | Out-Host
  if ($LASTEXITCODE -ne 0) { throw ("step failed (exit " + $LASTEXITCODE + "): python " + ($args -join " ")) }
}

if ($AllowCpu) { Invoke-Step setup\check_env.py --write } else { Invoke-Step setup\check_env.py --write --require-cuda }
Invoke-Step -m src.data.processing1 build
Invoke-Step -m src.data.processing2 build
Invoke-Step -m pytest
foreach ($m in $Models) { Invoke-Step -m src.code.train smoke --model $m }
foreach ($m in $Models) {
  if ($SkipHpo) {
    $run = $m + "_A_default"
    Invoke-Step -m src.code.train train --model $m
  } else {
    $run = $m + "_A_hpo"
    Invoke-Step -m src.code.hpo run --model $m --smoke
    Invoke-Step -m src.code.hpo run --model $m
    Invoke-Step -m src.code.train train --model $m --from-hpo
  }
  Invoke-Step -m src.code.validate --run $run
  Invoke-Step -m src.code.test testa --run $run
}
Invoke-Step -m src.code.test compare --rule $Rule
$top = ((& $VPy -c "import pandas as pd; r = pd.read_csv('outputs/logs/test/ranking.csv'); print(' '.join(r[r['packable']]['name'].head($LoaoTop)))") | Out-String).Trim()
foreach ($r in ($top -split " ")) { if ($r) { Invoke-Step -m src.code.test loao --run $r } }
Invoke-Step -m src.code.test compare --rule $Rule
$pick = ((& $VPy -c "import json; print(json.load(open('outputs/logs/test/production_pick.json'))['production_run'])") | Out-String).Trim()
Write-Log ("production pick: " + $pick)
Invoke-Step -m src.code.train final --from-run $pick
Invoke-Step -m src.code.validate --run ("final_" + $pick)
Invoke-Step -m src.code.inference package --run ("final_" + $pick) --metrics-run $pick
Write-Log ("`n===== done: outputs\model\production\croptype_model.zip | ranking: outputs\logs\test\ranking.md | log: " + $Log)
