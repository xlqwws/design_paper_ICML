param(
    [string]$Python = 'D:\Users\xlq\Miniconda3\envs\pytorchgpu11.7\python.exe',
    [string]$Sources,
    [string]$Dataset = 'D:\dataset\CSECICIDS2018',
    [string]$Destination = (Join-Path (Split-Path $PSScriptRoot -Parent) ('runs\external_budget_' + (Get-Date -Format yyyyMMdd_HHmmss)))
)
$ErrorActionPreference = 'Stop'
if (-not $Sources) { throw 'Provide a directory containing portmap.csv, udplag.csv and insdn.zip.' }
if (Test-Path -LiteralPath $Destination) { throw 'Choose a new destination.' }
$Project = Split-Path $PSScriptRoot -Parent
$Locked = Join-Path $Destination 'frozen'
$External = Join-Path $Destination 'external'
$Optimized = Join-Path $Destination 'optimized'
$Prepared = Join-Path $External 'prepared'
function Invoke-ExternalStep {
    param([string]$Script, [string[]]$Options)
    & $Python -B -u (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE -ne 0) { throw "Experiment step failed $Script" }
}
Invoke-ExternalStep 'freeze_flow_screen.py' @('--project',$Project,'--out',$Locked)
Invoke-ExternalStep 'external_flow_validation.py' @('--input',$Sources,'--lock',$Locked,'--out',$External)
Invoke-ExternalStep 'external_clock_sensitivity.py' @('--evaluation',$External,'--lock',$Locked,'--prior',(Join-Path $Project 'runs\prospective_20261210\hoic_flow_screen_scores.npz'))
Invoke-ExternalStep 'external_threshold_feedback.py' @('--external',$External,'--lock',$Locked)
$Common = @('--external',$Prepared,'--out',$Optimized)
Invoke-ExternalStep 'run_budget_vae.py' ($Common + @('--root',$Dataset,'--stage','lock'))
Invoke-ExternalStep 'run_budget_vae.py' ($Common + @('--root',$Dataset,'--stage','run'))
Invoke-ExternalStep 'close_external_calibration.py' $Common
Invoke-ExternalStep 'budget_classical.py' $Common
Invoke-ExternalStep 'oneclass_external.py' $Common
Invoke-ExternalStep 'budget_context_replay.py' $Common
Invoke-ExternalStep 'compare_budget_models.py' $Common
Invoke-ExternalStep 'audit_budget_validation.py' @('--external',$External,'--lock',$Locked,'--optimized',$Optimized)
Write-Output "Verified external results in $Destination"

