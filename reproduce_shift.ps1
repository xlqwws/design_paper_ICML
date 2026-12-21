param(
    [string]$Python = 'D:\Users\xlq\Miniconda3\envs\pytorchgpu11.7\python.exe',
    [string]$Prior = (Join-Path (Split-Path $PSScriptRoot -Parent) 'runs\panel_20261210'),
    [string]$Destination = (Join-Path (Split-Path $PSScriptRoot -Parent) ('runs\shift_' + (Get-Date -Format yyyyMMdd_HHmmss)))
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Destination) { throw 'Choose a new destination.' }
$InputPanel = Join-Path $Destination 'panel'
function Invoke-ShiftStep {
    param([string]$Script, [string[]]$Options)
    & $Python -B -u (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE -ne 0) { throw "Experiment step failed $Script" }
}
Invoke-ShiftStep 'prepare_shift.py' @('--prior',(Join-Path $Prior 'panel'),'--out',$InputPanel)
$Common = @('--input',$InputPanel,'--out',$Destination)
Invoke-ShiftStep 'run_shift.py' $Common
Invoke-ShiftStep 'run_known_attack.py' $Common
Invoke-ShiftStep 'irregular_benchmark.py' @('--out',$Destination)
Invoke-ShiftStep 'diagnose_hoic.py' $Common
Invoke-ShiftStep 'reserve_hoic.py' $Common
Invoke-ShiftStep 'analyze_shift.py' @('--out',$Destination,'--prior',$Prior)
Invoke-ShiftStep 'ensemble_shift.py' $Common
Invoke-ShiftStep 'conditional_shift.py' $Common
Invoke-ShiftStep 'shift_timing.py' $Common
Invoke-ShiftStep 'validation_sensitivity.py' $Common
Invoke-ShiftStep 'audit_shift.py' $Common
Write-Output "Validated results $Destination"

