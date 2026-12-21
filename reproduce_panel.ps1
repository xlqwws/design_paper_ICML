param(
    [string]$Python = 'D:\Users\xlq\Miniconda3\envs\pytorchgpu11.7\python.exe',
    [string]$Dataset = 'D:\dataset',
    [string]$Destination = (Join-Path (Split-Path $PSScriptRoot -Parent) ('runs\replication_' + (Get-Date -Format yyyyMMdd_HHmmss)))
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Destination) { throw 'Use a new output directory to preserve completed jobs.' }
$Panel = Join-Path $Destination 'panel'
function Invoke-ResearchStep {
    param([string]$Script, [string[]]$Options)
    & $Python -B -u (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE -ne 0) { throw "Step failed $Script" }
}
Invoke-ResearchStep '..\tests\test_guarded.py' @()
Invoke-ResearchStep 'prepare_panel.py' @('--out',$Panel,'--root',$Dataset)
$Common = @('--panel',$Panel,'--out',$Destination)
Invoke-ResearchStep 'run_panel.py' ($Common + @('--mode','deep'))
Invoke-ResearchStep 'run_panel.py' ($Common + @('--mode','classical'))
Invoke-ResearchStep 'run_reference.py' $Common
Invoke-ResearchStep 'run_persistence.py' $Common
Invoke-ResearchStep 'analyze_panel.py' @('--out',$Destination)
Invoke-ResearchStep 'reserve.py' ($Common + @('--root',$Dataset))
Invoke-ResearchStep 'verify_panel.py' $Common
Invoke-ResearchStep 'export_detector.py' $Common
Write-Output "Validated panel written to $Destination"

