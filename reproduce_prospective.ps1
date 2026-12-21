param(
    [string]$Python = 'D:\Users\xlq\Miniconda3\envs\pytorchgpu11.7\python.exe',
    [string]$Dataset = 'D:\dataset',
    [string]$Prior = (Join-Path (Split-Path $PSScriptRoot -Parent) 'runs\shift_20261210'),
    [string]$Destination = (Join-Path (Split-Path $PSScriptRoot -Parent) ('runs\prospective_' + (Get-Date -Format yyyyMMdd_HHmmss)))
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Destination) { throw 'Choose a new destination.' }
$InputPanel = Join-Path $Destination 'panel'
function Invoke-ProspectiveStep {
    param([string]$Script, [string[]]$Options)
    & $Python -B -u (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE -ne 0) { throw "Experiment step failed $Script" }
}
$Common = @('--input',$InputPanel,'--out',$Destination)
Invoke-ProspectiveStep 'prepare_prospective.py' @('--root',$Dataset,'--out',$InputPanel,'--stage','source')
Invoke-ProspectiveStep 'run_prospective.py' ($Common + @('--stage','freeze'))
Invoke-ProspectiveStep 'flow_budget.py' ($Common + @('--stage','lock'))
Invoke-ProspectiveStep 'prepare_prospective.py' @('--root',$Dataset,'--out',$InputPanel,'--stage','evaluation')
Invoke-ProspectiveStep 'run_prospective.py' ($Common + @('--stage','commission'))
Invoke-ProspectiveStep 'run_prospective.py' ($Common + @('--stage','evaluate'))
Invoke-ProspectiveStep 'flow_budget.py' ($Common + @('--stage','evaluate'))
Invoke-ProspectiveStep 'iscx_normal_day.py' @('--root',(Join-Path $Dataset 'iscx2012'),'--out',$Destination)
Invoke-ProspectiveStep 'prospective_tail.py' $Common
Invoke-ProspectiveStep 'prospective_feedback.py' $Common
Invoke-ProspectiveStep 'prospective_flow_screen.py' ($Common + @('--root',(Join-Path $Dataset 'CSECICIDS2018'),'--prior-panel',(Join-Path $Prior 'panel'),'--prior-run',$Prior))
Invoke-ProspectiveStep 'audit_prospective.py' $Common
Write-Output "Verified results written to $Destination"

