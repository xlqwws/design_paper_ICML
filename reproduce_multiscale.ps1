param(
    [string]$Python = 'D:\Users\xlq\Miniconda3\envs\pytorchgpu11.7\python.exe',
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Udp,
    [Parameter(Mandatory)][string]$Gicap,
    [Parameter(Mandatory)][string]$Destination
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Destination) { throw 'Choose a new destination.' }
$Project = Split-Path $PSScriptRoot -Parent
$previousPythonPath = $env:PYTHONPATH
function Invoke-Step {
    param([string]$Script, [string[]]$Options)
    & $Python -B -u (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE -ne 0) { throw "Experiment step failed $Script" }
}
try {
    $env:PYTHONPATH = Join-Path $Project 'src'
    $Prepared = Join-Path $Destination 'gicap'
    $Results = Join-Path $Destination 'results'
    $Common = @('--out',$Results,'--udp',$Udp,'--gicap',$Prepared)
    Invoke-Step 'prepare_gicap.py' @('--input',$Gicap,'--out',$Prepared)
    Invoke-Step 'run_multiscale.py' @('--source',$Source,'--out',$Results,'--stage','fit')
    Invoke-Step 'multiscale_fusion.py' $Common
    Invoke-Step 'run_multiscale.py' ($Common + @('--source',$Source,'--stage','eval'))
    Invoke-Step 'multiscale_fusion.py' $Common
    Invoke-Step 'compare_multiscale.py' $Common
    Invoke-Step 'diagnose_multiscale.py' $Common
    Invoke-Step 'full_icmp_multiscale.py' @('--out',$Results,'--gicap',$Prepared)
    Invoke-Step 'audit_multiscale.py' $Common
    Write-Output "Verified experiment in $Destination"
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
