param(
    [string]$Python = 'D:\Users\xlq\Miniconda3\envs\pytorchgpu11.7\python.exe',
    [string]$Source = 'D:\dataset\CSECICIDS2018',
    [Parameter(Mandatory)][string]$Udp,
    [Parameter(Mandatory)][string]$Aci,
    [Parameter(Mandatory)][string]$Destination
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Destination) { throw 'Choose a new output destination.' }
$PreviousPath = $env:PYTHONPATH
function Invoke-Step {
    param([string]$Script,[string[]]$Options)
    & $Python -B -u (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE -ne 0) { throw "Experiment step failed $Script" }
}
try {
    $env:PYTHONPATH = Join-Path (Split-Path $PSScriptRoot -Parent) 'src'
    $Prepared = Join-Path $Destination 'cic'
    $External = Join-Path $Destination 'aci'
    $Run = Join-Path $Destination 'results'
    $Main = @('--data',$Prepared,'--out',$Run)
    $WithAci = $Main + @('--external',$External)
    Invoke-Step 'prepare_distribution.py' @('--root',$Source,'--udp',$Udp,'--out',$Prepared)
    Invoke-Step 'prepare_aci_distribution.py' @('--input',$Aci,'--out',$External)
    Invoke-Step 'run_distribution.py' ($Main + @('--stage','fit'))
    Invoke-Step 'run_distribution.py' ($Main + @('--stage','dev'))
    Invoke-Step 'run_distribution.py' ($WithAci + @('--stage','external'))
    Invoke-Step 'check_distribution.py' $WithAci
} finally {
    $env:PYTHONPATH = $PreviousPath
}
