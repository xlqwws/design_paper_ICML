param(
    [string]$Python = 'D:\Users\xlq\Miniconda3\envs\pytorchgpu11.7\python.exe',
    [Parameter(Mandatory)][string]$Distribution,
    [Parameter(Mandatory)][string]$UdpSources,
    [Parameter(Mandatory)][string[]]$PrismMembers,
    [Parameter(Mandatory)][string]$Destination,
    [string]$Aci,
    [switch]$PartialPrism
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Destination) { throw 'Choose a new destination.' }
$Prev = $env:PYTHONPATH
function Invoke-Step {
    param([string]$Script,[string[]]$Options)
    & $Python -B -u (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE -ne 0) { throw "Experiment step failed $Script" }
}
try {
    $env:PYTHONPATH = Join-Path (Split-Path $PSScriptRoot -Parent) 'src'
    $Source = Join-Path $Destination 'source'
    $Base = Join-Path $Destination 'base'
    $Stable = Join-Path $Destination 'stable'
    $Prism = Join-Path $Destination 'prism'
    $Holdout = Join-Path $Destination 'holdout'
    $Prep = @('--out',$Prism,'--input') + $PrismMembers
    if ($PartialPrism) { $Prep += '--allow-partial' }
    Invoke-Step prepare_prism_tail.py $Prep
    Invoke-Step prepare_tail_sources.py @('--raw',$UdpSources,'--out',$Source)
    $Common = @('--data',$Distribution,'--source',$Source)
    foreach ($Stage in @('fit','lock','test')) {
        Invoke-Step run_tail_rank.py ($Common + @('--out',$Base,'--stage',$Stage))
    }
    Invoke-Step fit_tail_stability.py ($Common + @('--base',$Base,'--out',$Stable))
    $Outer = @('--external',(Join-Path $Prism 'iomt.npz'),'--out',$Holdout)
    if ($Aci) { $Outer += @('--aci',$Aci) }
    Invoke-Step evaluate_tail_holdout.py ($Common + $Outer + @('--base',$Base,'--stable',$Stable))
    Invoke-Step audit_tail_holdout.py ($Outer + @('--data',$Distribution))
    Invoke-Step tail_calibration_sensitivity.py ($Common + @('--base',$Base,'--external',(Join-Path $Prism 'iomt.npz'),
        '--outer',$Holdout,'--out',(Join-Path $Destination 'two_family_calibration')))
} finally {
    $env:PYTHONPATH = $Prev
}
