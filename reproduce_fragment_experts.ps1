param(
    [string]$Python = 'D:/Users/xlq/Miniconda3/envs/pytorchgpu11.7/python.exe',
    [Parameter(Mandatory)][string]$Workspace,
    [Parameter(Mandatory)][string]$Destination
)
$ErrorActionPreference = 'Stop'
$Destination = [System.IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath $Destination) { throw 'Choose a new experiment destination.' }
$Prior = $env:PYTHONPATH
function Invoke-Step {
    param([string]$Script,[string[]]$Options)
    & $Python -B (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE) { throw "Step failed $Script" }
}
Push-Location -LiteralPath $Workspace
try {
    $env:PYTHONPATH = Join-Path (Split-Path $PSScriptRoot -Parent) 'src'
    $Data = Join-Path $Destination 'data'
    foreach ($stage in @('industry','medical','consumer-cal')) {
        Invoke-Step 'prepare_fragment_experts.py' @('--stage',$stage,'--out',$Data)
    }
    Invoke-Step 'prepare_fragment_experts.py' @('--stage','consumer','--out',$Data,
        '--consumer','work/new_frag_direct','work/new_frag_more')
    $Common = @('--data',$Data,'--out',$Destination)
    foreach ($stage in @('fit','seal','evaluate')) {
        Invoke-Step 'run_fragment_experts.py' ($Common + @('--stage',$stage))
    }
    Invoke-Step 'audit_fragment_experts.py' $Common
    Invoke-Step 'probe_fragment_context.py' $Common
} finally {
    $env:PYTHONPATH = $Prior
    Pop-Location
}
