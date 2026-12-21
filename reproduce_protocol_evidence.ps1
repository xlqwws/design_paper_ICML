param(
    [string]$Python = 'D:/Users/xlq/Miniconda3/envs/pytorchgpu11.7/python.exe',
    [Parameter(Mandatory)][string]$Workspace,
    [Parameter(Mandatory)][string]$Destination,
    [string]$Previous = 'work/local_run'
)
$ErrorActionPreference = 'Stop'
$Destination = [System.IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath $Destination) { throw 'Choose a new destination.' }
$PreviousPythonPath = $env:PYTHONPATH
Push-Location -LiteralPath $Workspace
try {
    $env:PYTHONPATH = Join-Path (Split-Path $PSScriptRoot -Parent) 'src'
    $Data = Join-Path $Destination 'input'
    foreach ($Stage in @('medical','industrial')) {
        & $Python -B (Join-Path $PSScriptRoot 'prepare_protocol_evidence.py') --out $Data --stage $Stage
        if ($LASTEXITCODE) { throw "Preparation failed for $Stage" }
    }
    foreach ($Stage in @('fit','seal','evaluate')) {
        & $Python -B (Join-Path $PSScriptRoot 'run_protocol_evidence.py') --data $Data --out $Destination --previous $Previous --stage $Stage
        if ($LASTEXITCODE) { throw "Experiment failed during $Stage" }
    }
    & $Python -B (Join-Path $PSScriptRoot 'audit_protocol_evidence.py') --data $Data --out $Destination --previous $Previous
    if ($LASTEXITCODE) { throw 'Frozen result audit failed' }
    & $Python -B (Join-Path $PSScriptRoot 'replay_protocol_incumbent.py') --data $Data --out $Destination
    if ($LASTEXITCODE) { throw 'Incumbent replay failed' }
} finally {
    $env:PYTHONPATH = $PreviousPythonPath
    Pop-Location
}
