param(
    [string]$Python = 'D:/Users/xlq/Miniconda3/envs/pytorchgpu11.7/python.exe',
    [Parameter(Mandatory)][string]$Workspace,
    [Parameter(Mandatory)][string]$Destination,
    [string]$Manifest = 'work/anchor_strict_manifest.json',
    [string]$PrototypeRun = 'work/anchor_strict_run'
)
$ErrorActionPreference = 'Stop'
$Destination = [System.IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath $Destination) { throw 'Choose a new output directory.' }
$Previous = $env:PYTHONPATH
Push-Location -LiteralPath $Workspace
try {
    $env:PYTHONPATH = Join-Path (Split-Path $PSScriptRoot -Parent) 'src'
    foreach ($stage in @('fit','seal','evaluate')) {
        & $Python -B -u (Join-Path $PSScriptRoot 'run_local_residual.py') --manifest $Manifest --base $PrototypeRun --out $Destination --stage $stage
        if ($LASTEXITCODE -ne 0) { throw "Local residual step failed $stage" }
    }
    & $Python -B -u (Join-Path $PSScriptRoot 'audit_local_residual.py') --out $Destination
    if ($LASTEXITCODE -ne 0) { throw 'Local residual audit failed' }
} finally {
    $env:PYTHONPATH = $Previous
    Pop-Location
}
