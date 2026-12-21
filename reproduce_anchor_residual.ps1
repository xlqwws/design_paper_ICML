param(
    [string]$Python = 'D:/Users/xlq/Miniconda3/envs/pytorchgpu11.7/python.exe',
    [Parameter(Mandatory)][string]$Workspace,
    [Parameter(Mandatory)][string]$Manifest,
    [Parameter(Mandatory)][string]$Destination,
    [string]$Industrial,
    [string]$Fragment,
    [string[]]$IndustrialCalibration
)
$ErrorActionPreference = 'Stop'
$Destination = [System.IO.Path]::GetFullPath($Destination)
$Manifest = [System.IO.Path]::GetFullPath($Manifest)
if (Test-Path -LiteralPath $Destination) { throw 'Choose a new destination.' }
if ($Industrial) { $Industrial = [System.IO.Path]::GetFullPath($Industrial) }
if ($Fragment) { $Fragment = [System.IO.Path]::GetFullPath($Fragment) }
$IndustrialCalibration = @($IndustrialCalibration | ForEach-Object { [System.IO.Path]::GetFullPath($_) })
$Previous = $env:PYTHONPATH
function Invoke-Step {
    param([string]$Script,[string[]]$Options)
    & $Python -B -u (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE -ne 0) { throw "Experiment step failed $Script" }
}
Push-Location -LiteralPath $Workspace
try {
    $env:PYTHONPATH = Join-Path (Split-Path $PSScriptRoot -Parent) 'src'
    foreach ($stage in @('fit','seal','evaluate')) {
        Invoke-Step run_anchor_residual.py @('--manifest',$Manifest,'--out',$Destination,'--stage',$stage)
    }
    if ($Industrial) {
        $main = Join-Path $Destination 'industrial'
        $extra = @()
        if ($IndustrialCalibration.Count) { $extra = @('--calibration') + $IndustrialCalibration }
        $base = @('--manifest',$Manifest,'--run',$Destination)
        Invoke-Step evaluate_anchor_site.py ($base + @('--target',$Industrial,'--out',$main) + $extra)
        if ($Fragment) {
            Invoke-Step evaluate_anchor_site.py ($base + @('--target',$Fragment,'--site','iiot_fragment',
                '--out',(Join-Path $Destination 'fragment'),'--reuse-seal',(Join-Path $main 'frozen_site.json')) + $extra)
        }
    }
} finally {
    $env:PYTHONPATH = $Previous
    Pop-Location
}
