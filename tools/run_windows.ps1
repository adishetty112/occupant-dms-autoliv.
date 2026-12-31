[CmdletBinding()]
param(
    [int]$CameraIndex = 1
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Project environment not found. Run: powershell -ExecutionPolicy Bypass -File .\tools\setup_windows.ps1"
}

Write-Host "[DMS] Using project Python: $VenvPython"
$env:DMS_CAMERA_INDEX = "$CameraIndex"
Write-Host "[DMS] RGB camera index: $env:DMS_CAMERA_INDEX"
Write-Host "[DMS] Starting the canonical dual-camera DMS application. Press Q to exit."

& $VenvPython (Join-Path $ProjectRoot "run_dms.py")
$ExitCode = $LASTEXITCODE

if ($ExitCode -ne 0) {
    throw "DMS exited with code $ExitCode."
}
