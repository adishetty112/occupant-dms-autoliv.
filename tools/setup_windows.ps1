[CmdletBinding()]
param(
    [switch]$SkipModelDownload
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

Write-Host "[DMS] Project: $ProjectRoot"
Write-Host "[DMS] Checking Python 3.11..."

& py -3.11 --version
if ($LASTEXITCODE -ne 0) {
    throw "Python 3.11 is required. Install Python 3.11 and reopen VS Code."
}

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "[DMS] Creating project-local .venv..."
    & py -3.11 -m venv (Join-Path $ProjectRoot ".venv")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create .venv."
    }
}

Write-Host "[DMS] Installing compatible runtime dependencies..."
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

& $VenvPython -m pip install -r (Join-Path $ProjectRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Runtime dependency installation failed." }

$ModelPath = Join-Path $ProjectRoot "models\face_attrib_net.onnx"
if (-not $SkipModelDownload -and -not (Test-Path $ModelPath)) {
    Write-Host "[DMS] Downloading and verifying FaceAttribNet weights..."
    & $VenvPython (Join-Path $ProjectRoot "tools\download_face_attribute_model.py")
    if ($LASTEXITCODE -ne 0) { throw "FaceAttribNet download or checksum verification failed." }
}

Write-Host "[DMS] Verifying runtime imports..."
& $VenvPython -c "import cv2, mediapipe, numpy, scipy, torch, torchvision, ultralytics, onnxruntime; print('RUNTIME IMPORTS OK'); print('OpenCV:', cv2.__version__); print('MediaPipe:', mediapipe.__version__); print('NumPy:', numpy.__version__); print('PyTorch:', torch.__version__)"
if ($LASTEXITCODE -ne 0) {
    throw "Runtime import verification failed. Do not launch DMS until this is fixed."
}

Write-Host ""
Write-Host "[DMS] Setup completed."
Write-Host "[DMS] Run: powershell -ExecutionPolicy Bypass -File .\tools\run_windows.ps1"
