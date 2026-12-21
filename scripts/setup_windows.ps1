# SAUVC 2027 Windows Virtual AUV Autonomy Lab — Setup Script
# Usage: .\scripts\setup_windows.ps1

$ErrorActionPreference = "Stop"
Write-Host "=== SAUVC 2027 Windows Setup ===" -ForegroundColor Cyan

# 1. Windows version
$os = Get-CimInstance Win32_OperatingSystem
Write-Host "[1/11] OS: $($os.Caption) ($($os.Version))"

# 2. Python installation
$pyVer = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "Python is not installed or not in PATH."
}
Write-Host "[2/11] Python: $pyVer"

# 3. NVIDIA GPU check
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpu = nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    Write-Host "[3/11] GPU: $gpu"
} else {
    Write-Host "[3/11] GPU: nvidia-smi not found (CPU mode)" -ForegroundColor Yellow
}

# 4. RAM & Disk space
$ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)
$diskGB = [math]::Round((Get-PSDrive C).Free / 1GB, 2)
Write-Host "[4/11] RAM: $ramGB GB | Free Disk (C:): $diskGB GB"

# 5. Create virtual environment
if (-not (Test-Path ".venv")) {
    Write-Host "[5/11] Creating .venv..."
    python -m venv .venv
} else {
    Write-Host "[5/11] .venv already exists."
}

$venvPy = ".\.venv\Scripts\python.exe"
$venvPip = ".\.venv\Scripts\pip.exe"

# 6. Install dependencies
Write-Host "[6/11] Upgrading pip and installing requirements.txt..."
& $venvPy -m pip install --upgrade pip
& $venvPip install -r requirements.txt

# 7. Verify PyTorch (optional CUDA check)
Write-Host "[7/11] Checking PyTorch..."
& $venvPy -c "import importlib.util; print('torch installed:', importlib.util.find_spec('torch') is not None)"

# 8. Verify OpenCV
Write-Host "[8/11] Checking OpenCV..."
& $venvPy -c "import cv2; print('OpenCV version:', cv2.__version__)"

# 9. Verify simulation & backend core stack
Write-Host "[9/11] Checking NumPy, SciPy, FastAPI, Uvicorn..."
& $venvPy -c "import numpy, scipy, fastapi, uvicorn, pydantic, yaml; print('Core stack OK')"

# 10. Ensure required directories exist
$dirs = @(
    "simulation/worlds","simulation/models","simulation/physics","simulation/rendering","simulation/camera","simulation/configuration",
    "perception","navigation","control","sensors",
    "dataset/generator","dataset/images","dataset/annotations","dataset/training","dataset/validation","dataset/testing",
    "training","backend","frontend/css","frontend/js","diagnostics","configuration","tests","scripts"
)
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
Write-Host "[10/11] Directories verified ($($dirs.Count) folders)."

# 11. Generate setup report
$report = @{
    timestamp = (Get-Date).ToString("o")
    os = "$($os.Caption) $($os.Version)"
    python = "$pyVer"
    ram_gb = $ramGB
    free_disk_gb = $diskGB
    venv = ".venv"
    simulation_backend = "Custom 6-DOF NumPy/SciPy + Three.js 3D Web Visualization"
} | ConvertTo-Json -Depth 3
Set-Content -Path "diagnostics/setup_report.json" -Value $report -Encoding UTF8
Write-Host "[11/11] Setup report saved to diagnostics/setup_report.json" -ForegroundColor Green
Write-Host "Setup complete! Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Cyan
