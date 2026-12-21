# Launch SAUVC 2027 Windows Virtual AUV Autonomy Lab
# Usage: .\scripts\start_lab.ps1

$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
Write-Host "Starting SAUVC 2027 Virtual AUV Lab at http://127.0.0.1:8000 ..." -ForegroundColor Cyan
& $py -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
