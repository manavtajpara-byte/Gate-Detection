# SAUVC 2027 — Windows-Based Virtual AUV Autonomy Lab

100% Windows 11 native simulation, perception, control, and autonomy lab for the SAUVC 2027 qualification round (gate detection, alignment, traversal, 180° turn, reacquisition, return).

No WSL2, Ubuntu, or Docker required.

## Target Hardware
- Windows 11 (Home Single Language)
- NVIDIA GeForce RTX 3050 6GB Laptop GPU
- 16 GB RAM
- Python 3.13.15

## Quick Start (PowerShell)
```powershell
cd SAUVC_GATE_AUTONOMY
.\scripts\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
.\scripts\start_lab.ps1
```

## Development Phases
- [x] Phase 1: Windows environment setup & dependency verification
- [ ] Phase 2: Swimming-pool simulation & gate model
- [ ] Phase 3: AUV model & 6-DOF physics
- [ ] Phase 4: Virtual camera
- [ ] Phase 5: Gate detection & synthetic dataset generation
- [ ] Phase 6: Gate position estimation
- [ ] Phase 7: PID & thruster control
- [ ] Phase 8: Autonomous gate traversal
- [ ] Phase 9: 180-degree turn & return
- [ ] Phase 10: Dashboard & diagnostics (Three.js + Chart.js + FastAPI)
- [ ] Phase 11: Repeated qualification simulation trials (100+ trials)
- [ ] Phase 12: Jetson Orin Nano & Pixhawk 2.4.8 deployment preparation
