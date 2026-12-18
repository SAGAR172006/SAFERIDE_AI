# SafeRide AI — Gestures Based Security Alert System Through Cameras (Phase 1 MVP)

Offline-first Windows 11 desktop application built with **Python 3.11**, **PySide6**, **OpenCV**, **MediaPipe Hand Landmarker**, **PyTorch**, **ONNX Runtime**, and **SQLite** to detect passenger distress hand gestures (*Canadian Signal for Help*) in real time while filtering normal hand movements and incomplete sequences.

> **Disclaimer:** Any detected gesture is treated strictly as a *potential distress signal* for local demonstration and verification—never definitive evidence of danger, and Phase 1 does not contact real emergency services.

## Quick Start (Windows 11 PowerShell)

```powershell
# 1. Create Python 3.11 .venv, install dependencies, and download MediaPipe HandLandmarker
.\setup.ps1

# 2. Launch SafeRide AI
.\run.ps1
```

## Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Build Standalone Windows Executable
```powershell
.\build.ps1
```

## Architecture & Docs
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [DESIGN.md](DESIGN.md)
- [PROGRESS.md](PROGRESS.md)
- [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md)
- [docs/TEST_REPORT.md](docs/TEST_REPORT.md)
