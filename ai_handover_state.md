# AI Handover State
> Last updated: 2026-12-18 11:12

## Project Overview
SafeRide AI ("Gestures Based Security Alert System Through Cameras") — Local-first Windows 11 passenger safety & incident-management desktop platform. Phase 1 MVP (single-camera hand tracking + Signal for Help FSM + SQLite + PySide6) is complete; Phase 2A (Multi-Person Detection & Tracking) is approved and in progress.

## Tech Stack
- Python 3.11.9 (`.venv`), PySide6 6.8.3 (active UI for Phases 2A–2E; React+TS+Tauri in Phase 2F)
- OpenCV 4.11.0.86, MediaPipe 0.10.21 (`hand_landmarker.task`), NumPy 1.26.4
- PyTorch 2.5.1+cpu, ONNX 1.17.0, ONNX Runtime 1.20.1, scikit-learn 1.6.1, pandas 2.2.3
- SQLite (WAL mode), PyQtGraph 0.13.7, psutil 6.1.1, pytest 8.4.2, PyInstaller 6.22.3
- Node v24.11.0, npm 11.6.1, FFmpeg 9.0.2 installed globally

## Architecture
- Authoritative architecture reference: `info.md`
- Phase 1 baseline preserved in `app/` (`core/`, `ai/`, `incidents/`, `database/`, `ui/`, `workers/`) and `ml/`
- Phase 2A + Approved Evidence Update extends `app/` with `app/camera/`, `app/vision/`, `app/evidence/`, `app/location/`, optional `app/ai/gemini_assist.py`, and PySide6 `Evidence` tab (tiles + idle Leaflet/OSM map; manual `Dataset & Training` tab removed)

## Environment & Setup
- Setup: `.\setup.ps1` | Run: `.\run.ps1` | Test: `.\.venv\Scripts\python.exe -m pytest -v`
- **NVIDIA / CUDA NOTE (USER INSTRUCTION):** User intentionally disabled NVIDIA GPU for now (`nvidia-smi` fails permissions, `torch 2.5.1+cpu` installed). NVIDIA driver/GPU IS installed on the machine. **On future project relaunch when user re-enables NVIDIA, re-run CUDA/GPU verification (`nvidia-smi` and CUDA PyTorch test).** Until then, run CPU-first with ONNX/PyTorch CPU fallback.

## Current Work Focus
Phase 0 audit approved. Implementing Phase 2A (Multi-USB Camera Manager, YOLO Person Detection, ByteTrack/BoT-SORT Multi-Person Tracking, Per-Person Hand Tracking, Pose Evaluation, and Live Monitoring UI updates).

## Active Task Queue
- [x] Phase 0 — Repository Audit, Baseline Benchmark & Phase 2A Plan (Approved)
- [/] Phase 2A — Multi-Person Detection and Tracking (Implemented & Tested; awaiting user approval for Phase 2B)
- [ ] Phase 2B — Context-Aware AI Detection
- [ ] Phase 2C — Situation Awareness Engine
- [ ] Phase 2D — Incident Management, Operator Alerts & GPS
- [ ] Phase 2E — Local Evidence Management & Integrity
- [ ] Phase 2F — Desktop Control Center (FastAPI + React/TS + Tauri) & Training Workflow
- [ ] Phase 2G — Integration, Optimization & Validation

## Known Issues
- Laptop `USB2.0 HD UVC WebCam` emits 1-FPS black frames if forced to `1280x720`; `CameraService` auto-falls back to `640x480` (`~30 FPS`).
- NVIDIA GPU temporarily disabled by user; multi-person + pose benchmarks in Phase 2A initially reflect CPU execution on AMD Ryzen 7 7735HS and will be re-benchmarked when NVIDIA RTX 4050 CUDA is re-enabled.
- `rustc` / `cargo` not yet on PATH (needed later for Phase 2F Tauri packaging).

## Completed History
- 2026-12-18 — Monochrome UI/UX Redesign, `.env` Gemini key auto-loading (`app/core/env_loader.py`), real Windows OS device location (`GeoCoordinateWatcher`), and fixed Leaflet + self-location pin in `EvidencePage` (`30/30` pytest pass).
- 2026-12-18 — Phase 2A implemented & tested (`25/25` pytest pass; YOLO11n@416 `29.21 ms`, ByteTrack `1.15 ms`, BoT-SORT `1.56 ms`, RTMPose-t ONNX `8.02 ms`, MediaPipe crop `20.09 ms`, RAM `502.4 MB` on CPU). Awaiting user approval before Phase 2B.
- 2026-12-18 — Phase 0 Audit complete (`18/18` pytest pass, `29.63 FPS` live camera, `46.23 ms` pipeline, `117.7 MB` RAM); Phase 2A approved.
- 2026-12-09 — Built and verified full SafeRide AI Phase 1 MVP.
