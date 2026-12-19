# AI Handover State
> Last updated: 2026-12-18 11:12

## Project Overview
SafeRide AI ("Gestures Based Security Alert System Through Cameras") — Local-first Windows 11 passenger safety & incident-management desktop platform. Phase 1 MVP (single-camera hand tracking + Signal for Help FSM + SQLite + PySide6) is complete; Phase 2A (Multi-Person Detection & Tracking) is approved and in progress.

## Tech Stack
- Python 3.11.9 (`.venv`), PySide6 6.8.3 (active UI for Phases 2A–2E; React+TS+Tauri in Phase 2F)
- OpenCV 4.11.0.86, MediaPipe 0.10.21 (`hand_landmarker.task`), NumPy 1.26.4
- PyTorch 2.5.1+cu124 (CUDA enabled, RTX 4050), ONNX 1.17.0, ONNX Runtime 1.20.1, scikit-learn 1.6.1, pandas 2.2.3
- SQLite (WAL mode), PyQtGraph 0.13.7, psutil 6.1.1, pytest 8.4.2, PyInstaller 6.22.3
- Node v24.11.0, npm 11.6.1, FFmpeg 9.0.2 installed globally

## Architecture
- Authoritative architecture reference: `info.md`
- Phase 1 baseline preserved in `app/` (`core/`, `ai/`, `incidents/`, `database/`, `ui/`, `workers/`) and `ml/`
- Phase 2A + Approved Evidence Update extends `app/` with `app/camera/`, `app/vision/`, `app/evidence/`, `app/location/`, optional `app/ai/gemini_assist.py`, and PySide6 `Evidence` tab (tiles + idle Leaflet/OSM map; manual `Dataset & Training` tab removed)

## Environment & Setup
- Setup: `.\setup.ps1` | Run: `.\run.ps1` | Test: `.\.venv\Scripts\python.exe -m pytest -v`
- **NVIDIA / CUDA NOTE:** NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB VRAM, Driver 621.24, CUDA 13.5) is active with `torch 2.5.1+cu124` (`YOLO11n@416`: `14.78 ms` / `67.6 FPS` on GPU `device: 0`). `onnxruntime` remains CPU (`1.20.1`) for MediaPipe/RTMPose.

## Current Work Focus
Phase 0 audit approved. Implementing Phase 2A (Multi-USB Camera Manager, YOLO Person Detection, ByteTrack/BoT-SORT Multi-Person Tracking, Per-Person Hand Tracking, Pose Evaluation, and Live Monitoring UI updates).

## Active Task Queue
- [x] Phase 0 — Repository Audit, Baseline Benchmark & Phase 2A Plan (Approved)
- [/] Phase 2A — Multi-Person Detection and Tracking (Implemented & Tested; awaiting user approval for Phase 2B)
- [x] Phase 2B — Option A Whole-Body 133-kpt (`RTMW-m`), EmotiEffLib Facial Distress, Surroundings/Restraint Engine & Async Set-of-Mark VLM Auto-Ack (`35/35` pytest pass)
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
- 2026-12-19 — Implemented Option A + Phase 2B (`scripts/download_option_a_models.py`, `rtmw_wholebody` 133-kpt + anatomical tethering, `app/vision/face_distress.py`, `app/vision/surroundings_analyzer.py`, `app/ai/vlm_verifier.py` with `>=4.0s` deterministic fallback, `KIDNAPPING_RESTRAINT_SUSPECTED` auto-ack & SHA-256 immutable evidence hardening; `35/35` pytest pass).
- 2026-12-18 — Implemented `design/stitch_saferide_ai_monochrome_redesign/` across Phases 1–4 (with `rollback-pre-design` git tag & `_rollback/pre_design_snapshot.zip`), plus 1080p tracking/Stage 2 feedback fixes.
- 2026-12-18 — Monochrome UI/UX Redesign, `.env` Gemini key auto-loading (`app/core/env_loader.py`), real Windows OS device location (`GeoCoordinateWatcher`), and fixed Leaflet + self-location pin in `EvidencePage` (`30/30` pytest pass).
- 2026-12-18 — Phase 2A implemented & tested (`25/25` pytest pass; YOLO11n@416 `29.21 ms`, ByteTrack `1.15 ms`, BoT-SORT `1.56 ms`, RTMPose-t ONNX `8.02 ms`, MediaPipe crop `20.09 ms`, RAM `502.4 MB` on CPU). Awaiting user approval before Phase 2B.
- 2026-12-18 — Phase 0 Audit complete (`18/18` pytest pass, `29.63 FPS` live camera, `46.23 ms` pipeline, `117.7 MB` RAM); Phase 2A approved.
- 2026-12-09 — Built and verified full SafeRide AI Phase 1 MVP.
