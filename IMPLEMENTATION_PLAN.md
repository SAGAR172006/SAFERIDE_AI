# SafeRide AI — Implementation Plan (Phase 1 MVP)

> **Project:** Gestures Based Security Alert System Through Cameras  
> **Application:** SafeRide AI (Offline-First Windows 11 Desktop Application)  
> **Python Runtime:** Python 3.11.9 (isolated `.venv`)

---

## 1. Environment Findings (Verified)
- **OS:** Windows 11
- **Python 3.11:** `C:\Users\sagar\AppData\Local\Programs\Python\Python311\python.exe` (`Python 3.11.9`)
- **Camera:** `USB2.0 HD UVC WebCam` detected (`Status: OK`)
- **GPU Status:** `AMD Radeon(TM) Graphics` enumerated via WMI; `nvidia-smi` requires elevated/driver access in current shell context. Therefore, all live inference paths default to **CPU-safe execution** (`MediaPipe XNNPACK` + `ONNX Runtime CPUExecutionProvider` / PyTorch CPU), with optional automatic CUDA acceleration when `torch.cuda.is_available()` is `True`.

---

## 2. Milestones & Component Groupings

### Milestone 1 — Foundation
- Create isolated Python 3.11 `.venv`, install pinned compatible dependencies (`requirements.txt` + `requirements-training.txt`).
- Download official pretrained MediaPipe `hand_landmarker.task` (`float16` bundle) into `models/pretrained/`.
- Implement `app/core/config.py`, `app/core/logging_setup.py`, `app/core/types.py`, `app/core/event_bus.py`.
- Verify local webcam enumeration and frame capture with OpenCV (`CAP_DSHOW` / `CAP_MSMF`).

### Milestone 2 — Core Computer Vision
- Implement `app/core/camera.py` with bounded frame queue (drop stale frames), auto-reconnect, prolonged frame-loss detection, 480p/720p/1080p & 30/60 FPS support, and horizontal mirror toggle.
- Implement `app/ai/hand_tracker.py` wrapping `mediapipe.tasks.vision.HandLandmarker` (21 3D image + world landmarks, handedness, presence confidence).
- Implement `app/ai/identity_tracker.py` (IoU + centroid matching across frames with short occlusion tolerance so each hand keeps an independent ID).
- Implement `app/ai/feature_extractor.py` (wrist-centered + palm-scale + handedness-unified + palm-frame normalization, 15 finger flexion angles, thumb-tuck ratio, wrist motion/waving frequency).

### Milestone 3 — Emergency Gesture Recognition
- Implement `app/ai/state_machine.py` (Engine A): timestamp-driven FSM (`IDLE → PALM_DETECTED → THUMB_TUCKED → FINGERS_CLOSED → EMERGENCY_CONFIRMED → COOLDOWN`), normal static gesture recognition (`open_palm`, `closed_fist`, `thumbs_up`, `victory`, `pointing`), `casual_waving` vs experimental `repeated_waving`, `incomplete_sfh` rejection, and per-hand state isolation.
- Implement `app/ai/model_inference.py` (Engine B) and `app/ai/hybrid_classifier.py` supporting `rule_based`, `trained_model`, and `hybrid` modes with automatic fallback to Engine A if no valid model exists.

### Milestone 4 — Desktop Application (PySide6 + QSS)
- Implement dark-themed QSS design system (`app/ui/styles/dark_theme.qss`), `MainWindow`, 5 navigation pages (`Live Monitoring`, `Incident History`, `Dataset & Training`, `Analytics`, `Settings`), non-blocking emergency alert banner, and `QThread` monitoring worker (`app/workers/monitoring_worker.py`).

### Milestone 5 — Incident Management & SQLite Persistence
- Implement `app/database/connection.py` and `app/database/repositories.py` (SQLite schema for incidents, evaluation runs, and operational sessions).
- Implement `app/incidents/schemas.py` (including Phase-2-ready event payload contract) and `app/incidents/manager.py` (auto incidents, manual SOS, per-hand cooldown without blocking distinct new incidents, optional local sound alert, acknowledge/resolve/false-alarm, CSV export).

### Milestone 6 — Dataset Collection & PyTorch Training Pipeline
- Implement `data/dataset_registry.json` and `ml/datasets/registry.py`.
- Implement `ml/datasets/recorder.py`, `ml/datasets/splitter.py` (participant-disjoint splits preventing data leakage), `ml/datasets/sequence_dataset.py` (train-only landmark augmentation), `ml/architectures/temporal_models.py` (`GRU`, `LSTM`, `TCN`), `ml/training/trainer.py`, `ml/evaluation/evaluator.py`, and `ml/export/onnx_exporter.py`.
- Connect `app/workers/training_worker.py` and `Dataset & Training` UI page (countdown recording, preview/accept/reject, import/export, start/cancel training, live loss plot, model activation).

### Milestone 7 — Analytics, Evaluation & Optimization
- Implement `app/core/performance.py` (`psutil` CPU/RAM + optional GPU telemetry) and `Analytics` page separating **Live Operational Statistics** from **Offline Dataset Evaluation Results**.
- Run recorded-video regression (`scripts/evaluate_video.py`) and benchmark FPS, latency, and memory.

### Milestone 8 — Testing, Packaging & Documentation
- Implement and run comprehensive `pytest` suite (`tests/`).
- Implement `setup.ps1`, `run.ps1`, `build.ps1`, `README.md`, `docs/DEMO_GUIDE.md`, and `docs/TEST_REPORT.md` with actual observed test/benchmark results.
