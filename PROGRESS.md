# SafeRide AI — Development Progress

> Tracks Phase 1 milestones, verification runs, known issues, and next actions.

## Milestone Status

- [x] **Environment Inspection:** Located Python 3.11.9 (`AppData\Local\Programs\Python\Python311\python.exe`), `USB2.0 HD UVC WebCam` (`OK`), and Git 2.55.
- [x] **Milestone 1 — Foundation:** Created `.venv`, installed pinned runtime & training dependencies (`requirements.txt`, `requirements-training.txt`), downloaded `models/pretrained/hand_landmarker.task` (7.82 MB), implemented config, logging, typed schemas, and event bus.
- [x] **Milestone 2 — Core Computer Vision:** Implemented `CameraService` (DSHOW/MSMF, bounded queue, reconnect, 720p dummy-stream auto-fallback), `HandTracker` (MediaPipe Tasks), `HandIdentityTracker`, and invariant `FeatureExtractor` (86-dim vector).
- [x] **Milestone 3 — Emergency Gesture Recognition:** Implemented timestamped 3-stage `GestureStateMachine` (Engine A), normal/incomplete/experimental-waving classes, per-hand state isolation, cooldown, `TrainedGestureModel` (Engine B), and `HybridGestureClassifier`.
- [x] **Milestone 4 — Desktop Application:** Built dark QSS theme, `SafeRideMainWindow`, 5 navigation pages (`Live Monitoring`, `Incident History`, `Dataset & Training`, `Analytics`, `Settings`), non-blocking `EmergencyAlertBanner`, and `QThread` workers.
- [x] **Milestone 5 — Incident Management:** Implemented SQLite (`incidents`, `evaluation_runs`, `operational_sessions`), `IncidentManager`, manual SOS, acknowledge/resolve/false-alarm, and CSV export.
- [x] **Milestone 6 — Dataset & Training:** Implemented `DatasetRegistry` (`data/dataset_registry.json`), countdown sample recorder, participant-disjoint `split_by_participant`, `GestureGRU`/`GestureLSTM`/`GestureTCN`, calibration, evaluator, and ONNX export + parity verification.
- [x] **Milestone 7 — Analytics & Optimization:** Implemented `PerformanceMonitor` (`psutil`), separated Live Operational Telemetry vs Offline Evaluation UI, and fixed the `USB2.0 HD UVC WebCam` 720p 1-FPS black-frame hardware quirk (`640×480 @ 30.28 FPS` verified).
- [x] **Milestone 8 — Testing & Packaging:** All `18 / 18` `pytest` tests passed, live webcam + MediaPipe benchmark (`25.23 ms` avg latency, `117.2 MB` RAM), `evaluate_video.py` regression smoke test, GUI launch test, `setup.ps1`, `run.ps1`, `build.ps1`, `DEMO_GUIDE.md`, and `TEST_REPORT.md` completed.

## Remaining Manual Verification & Next Actions
1. Record consented human participant samples (`Signal for Help`, `Normal`, `Incomplete`) across `3+` anonymized participants (`P01..P15`) via the **Dataset & Training** tab (or import `PoliTo SFH` / `Kaggle SFH`).
2. Train `GRU`/`TCN` on real collected human data and evaluate real-world `F1-score` and `False Alarms per Hour`.
3. Optionally run `.\build.ps1` to generate `dist\SafeRideAI\SafeRideAI.exe` when ready to distribute.
