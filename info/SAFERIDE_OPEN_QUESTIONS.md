# SafeRide AI — Open Questions & Unresolved Items

> Items below could not be verified from static inspection or read-only checks and require user action, hardware re-enabling, or future implementation.

---

## 1. Hardware & Environment Unknowns
1. **NVIDIA RTX 4050 CUDA Performance:** The NVIDIA GPU is currently disabled by user instruction (`torch 2.5.1+cpu`, `CUDA: False`). Actual CUDA latency/VRAM for `yolo11n.pt`, `yolo11n-pose.pt`, and `RTMPose-t` is **Not verified**.
2. **Multi-USB Camera Physical Contention:** Only 1 integrated webcam (`USB2.0 HD UVC WebCam`) was referenced in prior logs. Simultaneous capture with 2+ physical USB webcams (USB controller bandwidth, DSHOW enumeration order, sequential `MonitoringWorker` loop FPS) is **Not verified**.
3. **Windows Location Hardware Accuracy:** `GeoCoordinateWatcher` is implemented and unit-tested on string fixtures, but live accuracy/latency on a moving vehicle (Wi-Fi/IP triangulation vs hardware GNSS) is **Not verified**.
4. **Rust/Tauri Toolchain:** `rustc` and `cargo` are not on `PATH` (noted in `ai_handover_state.md`), blocking Phase 2F Tauri builds until installed.

## 2. AI / ML & Dataset Unknowns
5. **Real-World Detection Accuracy & False Alarms/Hour:** Zero external datasets (`PoliTo SFH`, `Kaggle SFH`, `HaGRID`, `IPN Hand`, `NVGesture`) are downloaded, and `evaluation_runs` in `data/saferide_ai.db` has `0` rows. Real-world Precision, Recall, F1, mAP, IDF1/HOTA, and `FA/h` are **Not verified**.
6. **Custom Trained Model Weights:** `models/checkpoints/` and `models/exported/` do not exist. Engine B (`TrainedGestureModel`) and `HYBRID` mode have never been evaluated on real human recordings.
7. **Dataset Collection UI Removal:** `Dataset & Training` tab was removed in favor of `EvidencePage`, leaving `TrainingWorker` (`app/workers/training_worker.py`) and `MonitoringWorker.start_recording()` with no UI entry point. It is **unresolved** how users are expected to collect/train new `.npz` samples until Phase 2F.
8. **Pose Estimation Usage:** `PoseEstimator` (`RTMPose-t` / `YOLO11n-pose`) is implemented and renders skeletons, but `pose_backend` defaults to `"disabled"` and no Phase 2B logic consumes `PoseObservation`. Also, `RTMPose` relies on a remote OpenMMLab URL (`pose_estimator.py:63`) if not already cached locally.

## 3. Security, Data & Packaging Unknowns
9. **Gemini Live API Verification:** `GeminiVisionAssistant` is implemented and `.env` loading works, but no live API call was executed during this audit (per Audit Rule 13/15).
10. **PyInstaller Executable (`build.ps1`):** `build.ps1` exists and `PyInstaller 6.22.3` is installed, but `dist/SafeRideAI/SafeRideAI.exe` has not been built or tested on a clean Windows machine. Also, `build.ps1` does not bundle `rtmlib`/ONNX pose caches or `QWebEngineView` Leaflet offline assets (Leaflet CSS/JS are loaded from `https://unpkg.com`).
11. **Database Orphan Records:** `evidence_records.incident_id` lacks a SQL `FOREIGN KEY` constraint; purging/deleting incidents in `SettingsPage` does not remove corresponding `evidence_records` or `SafeRide_Data/Evidence/` files.
12. **5-Second Verification Target:** `gesture_sequence_window_sec` is `3.0s` (configurable `1.0–10.0s`), so FSM completion occurs within `3.0s` in synthetic tests, but end-to-end physical human gesture-to-alert latency under multi-person load is **Not verified**.
