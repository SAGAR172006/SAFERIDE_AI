# SafeRide AI — Implementation Status & Gap Analysis

> **Status Legend:** `Complete and verified` | `Implemented, not verified` | `Partially implemented` | `Placeholder` | `Not implemented` | `Blocked` | `Unknown`

---

## 1. Subsystem Implementation Matrix

| Subsystem | Planned Requirement (`info.md` / `IMPLEMENTATION_PLAN.md`) | Actual Implementation | Evidence / File | Status | Missing Work | Priority |
|---|---|---|---|---|---|---|
| **Single/Multi-USB Camera Capture** | 1..N USB cameras, DSHOW/MSMF, bounded queue, reconnect, 480p fallback | `CameraService` + `CameraManager` + `discover_usb_cameras` | `app/core/camera.py`, `app/camera/camera_manager.py`, `app/camera/usb_discovery.py` | **Complete and verified** (1 cam); **Implemented, not verified** (2+ physical cams) | Physical 2-USB camera stress test | High |
| **Frame Quality & Preprocessing** | Luma/blur check, CLAHE low-light copy preserving raw frame | `FramePreprocessor` | `app/vision/preprocessing.py` | **Complete and verified** | None | Low |
| **YOLO Person Detection** | Lightweight YOLO person detector (`yolo11n.pt`) | `PersonDetector` (COCO class 0) | `app/vision/person_detector.py` | **Complete and verified** (CPU) | CUDA GPU verification | High |
| **Multi-Person Tracking** | ByteTrack / BoT-SORT, <=5 tracks, `OBSERVED`/`PREDICTED`/`LOST` | `MultiPersonTracker` (Kalman + Hungarian + HSV hist) | `app/vision/multi_person_tracker.py` | **Complete and verified** (synthetic/unit); **Not verified** (live 5-person) | Live 2-5 person crossing/occlusion test | High |
| **Hand Landmark & Identity** | MediaPipe 21-point 3D landmarks + per-hand ID | `HandTracker` + `HandIdentityTracker` | `app/ai/hand_tracker.py`, `app/ai/identity_tracker.py` | **Complete and verified** | Multi-person live crop accuracy test | Medium |
| **Signal for Help FSM (Engine A)** | 3-stage FSM + normal/incomplete/waving rejection | `GestureStateMachine` + `FeatureExtractor` | `app/ai/state_machine.py`, `app/ai/feature_extractor.py` | **Complete and verified** (synthetic); **Not verified** (human dataset F1/FA-h) | Human participant evaluation | Critical |
| **Trained Temporal Models (Engine B)** | GRU/LSTM/TCN + ONNX export + real human weights | `ml/` pipeline + `TrainedGestureModel` | `ml/training/trainer.py`, `app/ai/model_inference.py` | **Partially implemented** | **No trained weights exist**; `Dataset & Training` UI tab removed | High |
| **Whole-Body Pose Estimation** | RTMPose / YOLO-pose + posture/fall/restraint analysis | `PoseEstimator` renders skeleton only | `app/vision/pose_estimator.py`, `app/ui/components/video_widget.py` | **Partially implemented** | Posture/fall/movement/restraint rules (Phase 2B) | High |
| **Face & Contextual Cues (Phase 2B)** | Face visibility, mouth obstruction, wrist restraint, abnormal posture | Not present | — | **Not implemented** | Entire Phase 2B module | High |
| **Situation Awareness & Adaptive Scheduler (Phase 2C)** | Multi-cue fusion, <=5s verification, CPU/GPU/VRAM adaptive scheduling | Only single-hand `HybridGestureClassifier` + passive `PerformanceMonitor` | `app/ai/hybrid_classifier.py`, `app/core/performance.py` | **Not implemented** (multi-cue fusion & scheduler) | Phase 2B cues + Phase 2C engine & scheduler | High |
| **Incident Management & Alerts** | Local incidents, Manual SOS, cooldown, sound, ack/resolve/false alarm | `IncidentManager` + `IncidentHistoryPage` + `EmergencyAlertBanner` | `app/incidents/manager.py`, `app/ui/pages/incident_history_page.py` | **Complete and verified** | External dispatch / SMS / email (intentionally deferred) | Medium |
| **GPS / Location & Leaflet Map** | Windows OS location + GNSS/manual interface + Leaflet/OSM map | `LocationService` (`GeoCoordinateWatcher`) + `EvidencePage` Leaflet | `app/location/gps_provider.py`, `app/ui/pages/evidence_page.py` | **Complete and verified** | USB serial NMEA GNSS parser; offline map tiles | Medium |
| **Evidence Capture & SHA-256** | Immediate frame save, `manifest.json`, SHA-256 verify, 2s incoming | `LocalEvidenceStore` + `EvidenceRepository` | `app/evidence/storage.py`, `app/database/repositories.py` | **Complete and verified** | Video clip pre/post buffer | Medium |
| **Encryption & Tamper-Evident Audit (Phase 2E)** | AES-256-GCM encryption, Ed25519 signing, hash-chained audit log | Only SHA-256 hash in JSON/SQLite | `app/evidence/storage.py` | **Not implemented** | Phase 2E cryptography & hash-chained log | Medium |
| **PySide6 Desktop UI (5 Tabs)** | Monochrome UI: Live, History, Evidence, Analytics, Settings | `SafeRideMainWindow` + 5 pages | `app/ui/main_window.py`, `app/ui/pages/*.py` | **Complete and verified** | None for Phase 2A scope | Low |
| **FastAPI + React/TS + Tauri (Phase 2F)** | FastAPI backend, React/TS UI, Tauri desktop wrapper | Not present (`rustc`/`cargo` not on PATH) | — | **Not implemented** | Entire Phase 2F stack | Low (deferred) |
| **Optional Gemini Vision Assist** | `.env` key auto-load, post-incident context analysis | `GeminiVisionAssistant` + `env_loader.py` | `app/ai/gemini_assist.py`, `app/core/env_loader.py` | **Implemented, not verified** (live API call not tested in audit) | Live API test with valid key | Low |
| **PyInstaller Packaging (`build.ps1`)** | Standalone `.exe` bundle | `build.ps1` exists; `dist/` not built | `build.ps1` | **Implemented, not verified** | Run `.\build.ps1` and test `.exe` | Low |

---

## 2. Documentation vs. Actual Implementation Contradictions

1. **`PROGRESS.md` & `IMPLEMENTATION_PLAN.md` vs. `app/ui/main_window.py`:** Both root docs list `Dataset & Training` as one of the 5 navigation tabs. In reality, `Dataset & Training` was **removed** and replaced by `Evidence` (`EvidencePage`), and `TrainingWorker` (`app/workers/training_worker.py`) is currently **orphaned** (not instantiated anywhere in `app/ui/`).
2. **`configs/user_config.json` vs. `configs/default_config.json`:** `user_config.json` requests `1280x720 @ 60 FPS`, while `default_config.json` sets `640x480 @ 30 FPS`. On the laptop's `USB2.0 HD UVC WebCam`, `CameraService._open_capture()` catches the 1-FPS black-frame 720p bug and auto-falls back to `640x480`.
3. **`info.md` vs. Codebase:** `info.md` describes the full Phase 2B–2G target architecture (FastAPI, React/Tauri, AES-256-GCM, Ed25519, face/restraint cues, adaptive scheduler, rolling video clips). None of Phases 2B–2G are implemented yet; the active system is **Phase 1 + Phase 2A + Evidence/Location Update** on PySide6.
4. **Recording Hooks in `MonitoringWorker`:** `MonitoringWorker` still retains `start_recording()` / `_maybe_append_recording()` / `recording_finished` (`monitoring_worker.py:210-256, 543-570`), which have no UI caller after the `Dataset & Training` tab was removed.
5. **Database Foreign Keys:** `EvidenceRepository` references `incident_id`, but `SCHEMA_SQL` defines no `FOREIGN KEY` constraint, so `SettingsPage._delete_all_incidents()` clears `incidents` without clearing `evidence_records`.
6. **Sample Count vs. Registry:** `data/dataset_registry.json` lists 10 datasets, all `not_downloaded` except `Custom SafeRide AI Dataset` (`local_collection_ready`), which has no collected `.npz` samples in `data/collected/`.

---

## 3. Critical Blockers & Recommended Next Order

- **Critical Blocker 1 (Hardware):** NVIDIA GPU is disabled in the current environment (`torch 2.5.1+cpu`). Multi-person CPU latency (~7.6 FPS estimated for 5 people without pose) cannot meet 15–30 FPS multi-camera targets without CUDA or adaptive scheduling.
- **Critical Blocker 2 (Data):** Zero real-world Signal for Help / negative benchmark datasets are downloaded or collected (`evaluation_runs` table has `0` rows). Real-world accuracy, precision, recall, F1, and False Alarms/Hour are **unmeasured**.
- **Recommended Implementation Order:** (1) Re-enable CUDA & re-benchmark Phase 2A -> (2) Collect/import real evaluation video dataset & measure Engine A baseline -> (3) Phase 2B (pose/face/context cues) -> (4) Phase 2C (Situation Awareness Engine + Adaptive Scheduler) -> (5) Phase 2E (AES-256-GCM + Ed25519) -> (6) Phase 2F (FastAPI + React + Tauri).
