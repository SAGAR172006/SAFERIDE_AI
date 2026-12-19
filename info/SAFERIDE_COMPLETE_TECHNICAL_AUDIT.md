# SafeRide AI — Complete Technical Audit & Engineering Dossier

> **Project Name:** SafeRide AI (*"Gestures Based Security Alert System Through Cameras"*)
> **Repository Root:** `c:\mini-project-5th`
> **Reported UI Version:** `2.0-dev` (`app/ui/main_window.py:163`), Phase 1 MVP + Phase 2A (Multi-Person Detection & Tracking) + Evidence/Location Update
> **Audit Date:** 2026-12-18
> **Audit Method:** Full source code inspection, dependency/runtime inspection (`.venv` Python `3.11.9`), read-only SQLite inspection (`data/saferide_ai.db`), and automated test execution (`pytest -v`: **30/30 PASSED**). Zero source files were modified.

---

## Chapter 1: Project Overview and Problem Statement

SafeRide AI is a local-first Windows 11 desktop passenger-safety monitoring application designed to detect the **Canadian Signal for Help** (a 3-stage hand distress gesture: open palm -> thumb tucked across palm -> four fingers closed over thumb) via USB cameras, track up to 5 people per camera, capture tamper-evident local evidence with SHA-256 digests and device location, and log incidents in SQLite for operator review.

**Core Design Constraints Observed in Code:**
- **Local-First & Offline-Capable:** All real-time computer vision inference runs locally (`main_window.py:164`). Network access is only used optionally for OpenStreetMap/Esri map tiles (`QWebEngineView`) and user-triggered `GeminiVisionAssistant` context analysis (`app/ai/gemini_assist.py`).
- **Distress Cue Framing:** Both `README.md:5` and `main_window.py:165` explicitly state that detected gestures are *potential distress cues* requiring human verification, not definitive proof of danger, and no external emergency dispatch is connected.

---

## Chapter 2: Existing System and Limitations

1. **Single-Process PySide6 Architecture:** UI, camera management, AI inference, and SQLite repositories run in one Python process (`main.py`), with `MonitoringWorker(QThread)` running cameras and inference sequentially (`app/workers/monitoring_worker.py:383-507`).
2. **CPU-Only Execution in Current Environment:** `torch 2.5.1+cpu` is installed (`CUDA: False`), and `onnxruntime 1.20.1` exposes `['AzureExecutionProvider', 'CPUExecutionProvider']`. Multi-person 5-track inference on CPU drops to `~7.6 FPS` (`130.8 ms`) without pose (`docs/TESTING_REPORT.md:36`).
3. **No Real-World Trained Weights:** `models/checkpoints/` and `models/exported/` do not exist. Only Engine A (`GestureStateMachine` rule-based FSM) is operational on real video; Engine B (`TrainedGestureModel`) has only been tested on synthetic fixtures.
4. **No Phase 2B–2F Features:** Body posture/fall/restraint rules, face/mouth obstruction analysis, multi-cue Situation Awareness Engine, adaptive CPU/GPU scheduler, AES-256-GCM/Ed25519 evidence cryptography, and FastAPI/React/Tauri Control Center (`info.md`) are **not implemented**.
5. **Orphaned Training Hooks:** Replacing the `Dataset & Training` tab with `EvidencePage` left `TrainingWorker` (`app/workers/training_worker.py`) and `MonitoringWorker.start_recording()` without a UI trigger.

---

## Chapter 3: Proposed System (Target vs. Implemented Scope)

| Phase | Target Scope (`info.md` / `ai_handover_state.md`) | Actual State |
|---|---|---|
| **Phase 1 MVP** | Single camera, MediaPipe 21-point hand tracking, 86-dim features, 3-stage FSM, SQLite, PySide6 UI, ML training pipeline | **Implemented & Verified** (except `Dataset & Training` tab later replaced by `Evidence`) |
| **Phase 2A + Evidence Update** | Multi-USB `CameraManager`, CLAHE preprocessing, `YOLO11n` person detection, `ByteTrack`/`BoT-SORT` (`<=5` tracks), per-person cropped hand FSM, optional `RTMPose`/`YOLO-pose`, `SafeRide_Data/` evidence + 2s incoming, `GeoCoordinateWatcher`, Leaflet map, `.env` Gemini | **Implemented & Unit-Tested** (30/30 pytest); multi-cam & 5-person live human tests pending |
| **Phases 2B–2G** | Context cues (restraint/mouth/fall), Situation Awareness Engine (`<=5s`), Adaptive Scheduler, AES-256-GCM + Ed25519, FastAPI + React + Tauri | **Planned / Not Implemented** |

---

## Chapter 4: System Architecture & Repository Inventory

### 4.1 Project File Inventory

| File / Directory | Purpose | Main Responsibilities | Status | Connected Components |
|---|---|---|---|---|
| `main.py` | Entry point | Logging, `.env` load, QSS theme, `ConfigManager`, `DatabaseManager`, `SafeRideMainWindow` | Implemented & Verified | `app/core/`, `app/database/`, `app/ui/` |
| `app/core/config.py` | Configuration | `AppConfig` dataclass, validation, `default_config.json` + `user_config.json` merge | Implemented & Verified | All subsystems |
| `app/core/types.py` | Data contracts | Enums & dataclasses (`MonitoringSnapshot`, `PersonTrack`, `HandFeatures`, etc.) | Implemented & Verified | `ai/`, `vision/`, `workers/`, `ui/` |
| `app/core/event_bus.py` | Signal bus | Qt `Signal` definitions + unused `subscribe_phase2` hook | Implemented & Verified | `MonitoringWorker`, `SafeRideMainWindow` |
| `app/core/camera.py` | Single-cam capture | `CameraService` thread, `CAP_DSHOW`/`MSMF`, 480p fallback, bounded deque (`maxlen=2`), reconnect | Implemented & Verified | `CameraManager` |
| `app/core/env_loader.py` | `.env` management | Zero-dep `parse_dotenv`, `load_dotenv_file`, `save_env_key` | Implemented & Verified | `main.py`, `SettingsPage`, `GeminiVisionAssistant` |
| `app/core/performance.py` | Telemetry | `psutil` CPU/RAM + `torch.cuda` check + rolling FPS/latency | Implemented & Verified | `MonitoringWorker`, `AnalyticsPage` |
| `app/camera/` | Multi-cam management | `CameraManager` (`CAM_01..`), `discover_usb_cameras` (skips active indices) | Implemented (1-cam verified) | `MonitoringWorker`, `SafeRideMainWindow` |
| `app/vision/` | Phase 2A CV pipeline | `FramePreprocessor`, `PersonDetector` (`yolo11n.pt`), `MultiPersonTracker`, `PoseEstimator`, `MultiPersonVisionPipeline` | Implemented & Tested | `MonitoringWorker`, `VideoFeedWidget` |
| `app/ai/` | Hand & Gesture AI | `HandTracker`, `HandIdentityTracker`, `FeatureExtractor`, `GestureStateMachine`, `TrainedGestureModel`, `HybridGestureClassifier`, `GeminiVisionAssistant` | Implemented & Tested (Engine A active) | `MultiPersonVisionPipeline`, `EvidencePage` |
| `app/database/` | SQLite persistence | `DatabaseManager` (WAL), `IncidentRepository`, `EvaluationRepository`, `SessionRepository`, `EvidenceRepository` | Implemented & Verified | `IncidentManager`, `MonitoringWorker`, `ui/pages/` |
| `app/evidence/storage.py` | Evidence & incoming | `LocalEvidenceStore`: `Evidence/YYYY/MM/<ID>/original/`, SHA-256, `manifest.json`, 2s incoming FIFO cap | Implemented & Verified | `MonitoringWorker`, `EvidencePage`, `SafeRideMainWindow` |
| `app/incidents/` | Incident lifecycle | `IncidentManager` (15s per-hand cooldown, `winsound.Beep`, status updates), `Incident`, `Phase2AlertPayload` | Implemented & Verified | `MonitoringWorker`, `IncidentHistoryPage`, `EmergencyAlertBanner` |
| `app/location/gps_provider.py` | OS/GNSS location | `LocationService`, PowerShell `GeoCoordinateWatcher` parser | Implemented & Tested | `SafeRideMainWindow`, `MonitoringWorker`, `EvidencePage` |
| `app/workers/monitoring_worker.py` | Background loop | `QThread` orchestrating cameras, 2s capture, `MultiPersonVisionPipeline`, incidents, evidence | Implemented & Verified | `SafeRideMainWindow`, `EventBus` |
| `app/workers/training_worker.py` | Background training | `QThread` wrapping `GestureTrainer` | **Orphaned** (no UI caller) | `ml/training/trainer.py` |
| `app/ui/` | PySide6 Desktop UI | `SafeRideMainWindow`, `LiveMonitoringPage`, `IncidentHistoryPage`, `EvidencePage`, `AnalyticsPage`, `SettingsPage`, `VideoFeedWidget`, `EmergencyAlertBanner` | Implemented & Verified | `EventBus`, repositories, `ConfigManager` |
| `ml/` | Offline ML pipeline | `GestureGRU`/`LSTM`/`TCN`, `GestureTrainer`, `split_by_participant`, `LandmarkSequenceDataset`, `evaluate_predictions`, `export_to_onnx`, `video_to_landmarks` | Implemented & Unit-Tested | `TrainingWorker`, `scripts/` |
| `scripts/` | CLI utilities | `download_model.py`, `benchmark_runtime.py`, `benchmark_phase2a.py`, `evaluate_video.py` | Implemented | Standalone CLI |
| `tests/` | Automated tests | 9 test modules + `synthetic_landmarks.py` (30 tests total) | **30/30 Passing** | `pytest` |

> Detailed Mermaid diagrams of the architecture, data flow, incident lifecycle, and ER schema are provided in [SAFERIDE_ARCHITECTURE_AND_DATA_FLOW.md](file:///c:/mini-project-5th/audit_report/SAFERIDE_ARCHITECTURE_AND_DATA_FLOW.md).

---

## Chapter 5: Hardware and Software Requirements

- **Verified Environment:** Windows 11, Python `3.11.9` (`.venv`), `AMD Ryzen 7 7735HS`, `16 GB` RAM (referenced in `ai_handover_state.md`), `USB2.0 HD UVC WebCam` (`640x480`), `Node v24.11.0`, `FFmpeg 9.0.2`.
- **GPU Status:** NVIDIA RTX 4050 Laptop GPU (`6 GB` VRAM) is present on the host hardware per `ai_handover_state.md:38`, but **intentionally disabled** in the current environment (`torch 2.5.1+cpu`, `CUDA: False`).
- **Missing Toolchain:** `rustc` / `cargo` not on `PATH` (required only for future Phase 2F Tauri builds).

---

## Chapter 6: Technology Stack & Dependency Audit

### A. Programming Languages
- **Python `3.11.9`:** Core application, CV/ML inference, training, and PySide6 UI.
- **PowerShell 5.1+:** Setup/run/build scripts (`setup.ps1`, `run.ps1`, `build.ps1`), Windows PnP camera name query (`usb_discovery.py:20`), and `GeoCoordinateWatcher` location lookup (`gps_provider.py:17-29`).
- **HTML/CSS/JavaScript (Embedded):** Leaflet `1.9.4` map inside `QWebEngineView` (`evidence_page.py:39-206`).

### B. Runtime & Development Dependencies (`.venv` Verified)

| Technology | Actual Version | Purpose | Used In | Runtime / Dev | Status |
|---|---|---|---|---|---|
| `PySide6` | `6.8.3` | Desktop UI, `QThread`, `QWebEngineView` | `main.py`, `app/ui/`, `app/workers/` | Runtime | **Active & Verified** |
| `opencv-python` / `contrib` | `4.11.0.86` | Camera capture, CLAHE, HSV hist, JPEG I/O, drawing | `camera.py`, `preprocessing.py`, `multi_person_tracker.py`, `storage.py`, `video_widget.py` | Runtime | **Active & Verified** |
| `mediapipe` | `0.10.21` | `HandLandmarker` 21-point 3D hand tracking | `app/ai/hand_tracker.py` | Runtime | **Active & Verified** |
| `ultralytics` | `8.3.253` | `YOLO11n` person detection & `YOLO11n-pose` | `person_detector.py`, `pose_estimator.py` | Runtime | **Active & Verified** |
| `rtmlib` | `0.0.16` | `RTMPose` ONNX pose estimation | `pose_estimator.py` | Runtime | **Active (disabled by default)** |
| `onnxruntime` | `1.20.1` | CPU inference for RTMPose & exported `.onnx` models | `pose_estimator.py`, `model_inference.py`, `onnx_exporter.py` | Runtime | **Active & Verified** |
| `torch` / `torchvision` | `2.5.1+cpu` / `0.20.1+cpu` | `YOLO11n` backend + `GRU`/`LSTM`/`TCN` training | `person_detector.py`, `ml/` | Runtime + Train | **Active (CPU-only)** |
| `numpy` | `1.26.4` | Array math, landmark normalization, Kalman filter | `app/ai/`, `app/vision/`, `ml/` | Runtime | **Active & Verified** |
| `scipy` | `1.17.1` | `linear_sum_assignment` (Hungarian matching) | `app/vision/multi_person_tracker.py` | Runtime | **Active & Verified** |
| `psutil` | `6.1.1` | Process RSS RAM & CPU% telemetry | `app/core/performance.py`, `scripts/` | Runtime | **Active & Verified** |
| `requests` | `2.34.2` | Gemini REST API HTTP client | `app/ai/gemini_assist.py` | Runtime (opt-in) | **Imported & Unit-Tested** |
| `scikit-learn` / `pandas` / `onnx` / `matplotlib` | `1.6.1` / `2.2.3` / `1.17.0` / `3.11.2` | Metrics, splitting, ONNX export | `ml/evaluation/`, `ml/export/` | Train/Eval | **Active in `ml/` & Tests** |
| `pyqtgraph` | `0.13.7` | Listed in `requirements.txt` | **Not imported anywhere** (`AnalyticsPage` uses custom `QPainter` `_MonochromeTrendChart`) | Unused | **Unused Dependency** |
| `lap` | `0.5.14` | Listed in `requirements.txt` (`>=0.5.12`) | **Not imported directly** (`MultiPersonTracker` uses `scipy`) | Unused / Transitive | **Unused Directly** |
| `pytest` | `8.4.2` | Automated test runner | `tests/` | Development | **Active & Verified** |
| `pyinstaller` | `6.22.3` | Windows `.exe` packaging | `build.ps1` | Development | **Not Executed** |

---

## Chapter 7: AI Models and Algorithms

> Full 22-point specifications for every model and algorithm are documented in [SAFERIDE_MODEL_AND_ALGORITHM_INVENTORY.md](file:///c:/mini-project-5th/audit_report/SAFERIDE_MODEL_AND_ALGORITHM_INVENTORY.md).

**Key Findings:**
- **Active Default Pipeline:** `FramePreprocessor` -> `PersonDetector` (`yolo11n.pt`, `imgsz=416`, `device=cpu`) -> `MultiPersonTracker` (`ByteTrack`, `max_people=5`) -> per-`OBSERVED`-track padded crop (`0.18`, resized `<=720px`) -> `HandTracker` (`hand_landmarker.task`, `IMAGE` mode) -> `HandIdentityTracker` -> `FeatureExtractor` (`86`-dim) -> `GestureStateMachine` (Engine A).
- **Pose Estimation:** `pose_backend` defaults to `"disabled"` (`default_config.json:29`). Both `RTMPose-t` and `YOLO11n-pose` are implemented and benchmarked (`8.02 ms` vs `19.44 ms` per crop on CPU).
- **Engine B (`TrainedGestureModel`):** Supports `.onnx` (`CPUExecutionProvider`) and `.pt`/`.pth` (`GestureGRU`, `GestureLSTM`, `GestureTCN`), requiring a companion `.manifest.json` (`seq_len`, `feature_dim`, `class_names`, `temperature`). Currently no trained weights exist in `models/`.

---

## Chapter 8: Camera and Multi-Person Tracking System

- **Discovery (`app/camera/usb_discovery.py`):** Queries Windows PnP `Win32_PnPEntity` (`PNPClass in ('Camera','Image')`) via PowerShell, skips indices already open in `CameraManager`, and probes remaining indices `0..5` via `cv2.CAP_DSHOW`.
- **Capture (`app/core/camera.py`):** `CameraService` runs a daemon thread (`SafeRideCameraThread`) with `CAP_PROP_BUFFERSIZE=1`, `MJPG` if `target_fps >= 60`, and automatic `640x480` fallback if `>480p` warmup frame has `mean < 1.0` or `read_dt > 0.75s` (mitigating the `USB2.0 HD UVC WebCam` 720p 1-FPS black-frame bug). Uses `collections.deque(maxlen=2)` so `get_latest_frame()` always returns the newest frame and drops stale ones.
- **Disconnect/Reconnect:** Marks `DEGRADED` on read failure, `DISCONNECTED` after `PROLONGED_LOSS_SEC = 2.5s`, releases capture, and retries `_open_capture()` every `2.0s`.
- **Multi-Person Tracking (`app/vision/multi_person_tracker.py`):** Custom 8-state Kalman filter + Hungarian assignment supporting `ByteTrack` (two-stage IoU at `0.45` and `0.15` confidence) and `BoT-SORT` (adds 16x8 HSV torso histogram cosine distance + center proximity). Caps active tracks at `max_people=5` (`TRACK_001..TRACK_005`), decays `PREDICTED` confidence exponentially (`exp(-1.2 * occluded_sec)`), and expires to `LOST` after `1.2s`. Temporary IDs are session-only and **never** persisted to SQLite.
- **Cross-Camera Tracking:** Not implemented. Each `camera_id` (`CAM_01`, `CAM_02`, ...) has an independent `MultiPersonVisionPipeline` and `MultiPersonTracker`.

---

## Chapter 9: Gesture, Pose, Face, and Context Analysis

- **Hand Gesture Recognition:** Implemented (`HandTracker` + `FeatureExtractor` + `GestureStateMachine`). Handles left/right handedness via X-axis mirroring (`feature_extractor.py:62-63`), wrist-centering, palm-scale normalization, and `quality_score >= 0.45` gating (`state_machine.py:192`). Distinguishes `Open palm`, `Thumbs up`, `Victory sign`, `Pointing`, `Closed fist`, `Casual waving`, `Repeated waving` (`EXPERIMENTAL_CUE`, never triggers emergency), `Incomplete Signal for Help` (`UNCONFIRMED`), and `Complete Signal for Help` (`EMERGENCY`).
- **Body Pose:** `PoseEstimator` (`app/vision/pose_estimator.py`) extracts 17 COCO keypoints per `OBSERVED` person crop when enabled, and `VideoFeedWidget` renders `POSE_CONNECTIONS`. **No posture, fall, collapse, or movement-anomaly classifier consumes `PoseObservation` yet.**
- **Face Processing:** **Not implemented.** No face detection, facial landmark extraction, mouth visibility, head orientation, emotion recognition, or facial identification exists anywhere in the codebase.
- **Contextual Cues:** **Not implemented.** No wrist-restraint, hands-behind-back, or mouth-obstruction logic exists.

---

## Chapter 10: Situation Awareness and Emergency Decision Engine

| Rule / Mode | Required Cues | Conditions | Threshold | Action | Implementation Status |
|---|---|---|---|---|---|
| **Engine A: 3-Stage SFH FSM** (`GestureStateMachine`) | Single tracked hand's 21 landmarks | `PALM_DETECTED` (`ext>=4`, `tuck>=0.70`, `not waving`) -> `THUMB_TUCKED` (`ext>=3`, `curl<=1`, `tuck<=0.78`) -> `is_stage3` (`curl>=3`, `tuck<=0.78`) within `3.0s` | `quality>=0.45`; `min_stage_stability_sec=0.12s` (`0.05s` S2, `0.06s` S3); `15.0s` cooldown | `EMERGENCY_CONFIRMED` -> `COOLDOWN` -> `IncidentManager.trigger_ai_incident` | **Implemented & Verified** (synthetic) |
| **Engine B: Trained Model** (`HybridGestureClassifier`) | `86`-dim sequence over `2.5s` (resampled to `30` steps) | `TRAINED_MODEL` mode; `model_cls == "emergency_sfh"` and not in cooldown | `model_prob >= 0.85` (temperature-scaled softmax) | Triggers `Complete Signal for Help (Model)` | **Implemented; No Real Weights** |
| **Hybrid Consensus** (`HybridGestureClassifier`) | Engine A FSM + Engine B sequence | `HYBRID` mode: requires `rule_agrees` (`stage_2_thumb` in `stage_timestamps` or FSM trigger) + model `emergency_sfh >= 0.85`; downgrades if model predicts non-emergency `>= 0.75` | `0.85` trigger / `0.75` veto | Triggers `Complete Signal for Help (Hybrid)` or downgrades to `Unconfirmed` | **Implemented; No Real Weights** |
| **Multi-Cue Situation Engine (Phase 2C)** | Hand + Pose + Face + Context | Not implemented | N/A | N/A | **Not Implemented** |

- **5-Second Verification Target:** `gesture_sequence_window_sec` defaults to `3.0s` (`default_config.json:11`), within the 5-second design objective, but end-to-end physical human verification latency has **not been measured**.

---

## Chapter 11: Incident Management, Operator Alerts, and GPS Integration

- **Incident Creation (`app/incidents/manager.py`):** `trigger_ai_incident()` enforces a `15.0s` per-source cooldown keyed by `f"hand:{hand_id}:{detected_gesture}"` (`manager.py:59`) so unresolved past incidents or another hand/Manual SOS are never blocked. Generates `INC-YYYYMMDD-HHMMSS-<6HEX>` IDs.
- **Operator Notification:** Local-only: `EmergencyAlertBanner` (`alert_banner.py`) slides visible at top of `SafeRideMainWindow`, status bar updates, `IncidentHistoryPage` / `LiveMonitoringPage` refresh, and optional `winsound.Beep(880,180); winsound.Beep(1175,220)` plays if `alert_sound_enabled=True`. **No email, SMS, WebSocket, or external dispatch exists.**
- **GPS / Location (`app/location/gps_provider.py`):** `LocationService` runs a background PowerShell `System.Device.Location.GeoCoordinateWatcher` query on startup and every `60s` (`main_window.py:100-103`). Returns `None` cleanly if permission is denied or location is unknown (never fabricates coordinates).
- **Map (`app/ui/pages/evidence_page.py`):** Real embedded `QWebEngineView` running Leaflet `1.9.4` with OpenStreetMap street tiles and Esri World Imagery satellite toggle, showing green self-location pin (`setSelfLocation`) and red incident pin (`focusEvidencePin`). Requires internet for map tiles; degrades to `#offline-msg` if Leaflet CDN is unreachable.
- **Location Distinction:** `self_fix` represents the **Windows device's** current OS location at query time, stored onto `evidence_records` at incident creation (`monitoring_worker.py:159`) and into `manifest.json` (`acknowledgment_location`) at operator acknowledgment (`main_window.py:428-440`).

---

## Chapter 12: Evidence Storage, Security, and Data Integrity

- **Immediate Capture (`app/evidence/storage.py`):** On incident creation, `LocalEvidenceStore.save_incident_evidence()` writes `SafeRide_Data/Evidence/YYYY/MM/<INCIDENT_ID>/original/<INCIDENT_ID>_<CAM_ID>.jpg` (JPEG quality 95, never overwrites existing original), computes **SHA-256** of the JPEG bytes (`compute_sha256`), and writes `manifest.json`.
- **2-Second Incoming Capture:** When `continuous_training_capture_enabled=True` and camera is unpaused, `MonitoringWorker` saves a JPEG every `2.0s` to `SafeRide_Data/Training_Data/incoming/<CAM_ID>/`, appends to `incoming_index.csv`, and evicts oldest `.jpg` files above `max_incoming_training_images` (`500`).
- **Acknowledgment:** `record_acknowledgment()` updates `manifest.json` and optionally writes `snapshots/<ID>_<CAM>_ack.jpg` without modifying `original/`.
- **Security Gaps:**
  - **SHA-256 is tamper detection, not encryption or deletion prevention.** Local files are unencrypted (`AES-256-GCM` not implemented) and unsigned (`Ed25519` not implemented).
  - **No hash-chained audit log** or external backup exists (`SafeRide_Data/Integrity_Logs/` and `Backups/` are created empty).
  - **Manual Verification:** `EvidencePage._verify_selected()` recomputes SHA-256 on demand and alerts if `MISSING` or `MODIFIED`.

---

## Chapter 13: Database and Data Flow

`data/saferide_ai.db` (SQLite WAL mode, `PRAGMA foreign_keys=ON`, `threading.Lock` in `DatabaseManager`):
- `incidents`: **22 rows** currently stored. Indexed on `timestamp DESC` and `status`.
- `evidence_records`: **8 rows** currently stored. Indexed on `timestamp DESC` and `camera_id`. **No SQL `FOREIGN KEY` to `incidents`.**
- `operational_sessions`: **11 rows** currently stored. Upserted every `5.0s` and on worker exit.
- `evaluation_runs`: **0 rows** currently stored.

---

## Chapter 14: Frontend, Backend, and API Connectivity

- **UI Framework:** PySide6 `6.8.3` with monochrome dark QSS (`app/ui/styles/dark_theme.qss`).
- **5 Active Pages:** `LiveMonitoringPage` (camera feed, 3-stage progress + Stage 2 "Did it work?" prompt, health table, <=5 person tracks table, recent alerts), `IncidentHistoryPage` (search/status/date filter, Ack/Resolve/False Alarm, CSV export), `EvidencePage` (tile grid, status tabs, detail dialog with Prev/Next, SHA-256 verify/copy, Gemini context button, Leaflet map), `AnalyticsPage` (live telemetry + `QPainter` trend charts + offline eval table), `SettingsPage` (camera, detection, FSM, engine, multi-person, retention, `.env` Gemini key).
- **Backend Connectivity:** Purely in-process Qt Signals (`EventBus`). Zero HTTP/REST/WebSocket endpoints exist.

---

## Chapter 15: Adaptive Scheduling and Hardware Resource Management

- **Implemented:** `PerformanceMonitor` (`app/core/performance.py`) passively samples process RSS RAM, CPU%, and rolling FPS/latency every `0.5s`. `CameraService` drops stale frames (`deque(maxlen=2)`). `MultiPersonVisionPipeline._resize_for_hand_tracker()` downscales crops to `<=720px`.
- **Not Implemented:** No CPU/GPU/VRAM-driven adaptive scheduler, no dynamic frame-skipping or round-robin person scheduling, no multi-threaded per-camera inference workers.

---

## Chapter 16: Testing and Experimental Validation

- **Automated Tests:** `30 / 30` `pytest` tests passed (`16.86s`) in this audit. Most AI/tracking tests use synthetic landmarks (`tests/synthetic_landmarks.py`) or mocked detectors; `test_real_yolo_and_mediapipe_image_mode_smoke` tests real `yolo11n.pt` + `hand_landmarker.task` on a blank frame.
- **Hardware Benchmarks (from `docs/`):** Phase 1 webcam `30.28 FPS` / `25.23 ms` / `117.2 MB`; Phase 2A CPU `YOLO11n@416 = 29.21 ms`, `ByteTrack = 1.15 ms`, `BoT-SORT = 1.56 ms`, `MediaPipe crop = 20.09 ms`, `RTMPose-t = 8.02 ms`, `RAM = 502.4 MB`.
- **Unmeasured:** Real-world human accuracy (Precision, Recall, F1, mAP, IDF1/HOTA, `FA/h`), CUDA performance, and multi-USB camera stress tests.

---

## Chapters 17–23: Feasibility, Novelty, Risks, Privacy, and Roadmap

- **Feasibility:** 1-camera 1-person CPU operation is feasible (`~19.8 FPS`). 5-person CPU operation (`~7.6 FPS`) and multi-camera operation require CUDA re-enabling plus Phase 2C adaptive hand-inference scheduling (see [SAFERIDE_TESTING_AND_FEASIBILITY.md](file:///c:/mini-project-5th/audit_report/SAFERIDE_TESTING_AND_FEASIBILITY.md)).
- **Novelty:** Primary implemented contributions are the 3-stage SFH FSM with anti-false-positive guards and per-person isolated FSM with `PREDICTED`-track occlusion safety gating. Literature comparisons remain **pending literature review** (see [SAFERIDE_RESEARCH_AND_NOVELTY_ANALYSIS.md](file:///c:/mini-project-5th/audit_report/SAFERIDE_RESEARCH_AND_NOVELTY_ANALYSIS.md)).
- **Privacy & Security:** Local-only CV, no facial recognition, temporary `TRACK_001..005` IDs, and gitignored `.env` for `GEMINI_API_KEY` are implemented; AES-256-GCM encryption, Ed25519 signing, access control, and consent notices are not implemented.
- **Open Questions:** Documented in [SAFERIDE_OPEN_QUESTIONS.md](file:///c:/mini-project-5th/audit_report/SAFERIDE_OPEN_QUESTIONS.md).

---

## Chapter 24: Technical References and Source Inventory

- Entry & Core: `main.py`, `app/core/config.py`, `app/core/types.py`, `app/core/camera.py`, `app/core/event_bus.py`, `app/core/env_loader.py`, `app/core/performance.py`
- Vision & AI: `app/camera/camera_manager.py`, `app/camera/usb_discovery.py`, `app/vision/preprocessing.py`, `app/vision/person_detector.py`, `app/vision/multi_person_tracker.py`, `app/vision/pose_estimator.py`, `app/vision/person_pipeline.py`, `app/ai/hand_tracker.py`, `app/ai/identity_tracker.py`, `app/ai/feature_extractor.py`, `app/ai/state_machine.py`, `app/ai/model_inference.py`, `app/ai/hybrid_classifier.py`, `app/ai/gemini_assist.py`
- Persistence & UI: `app/database/connection.py`, `app/database/repositories.py`, `app/evidence/storage.py`, `app/incidents/manager.py`, `app/incidents/schemas.py`, `app/location/gps_provider.py`, `app/workers/monitoring_worker.py`, `app/ui/main_window.py`, `app/ui/pages/*.py`, `app/ui/components/*.py`
- ML & Scripts: `ml/architectures/temporal_models.py`, `ml/training/trainer.py`, `ml/datasets/*.py`, `ml/evaluation/evaluator.py`, `ml/export/onnx_exporter.py`, `scripts/*.py`, `tests/*.py`
