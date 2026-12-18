# SafeRide AI — Implementation Status

> Updated after every development session. Statuses: `Not started` | `In progress` | `Implemented` | `Tested` | `Approved`

## Phase 1 Baseline
| Feature | Status | Notes |
|---|---|---|
| Single USB Camera Capture (`CameraService`) | Approved | 29.63 FPS @ 640x480 DSHOW verified; auto-fallback from 720p black frames |
| MediaPipe Hand Landmarker (21 3D points) | Approved | `hand_landmarker.task` (7.82 MB), CPU XNNPACK |
| Invariant 86-dim Feature Extraction | Approved | Translation, palm-scale, left/right mirror, 15 joint angles, waving cue |
| Signal for Help 3-Stage FSM (Engine A) | Approved | Per-hand isolation, incomplete sequence rejection, cooldown |
| Trainable GRU / LSTM / TCN + ONNX Export (Engine B) | Tested | Pipeline verified on fixture dataset; awaiting real human recordings |
| SQLite Incidents, Manual SOS, CSV Export | Approved | 11 real incidents & 3 sessions verified in `data/saferide_ai.db` |
| PySide6 Dark-Theme 5-Page Desktop UI | Approved | Monochrome UI/UX redesign applied (`#101112` / `#141516` / `#191A1C` / `#F2F2F2`), Top Bar + Fullscreen |
| Windows Device Location + Self-Location Leaflet Map | Tested | `LocationService` queries `GeoCoordinateWatcher`; `EvidencePage` fixes WebEngine `baseUrl`/`ResizeObserver` & shows self pin |
| `.env` Gemini API Integration | Tested | `app/core/env_loader.py` + `.env` (gitignored) always loaded on startup & synced via Settings |

## Phase 2A — Multi-Person Detection & Tracking
| Feature | Status | Notes |
|---|---|---|
| Multi-USB camera discovery & `CameraManager` (`camera_id`) | Tested | `app/camera/usb_discovery.py`, `camera_manager.py`; non-disruptive active-index skip |
| Frame quality & CLAHE low-light preprocessing | Tested | `app/vision/preprocessing.py` (preserves raw frame separately) |
| YOLO lightweight person detector (`yolo11n.pt`) | Tested | `app/vision/person_detector.py`; 29.21 ms @ 416px vs 46.75 ms @ 640px (CPU) |
| ByteTrack & BoT-SORT tracker (`TRACK_001..005`, `OBSERVED`/`PREDICTED`/`LOST`) | Tested | `app/vision/multi_person_tracker.py`; 1.15 ms (ByteTrack) / 1.56 ms (BoT-SORT) |
| Per-person cropped hand tracking & isolated FSM | Tested | `app/vision/person_pipeline.py`; `PREDICTED` tracks blocked from emergencies |
| Whole-body pose evaluation (`RTMPose-t` ONNX vs `YOLO11n-pose`) | Tested | `app/vision/pose_estimator.py`; RTMPose 8.02 ms vs YOLO-pose 19.44 ms (CPU) |
| Live Monitoring multi-camera & track overlay UI | Tested | Solid/dashed Observed/Predicted boxes, pose skeleton, track list, stage latency |
| `SafeRide_Data/` 2s incoming capture + immediate detection Evidence store | Tested | `app/evidence/storage.py`, `evidence_records` SQLite table, SHA-256 + ack updates |
| `Evidence` tab (camera-id tiles + idle Leaflet/OSM map) | Tested | `app/ui/pages/evidence_page.py` (replaces manual `Dataset & Training` tab) |
| Optional Gemini API environment/context & dataset helper | Tested | `app/ai/gemini_assist.py` (opt-in via `GEMINI_API_KEY`; graceful offline fallback) |

## Upcoming Phases
- **Phase 2B (Context-Aware AI):** Not started
- **Phase 2C (Situation Awareness & Adaptive Scheduler):** Not started
- **Phase 2D (Incident Lifecycle & GPS/Leaflet):** Not started
- **Phase 2E (Evidence Vault, SHA-256, AES-256-GCM):** Not started
- **Phase 2F (FastAPI + React/TS + Tauri Control Center):** Not started
- **Phase 2G (End-to-End Integration & Validation):** Not started
