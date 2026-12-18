# SafeRide AI — System Architecture

> Authoritative reference: [info.md](../info.md)  
> Current runtime stage: Phase 1 Complete → Phase 2A In Progress (Multi-Person Detection & Tracking)

## 1. Architectural Evolution
- **Phase 1 (Operational Baseline):** Single USB camera (`app/core/camera.py`) → MediaPipe `HandLandmarker` → `HandIdentityTracker` → 86-dim `FeatureExtractor` → Engine A 3-stage Signal for Help FSM / Engine B ONNX GRU/LSTM/TCN → `IncidentManager` → SQLite (`data/saferide_ai.db`) → PySide6 5-page desktop app.
- **Phase 2A (Current):** Multi-USB camera discovery & manager (`app/camera/`) assigning unique `camera_id` (`CAM_01`, ...) → Ultralytics YOLO person detection → ByteTrack / BoT-SORT multi-object tracking (`TRACK_001..TRACK_005` per camera, explicit `OBSERVED` / `PREDICTED` / `LOST` states) → Per-person cropped MediaPipe hand tracking + isolated per-`(camera_id, track_id)` gesture FSM + optional whole-body pose evaluation (`RTMPose`/`YOLO-pose`) → PySide6 multi-camera & track visualization.
- **Phases 2B–2F (Planned):** Context-aware movement/face/restraint cues (2B) → Situation Awareness Engine & Adaptive Scheduler (2C) → GPS & Leaflet/OSM map (2D) → `SafeRide_Data/` AES-256-GCM + SHA-256 + signed manifest + hash-chained audit logs (2E) → FastAPI + React + TypeScript + Tauri Control Center (2F).
