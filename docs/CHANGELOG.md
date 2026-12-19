# SafeRide AI — Changelog

## [Stitch Monochrome Design Implementation (Phases 1–4)] — 2026-12-18
- Created local rollback checkpoint (`git tag rollback-pre-design` + `_rollback/pre_design_snapshot.zip`).
- **Phase 1:** Aligned `dark_theme.qss` and `SafeRideMainWindow` to `design/stitch_saferide_ai_monochrome_redesign/saferide_ai_design_system.md` (`240px` sidebar, `52px` top bar, `Inter` + `IBM Plex Mono` typography).
- **Phase 2:** Upgraded `LiveMonitoringPage` *Active Person Tracking* to a 6-column table (`Track ID`, `Zone`, `Pose State`, `Hands`, `Confidence`, `Status`) and applied `IBM Plex Mono` formatting in `IncidentHistoryPage`.
- **Phase 3:** Added `All / Active / Acknowledged / Resolved` status filter tabs, `Copy` SHA-256 button, `Map / Sat` tile layer toggle + `+` / `-` zoom controls, and `Previous` / `Next` navigation inside `_EvidenceDetailDialog`.
- **Phase 4:** Aligned `AnalyticsPage` (`Refresh Telemetry`, `Confusion Matrix (Predicted vs Actual)` diagonal highlight) and `SettingsPage` (`Visualization, Alerts & Retention`, `Reset Defaults`, `Save Configuration`).

## [Monochrome UI Redesign, .env Gemini Support & Self-Location Map Fix] — 2026-12-18
- Added gitignored `.env` + `.env.example` + zero-dependency `app/core/env_loader.py`, wired into `main.py`, `GeminiVisionAssistant`, and `SettingsPage` so `GEMINI_API_KEY` loads automatically on launch.
- Fixed Leaflet/OpenStreetMap rendering inside `EvidencePage` (`QUrl("https://saferide.local/")` baseUrl, `SafeRideAI/1.0` HTTP User-Agent, `ResizeObserver` + `showEvent` `invalidateSize()`).
- Added real Windows OS location retrieval (`System.Device.Location.GeoCoordinateWatcher` via background thread in `app/location/gps_provider.py`), updating Top Bar GPS status and placing a live `Current Device Location` self pin + `My Location` / `Refresh GPS` controls on the map (returning `None` cleanly if unavailable).
- Redesigned QSS theme (`app/ui/styles/dark_theme.qss`), `VideoFeedWidget`, `EmergencyAlertBanner`, `SafeRideMainWindow` (Top Bar + monochrome Sidebar), `LiveMonitoringPage` (Fullscreen toggle + monochrome cards), `IncidentHistoryPage`, `EvidencePage`, `AnalyticsPage` (monochrome `QPainter` trend charts), and categorized `SettingsPage` using `#101112` / `#141516` / `#191A1C` / `#F2F2F2` monochrome tokens while keeping 100% of backend pipelines intact.

## [Evidence Tab, 2s Incoming Capture & Approved Updates] — 2026-12-18
- Updated `info.md` with user-approved decisions: `SafeRide_Data/Training_Data/incoming/` continuous 2s capture when camera active & unpaused, immediate `SafeRide_Data/Evidence/` capture on detection + acknowledgment metadata update, optional `GEMINI_API_KEY` context/dataset helper, and `Evidence` tab replacing manual `Dataset & Training`.
- Added `app/evidence/storage.py`, `app/location/gps_provider.py`, `app/ai/gemini_assist.py`, `evidence_records` SQLite table, and `app/ui/pages/evidence_page.py` (tiles + idle Leaflet/OpenStreetMap map).

## [Phase 2A - Implemented & Tested] — 2026-12-18
- Added `app/camera/` (`usb_discovery.py`, `camera_manager.py`) for safe Windows USB camera enumeration and multi-camera `CAM_01..CAM_NN` management.
- Added `app/vision/` (`preprocessing.py`, `person_detector.py`, `multi_person_tracker.py`, `pose_estimator.py`, `person_pipeline.py`) implementing YOLO11n person detection, ByteTrack & BoT-SORT tracking (`<=5` temporary `TRACK_001..TRACK_005` IDs, `OBSERVED`/`PREDICTED`/`LOST` occlusion states), per-person cropped MediaPipe hand tracking, and RTMPose ONNX vs YOLO11n-pose evaluation.
- Integrated Phase 2A pipeline into `MonitoringWorker`, `VideoFeedWidget` (solid `Observed` vs dashed `Predicted` boxes + pose skeleton), `LiveMonitoringPage`, and `SettingsPage`.
- Verified `25 / 25` pytest tests passing and benchmarked all Phase 2A models on Ryzen 7 7735HS CPU.

## [Phase 0 - Approved] — 2026-12-18
- Completed repository audit, baseline benchmarks, and `docs/` documentation suite.

## [Phase 1 MVP] — 2026-12-09
- Implemented offline single-camera MediaPipe Hand Landmarker + 3-stage Signal for Help FSM + GRU/LSTM/TCN training + ONNX export + SQLite incident engine + PySide6 5-page desktop app.
