# SafeRide AI — Testing & Benchmark Report

> **Environment:** Windows 11 · Python 3.11.9 (`.venv`) · AMD Ryzen 7 7735HS · NVIDIA GPU disabled by user (`torch 2.5.1+cpu`) · `USB2.0 HD UVC WebCam`

## 1. Automated Unit & Integration Tests (`pytest -v`)
- **Total:** **30 / 30 PASSED** (`13.64s`)
- **Phase 1 Suite (`17` core tests) + Updated UI Smoke (`1` test):** Config validation, invalid camera failure, joint angles, invariance, Signal for Help 3-stage FSM, normal/incomplete/reversed/waving rejection, hand tracking loss & multi-hand isolation, SQLite persistence & CSV export, participant-disjoint splitter, GRU training + ONNX export, missing/corrupted model fallback, PySide6 5-tab monochrome UI (`Live Monitoring`, `Incident History`, `Evidence`, `Analytics`, `Settings`), fullscreen toggle, self-location pin & Leaflet pin click smoke test.
- **Evidence, 2s Capture, `.env`, Location & Gemini Suite (`5` tests in `tests/test_evidence_and_gemini.py`):**
  1. `test_2s_incoming_training_capture_and_cap` — `SafeRide_Data/Training_Data/incoming/` frame capture and FIFO cap enforcement.
  2. `test_incident_evidence_save_sha256_location_and_ack` — Immediate detection frame save, SHA-256 verification, optional GNSS `LocationFix`, acknowledgment manifest/snapshot update.
  3. `test_gemini_assistant_graceful_without_api_key` — Safe offline fallback when `GEMINI_API_KEY` is unset.
  4. `test_dotenv_loader_and_gemini_key` — `.env` persistence (`save_env_key` / `parse_dotenv` / `load_dotenv_file`) and `GeminiVisionAssistant` pickup.
  5. `test_parse_windows_location_output` — Parsing `GeoCoordinateWatcher` output (valid Ready/Granted fix, Denied/Unknown fallback, empty output).
- **Phase 2A Suite (`7` tests in `tests/test_phase2a_tracking.py`):**
  1. `test_camera_manager_profiles_and_active_skip` — `CAM_01`/`CAM_02` profile config and non-disruptive active camera skip.
  2. `test_preprocessing_preserves_raw_frame_in_low_light` — CLAHE enhancement without mutating original frame.
  3. `test_tracker_enforces_five_person_cap_and_temporary_ids` — 7 detections capped at 5 temporary `TRACK_001..TRACK_005` IDs.
  4. `test_tracker_occlusion_observed_predicted_decay_and_lost` — `OBSERVED` → `PREDICTED` (exponential confidence decay) → reacquired `OBSERVED` → `LOST`.
  5. `test_botsort_crossing_people_maintain_distinct_ids` — BoT-SORT IoU + HSV torso appearance matching across crossing trajectories.
  6. `test_per_person_isolated_fsm_and_predicted_track_safety` — Two-person non-contamination & verification that `PREDICTED` tracks cannot run hand inference or advance FSM.
  7. `test_real_yolo_and_mediapipe_image_mode_smoke` — Real `yolo11n.pt` + MediaPipe `HandLandmarker` (`IMAGE` mode) integration.

## 2. Phase 2A CPU Hardware Benchmark (`scripts/benchmark_phase2a.py`)
*(Measured on Ryzen 7 7735HS CPU while NVIDIA GPU is intentionally disabled)*

| Component | Measured Avg Latency | Notes |
|---|---:|---|
| `YOLO11n` Person Detection (`imgsz=416`) | **29.21 ms** | Recommended CPU default (37.5% faster than 640 px) |
| `YOLO11n` Person Detection (`imgsz=640`) | **46.75 ms** | Higher resolution option |
| `ByteTrack` (5 tracks) | **1.15 ms** | Fast IoU + Kalman two-stage association |
| `BoT-SORT` (5 tracks) | **1.56 ms** | Adds torso HSV appearance matching (+0.41 ms) |
| `MediaPipe HandLandmarker` (person crop) | **20.09 ms** | `IMAGE` mode per observed person ROI |
| `RTMPose-t` ONNX (`rtmlib` crop) | **8.02 ms** | **Recommended Pose Backend** (2.42× faster than YOLO-pose on CPU) |
| `YOLO11n-pose` (crop) | **19.44 ms** | Alternative pose candidate |
| Estimated 1-Person CPU Pipeline (no pose) | **~19.8 FPS** | `50.45 ms` (YOLO@416 + ByteTrack + MediaPipe crop) |
| Estimated 5-Person CPU Pipeline (no pose) | **~7.6 FPS** | `130.8 ms` — motivates Phase 2C adaptive scheduling & CUDA re-benchmark |
| Process RAM (all benchmark models loaded) | **502.4 MB** | Within 1.5 GB budget |

## 3. Manual / Pending Interactive Tests (Multi-Person & Multi-Camera)
- Multi-person live webcam tests with 2–5 physical participants crossing/occluding in varying lighting.
- Multi-USB physical camera plug/unplug stress test with 2+ simultaneous USB webcams (`Camera 0` + external USB webcam).
- Re-benchmark with NVIDIA RTX 4050 CUDA PyTorch once user re-enables the NVIDIA GPU.
