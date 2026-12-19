# SafeRide AI — Testing, Validation, and Feasibility Analysis

---

## 1. Automated Test Suite Evidence (`pytest -v`)

Executed in this audit on `2026-12-18` via `.\.venv\Scripts\python.exe -m pytest -v`:
- **Result:** **30 / 30 PASSED** in `16.86s` (`3` PyTorch ONNX `TracerWarning` / `UserWarning` messages on `GestureGRU` dynamic batch size).

| Test File | Tests | Objective & Method | Actual Result | Limitation / Evidence Scope |
|---|---|---|---|---|
| `tests/test_config_and_camera.py` | 2 | Config validation/save/restore; invalid camera index `99` error handling | **PASSED** | Does not test physical 2-camera contention |
| `tests/test_evidence_and_gemini.py` | 5 | 2s incoming capture + FIFO cap (`10`); evidence JPEG + SHA-256 + LocationFix + ack; Gemini unset-key fallback; `.env` save/load; `GeoCoordinateWatcher` parser | **PASSED** | Gemini tested offline only; Windows location tested via string fixture |
| `tests/test_features.py` | 3 | Joint angle math (`90°`, `180°`); translation/scale/left-right invariance; 86-dim vector shape | **PASSED** | Synthetic landmarks |
| `tests/test_identity_and_multi_hand.py` | 2 | Two-hand non-contamination; `0.20s` tracking loss preservation | **PASSED** | Synthetic landmarks |
| `tests/test_incidents_and_db.py` | 1 | SQLite persistence, per-hand cooldown, Manual SOS, status update, CSV export | **PASSED** | Uses `tmp_path` SQLite DB |
| `tests/test_ml_pipeline.py` | 3 | Participant-disjoint splitter (0 leakage, `<3` participants error); GRU training + ONNX export + ORT load; missing/corrupted model fallback | **PASSED** | Uses synthetic landmark sequences (`12` samples) |
| `tests/test_phase2a_tracking.py` | 7 | `CameraManager` profiles + active skip; CLAHE raw-frame preservation; 5-person cap; `OBSERVED`->`PREDICTED`->`LOST`; BoT-SORT crossing IDs; per-person FSM isolation + `PREDICTED` safety block; real `yolo11n.pt` + MediaPipe `IMAGE` smoke on blank frame | **PASSED** | 6 of 7 use mocked detectors/synthetic frames; 1 real-model smoke uses blank `480x640` frame |
| `tests/test_state_machine.py` | 6 | 3-stage SFH trigger + cooldown; normal pose rejection; skipped thumb-tuck rejection; reversed order rejection; expired window reset; repeated waving experimental cue | **PASSED** | Synthetic landmarks (`tests/synthetic_landmarks.py`) |
| `tests/test_ui_smoke.py` | 1 | Offscreen `SafeRideMainWindow` 5 tabs, evidence tile click + map status, Manual SOS, self-location pin, fullscreen toggle, Stage 2 "Did it work?" prompt | **PASSED** | Offscreen Qt (`QT_QPA_PLATFORM=offscreen`); OSM tile network load not asserted |

---

## 2. Recorded Hardware Benchmarks (From `docs/TEST_REPORT.md` & `docs/TESTING_REPORT.md`)

> **Caveat:** These numbers were recorded in prior project sessions on `AMD Ryzen 7 7735HS` with `NVIDIA GPU disabled` (`torch 2.5.1+cpu`). `benchmark_runtime.py` and `benchmark_phase2a.py` were inspected in this audit but **not re-executed** during this read-only audit.

| Benchmark | Measured Value | Conditions |
|---|---|---|
| Phase 1 Live Webcam (`USB2.0 HD UVC WebCam`, `640x480` DSHOW) | `30.28 FPS` capture, `25.23 ms` pipeline (`39.6 FPS` equiv.), `117.2 MB` RAM | `scripts/benchmark_runtime.py` (45 frames) |
| `YOLO11n` Person Detection (`imgsz=416`, CPU) | `29.21 ms` | `scripts/benchmark_phase2a.py` (synthetic `480x640` frame) |
| `YOLO11n` Person Detection (`imgsz=640`, CPU) | `46.75 ms` | `scripts/benchmark_phase2a.py` |
| `ByteTrack` (5 synthetic tracks) | `1.15 ms` | `scripts/benchmark_phase2a.py` |
| `BoT-SORT` (5 synthetic tracks) | `1.56 ms` | `scripts/benchmark_phase2a.py` |
| `MediaPipe HandLandmarker` (`IMAGE` mode, person crop) | `20.09 ms` | `scripts/benchmark_phase2a.py` |
| `RTMPose-t` ONNX (`rtmlib`, crop, CPU) | `8.02 ms` | `scripts/benchmark_phase2a.py` |
| `YOLO11n-pose` (crop, CPU) | `19.44 ms` | `scripts/benchmark_phase2a.py` |
| Estimated 1-Person CPU Pipeline (no pose) | `50.45 ms` (`~19.8 FPS`) | Sum of YOLO@416 + ByteTrack + 1x MediaPipe crop |
| Estimated 5-Person CPU Pipeline (no pose) | `~130.8 ms` (`~7.6 FPS`) | YOLO@416 + ByteTrack + 5x MediaPipe crops (sequential) |
| Process RAM (all Phase 2A models loaded) | `502.4 MB` | `scripts/benchmark_phase2a.py` |

---

## 3. Hardware Feasibility Analysis (Target Baseline: Windows 11, Ryzen 7 7735HS, RTX 4050 6GB VRAM, 16GB RAM)

1. **Current CPU-Only Reality (`torch 2.5.1+cpu`):**
   - **1 Camera, 1 Person (no pose):** `~19.8 FPS` (`50.45 ms`) — **Feasible**.
   - **1 Camera, 5 People (no pose):** `~7.6 FPS` (`130.8 ms`) — **Degraded**. With `RTMPose-t` enabled on 5 people (`+40.1 ms`), drops to `~5.8 FPS`.
   - **2+ Cameras, 5 People each (CPU):** `>260 ms` per cycle (`<3.8 FPS`) because `MonitoringWorker` processes all cameras **sequentially** in a single `QThread` (`monitoring_worker.py:383-507`).
2. **Projected CUDA Feasibility (RTX 4050 6GB VRAM — Not Yet Verified):**
   - `yolo11n.pt` (5.6 MB) + `yolo11n-pose.pt` (6.3 MB) fit easily in 6 GB VRAM (`<1.0 GB` runtime footprint).
   - MediaPipe `HandLandmarker` (`0.10.21` on Windows) runs on CPU XNNPACK regardless of CUDA, so `5 people x 20 ms = ~100 ms` remains the primary CPU bottleneck per camera unless hand inference is **adaptively scheduled** (e.g., round-robin or triggered only for tracks with raised hands / active motion).
3. **Practical Local Solutions:**
   - Re-enable NVIDIA CUDA (`pip install torch` with CUDA) for YOLO11n + RTMPose/YOLO-pose.
   - Implement Phase 2C adaptive scheduling: run `HandTracker` only on tracks whose pose/wrist-height or motion indicates hand visibility, or stagger non-priority tracks every 2nd/3rd frame.
   - Use per-camera worker threads or async inference queues if running 2+ simultaneous USB cameras.

---

## 4. Proposed Benchmark Plan (For Next Validation Phase)

1. **Single-Camera Baseline (CPU vs CUDA):** 1 person at `640x480` and `1280x720`, measuring `person_detector_ms`, `hand_ms`, `pose_ms`, end-to-end latency, RAM, and VRAM.
2. **Person-Count Scaling (1 to 5 People):** Measure `MultiPersonVisionPipeline.process_frame()` latency as `OBSERVED` tracks scale from `1` to `5`.
3. **Multi-Camera Load (1 vs 2 vs 3 USB Cameras):** Measure `MonitoringWorker` loop FPS, frame-drop rate in `CameraService`, and USB bus bandwidth saturation.
4. **Long-Duration Stability (2+ Hours):** Monitor RSS RAM (`psutil`), SQLite WAL size, and `SafeRide_Data/Training_Data/incoming/` FIFO cap stability.
5. **Accuracy & False-Alarm Evaluation:** Run `scripts/evaluate_video.py` on `PoliTo SFH` (positive) and `IPN Hand D0X` / `NVGesture` (negative) to measure Precision, Recall, F1, Confusion Matrix, and False Alarms per Hour (`FA/h`).
