# SafeRide AI — Actual Performance & Testing Report (Phase 1 MVP)

> **Environment:** Windows 11 · Python 3.11.9 (`.venv`) · AMD Ryzen 7 7735HS · Integrated `USB2.0 HD UVC WebCam` · CPU Runtime (`MediaPipe XNNPACK` + `ONNX Runtime CPU` + `PyTorch 2.5.1+cpu`)

---

## 1. Test Classification (Strict Separation)

1. **Automated Unit & Integration Tests (`pytest -v`):** **18 / 18 PASSED** in `8.91s`.
   - `tests/test_config_and_camera.py`: Config validation, persistence, default restoration, and graceful error handling on invalid camera index `99`.
   - `tests/test_features.py`: Joint angle geometry (`90°`, `180°`), translation/scale/left-right mirror invariance, 86-dim feature vector shape.
   - `tests/test_state_machine.py`: Valid 3-stage Signal for Help triggering once followed by `COOLDOWN`, zero false triggers across normal poses (`open_palm`, `closed_fist_outside`, `thumbs_up`, `victory`, `pointing`), incomplete sequence rejection (skipped thumb tuck, expired window, reversed order), and experimental `repeated_waving` logging without emergency trigger.
   - `tests/test_identity_and_multi_hand.py`: Two-hand non-interference (Hand 1 stages 1+2 + Hand 2 stage 3 does NOT trigger) and brief `0.20s` tracking-loss preservation.
   - `tests/test_incidents_and_db.py`: SQLite persistence across reopen, per-hand duplicate cooldown without blocking other hands or Manual SOS, status updates (`False alarm`), CSV export.
   - `tests/test_ml_pipeline.py`: Participant-disjoint splitting (`zero leakage`, `<3 participants` rejection), end-to-end GRU training on synthetic pipeline fixtures + ONNX export + ONNX Runtime loading, missing/corrupted model fallback to Engine A.
   - `tests/test_ui_smoke.py`: Offscreen PySide6 `SafeRideMainWindow` construction (5 pages), Manual SOS trigger, and clean shutdown.
   - *Note:* Synthetic landmark generators in `tests/synthetic_landmarks.py` verify pipeline mechanics and state logic only; they do **not** represent real-world dataset accuracy.

2. **Real Webcam & MediaPipe Benchmark (`scripts/benchmark_runtime.py`):**
   - **Discovered Camera:** `Camera 0 (640x480) [DSHOW]`
   - **Live Camera Test:** `ok (45 frames)` at `640x480`
   - **Measured Live Camera FPS:** **`30.28 FPS`**
   - **Measured Live Pipeline Avg Latency (MediaPipe + Identity + Features + FSM):** **`25.23 ms`** (`39.6 FPS` equivalent)
   - **Synthetic 720p MediaPipe Avg Latency:** **`21.24 ms`** (`47.1 FPS` equivalent)
   - **Measured Process RAM:** **`117.2 MB`** (well under the `1.5 GB` target)

3. **Prerecorded Video Regression Runner (`scripts/evaluate_video.py`):**
   - Executed on 30-frame `640x480 @ 30 FPS` test video: `0` false emergency triggers (`0.0 FA/h`), **`18.47 ms`** average inference latency.

4. **Windows GUI Launch Verification (`main.py`):**
   - Launched full PySide6 GUI via `.venv\Scripts\python.exe main.py` and verified live window remained responsive over 3s startup check with zero crashes (`GUI_LAUNCH_ALIVE=True`).

5. **Tests Requiring Manual Interactive Verification (Not Automated):**
   - Live human webcam demonstration of all 11 gesture classes under varying indoor/cabin lighting and camera angles.
   - Real-world multi-hour **False Alarms per Hour (FA/h)** measurement on unscripted human recordings (e.g., `IPN Hand D0X` / `Drive&Act` / custom participant sessions).
   - Executable packaging execution (`.\build.ps1` via PyInstaller — script created and PyInstaller 6.22.3 installed, full `.exe` bundle generation deferred for user execution on demand).

---

## 2. Engineering Findings & Limitations
- **Laptop Webcam 720p Driver Behavior:** Testing on `USB2.0 HD UVC WebCam` revealed that requesting `1280×720` via DirectShow produces black (`mean_luma=0.0`) frames at `1.0 FPS`, whereas `640×480` delivers bright (`mean_luma=132–143`) frames at `29.4–30.3 FPS`. `CameraService._open_capture()` now automatically detects dark/slow `>480p` warmup frames and falls back to `640×480`, and `default_config.json` defaults to `640×480` (still configurable to `720p`/`1080p` for external HD USB cameras).
- **GPU Status:** `nvidia-smi` failed with permission restriction in the current environment (`AMD Radeon(TM) Graphics` active); CPU PyTorch `2.5.1+cpu` and MediaPipe XNNPACK CPU delegates run smoothly above `39 FPS` equivalent inference.
- **Trained Model Status:** No external Signal for Help dataset has been downloaded or human-recorded yet; therefore, Engine A (`Rule-Based`) is active by default and no real-world trained-model accuracy is claimed.
