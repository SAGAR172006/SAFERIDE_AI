# SafeRide AI — Detailed Technical Overview & Mathematical Reference

> **Repository:** `c:\mini-project-5th`  
> **Version:** `2.0-dev` (Phase 1 MVP + Phase 2A Multi-Person Tracking + Option A Whole-Body 133-kpt + Phase 2B Restraint/Surroundings/VLM Auto-Ack)  
> **Runtime Verified:** Windows 11 · Python `3.11.9` (`.venv`) · PySide6 `6.8.3` · PyTorch `2.5.1+cu124` (NVIDIA RTX 4050 `6141 MiB`) · ONNX Runtime `1.20.1` · `rtmlib 0.0.16` · `emotiefflib 1.1.1` · `transformers 4.51.3` · MediaPipe `0.10.21` · Ultralytics `8.3.253` · OpenCV `4.11.0.86`  
> **Verification Status:** `35/35` pytest passing (`tests/test_kidnapping_auto_ack.py` + full suite)  
> **Related Audit Dossier:** [SAFERIDE_COMPLETE_TECHNICAL_AUDIT.md](file:///c:/mini-project-5th/info/SAFERIDE_COMPLETE_TECHNICAL_AUDIT.md)

---

## 1. Project Overview & Runtime Architecture

**SafeRide AI** (*"Gestures Based Security Alert System Through Cameras"*) is an offline-first Windows 11 desktop passenger-safety monitoring application. It detects the **Canadian Signal for Help** (a 3-stage distress hand gesture) across 1–N USB cameras, tracks up to 5 people per camera using temporary session-only IDs, captures SHA-256-verified local evidence with Windows OS location coordinates, and logs incidents in SQLite for operator review.

### Execution Topology (Single-Process, Multi-Threaded)
- **Entry Point (`main.py`):** Initializes rotating logging (`logs/saferide_ai.log`), loads `.env` (`app/core/env_loader.py`), applies `app/ui/styles/dark_theme.qss`, initializes `ConfigManager` (`configs/default_config.json` + `configs/user_config.json`) and `DatabaseManager` (`data/saferide_ai.db` in WAL mode), and launches `SafeRideMainWindow`.
- **Main Thread (`app/ui/main_window.py`):** Hosts 5 PySide6 tabs (`Live Monitoring`, `Incident History`, `Evidence`, `Analytics`, `Settings`) and `EmergencyAlertBanner`. Receives background updates via Qt Signals on `EventBus` (`app/core/event_bus.py`).
- **Background AI Thread (`app/workers/monitoring_worker.py`):** `MonitoringWorker(QThread)` pulls latest frames from `CameraManager`, runs `MultiPersonVisionPipeline`, triggers incidents via `IncidentManager`, and persists evidence/telemetry.
- **Database (`data/saferide_ai.db`):** 4 SQLite tables (`incidents`, `evidence_records`, `operational_sessions`, `evaluation_runs`).

> **Note:** Detected gestures are strictly treated as *potential distress cues* requiring human verification; no external emergency dispatch is connected.

---

## 2. Camera Capture, Resolution Fallback, Preprocessing & Scaling

### A. USB Camera Discovery & Capture (`app/camera/usb_discovery.py`, `app/core/camera.py`, `app/camera/camera_manager.py`)
- **Non-Disruptive Discovery:** Queries Windows `Win32_PnPEntity` (`PNPClass in ('Camera', 'Image')`) via PowerShell, skips device indices already active in `CameraManager` (so open DirectShow handles are not interrupted), and probes remaining indices `0..5` with `cv2.CAP_DSHOW`.
- **720p Black-Frame Auto-Fallback:** In `CameraService._open_capture()`, if a requested resolution is `> 640x480` and the warmup frame has `mean_luma < 1.0` or `read_dt > 0.75s` (mitigating a verified `USB2.0 HD UVC WebCam` driver quirk at `1280x720`), it automatically falls back to `640x480`.
- **Bounded Frame Queue:** `collections.deque(maxlen=2)` stores `FramePacket`s. `get_latest_frame()` returns the newest frame and discards older buffered frames to prevent latency buildup.
- **Disconnect Recovery:** Read failures mark `DEGRADED`; after `PROLONGED_LOSS_SEC = 2.5s`, it marks `DISCONNECTED`, releases the handle, and attempts reconnection every `2.0s`.

### B. Low-Light Preprocessing & Crop Scaling (`app/vision/preprocessing.py`, `app/vision/person_pipeline.py`)
There is **no AI super-resolution/upscaling** in the codebase. Instead, the pipeline performs quality-aware contrast enhancement and downscaling:
1. **Frame Quality Assessment (`FramePreprocessor.assess_and_prepare`):**
   - Resizes raw BGR to `160x120`, converts to grayscale $G$, and computes mean luminance and Laplacian blur variance:
     $$\mu_{\text{luma}} = \text{mean}(G), \qquad \sigma^2_{\text{blur}} = \text{Var}(\nabla^2 G)$$
   - Computes quality factor $q \in [0.1, 1.0]$ starting at $1.0$ and scaling by $\max(0.35, \mu_{\text{luma}}/55)$ if $\mu_{\text{luma}} < 55$, $0.65$ if $\mu_{\text{luma}} > 225$, and $\max(0.40, \sigma^2_{\text{blur}}/35)$ if $\sigma^2_{\text{blur}} < 35$.
2. **Conditional CLAHE:** When $\mu_{\text{luma}} < 55$ (`is_low_light`), converts a **copy** to LAB color space and applies `cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))` to the `L` channel only. The original raw frame is preserved untouched for evidence storage.
3. **Person-Crop Extraction & Downscaling (`MultiPersonVisionPipeline`):**
   - Extracts each `OBSERVED` person's bounding box padded by `pad_ratio = 0.18`.
   - `_resize_for_hand_tracker()` downscales crops whose longest dimension exceeds `720px` (`cv2.INTER_AREA`) before MediaPipe inference (normalized `[0, 1]` landmarks are scale-invariant).
   - `_map_hand_to_full_frame()` projects crop-normalized coordinates $(x_c, y_c)$ back to full-frame $[0, 1]$ coordinates:
     $$x_{\text{full}} = x_1 + x_c \cdot (x_2 - x_1), \qquad y_{\text{full}} = y_1 + y_c \cdot (y_2 - y_1)$$

---

## 3. AI Models, Tracking Algorithms & Mathematics

### A. Person Detection — `YOLO11n` (`app/vision/person_detector.py`)
- **Model:** Ultralytics `models/pretrained/yolo11n.pt` (`5.61 MB`), restricted to COCO class `0` (`person`).
- **Parameters:** `yolo_imgsz = 416` (default; configurable `320/480/640`), `low_conf_threshold = 0.15` (feeds ByteTrack's 2nd-stage occlusion matching), `device = "auto"` (selects CUDA `device: 0` on RTX 4050: **`14.78 ms` / `67.6 FPS`** vs `29.21 ms` CPU). Filters out boxes with normalized width `< 0.02` or height `< 0.04`.

### B. Multi-Person Tracking — `ByteTrack` & `BoT-SORT` (`app/vision/multi_person_tracker.py`)
Enforces `max_people = 5` (`TRACK_001`..`TRACK_005`, session-only).
1. **8-State Constant-Velocity Kalman Filter (`_KalmanBoxTracker`):**
   - State vector: $\mathbf{x} = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T$.
   - Prediction ($\Delta t \in [0.005, 0.5]$ s):
     $$\mathbf{x}_{k|k-1} = F \mathbf{x}_{k-1}, \qquad P_{k|k-1} = F P_{k-1} F^T + Q$$
     where $F$ has $1$ on the diagonal and $\Delta t$ on $(i, i+4)$ for $i \in \{0..3\}$, and $Q = 0.015 \Delta t \cdot \text{diag}(1,1,1,1,2,2,2,2)$.
   - Measurement update ($\mathbf{z} = [c_x, c_y, w, h]^T$, $H = [I_4 \mid 0_4]$, $R = 0.01 I_4$):
     $$K = P_{k|k-1} H^T (H P_{k|k-1} H^T + R)^{-1}, \qquad \mathbf{x}_k = \mathbf{x}_{k|k-1} + K(\mathbf{z} - H\mathbf{x}_{k|k-1})$$
2. **Two-Stage Hungarian Assignment (`scipy.optimize.linear_sum_assignment`):**
   - **Stage 1:** Matches all tracks against high-confidence detections ($c \ge 0.45$, $\text{IoU} \ge 0.25$).
   - **Stage 2:** Matches remaining unmatched tracks against low-confidence detections ($0.15 \le c < 0.45$, $\text{IoU} \ge 0.15$) for occlusion recovery.
   - **ByteTrack Cost:** $C_{i,j} = 1 - \text{IoU}(b_i, d_j)$.
   - **BoT-SORT Cost:** Extracts an $L_2$-normalized `16x8` HSV torso histogram $\mathbf{h}$ from `[0.15..0.85]x`, `[0.15..0.65]y`, updates via EMA $\mathbf{h}_t \leftarrow \text{norm}(0.8\mathbf{h}_t + 0.2\mathbf{h}_d)$, and computes:
     $$C_{i,j} = 0.60(1 - \text{IoU}_{i,j}) + 0.25(1 - \mathbf{h}_i \cdot \mathbf{h}_j) + 0.15 \min\!\left(1, \frac{\|\mathbf{c}_i - \mathbf{c}_j\|_2}{0.35}\right)$$
3. **Occlusion & Safety Gating:** Unmatched tracks enter `PREDICTED` with exponential confidence decay:
   $$c(t) = c_{\text{base}} \cdot \exp\!\big(-1.2 \cdot (t - t_{\text{last\_obs}})\big)$$
   After `max_occlusion_sec = 1.2s`, tracks expire to `LOST`. `MultiPersonVisionPipeline` **blocks** `PREDICTED` tracks from hand inference, pose inference, or emergency triggers.

### C. Whole-Body 133-Keypoint Pose & Anatomical Tethering (`app/vision/pose_estimator.py`, `app/vision/person_pipeline.py`)
- **Backends:** `rtmw_wholebody` (Option A default: `RTMW-m` ONNX via `rtmlib.Wholebody`, auto-selecting `CUDAExecutionProvider` or `CPUExecutionProvider`), plus backward-compatible `rtmpose`, `yolo_pose`, and `disabled`.
- **133 COCO-WholeBody Keypoints:** Mapped to full-frame `[0, 1]` coordinates per `OBSERVED` crop: Body (`0..16`), Feet (`17..22`), Face (`23..90`, 68 keypoints), Left Hand (`91..111`, 21 keypoints), Right Hand (`112..132`, 21 keypoints).
- **Anatomical Tether Gate (`verify_anatomical_tethering`):** When two `OBSERVED` person boxes overlap ($\text{IoU} > 0.15$):
  - Rejects hand keypoint clusters (`91..111` or `112..132`) unless the wrist aligns within $\le 0.25\,w_s$ of that track's own body wrist (`9` or `10`) along the shoulder→elbow→wrist chain and wins confidence against overlapping tracks.
  - Rejects 68 face keypoints (`23..90`) unless their centroid sits above shoulder midpoint $\frac{1}{2}(\mathbf{k}_5 + \mathbf{k}_6)$ and aligns within $0.65\,w_s$ of nose/neck; else sets `face_binding_status = "unverified_or_occluded"`.
- **MediaPipe Wrist-Tether Gate (`_filter_hands_by_wrist_tether`):** When `rtmw_wholebody` is active and tracks overlap, discards MediaPipe hand detections inside `TRACK_i`'s crop whose wrist is $> 0.45\,w_s$ from `TRACK_i`'s tethered wrists or closer to `TRACK_j`'s wrist.

### D. Hand Tracking & 86-Dim Feature Extraction (`app/ai/hand_tracker.py`, `app/ai/identity_tracker.py`, `app/ai/feature_extractor.py`)
- **MediaPipe HandLandmarker:** `models/pretrained/hand_landmarker.task` (`7.82 MB`, `IMAGE` mode in `MonitoringWorker` to avoid monotonic timestamp collisions across crops). Outputs `21x3` normalized landmarks, `21x3` metric `world_landmarks`, `handedness`, and `quality_score = 0.7 * handedness_score + 0.3 * clip(box_area / 0.01, 0.2, 1.0)`.
- **HandIdentityTracker:** Per-person greedy matching minimizing `dist - 0.35 * IoU + hand_penalty` (`0.15` if handedness differs), tolerating `0.35s` drops.
- **Invariant Normalization & 86-Dim Vector (`FeatureExtractor.extract`):**
  1. **Translation & Mirroring:** Center on wrist $\mathbf{p}_0$: $\mathbf{c}_i = \mathbf{p}_i - \mathbf{p}_0$. If `Left` hand, mirror X: $c_{i,x} \leftarrow -c_{i,x}$.
  2. **Palm Scale:** $s = \max(\|\mathbf{c}_9\|_2, 10^{-4})$. Normalized coords: $\hat{\mathbf{p}}_i = \mathbf{c}_i / s$ (`63` dims).
  3. **Palm Facing Score:** $\text{palm\_facing} = \hat{p}_{5,x}\hat{p}_{17,y} - \hat{p}_{5,y}\hat{p}_{17,x}$.
  4. **15 Joint Angles:** 3 angles per finger (from `world_landmarks` when non-degenerate), divided by $180^\circ$:
     $$\theta(A, B, C) = \arccos\!\left(\text{clip}\!\left(\frac{(A-B)\cdot(C-B)}{\|A-B\|\|C-B\|}, -1, 1\right)\right)$$
  5. **5 Extension Ratios:** $e_k = \|\hat{\mathbf{p}}_{\text{tip}_k, :2}\|_2$ for tips `{4, 8, 12, 16, 20}`.
  6. **Thumb Tuck Ratio:** $r_{\text{tuck}} = \min(\|\hat{\mathbf{p}}_{4,:2} - \hat{\mathbf{p}}_{17,:2}\|_2,\; 1.05\|\hat{\mathbf{p}}_{4,:2} - \hat{\mathbf{p}}_{13,:2}\|_2)$.
  7. **Motion & Waving:** Scale-normalized `wrist_velocity` and `waving_score` (horizontal direction reversals over `1.6s` with step $> 0.12 s$ and span $\ge 0.45$).

---

## 4. Hand Sign Stages — 3-Stage Signal for Help FSM (`app/ai/state_machine.py`)

Per-hand isolated FSM (`GestureStateMachine`, Engine A):
- **Finger States:** Extended if `(ext >= 1.38 and pip_angle >= 135°)` or `(ext >= 1.52 and pip_angle >= 120° and dip_angle >= 120°)`; Curled if `ext <= 1.22` or `pip_angle <= 112°`.
- **Quality Gate:** Transitions require `quality_score >= 0.45`.
- **3-Stage Sequence (within `gesture_sequence_window_sec = 3.0s`):**
  1. **Stage 1 (`PALM_DETECTED`):** `ext_count >= 4`, `thumb_tuck_ratio >= 0.70`, `thumb_ext >= 0.85`, `not waving_cue`, held `>= 0.12s`.
  2. **Stage 2 (`THUMB_TUCKED`):** `ext_count >= 3`, `curled_count <= 1`, `thumb_tuck_ratio <= 0.78`, held `>= min(0.12, 0.05) = 0.05s`. (Jumping directly to closed fist for `0.12s` triggers `S3_SKIP` rejection as `Incomplete Signal for Help`.)
  3. **Stage 3 (`EMERGENCY_CONFIRMED` -> immediate `COOLDOWN`):** `curled_count >= 3` and `thumb_tuck_ratio <= 0.78`, held `>= min(0.12, 0.06) = 0.06s`. Triggers incident once, then enters `15.0s` cooldown.
- **Other Static Classes:** `Open palm`, `Thumbs up`, `Victory sign`, `Pointing`, `Closed fist`, `Casual waving` (`waving_score >= 0.40`), `Repeated waving` (`>= 0.75`, `EXPERIMENTAL_CUE`, never triggers emergency).

---

## 5. Temporal ML Models (Engine B), Hybrid Consensus & AI Feedback/Training

### A. Temporal Architectures & Calibration (`ml/architectures/temporal_models.py`, `app/ai/model_inference.py`, `app/ai/hybrid_classifier.py`)
- **Architectures:** `GestureGRU` (2-layer Bi-GRU, `hidden=64`), `GestureLSTM` (2-layer Bi-LSTM, `hidden=64`), `GestureTCN` (3 residual dilated 1D conv blocks, `kernel=3`, dilations `1, 2, 4`), pooling `0.5 * last_step + 0.5 * mean_over_time`.
- **Inference & Temperature Scaling:** `TrainedGestureModel` buffers `2.5s` of 86-dim vectors, linearly interpolates to `seq_len = 30`, runs ONNX Runtime (`CPUExecutionProvider`) or PyTorch CPU, and applies temperature-scaled softmax:
  $$P(y = i \mid \mathbf{z}) = \frac{\exp(z_i / T)}{\sum_{j} \exp(z_j / T)}$$
  where $T \in [0.1, 10.0]$ is fit on validation logits via `L-BFGS` NLL minimization.
- **Hybrid Mode:** Requires Engine A `stage_2_thumb` agreement + Engine B `emergency_sfh >= 0.85` to trigger, and downgrades Engine A emergencies to `Unconfirmed` if Engine B predicts a non-emergency class with `prob >= 0.75`.
- **Current Status:** **No trained model weights exist** in `models/checkpoints/` or `models/exported/`. Engine A (`rule_based`) is active by default.

### B. Feedback & Training Pipeline
- **Stage 2 Interactive Feedback (`app/ui/pages/live_monitoring_page.py`):** Entering Stage 2 triggers a 6-second `"Stage 2 cleared — Did it work?"` prompt (`Yes`/`No`, auto-`No` on timeout or drop) logged to `SafeRide_Data/stage2_feedback.jsonl`.
- **2-Second Incoming Capture (`app/workers/monitoring_worker.py`):** Saves a JPEG every `2.0s` (when unpaused) to `SafeRide_Data/Training_Data/incoming/<CAM_ID>/` with FIFO eviction above `500` images, indexed in `incoming_index.csv`.
- **Offline Training (`ml/`):** Participant-disjoint splitting (`ml/datasets/splitter.py`, $\ge 3$ participants), train-only augmentation (`82–100%` speed warp, $\sigma=0.012$ Gaussian jitter, frame dropout), class-weighted `CrossEntropyLoss` + `AdamW`, and ONNX export (`opset=14`, parity check $\le 10^{-3}$). *Note:* `Dataset & Training` UI tab was removed in favor of `EvidencePage`, leaving `TrainingWorker` unused in the UI.
- **Opt-in Gemini Assist (`app/ai/gemini_assist.py`):** Calls `gemini-3.5-flash-lite` via REST (`x-goog-api-key` header, `GEMINI_API_KEY` from `.env`, with automatic `404` fallback across `gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-flash-latest`) when triggered from `EvidencePage`.

---

## 5B. Phase 2B Situation Awareness, Facial Distress & Async VLM Auto-Ack

### A. Per-Person Facial Distress & Occlusion (`app/vision/face_distress.py`)
- **Emotion & Geometric Distress:** Crops a tight ROI strictly from `TRACK_i`'s verified 68 face keypoints, runs `EmotiEffLib` (`enet_b0_8_best_vgaf` ONNX, 8 AffectNet classes), and combines weighted probabilities with 68-keypoint inner-brow/mouth tension cues:
  $$d_{\text{emo}} = 1.00\,P(\text{Fear}) + 0.65\,P(\text{Sadness}) + 0.55\,P(\text{Anger}) + 0.45\,P(\text{Surprise})$$
  $$\text{distress\_score} = \operatorname{clip}\!\big((0.72\,d_{\text{emo}} + 0.28\,d_{\text{geom}}) \cdot s_{\text{vis}} \cdot q,\; 0,\; 1\big)$$
- **Face Covered / Tied Detector (`>= 2.0 s`):** Flags `face_covered_candidate = True` when shoulders (`5, 6`) have `conf > 0.60`, head ROI is inside frame, $\sigma_{\text{blur}}^2 \ge 35$ & $\mu_{\text{luma}} \ge 12$, and mean 68-face confidence $< 0.25$.
- **Back-of-Head Guard:** Symmetrically visible ears (`3, 4` `conf >= 0.40`) with absent nose/eyes (`0, 1, 2` `< 0.25`) marks `possible_back_turned` (escalated only if paired with `hands_bound_candidate` or `coercion_context`) vs `full_face_occluded`.

### B. Spatial Restraint & Coercion Engine (`app/vision/surroundings_analyzer.py`)
Pure-NumPy per-frame computation across `OBSERVED` tracks producing a strict `track_id`-keyed snapshot:
- **Front/Side Bound Wrists (`>= 2.5 s`):** Wrists (`9, 10`) `conf >= 0.35`, $\|\mathbf{w}_L - \mathbf{w}_R\|_2 / w_s < 0.28$, relative inter-wrist velocity $< 0.35\,w_s/\text{s}$.
- **Behind-the-Back Bound Wrists (`>= 2.5 s`):** Elbows (`7, 8`) inward $\|\mathbf{e}_L - \mathbf{e}_R\|_2 < 0.95\,w_s$, $e_y > s_y$, and both wrists `conf < 0.25`.
- **Pairwise Coercion (`TRACK_i`, `TRACK_j`):** Computes normalized torso distance $d_{\text{norm}} = \|\mathbf{c}_j - \mathbf{c}_i\|_2 / w_{s,i}$, approach velocity $(d_{\text{norm}}(t_0) - d_{\text{norm}}(t))/\Delta t$, **physical intrusion** (hand/wrist inside `TRACK_i`'s upper-body box `>= 0.5 s`), and **lockstep dragging** ($d_{\text{norm}} < 1.0$, speeds $> 0.015\text{ norm/s}$, $\cos(\mathbf{v}_i, \mathbf{v}_j) \ge 0.60$, `>= 1.5 s`).

### C. Async Set-of-Mark VLM & Auto-Ack (`app/ai/vlm_verifier.py`, `app/incidents/manager.py`)
- **Non-Blocking Execution:** Dedicated `ThreadPoolExecutor(max_workers=1)` + bounded queue (`maxsize=2`) + 10s rolling raw frame ring buffer (~3 FPS sampled). Renders `[TRACK_001]` Set-of-Mark boxes onto 3 keyframes (last `2.0 s`) for local HF VLM (`SmolVLM2-500M-Video-Instruct` on CPU / `Qwen3-VL-2B-Instruct` on GPU; cached via `scripts/download_option_a_models.py`).
- **Deterministic Fallback (`>= 4.0 s`):** Triggers `KIDNAPPING_RESTRAINT_SUSPECTED` if `vlm.enabled = false`, VLM times out (`> 15.0 s`), or inference errors.
- **Auto-Acknowledgement & Cooldown:** Enforces `60.0 s` per-`(camera_id, track_id)` cooldown and logs `status = "Acknowledged"` with `acknowledged_by: "AI_AUTO_VERIFIER"`, `auto_acknowledged: true`, `timestamp_utc`, `timestamp_local`, `unix_epoch_ms`, `location_status`, and `vlm_verification`.

---

## 6. Evidence Protection & Data Integrity (`app/evidence/storage.py`)

- **Immediate Capture:** On incident creation, `save_incident_evidence()` writes `SafeRide_Data/Evidence/YYYY/MM/<INCIDENT_ID>/original/<INCIDENT_ID>_<CAM_ID>.jpg` (JPEG quality `95`, never overwrites), computes **SHA-256** of the file bytes (`compute_sha256`), and writes `manifest.json` + SQLite `evidence_records`.
- **Acknowledgment Isolation:** `record_acknowledgment()` updates `manifest.json` (`acknowledged_at`, `acknowledgment_location`, plus `acknowledged_by`, `auto_acknowledged`, `timestamp_utc`, `timestamp_local`, `unix_epoch_ms`, `location_status`, `vlm_verification` for auto-ack) and saves `snapshots/<ID>_<CAM>_ack.jpg`, `snapshots/<ID>_<CAM>_som.jpg` (with burned-in GPS + timestamp overlay), and optional `snapshots/<ID>_<CAM>_pre.avi` without ever modifying `original/`.
- **Verification:** `EvidencePage` recomputes SHA-256 on demand (`Verify SHA-256`) and reports `VERIFIED`, `MODIFIED`, or `MISSING`.
- **Limitation:** SHA-256 provides **tamper detection only**; Phase 2E (`AES-256-GCM` encryption, `Ed25519` signatures, hash-chained audit logs) is not yet implemented.

---

## 7. GPS, Location & Leaflet Map (`app/location/gps_provider.py`, `app/ui/pages/evidence_page.py`)

- **Location Acquisition:** `LocationService` supports an optional static-camera override (`location.fixed_override_enabled`, `fixed_lat`, `fixed_lon` in `configs/default_config.json`) and otherwise runs a background PowerShell `System.Device.Location.GeoCoordinateWatcher` query on startup and every `60s`. Auto-trigger/auto-ack reads the cached fix non-blockingly and records `gps: null` with `location_status: "unavailable"` if denied or `Unknown` (never fabricates coordinates).
- **Map Rendering:** `EvidencePage` embeds `QWebEngineView` running **Leaflet 1.9.4** (OpenStreetMap street tiles + Esri World Imagery satellite toggle), displaying a green **Device Self-Location** pin (with accuracy circle) and red **Incident Evidence** pins.
