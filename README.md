# SafeRide AI (`v2.0-dev`) — Passenger Safety & Security Operations Platform

Offline-first Windows 11 desktop platform built with **Python 3.11**, **PySide6**, **OpenCV**, **Ultralytics YOLO11n** (CUDA/CPU), **MediaPipe Hand Landmarker**, **RTMW-m ONNX (133-keypoint WholeBody)**, **EmotiEffLib ONNX**, **PyTorch + ONNX Runtime**, and **SQLite (WAL)** for real-time passenger distress detection, restraint/coercion monitoring, self-training temporal models, and tamper-evident local evidence management.

> **Disclaimer:** AI detections (hand gestures, facial distress, restraint/coercion cues, and VLM summaries) are treated as *potential safety alerts* for local demonstration and operator verification—never definitive proof of danger.

---

## 1. Framework & Model Stack

| Layer | Model / Tool | Backend & Device | Input / Output | Purpose |
|---|---|---|---|---|
| **Person Detection** | `YOLO11n` (`yolo11n.pt`) | PyTorch `2.5.1+cu124` (RTX 4050 CUDA `device: 0` / CPU fallback) | `416×416` BGR → COCO class `0` (`person`) boxes | Multi-person ROI detection (`conf >= 0.30`, `low_conf >= 0.15`) |
| **Multi-Person Tracking** | `ByteTrack` / `BoT-SORT` | Pure NumPy / `lap` | Normalized boxes + 2nd-stage low-conf association | Up to 5 tracks (`TRACK_001`..`TRACK_005`) with `OBSERVED` / `PREDICTED` / `LOST` gating |
| **Whole-Body Pose (Option A)** | `RTMW-m` (`rtmlib` `Wholebody`) | ONNX Runtime (`CUDAExecutionProvider` / `CPUExecutionProvider`) | `288×384` person crop → **133 keypoints** (`17` body, `6` feet, `68` face, `42` hands) | Anatomical tethering, wrist restraint, head/shoulder geometry |
| **Hand Landmarking** | `MediaPipe HandLandmarker` | TFLite XNNPACK (CPU, `IMAGE` mode) | Padded person crop (downscaled `<= 720px`) → `21×3` landmarks | Per-person isolated hand tracking + 86-dim feature extraction |
| **Facial Distress (Option A)** | `EmotiEffLib` (`enet_b0_8_best_vgaf`) | ONNX Runtime | `224×224` verified face ROI → 8 AffectNet probabilities | Per-person distress scoring (`Fear`, `Sadness`, `Anger`, `Surprise`) |
| **Hand Gesture Engine A** | `GestureStateMachine` | Deterministic Python/NumPy | `HandFeatures` (86-dim) | 3-stage *Canadian Signal for Help* temporal FSM |
| **Hand Gesture Engine B** | `GRU` / `LSTM` / `TCN` | PyTorch / ONNX Runtime | `(T=30, D=86)` sliding sequence → 3 classes | Self-trained temporal classifier (`emergency_sfh`, `normal`, `incomplete_sfh`) |
| **Event-Triggered VLM** | `SmolVLM2-500M` (CPU) / `Qwen3-VL-2B` (GPU) | Hugging Face `transformers` (`ThreadPoolExecutor(1)`) | 3 Set-of-Mark `[TRACK_xxx]` keyframes → strict JSON | Async kidnapping/coercion verification with `>= 4.0s` deterministic fallback |
| **Operator Cloud Review** | `GeminiVisionAssistant` | REST (`x-goog-api-key`, `gemini-3.5-flash-lite` + `404` fallback) | Evidence JPEG → JSON summary | Opt-in operator context review on saved evidence |

---

## 2. FPS Scaling & Real-Time Throughput Optimization

SafeRide AI preserves real-time responsiveness across CPU and RTX 4050 GPU setups using bounded buffers and adaptive scaling:

1. **GPU Acceleration (`torch 2.5.1+cu124` on RTX 4050):**
   - `PersonDetector` (`app/vision/person_detector.py`) auto-selects CUDA `device: 0`, reducing `YOLO11n@416` inference from `29.21 ms` (CPU) to **`14.78 ms` (`67.6 FPS`)**.
   - `PoseEstimator` (`app/vision/pose_estimator.py`) auto-selects `CUDAExecutionProvider` when available in `onnxruntime`, falling back to `CPUExecutionProvider`.
2. **Camera Capture & Resolution Fallback (`app/core/camera.py`):**
   - Uses `CAP_DSHOW` / `CAP_MSMF` with `CAP_PROP_BUFFERSIZE = 1` and a bounded frame slot (size `1–2`, overwriting stale frames so latency never accumulates).
   - Auto-detects slow/black `1280×720` UVC webcam streams (`dt > 0.75s` or near-zero luma) and falls back to `640×480` (`~30 FPS`).
3. **Crop Downscaling (`app/vision/person_pipeline.py`):**
   - `_resize_for_hand_tracker(max_dim=720)` downscales `1080p+` person crops via `cv2.INTER_AREA` before MediaPipe `HandLandmarker` (normalized `[0, 1]` coordinates remain scale-invariant).
4. **Occlusion & Async Isolation:**
   - `PREDICTED` and `LOST` tracks skip pose, hand, face-distress, and emergency inference completely.
   - `AsyncVLMVerifier` (`app/ai/vlm_verifier.py`) runs in a background thread with `ThreadPoolExecutor(max_workers=1)` and a bounded queue (`maxsize=2`, dropping oldest on overflow) so VLM latency never blocks `MonitoringWorker`.

---

## 3. Hand Sign Processing: Math & Temporal FSM

### A. Invariant Landmark Normalization (`app/ai/feature_extractor.py`)
Given 21 MediaPipe 3D landmarks $\mathbf{p}_i = (x_i, y_i, z_i)$ for $i \in \{0,\dots,20\}$:

1. **Wrist-Centered Translation & Left→Right Canonical Mirroring:**
   $$\mathbf{c}_i = \mathbf{p}_i - \mathbf{p}_0, \qquad c_{i,x} \leftarrow -c_{i,x} \;\text{ if Left hand}$$
2. **Palm-Scale Normalization:**
   $$s_{\text{palm}} = \max\left(\|\mathbf{c}_{9, xy}\|_2,\; 10^{-4}\right), \qquad \hat{\mathbf{p}}_i = \frac{\mathbf{c}_i}{s_{\text{palm}}}$$
3. **Palm Orientation Score (2D Cross Product):**
   $$s_{\text{face}} = \hat{p}_{5,x}\hat{p}_{17,y} - \hat{p}_{5,y}\hat{p}_{17,x}$$
   where $i=5$ is Index MCP and $i=17$ is Pinky MCP ($s_{\text{face}} > 0$ indicates palm facing camera).

### B. 86-Dimensional Feature Vector (`HandFeatures.to_feature_vector`)
- **Normalized Coordinates (`63` dims):** Flattened $\hat{\mathbf{p}} \in \mathbb{R}^{21 \times 3}$.
- **Joint Flexion Angles (`15` dims, divided by $180^\circ$):** For each triplet $(a, b, c)$ across all 5 fingers (3 joints/finger):
  $$\theta(a,b,c) = \arccos\left(\operatorname{clip}\left(\frac{(\mathbf{p}_a - \mathbf{p}_b)\cdot(\mathbf{p}_c - \mathbf{p}_b)}{\|\mathbf{p}_a - \mathbf{p}_b\|_2 \|\mathbf{p}_c - \mathbf{p}_b\|_2},\; -1,\; 1\right)\right) \cdot \frac{180}{\pi}$$
- **Fingertip Extension Ratios (`5` dims):** $r_k = \|\hat{\mathbf{p}}_{k, xy}\|_2$ for tips $k \in \{4, 8, 12, 16, 20\}$.
- **Thumb Tuck Ratio (`1` dim):**
  $$r_{\text{tuck}} = \min\left(\|\hat{\mathbf{p}}_{4,xy} - \hat{\mathbf{p}}_{17,xy}\|_2,\;\; 1.05\,\|\hat{\mathbf{p}}_{4,xy} - \hat{\mathbf{p}}_{13,xy}\|_2\right)$$
- **Palm Facing (`1` dim) & Normalized Wrist Velocity (`1` dim):**
  $$v_{\text{wrist}} = \frac{\|\mathbf{p}_{0,xy}(t) - \mathbf{p}_{0,xy}(t_0)\|_2}{\Delta t \cdot \max(s_{\text{palm}}, 0.05)}$$
- **Waving Cue (`waving_score`):** Counts horizontal sign reversals of $p_{0,x}$ over a $1.6\text{ s}$ window with step $> 0.12\,\max(s_{\text{palm}}, 0.05)$ and span $\ge 0.45\,s_{\text{palm}}$.

### C. 3-Stage Signal for Help FSM (`app/ai/state_machine.py`)
Per-hand isolated state machine enforcing strict chronological order:
$$\texttt{IDLE} \;\rightarrow\; \texttt{PALM\_DETECTED} \;\rightarrow\; \texttt{THUMB\_TUCKED} \;\rightarrow\; \texttt{FINGERS\_CLOSED} \;\rightarrow\; \texttt{EMERGENCY\_CONFIRMED} \;\rightarrow\; \texttt{COOLDOWN}$$
- **Finger Extension:** `ext >= 1.38 and pip_angle >= 135°` (or `ext >= 1.52` with `pip, dip >= 120°`).
- **Finger Curled:** `ext <= 1.22 or pip_angle <= 112°`.
- **Temporal Guards:** `min_stage_stability_sec = 0.12 s`, `gesture_sequence_window_sec = 3.0 s`, `max_tracking_interruption_sec = 0.35 s`, `duplicate_alert_cooldown_sec = 15.0 s`.

---

## 4. Situation Awareness, Anatomical Tethering & Restraint Math

### A. Frame Quality & Low-Light CLAHE (`app/vision/preprocessing.py`)
- Computes mean luma $\mu_Y$ and Laplacian blur variance $\sigma_{\text{blur}}^2 = \operatorname{Var}(\nabla^2 I_{\text{gray}})$ on a $160\times 120$ thumbnail.
- Quality factor $q \in [0.1, 1.0]$ penalizes low light ($\mu_Y < 55$), overexposure ($\mu_Y > 225$), and blur ($\sigma_{\text{blur}}^2 < 35$).
- When low-light, applies LAB L-channel CLAHE (`clipLimit=2.2`, `tileGridSize=(8, 8)`) on an inference copy while preserving the raw frame for evidence.

### B. Whole-Body 133-Keypoint Anatomical Tether Gate (`app/vision/pose_estimator.py`)
When two `OBSERVED` person boxes overlap with $\text{IoU} > 0.15$:
- **Shoulder Width Reference:** $w_s = \max(\|\mathbf{k}_5 - \mathbf{k}_6\|_2,\; 0.03)$ (fallback $0.35\,(x_2 - x_1)$).
- **Hand Tether:** Whole-body hand wrist (`91` Left, `112` Right) must satisfy $\|\mathbf{k}_{\text{hand\_wrist}} - \mathbf{k}_{\text{body\_wrist}}\|_2 \le 0.25\,w_s$, stay within the shoulder→elbow→wrist reach bound, and not lose confidence/proximity to an overlapping track.
- **Face Tether:** Centroid of 68 face keypoints (`23..90`) must sit above shoulder midpoint $\frac{1}{2}(\mathbf{k}_5 + \mathbf{k}_6)$ and align horizontally within $0.65\,w_s$ of nose/neck; otherwise `face_binding_status = "unverified_or_occluded"`.
- **MediaPipe Wrist Gate (`app/vision/person_pipeline.py`):** Discards any MediaPipe hand detection inside `TRACK_i`'s crop whose wrist is $> 0.45\,w_s$ from `TRACK_i`'s tethered wrist or closer to `TRACK_j`'s wrist.

### C. Per-Person Facial Distress & Occlusion (`app/vision/face_distress.py`)
- **AffectNet + Geometric Distress Score:**
  $$d_{\text{emo}} = 1.00\,P(\text{Fear}) + 0.65\,P(\text{Sadness}) + 0.55\,P(\text{Anger}) + 0.45\,P(\text{Surprise})$$
  Combined with 68-keypoint inner-brow elevation and mouth openness/stretch tension $d_{\text{geom}} \in [0, 1]$:
  $$\text{distress\_score} = \operatorname{clip}\left((0.72\,d_{\text{emo}} + 0.28\,d_{\text{geom}}) \cdot s_{\text{vis}} \cdot q,\; 0,\; 1\right)$$
- **Face Covered / Tied Detector (`>= 2.0 s`):** Triggers `face_covered_candidate = True` when shoulders (`5, 6`) have `conf > 0.60`, head ROI is inside frame, $\sigma_{\text{blur}}^2 \ge 35$ & $\mu_Y \ge 12$, and mean 68-face confidence $< 0.25$.
- **Back-of-Head Guard:** If ears (`3, 4`) are symmetrically visible (`conf >= 0.40`) while nose/eyes (`0, 1, 2`) are `< 0.25`, marks `possible_back_turned` (only escalated if paired with `hands_bound_candidate` or `coercion_context`); otherwise `full_face_occluded`.

### D. Spatial Restraint & Coercion Engine (`app/vision/surroundings_analyzer.py`)
Pure-NumPy per-frame engine keyed strictly by `track_id`:
- **Front/Side Bound Wrists (`>= 2.5 s`):** Both wrists (`9, 10`) have `conf >= 0.35`, normalized distance $\|\mathbf{w}_L - \mathbf{w}_R\|_2 / w_s < 0.28$, and relative inter-wrist velocity $< 0.35\,w_s/\text{s}$.
- **Behind-the-Back Bound Wrists (`>= 2.5 s`):** Elbows (`7, 8`) pulled inward $\|\mathbf{e}_L - \mathbf{e}_R\|_2 < 0.95\,w_s$ with upper arms angled down ($e_y > s_y$) while both wrists (`9, 10`) have `conf < 0.25`.
- **Pairwise Coercion (`TRACK_i`, `TRACK_j`):**
  - Normalized torso distance $d_{\text{norm}} = \|\mathbf{c}_j - \mathbf{c}_i\|_2 / w_{s,i}$ and approach velocity $v_{\text{app}} = (d_{\text{norm}}(t_0) - d_{\text{norm}}(t)) / \Delta t$.
  - **Physical Intrusion / Grabbing (`>= 0.5 s`):** `TRACK_j`'s wrist/hand enters `TRACK_i`'s upper-body box (head/neck/shoulders/torso).
  - **Lockstep Dragging (`>= 1.5 s`):** $d_{\text{norm}} < 1.0$, both speeds $> 0.015\text{ norm/s}$, and velocity cosine similarity $\frac{\mathbf{v}_i \cdot \mathbf{v}_j}{\|\mathbf{v}_i\|_2 \|\mathbf{v}_j\|_2} \ge 0.60$.

### E. Async Set-of-Mark VLM & Deterministic Fallback (`app/ai/vlm_verifier.py`)
- Maintains a 10s rolling raw frame ring buffer (~3 FPS sampled) per camera and renders crisp `[TRACK_001]` Set-of-Mark boxes onto 3 keyframes from the last `2.0 s`.
- When VLM is disabled, times out (`> 15.0 s`), or errors, a **deterministic `>= 4.0 s` fallback** fires `KIDNAPPING_RESTRAINT_SUSPECTED` if `hands_bound_candidate` (or non-benign `face_covered_candidate` + `coercion_context`) persists.

---

## 5. Evidence Integrity, Auto-Ack & GPS (`app/evidence/`, `app/location/`)

- **Immutable Original Evidence:** `SafeRide_Data/Evidence/YYYY/MM/<INCIDENT_ID>/original/<INCIDENT_ID>_<CAM_ID>.jpg` is written once and SHA-256 hashed (`compute_sha256`), never overwritten or annotated.
- **Snapshots & Manifests:** Auto-acknowledged incidents (`acknowledged_by: "AI_AUTO_VERIFIER"`, `auto_acknowledged: true`, `60.0 s` per-`(camera_id, track_id)` cooldown) write `_som.jpg`, `_ack.jpg` (with burned-in GPS + timestamp overlay), and optional `_pre.avi` strictly under `snapshots/`, recording hashes, `timestamp_utc`, `timestamp_local`, `unix_epoch_ms`, and `vlm_verification` in `manifest.json`.
- **Non-Blocking GPS (`app/location/gps_provider.py`):** Reads cached Windows `GeoCoordinateWatcher` fix or explicit `location.fixed_override_enabled` from `configs/default_config.json`; records `gps: null` and `location_status: "unavailable"` if unavailable (never fabricates coordinates).
- **Continuous 2s Training Capture:** Saves unpaused frames to `SafeRide_Data/Training_Data/incoming/` with FIFO eviction capped at `max_incoming_training_images = 500`.

---

## 6. Self-Training Temporal ML Pipeline (`ml/`)

- **Participant-Disjoint Splitting (`ml/datasets/splitter.py`):** `split_by_participant` ensures zero participant leakage across train (`70%`), validation (`15%`), and test (`15%`) splits.
- **Temporal Architectures (`ml/architectures/temporal_models.py`, `ml/training/trainer.py`):**
  - Supports **GRU**, **LSTM**, and **TCN** over time-normalized sequences (`seq_len = 30`, `input_dim = 86`, `hidden_dim = 64`, `num_layers = 2`, `dropout = 0.25`).
  - Trained with class-weighted `CrossEntropyLoss` (weights clipped to `[0.5, 5.0]`), `Adam` (`lr = 1e-3`, `weight_decay = 1e-4`), and post-hoc **temperature scaling** (`fit_temperature_scalar`) for calibrated probabilities.
- **ONNX Export & Hybrid Mode (`ml/export/onnx_exporter.py`, `app/ai/hybrid_classifier.py`):** Exports `.onnx` + metadata JSON to `models/exported/` for CPU/GPU inference; **Hybrid Mode** requires both calibrated Engine B probability $\ge 0.85$ and Engine A temporal FSM stage agreement.

---

## 7. Quick Start, Tests & Docs

```powershell
# 1. Create Python 3.11 .venv, install dependencies, and download base models
.\setup.ps1

# 2. Download & verify Option A ONNX / local VLM models (add --skip-vlm to skip HF VLM weights)
.\.venv\Scripts\python.exe scripts\download_option_a_models.py --skip-vlm

# 3. Launch SafeRide AI
.\run.ps1

# 4. Run full test suite (35 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 5. Build standalone Windows executable
.\build.ps1
```

### Documentation
- [info.md](info.md) — Authoritative system specification
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — Phase implementation roadmap
- [ARCHITECTURE.md](ARCHITECTURE.md) — Layered architecture & threading model
- [DESIGN.md](DESIGN.md) — UI/UX monochrome design specification
- [ai_handover_state.md](ai_handover_state.md) — Current session state & benchmarks
- [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) & [docs/TEST_REPORT.md](docs/TEST_REPORT.md)
