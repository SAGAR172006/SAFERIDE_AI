# SafeRide AI — Model and Algorithm Inventory

> **Audit Scope:** Every AI model, computer vision model, tracking algorithm, rule-based FSM, statistical/preprocessing filter, and training architecture present in `c:\mini-project-5th`.
> **Runtime Verified:** Python `3.11.9`, PyTorch `2.5.1+cpu` (`torch.cuda.is_available() == False`), ONNX Runtime `1.20.1` (`['AzureExecutionProvider', 'CPUExecutionProvider']`), MediaPipe `0.10.21`, Ultralytics `8.3.253`, OpenCV `4.11.0.86`, rtmlib `0.0.16`.

---

## 1. Master Model & Algorithm Summary Table

| Model / Algorithm | Category | Task | Version / Weights | Input | Output | Runtime | Hardware | Implementation Status |
|---|---|---|---|---|---|---|---|---|
| **YOLO11n (`yolo11n.pt`)** | AI Model (Object Detector) | Person detection (COCO class `0` only) | `yolo11n.pt` (5,613,764 B) | BGR image, resized to `yolo_imgsz` (`416` default; `320/480/640`) | Normalized `(x1, y1, x2, y2)`, `confidence` (`>= 0.15` low, `0.30` config) | Ultralytics `8.3.253` / PyTorch `2.5.1+cpu` | CPU (`device="auto"` resolves `"cpu"` while CUDA disabled) | **Implemented & Verified** (smoke + `benchmark_phase2a.py`) |
| **MediaPipe HandLandmarker** | AI Model (Landmark Detector) | 21-point 3D hand landmark & handedness extraction | `hand_landmarker.task` (7,819,105 B, float16) | RGB image (`IMAGE` mode per-person crop resized `<=720px`, or `VIDEO` mode in scripts) | `21x3` normalized & world landmarks, `handedness`, `quality_score` | `mediapipe 0.10.21` Tasks Vision (XNNPACK) | CPU | **Implemented & Verified** |
| **RTMPose-t (ONNX)** | AI Model (Pose Estimator) | 17-keypoint COCO whole-body pose on person crop | `rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip` (remote URL in `pose_estimator.py:63`) | BGR person crop + `bboxes=[[0, 0, cw, ch]]`, `192x256` | `17x2` normalized `[0,1]` keypoints + `17` scores | `rtmlib 0.0.16` + `onnxruntime 1.20.1` | CPU (`device="cpu"` hardcoded in `monitoring_worker.py:303`) | **Implemented & Benchmarked** (`pose_backend="disabled"` by default in config) |
| **YOLO11n-Pose (`yolo11n-pose.pt`)** | AI Model (Pose Estimator) | Alternative 17-keypoint COCO pose on person crop | `yolo11n-pose.pt` (6,255,593 B) | BGR person crop, `imgsz=256`, `conf=0.25` | `17x2` normalized `[0,1]` keypoints + `17` scores | Ultralytics `8.3.253` / PyTorch `2.5.1+cpu` | CPU (`device="cpu"`) | **Implemented & Benchmarked** (disabled by default) |
| **GestureGRU / GestureLSTM / GestureTCN** | AI Model (Temporal Sequence Classifier) | 3-class hand sequence classification (`emergency_sfh`, `normal`, `incomplete_sfh`) | **No pretrained/trained weights exist in `models/checkpoints/` or `models/exported/`** | `(B, 30, 86)` float32 feature tensor | `(B, 3)` logits -> temperature-scaled softmax probs | PyTorch `2.5.1+cpu` or ONNX Runtime `1.20.1` (`CPUExecutionProvider`) | CPU | **Pipeline Implemented & Unit-Tested on Synthetic Data; No Real-World Weights** |
| **Gemini Vision (`gemini-2.5-flash`)** | External Cloud VLM (Opt-in) | Post-incident environment summary & incoming frame label suggestion | `gemini-2.5-flash` via REST `v1beta` | Base64 JPEG image + text prompt | JSON summary (`environment_type`, `lighting_condition`, etc.) | `requests 2.34.2` | Cloud API (opt-in, non-blocking) | **Implemented & Unit-Tested (Offline Fallback)** |
| **MultiPersonTracker (ByteTrack / BoT-SORT)** | Tracking Algorithm | Multi-person ID assignment (`TRACK_001..005`), occlusion prediction | Custom implementation (`app/vision/multi_person_tracker.py`) | `List[PersonDetection]`, optional `frame_bgr` | `List[PersonTrack]` (`OBSERVED`/`PREDICTED`/`LOST`) | NumPy + SciPy `linear_sum_assignment` + OpenCV HSV hist | CPU | **Implemented & Verified** (unit tests + benchmark) |
| **HandIdentityTracker** | Tracking Algorithm | Per-hand ID matching across frames | Custom greedy IoU + centroid + handedness (`app/ai/identity_tracker.py`) | `List[RawHandDetection]` | `List[TrackedHand]` | NumPy | CPU | **Implemented & Verified** |
| **GestureStateMachine (Engine A)** | Rule-Based FSM | 3-stage Signal for Help verification & static pose classification | Custom FSM (`app/ai/state_machine.py`) | `HandFeatures` + `timestamp` | `HandGestureStateSnapshot` | Pure Python | CPU | **Implemented & Verified** (synthetic tests + live smoke) |
| **HybridGestureClassifier** | Hybrid Decision Logic | Orchestrates Engine A (`rule_based`), Engine B (`trained_model`), or `hybrid` consensus | Custom (`app/ai/hybrid_classifier.py`) | `List[HandFeatures]` + `timestamp` | `List[HandGestureStateSnapshot]` | Python | CPU | **Implemented & Unit-Tested** (defaults to `rule_based`) |
| **FeatureExtractor** | Feature Engineering / Geometric Normalization | 86-dim invariant hand feature vector + waving cue | Custom (`app/ai/feature_extractor.py`) | `21x3` landmarks + `world_landmarks` + `handedness` | `HandFeatures` (`86`-dim float32 vector) | NumPy | CPU | **Implemented & Verified** |
| **FramePreprocessor** | Traditional CV Preprocessing | Brightness/blur assessment + low-light CLAHE | OpenCV (`app/vision/preprocessing.py`) | `frame_bgr` | `(enh_bgr, FrameQualityReport)` | OpenCV `4.11.0.86` | CPU | **Implemented & Verified** |

---

## 2. Category Distinctions

1. **AI Models (Learned Neural Networks):** `yolo11n.pt`, `hand_landmarker.task`, `rtmpose-t` (ONNX), `yolo11n-pose.pt`, `GestureGRU`/`GestureLSTM`/`GestureTCN`, and optional `gemini-2.5-flash`.
2. **Tracking Algorithms (State Estimation & Data Association):** `MultiPersonTracker` (8-state constant-velocity Kalman filter `_KalmanBoxTracker` + Hungarian `linear_sum_assignment` with IoU and optional HSV torso histogram cosine distance) and `HandIdentityTracker` (greedy bipartite matching using centroid distance, IoU, and handedness penalty).
3. **Rule-Based Logic:** `GestureStateMachine` (geometric thresholds on finger extension ratios, joint angles, thumb-tuck ratio, and temporal stage stability/window timers) and `HybridGestureClassifier` (mode routing and consensus gating).
4. **Preprocessing & Feature Engineering:** `FramePreprocessor` (160x120 grayscale luma mean, Laplacian variance blur metric, conditional LAB-space CLAHE `clipLimit=2.2, tileGridSize=(8,8)`) and `FeatureExtractor` (wrist-centering, left-to-right X-mirroring, palm-scale division, 15 joint angles, 5 tip ratios, thumb-tuck ratio, wrist velocity, horizontal reversal waving score).

---

## 3. Detailed Per-Component Specifications

### 3.1 `PersonDetector` (`app/vision/person_detector.py`)
- **Architecture:** Ultralytics YOLO11n (`models/pretrained/yolo11n.pt`, 5.61 MB).
- **Invocation:** `self._model.predict(source=frame_bgr, classes=[0], conf=self.low_conf_threshold, imgsz=self.imgsz, device=self.device, verbose=False)` (`person_detector.py:85-92`).
- **Thresholds:** Queries down to `low_conf_threshold=0.15` so ByteTrack's 2nd-stage association can match occluded detections; `conf_threshold=0.30` in config (`default_config.json:28`), while `MultiPersonTracker` splits at `high_conf_thresh=0.45` (`multi_person_tracker.py:139`).
- **Postprocessing:** Normalizes `xyxy` to `[0, 1]`, filters out boxes with width `< 0.02` or height `< 0.04` (`person_detector.py:108`).
- **Measured CPU Latency (`benchmark_phase2a.py` in `docs/TESTING_REPORT.md`):** `29.21 ms` at `imgsz=416`; `46.75 ms` at `imgsz=640`.
- **Execution Mode:** Loaded once per `MonitoringWorker.run()`, shared across all cameras sequentially in the worker loop, runs on full frames at camera loop rate.

### 3.2 `MultiPersonTracker` (`app/vision/multi_person_tracker.py`)
- **Not Ultralytics' built-in tracker:** Custom implementation inspired by ByteTrack and BoT-SORT.
- **Kalman Filter (`_KalmanBoxTracker`, lines 72–106):** 8-state `[cx, cy, w, h, vx, vy, vw, vh]` constant-velocity model with `dt` clipped to `[0.005, 0.5]`.
- **ByteTrack Mode:** Two-stage `scipy.optimize.linear_sum_assignment` on `1 - IoU` cost: Stage 1 matches `confidence >= 0.45` (`iou_match_thresh=0.25`); Stage 2 matches remaining tracks against `0.15 <= confidence < 0.45` (`max(0.15, iou_match_thresh - 0.1)`).
- **BoT-SORT Mode:** Extracts 16x8 HSV torso histogram (`_extract_torso_hsv_hist`, lines 55–69) from inner torso crop (`[0.15..0.85]x`, `[0.15..0.65]y`) and computes `cost = 0.60*(1 - IoU) + 0.25*(1 - cos_sim) + 0.15*center_dist_norm`, with exponential moving average (`0.8*old + 0.2*new`).
- **Track Cap & States:** Hard cap `max_people=5` (`TRACK_001..TRACK_005`). Unmatched tracks enter `TrackVisibilityState.PREDICTED` with exponential confidence decay `base_confidence * exp(-1.2 * occluded_sec)` up to `max_occlusion_sec=1.2s`, then emit as `LOST` and are deleted.
- **Measured CPU Latency (5 synthetic people):** `1.15 ms` (ByteTrack), `1.56 ms` (BoT-SORT).

### 3.3 `HandTracker` (`app/ai/hand_tracker.py`)
- **Model:** MediaPipe Tasks `HandLandmarker` (`models/pretrained/hand_landmarker.task`, 7.82 MB).
- **Invocation:** In `MonitoringWorker.run()` (`monitoring_worker.py:276-283`), initialized with `running_mode="IMAGE"` so a single `HandTracker` instance can evaluate independent person crops across multiple people and cameras without monotonic timestamp collisions. (`scripts/benchmark_runtime.py` and `scripts/evaluate_video.py` use `running_mode="VIDEO"`).
- **Crop Pipeline (`person_pipeline.py:246-263`):** For each `OBSERVED` person track, extracts padded crop (`pad_ratio=0.18`), downscales longest side to `<= 720px` (`_resize_for_hand_tracker`), runs `HandTracker.detect()`, and maps normalized landmarks and bbox back to full-frame `[0, 1]` coordinates (`_map_hand_to_full_frame`).
- **Close-up Fallback (`person_pipeline.py:286-305`):** If no person tracks are detected and `fallback_fullframe_when_empty=True`, runs `HandTracker.detect()` on full frame under synthetic track `"TRACK_CLOSEUP"`.
- **Measured CPU Latency:** `20.09 ms` per person crop (`IMAGE` mode, `benchmark_phase2a.py`); `25.23 ms` full Phase 1 pipeline on `640x480` (`benchmark_runtime.py`).

### 3.4 `PoseEstimator` (`app/vision/pose_estimator.py`)
- **Backends:** `disabled` (default in `default_config.json:29`), `rtmpose` (via `rtmlib.RTMPose` with `onnxruntime` CPU), `yolo_pose` (`models/pretrained/yolo11n-pose.pt` at `imgsz=256`).
- **RTMPose Source:** Downloads/caches OpenMMLab `rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip` (`pose_estimator.py:63`).
- **Current Usage:** Runs on `OBSERVED` person crops (`estimate_on_crop`), outputs `PoseObservation` (`17x2` COCO keypoints + scores) for UI skeleton rendering (`video_widget.py:118-127`). **Not yet consumed by any posture/fall/restraint decision rule** (Phase 2B not started).
- **Measured CPU Latency (single crop):** `8.02 ms` (`RTMPose-t`), `19.44 ms` (`YOLO11n-pose`).

### 3.5 `FeatureExtractor` (`app/ai/feature_extractor.py`)
- **Output:** `HandFeatures` including `to_feature_vector()` (`86`-dim `float32`):
  - `63` dims: `normalized_coords` (`21x3`, wrist-centered, left-handed X-mirrored to canonical right hand, divided by `palm_scale = ||p9 - p0||`).
  - `15` dims: `joint_angles_deg / 180.0` (computed from `world_landmarks` if `||p9 - p0|| > 1e-4`, else `normalized_coords`).
  - `5` dims: `finger_extension_ratios` (`||tip - wrist|| / palm_scale` for tips `4, 8, 12, 16, 20`).
  - `3` dims: `[thumb_tuck_ratio, palm_facing_score, wrist_velocity]`.
- **Waving Cue:** Counts horizontal wrist direction reversals over a `1.6s` window (`min_step = 0.12 * palm_scale`, `span >= 0.45`, `reversals >= 2`).

### 3.6 `GestureStateMachine` (Engine A, `app/ai/state_machine.py`)
- **States:** `IDLE` -> `PALM_DETECTED` -> `THUMB_TUCKED` -> `EMERGENCY_CONFIRMED` -> `COOLDOWN` (`FINGERS_CLOSED` is defined in `FSMState` enum but `update()` transitions directly from `THUMB_TUCKED` on `is_stage3` to `EMERGENCY_CONFIRMED` and immediately to `COOLDOWN`).
- **Stage Conditions:**
  - `is_stage1`: `ext_count >= 4` and `thumb_tuck_ratio >= 0.70` and `thumb_ext >= 0.85` and `not waving_cue` (`min_stage_stability_sec = 0.12s`).
  - `is_stage2`: `ext_count >= 3` and `curled_count <= 1` and `thumb_tuck_ratio <= 0.78` (`required_sec = min(min_stage_stability_sec, 0.05s)`).
  - `is_stage3`: `curled_count >= 3` and `thumb_tuck_ratio <= 0.78` (`required_sec = min(min_stage_stability_sec, 0.06s)`).
- **Guards:** `quality_score >= 0.45`, `gesture_sequence_window_sec = 3.0s`, `duplicate_alert_cooldown_sec = 15.0s`, skipped-thumb-tuck rejection (`S3_SKIP`), reversed-order rejection.

### 3.7 Temporal ML Models (`ml/architectures/temporal_models.py`, `app/ai/model_inference.py`)
- **Architectures:** `GestureGRU` (2-layer bidirectional GRU, `hidden_dim=64`), `GestureLSTM` (2-layer bidirectional LSTM, `hidden_dim=64`), `GestureTCN` (3-block dilated 1D ResNet, `kernel_size=3`, dilations `1, 2, 4`). All pool `0.5 * last_step + 0.5 * temporal_mean`.
- **Inference (`TrainedGestureModel`):** Buffers per-hand 86-dim vectors over `2.5s` (min `max(10, seq_len // 2)` frames), linearly resamples to `seq_len=30`, runs ONNX Runtime (`CPUExecutionProvider`) or PyTorch CPU, applies temperature scaling (`logits / temperature`) + softmax, and thresholds `emergency_sfh` at `0.85`.
- **Status:** **No trained model artifacts exist in `models/checkpoints/` or `models/exported/`**. Only tested on synthetic fixtures in `tests/test_ml_pipeline.py`.
