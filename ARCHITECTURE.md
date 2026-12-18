# SafeRide AI — System Architecture (Phase 1)

## 1. High-Level Layered Architecture

SafeRide AI follows a strict **offline-first, modular separation of concerns** so the computer vision and AI engines remain completely decoupled from the PySide6 desktop frontend and prepared for future Phase 2 extensions.

```text
+-----------------------------------------------------------------------+
|                     PySide6 Desktop Frontend (UI Thread)              |
|  Live Monitoring | Incident History | Dataset & Training | Analytics  |
|                            Settings                                   |
+-----------------------------------+-----------------------------------+
                                    ^  Qt Signals (Thread-Safe EventBus)
                                    |
+-----------------------------------+-----------------------------------+
|                   Background Workers (QThread)                        |
|  MonitoringWorker (Capture -> AI -> Incident)   TrainingWorker (ML)   |
+-----------+-----------------------+-----------------------+-----------+
            |                       |                       |
            v                       v                       v
+-------------------+   +-----------------------+   +-------------------+
|   CameraService   |   |    AI Hybrid Engine   |   |  IncidentManager  |
| - DSHOW / MSMF    |   | - HandTracker (MP)    |   | - Auto & Manual   |
| - Bounded Queue=2 |   | - IdentityTracker     |   | - Per-hand Cooldown|
| - Health/Reconnect|   | - FeatureExtractor    |   | - Phase2 Hook     |
+-------------------+   | - Engine A (FSM)      |   +---------+---------+
                        | - Engine B (ONNX/PT)  |             |
                        | - HybridClassifier    |             v
                        +-----------------------+   +-------------------+
                                                    | SQLite Repository |
                                                    | - Incidents       |
                                                    | - Eval Reports    |
                                                    | - Session Stats   |
                                                    +-------------------+
```

## 2. Threading & Latency Design
1. **Camera Capture Loop (inside `CameraService` / worker thread):** Reads frames from OpenCV (`CAP_DSHOW` / `CAP_MSMF` with `CAP_PROP_BUFFERSIZE=1`). Uses a **bounded queue/slot of size 1–2** that overwrites stale frames so inference latency never snowballs.
2. **AI Monitoring Worker (`QThread`):** Consumes latest frame, runs MediaPipe `HandLandmarker`, assigns persistent hand IDs, extracts invariant geometric features, updates per-hand FSM and/or ONNX/PyTorch temporal sequence buffers, triggers `IncidentManager`, and emits lightweight typed snapshots (`MonitoringSnapshot`) to UI.
3. **Training Worker (`QThread`):** Runs dataset loading, participant-disjoint splitting, PyTorch training, evaluation, and ONNX export off the UI thread. Explicitly enforces a guard preventing heavy GPU training while live GPU inference is active.
4. **UI Thread:** Renders `QImage` video frames, landmark overlays, state badges, and charts without running heavy NumPy/CV/SQLite blocking operations.

## 3. Dual AI Recognition Engines
- **Engine A (Mandatory Rule-Based Temporal FSM):**
  - Uses normalized 21 landmarks (wrist-centered, palm-scale `||p9 - p0||`, unified right-hand mirror, 3D palm orientation) and finger joint angles.
  - Validates strict timestamped order: `IDLE → PALM_DETECTED → THUMB_TUCKED → FINGERS_CLOSED → EMERGENCY_CONFIRMED → COOLDOWN`.
  - Rejects incomplete sequences, reversed sequences, expired stages, low landmark quality, and out-of-order transitions.
- **Engine B (Trainable Temporal Model — GRU / LSTM / TCN):**
  - Consumes time-normalized sliding windows (`T=30` steps over `1.5–2.0 s`, 83 features/step: 63 normalized 3D coords + 15 joint angles + 5 geometric/motion descriptors).
  - Outputs calibrated class probabilities (`emergency_sfh`, `normal`, `incomplete_sfh`) via PyTorch or ONNX Runtime.
  - Automatically disabled if weights/metadata are missing or corrupted; UI explicitly reports fallback to Engine A.
- **Hybrid Mode:** Requires **both** Engine B probability above calibrated threshold (`>= 0.85` sustained) **and** Engine A temporal stage agreement (`PALM_DETECTED` + `THUMB_TUCKED` $\rightarrow$ `FINGERS_CLOSED`) before firing an emergency event.

## 4. Phase 2 Compatibility Contract
`IncidentEvent` and `Phase2AlertPayload` in `app/incidents/schemas.py` expose a JSON-serializable, transport-agnostic interface via `EventBus.subscribe_phase2(callback)` so future Phase 2 modules (GPS telemetry, encrypted notifications, safe-point routing, centralized fleet sync) can subscribe without modifying `app/ai/` or `app/core/`.
