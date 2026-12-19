# SafeRide AI — Research and Novelty Analysis

> **Methodology Note:** No external literature database is present in the workspace; all literature comparisons are marked **pending literature review**. Potential contributions are strictly classified by what is **actually implemented** versus **planned**.

---

## 1. Potential Research & Engineering Contributions

| Area | Proposed Contribution | Actual Implementation Status | Component(s) | Contribution Type | Evidence Needed to Validate |
|---|---|---|---|---|---|
| **1. Temporal 3-Stage SFH FSM with Anti-False-Positive Guards** | Enforces strict ordered sequence (`Open Palm` -> `Thumb Tuck` -> `Fingers Closed`) with stage-stability timers, window expiration, and skipped-tuck rejection (`S3_SKIP`) | **Implemented & Unit-Tested (Synthetic)** | `app/ai/state_machine.py`, `app/ai/feature_extractor.py` | **Engineering / Algorithmic Application** | Real-world F1 & False-Alarms/Hour (`FA/h`) comparison against static frame-level classifiers on `PoliTo SFH` + `IPN Hand D0X` |
| **2. Per-Person Isolated Multi-Track Gesture FSM & Occlusion Safety Gate** | Isolates `HandIdentityTracker`, `FeatureExtractor`, and `GestureStateMachine` per `TRACK_ID`, and **blocks** `PREDICTED` (occluded) tracks from running hand inference or advancing emergency state | **Implemented & Unit-Tested (Mocked + Real Smoke)** | `app/vision/person_pipeline.py`, `app/vision/multi_person_tracker.py` | **System Integration Contribution** | Multi-person crossing/occlusion video evaluation showing 0 cross-person false triggers |
| **3. Invariant 86-Dim Hand Representation + Hybrid FSM-ML Consensus** | Wrist-centered, palm-scale, left/right-mirrored 21-landmark + 15-joint-angle + 5-extension + 3-meta feature vector, plus Hybrid mode requiring FSM stage agreement with GRU/LSTM/TCN | **Pipeline Implemented; No Real Trained Weights** | `app/ai/feature_extractor.py`, `app/ai/hybrid_classifier.py`, `ml/training/trainer.py` | **Algorithmic + Integration** | Ablation comparing `rule_based` vs `trained_model` vs `hybrid` on participant-disjoint real human recordings |
| **4. Privacy-Conscious Local-First Evidence & GPS Workflow** | Local-only CV inference, temporary session-only `TRACK_001..005` IDs, no facial recognition, immediate SHA-256 manifest + Windows OS location pin | **Implemented & Verified** | `app/evidence/storage.py`, `app/location/gps_provider.py`, `app/ui/pages/evidence_page.py` | **Engineering Application** | Security & privacy audit; Phase 2E encryption/signing addition |
| **5. Multi-Cue Distress Fusion (Gesture + Pose + Face + Context)** | Fusing hand gestures with body posture, fall/collapse, wrist restraint, and mouth obstruction cues | **Not Implemented** (only `PoseEstimator` skeleton rendering exists) | Planned for Phase 2B & 2C (`info.md`) | **Future Research Contribution** | Implementation + ablation (gesture-only vs multi-cue) |
| **6. Adaptive Inference Scheduling for Constrained Edge Hardware** | Dynamic CPU/GPU/VRAM-aware scheduling across 1..N cameras and <=5 people | **Not Implemented** (passive `PerformanceMonitor` only) | Planned for Phase 2C (`info.md`) | **Future System Contribution** | Fixed-rate vs adaptive scheduling FPS & alert-latency benchmark |

---

## 2. Key Research Questions & Experimental Roadmap

1. **RQ1 (Temporal Verification vs Static Pose):** Does the 3-stage `GestureStateMachine` reduce `False Alarms per Hour (FA/h)` on continuous natural hand motion (`IPN Hand D0X` / `NVGesture`) compared to single-frame gesture classification without exceeding the `5.0s` verification target?
   - *Hypothesis:* Temporal stage ordering eliminates >90% of single-frame open-palm/fist false positives.
   - *Comparison:* Static `classify_static_pose()` vs `GestureStateMachine.update()`.
2. **RQ2 (Full-Frame vs Person-Crop Hand Inference):** Does `MultiPersonVisionPipeline` (YOLO11n person crop -> MediaPipe `IMAGE` mode) improve multi-person recall at distance/1080p compared to full-frame MediaPipe `VIDEO` mode, and at what latency cost?
   - *Hypothesis:* Cropped inference improves small-hand landmark detection for 2–5 seated passengers at the cost of `N * 20 ms` CPU time.
3. **RQ3 (Hybrid FSM + Temporal Neural Model vs Rule-Based Only):** On participant-disjoint `PoliTo SFH` + custom recordings, does `HybridGestureClassifier(HYBRID)` outperform `RULE_BASED` and `TRAINED_MODEL` alone in macro F1 and `FA/h`?
   - *Status:* Blocked until real human samples are collected/downloaded and trained.
4. **RQ4 (ByteTrack vs BoT-SORT in Cabin Occlusions):** Does BoT-SORT's HSV torso appearance cost (`+0.41 ms` overhead on 5 tracks) measurably reduce ID switches (`IDF1` / `HOTA`) during passenger crossing/occlusion?
5. **RQ5 (CPU vs CUDA + Adaptive Scheduling):** On RTX 4050 (6 GB VRAM) + Ryzen 7 7735HS, what is the maximum camera/person load sustainable at >=15 FPS with and without adaptive hand-inference scheduling?

*All external literature comparisons are marked **pending literature review**.*
