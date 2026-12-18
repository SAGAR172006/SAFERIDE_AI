# SafeRide AI — Phase 1 Research Synthesis

This folder summarizes verified academic findings guiding SafeRide AI's Phase 1 implementation:

1. **Signal for Help Definition (Canadian Women's Foundation, 2020):** Single-hand 3-stage sequential gesture: (1) Open palm facing camera -> (2) Thumb tucked into palm -> (3) Four fingers folded over thumb. Any detection is treated strictly as a *potential distress signal* requiring discreet verification, never definitive proof of danger.
2. **Primary Literature Baselines:**
   - Azimi et al. (2023), *Intelligent Systems with Applications* (`10.1016/j.iswa.2022.200174`): MediaPipe + MobileNet CNN on 200 custom SFH videos + Jester; 91.25% accuracy, 16 FPS desktop / 6 FPS Jetson Nano.
   - Buccellato et al. (2025), *Intelligent Systems with Applications* (`10.1016/j.iswa.2025.200536`): End-to-end SFH detection-to-intervention alert framework.
   - Viejo-López et al. (2023), *Springer LNNS* (`10.1007/978-3-031-18409-3_3`): MediaPipe + sequential transition logic; 96.43% controlled accuracy.
   - Erdoğan & Kotan (2025): YOLO11m-pose on Hand-Keypoints + custom 160 clips; 86.8% accuracy, 0.861 F1 on SFH (demonstrating single-frame pose limitations without temporal validation).
   - Zhang et al. (2020), *MediaPipe Hands* (`arXiv:2006.10214`): 21 3D hand landmarks + BlazePalm.
   - Molchanov et al. (2016), *CVPR* (`10.1109/CVPR.2016.456`): Online R3DCNN + CTC + NVGesture in-car benchmark.
   - Köpüklü et al. (2019), *IEEE FG* (`10.1109/FG.2019.8756576`): Hierarchical detector + classifier and Levenshtein online metric.
   - Yang et al. (2019), *ACM MMAsia* (`10.1145/3338533.3366569`): DD-Net invariant skeleton features at >2,000 FPS CPU.
   - Kedia et al. (2019), *IEEE ICVES* (`10.1109/ICVES.2019.8906349`): In-seat PSC passenger vigilance prototype (motivates non-invasive camera-only approach).
3. **Architectural Takeaway:** MediaPipe `HandLandmarker` -> invariant geometric & angular normalization -> Hybrid Engine A (timestamped 3-stage FSM) + Engine B (lightweight BiGRU/LSTM/TCN trained on participant-disjoint landmark windows, exported to ONNX).
