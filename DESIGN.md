# SafeRide AI — Design Specification (Phase 1)

## 1. Visual Design System
- **Theme:** Dark security-monitoring workspace (`app/ui/styles/dark_theme.qss`).
- **Palette:**
  - App Background: `#0B0F17` (near-black navy)
  - Elevated Card / Panel: `#131A26` (dark slate), Border `#232E42`
  - Primary Accent: `#06B6D4` (cyan) / `#10B981` (emerald highlight)
  - Normal / Healthy Status: `#22C55E` (green)
  - Unconfirmed / Experimental / Warning: `#F59E0B` (amber)
  - Emergency / Error Status: `#EF4444` (red)
  - Primary Text: `#F1F5F9`, Secondary Text: `#94A3B8`
- **Typography:** `Segoe UI`, `Inter`, sans-serif; monospace (`Consolas`) for FPS, latency, and incident IDs.
- **Responsiveness:** Usable cleanly at both `1366×768` and `1920×1080` with scrollable panels and stretchable video viewport.

## 2. Five-Page Navigation
1. **Live Monitoring:** Left 65–70% live camera viewport with optional 21-landmark skeleton + bounding boxes; right 30–35% status cards (Gesture, Classification, Active Engine, Sequence Progress bar/stages, Detected Hands, Tracking Quality, Camera FPS, Inference FPS, Health Indicator, Controls, Manual SOS, Recent Alerts). Non-blocking red alert banner appears at top on emergency trigger with Acknowledge button.
2. **Incident History:** Filterable SQLite table (search text, date range, status filter), action buttons (`Acknowledge`, `Resolve`, `Mark False Alarm`), metadata inspector, and `Export CSV`.
3. **Dataset & Training:** Top split distinguishing *Available Data*, *Active Training*, *Trained/Evaluated Models*, and *Deployed Model*. Left/top recorder supports class selection, anonymized participant ID, duration, countdown, start/stop/cancel, preview, accept/reject, delete, import/export. Right/bottom trainer configures architecture (`GRU`/`LSTM`/`TCN`), splits, epochs, batch size, LR, device (`CPU`/`CUDA`), live PyQtGraph/Matplotlib loss plot, and ONNX export.
4. **Analytics:** Two strictly separated sections: (A) *Live Operational Statistics* (session duration, incident counts, AI vs Manual SOS vs False Alarms, measured avg FPS/latency, CPU/RAM/GPU usage) and (B) *Offline Dataset Evaluation* (Accuracy, Precision, Recall, F1, Confusion Matrix, FP/FN, False Alarms/Hour, Completion-to-Alert Latency). Never populated with placeholder metrics.
5. **Settings:** Persistent JSON-backed controls for camera device, resolution (`640×480`, `1280×720`, `1920×1080`), target FPS (`30`/`60`), max hands, detection/tracking confidences, gesture window, stage stability, interruption tolerance, cooldown, active engine, landmark toggle, alert sound, retention days, model selector, and `Restore Defaults`.

## 3. Gesture & Landmark Feature Design
- **Canonical Normalization:** Wrist (`#0`) subtracted; divided by palm reference scale `||p9 - p0||`; left hands mirrored along `x`; optional palm-basis alignment; 15 joint flexion angles (`thumb_ip`, `thumb_mcp`, `index/middle/ring/pinky mcp/pip/dip`); thumb-to-pinky-MCP tuck distance; wrist velocity for waving vs steady distress.
- **No Arbitrary Confidence Percentages for Rules:** Rule-based mode reports explicit stage progress (`Stage 1/3`, `Stage 2/3`, `Stage 3/3`) and rule agreement status rather than fabricated probabilities.
