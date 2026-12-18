# SafeRide AI — Academic Demonstration Guide

## 1. Pre-Demo Checklist
1. Confirm `.venv` is installed (`.\setup.ps1` completed cleanly).
2. Confirm `models/pretrained/hand_landmarker.task` exists (~7.8 MB).
3. Launch via `.\run.ps1`.
4. Ensure adequate front/overhead lighting on the presenter's hand.

## 2. Live Demonstration Flow (5–7 Minutes)
1. **Live Monitoring Startup:**
   - On **Live Monitoring**, select your camera and click **Start Camera**.
   - Point out separate **Camera FPS**, **Inference FPS**, **Detected Hands**, **Tracking Quality**, and **Healthy (Active)** badge.
   - Show that **Rule-Based (Engine A)** is active by default (no internet required).
2. **False-Positive Rejection (Normal & Incomplete Gestures):**
   - Perform **Open palm**, **Closed fist**, **Thumbs up**, **Victory sign**, **Pointing**, and **Casual waving**.
   - Verify the classification remains **Normal** (Green) and **zero** emergency alerts trigger.
   - Perform an **Incomplete Signal for Help** (open palm $\rightarrow$ closed fist *without* tucking thumb, or open palm $\rightarrow$ thumb tuck $\rightarrow$ re-open). Verify it classifies as **Unconfirmed** (Amber) and resets without alerting.
   - Wave rapidly for ~2 seconds to demonstrate **Repeated waving** (`Experimental suspicious cue`)—confirm it does NOT independently trigger an emergency alert.
3. **Complete Signal for Help Emergency Detection:**
   - Perform the 3 stages smoothly within 3 seconds: (1) Raise open palm $\rightarrow$ (2) Tuck thumb across palm $\rightarrow$ (3) Close four fingers over thumb.
   - Show the **3/3 Stages** progress bar, the non-blocking red **Emergency Alert Banner**, and automatic entry into **Recent Alerts** and **Incident History** (SQLite).
   - Hold the closed fist to show **Cooldown** prevents duplicate alerts from the same gesture.
4. **Incident Management & Manual SOS:**
   - Click **Acknowledge** on the banner or switch to **Incident History** to mark **Resolved** or **False alarm**, filter rows, and **Export CSV**.
   - Click **MANUAL SOS** to show an independent Manual SOS incident.
5. **Dataset Collection & PyTorch Training (Optional Live Step):**
   - Switch to **Dataset & Training** to show anonymized participant recording (`P01`), dataset registry (`dataset_registry.json`), and participant-disjoint GRU/LSTM/TCN training + ONNX export.
6. **Analytics & Settings:**
   - Show **Analytics** separating live runtime telemetry from offline dataset evaluations, and **Settings** showing configurable thresholds and privacy controls.
