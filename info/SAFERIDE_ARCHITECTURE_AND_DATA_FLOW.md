# SafeRide AI — Architecture and Data Flow

> **Audit Scope:** Actual implemented architecture, entry points, thread/signal topology, database schema, and component data flows. Unimplemented/planned components from `info.md` are explicitly marked `[PLANNED]`.

---

## 1. Entry Points & Lifecycle

1. **Application Entry Point:** `main.py:main()` (`main.py:18-36`)
   - Calls `setup_logging()` (`app/core/logging_setup.py`) -> rotating log at `logs/saferide_ai.log`.
   - Calls `load_dotenv_file()` (`app/core/env_loader.py`) -> loads `.env` into `os.environ` without overwriting existing env vars.
   - Creates `QApplication`, loads `app/ui/styles/dark_theme.qss`.
   - Instantiates `ConfigManager()` (merges `configs/default_config.json` + `configs/user_config.json`) and `DatabaseManager()` (`data/saferide_ai.db`, WAL mode).
   - Instantiates `SafeRideMainWindow(config_manager, db)` and runs `app.exec()`.
2. **Backend/Worker Startup:** Triggered by user clicking **Start Camera** on `LiveMonitoringPage` -> `SafeRideMainWindow._start_monitoring()` (`main_window.py:342-363`) -> spawns `MonitoringWorker(QThread)`.
3. **Frontend-Backend Communication:** **No HTTP/REST/WebSocket/Tauri IPC exists.** All communication is in-process via PySide6 Qt Signals (`EventBus` in `app/core/event_bus.py`) and direct repository/manager method calls on the main thread.
4. **Shutdown & Cleanup:** `SafeRideMainWindow.closeEvent()` (`main_window.py:472-477`) stops `_loc_timer` and calls `_monitoring_worker.stop()`, which sets `_stop_event`, cancels any recording, stops `CameraManager` threads (`join(timeout=5.0)`), closes `HandTracker`, and persists the final `operational_sessions` row.

---

## 2. High-Level System Architecture (Actual vs Planned)

```mermaid
flowchart TB
    subgraph UI["PySide6 Desktop UI (Main Thread)"]
        MW["SafeRideMainWindow<br/>(app/ui/main_window.py)"]
        P1["LiveMonitoringPage<br/>+ VideoFeedWidget"]
        P2["IncidentHistoryPage"]
        P3["EvidencePage<br/>+ QWebEngineView Leaflet"]
        P4["AnalyticsPage"]
        P5["SettingsPage"]
        AB["EmergencyAlertBanner"]
    end

    subgraph BUS["In-Process Event Bus"]
        EB["EventBus (Qt Signals)<br/>app/core/event_bus.py"]
    end

    subgraph WORKER["Background Processing (QThread)"]
        MON["MonitoringWorker<br/>app/workers/monitoring_worker.py"]
        CM["CameraManager<br/>(1..N CameraService Threads)"]
        PIP["MultiPersonVisionPipeline<br/>(per camera_id)"]
    end

    subgraph STORAGE["Local Persistence"]
        DB["SQLite (WAL)<br/>data/saferide_ai.db"]
        FS["SafeRide_Data/<br/>Evidence, Incoming, Stage2 JSONL"]
        ENV[".env & configs/user_config.json"]
    end

    subgraph EXT["External / OS Services"]
        WIN["Windows GeoCoordinateWatcher<br/>(PowerShell subprocess)"]
        OSM["OSM / Esri Tile Servers<br/>(QWebEngineView HTTPS)"]
        GEM["Gemini 2.5 Flash REST API<br/>(Opt-in manual button)"]
    end

    subgraph PLANNED["[PLANNED - Not Implemented]"]
        FAST["[PLANNED] FastAPI + WebSocket"]
        TAURI["[PLANNED] React + TS + Tauri"]
        CRYPTO["[PLANNED] AES-256-GCM + Ed25519"]
        SA["[PLANNED] Phase 2B/2C Situation Engine"]
    end

    MW --> P1 & P2 & P3 & P4 & P5 & AB
    MON --> CM --> PIP
    MON -->|Signals| EB --> MW
    MW -->|Direct calls| DB
    MON -->|Direct calls| DB & FS
    MW -->|Async thread| WIN
    P3 -->|HTTPS tiles| OSM
    P3 -->|Opt-in HTTPS| GEM
    MW --> ENV

    style PLANNED fill:#1f1f1f,stroke:#707478,stroke-dasharray: 5 5
```

---

## 3. Camera-to-Incident Data Flow & AI Execution Pipeline

```mermaid
flowchart LR
    CAM["USB Camera<br/>CameraService._capture_loop<br/>(bounded deque maxlen=2)"] -->|get_latest_frame| MON["MonitoringWorker.run"]
    MON -->|every 2.0s if unpaused| INC_IMG["SafeRide_Data/Training_Data/incoming/"]
    MON --> PREP["FramePreprocessor<br/>(luma/blur + conditional CLAHE)"]
    PREP --> DET["PersonDetector<br/>YOLO11n @ 416px (CPU)"]
    DET --> TRK["MultiPersonTracker<br/>ByteTrack / BoT-SORT (max 5)"]
    TRK -->|OBSERVED tracks| CROP["Padded Crop (0.18)<br/>Resize <= 720px"]
    TRK -->|PREDICTED tracks| SKIP["Blocked from Hand/Pose/Emergency"]
    CROP -->|optional| POSE["PoseEstimator<br/>RTMPose-t / YOLO11n-pose"]
    CROP --> HAND["HandTracker (MediaPipe IMAGE mode)"]
    HAND --> MAP["Map landmarks to full frame"]
    MAP --> HID["HandIdentityTracker<br/>(per-person _PerPersonContext)"]
    HID --> FEAT["FeatureExtractor<br/>(86-dim vector + waving)"]
    FEAT --> CLS["HybridGestureClassifier<br/>(Engine A FSM / Engine B / Hybrid)"]
    CLS -->|emergency_triggered=True| IM["IncidentManager.trigger_ai_incident<br/>(15s per-hand cooldown)"]
    IM --> DB_INC["SQLite: incidents"]
    IM --> EB_INC["EventBus.incident_created -> AlertBanner"]
    MON -->|if inc created| EV["LocalEvidenceStore.save_incident_evidence<br/>JPEG + SHA-256 + manifest.json"]
    EV --> DB_EV["SQLite: evidence_records"]
    EV --> EB_EV["EventBus.evidence_created -> EvidencePage"]
```

---

## 4. Incident Lifecycle & Evidence Integrity Workflow

```mermaid
stateDiagram-v2
    [*] --> Detected: AI 3-Stage FSM or Manual SOS
    Detected --> Acknowledged: Operator clicks Acknowledge (Banner or History)
    Detected --> Resolved: Operator clicks Resolve (History)
    Detected --> FalseAlarm: Operator clicks Mark False Alarm (History)
    Acknowledged --> Resolved: Operator clicks Resolve
    Acknowledged --> FalseAlarm: Operator clicks Mark False Alarm

    note right of Detected
        Saves original JPEG (q=95),
        computes SHA-256, writes manifest.json,
        inserts into incidents & evidence_records
    end note

    note right of Acknowledged
        Updates incidents.acknowledged_at,
        updates manifest.json (without touching original/),
        optionally saves snapshots/*_ack.jpg
    end note
```

---

## 5. Database Entity-Relationship Diagram (Actual `data/saferide_ai.db`)

```mermaid
erDiagram
    incidents {
        TEXT incident_id PK
        TEXT timestamp
        TEXT detected_gesture
        TEXT recognition_engine
        TEXT alert_source
        TEXT status
        TEXT metadata_json
        TEXT acknowledged_at
        TEXT resolved_at
        TEXT notes
    }

    evidence_records {
        TEXT evidence_id PK
        TEXT incident_id
        TEXT camera_id
        TEXT timestamp
        TEXT detected_gesture
        TEXT status
        TEXT image_path
        TEXT manifest_path
        TEXT sha256
        REAL latitude
        REAL longitude
        REAL location_accuracy_m
        TEXT location_source
        TEXT acknowledged_at
        TEXT gemini_summary
    }

    evaluation_runs {
        TEXT run_id PK
        TEXT created_at
        TEXT model_name
        TEXT architecture
        TEXT dataset_name
        TEXT split_name
        INTEGER sample_count
        REAL accuracy
        REAL precision_macro
        REAL recall_macro
        REAL f1_macro
        INTEGER false_positives
        INTEGER false_negatives
        REAL false_alarms_per_hour
        REAL completion_to_alert_ms
        TEXT confusion_matrix_json
        TEXT notes
    }

    operational_sessions {
        TEXT session_id PK
        TEXT started_at
        TEXT ended_at
        REAL duration_sec
        REAL avg_camera_fps
        REAL avg_inference_fps
        REAL avg_latency_ms
    }

    incidents ||--o{ evidence_records : "logical incident_id (no FK constraint)"
```

> **Note:** `evidence_records.incident_id` has **no SQL `FOREIGN KEY` constraint** in `SCHEMA_SQL` (`app/database/connection.py:60-76`). Deleting incidents via `SettingsPage._delete_all_incidents()` (`IncidentRepository.delete_all()`) leaves orphan rows in `evidence_records`.

---

## 6. Signal / Event Inventory (Replaces REST/WebSocket API Table)

| Signal / Channel | Emitter | Payload | Consumer(s) | Status |
|---|---|---|---|---|
| `EventBus.monitoring_snapshot` | `MonitoringWorker.run` | `MonitoringSnapshot` | `LiveMonitoringPage.update_snapshot` | **Implemented & Verified** |
| `EventBus.performance_updated` | `MonitoringWorker.run` (every 0.5s) | `PerformanceSnapshot` | `AnalyticsPage.update_performance` | **Implemented & Verified** |
| `EventBus.incident_created` | `IncidentManager._create_and_dispatch` | `Incident` | `SafeRideMainWindow._on_incident_created` -> `EmergencyAlertBanner` | **Implemented & Verified** |
| `EventBus.incident_updated` | `IncidentManager.update_status` | `Incident` | `SafeRideMainWindow._on_incident_updated` -> `LocalEvidenceStore.record_acknowledgment` | **Implemented & Verified** |
| `EventBus.evidence_created` | `MonitoringWorker._save_incident_evidence_sync` | `EvidenceRecord` | `EvidencePage.refresh_tiles` | **Implemented & Verified** |
| `EventBus.camera_error` | `MonitoringWorker.run` | `str` | `SafeRideMainWindow._on_camera_error` (`QMessageBox.warning`) | **Implemented & Verified** |
| `EventBus.training_progress` / `finished` / `failed` | `TrainingWorker.run` | `dict` / `str` | **No active UI consumer** (`TrainingWorker` unused after `Dataset & Training` tab removal) | **Orphaned / Unused in Active UI** |
| `EventBus.emit_phase2_event` | `IncidentManager._create_and_dispatch` | `Phase2AlertPayload.to_dict()` | **No registered subscribers** | **Placeholder Hook** |
| `LiveMonitoringPage.stage2_feedback_submitted` | `LiveMonitoringPage._resolve_stage2_feedback` | `(bool, str)` | **No external slot connected** (writes directly to `SafeRide_Data/stage2_feedback.jsonl`) | **Implemented (Local File)** |
