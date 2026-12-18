"""Thread-safe SQLite connection and schema initialization."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from app.core.config import PROJECT_ROOT

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "saferide_ai.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS incidents (
    incident_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    detected_gesture TEXT NOT NULL,
    recognition_engine TEXT NOT NULL,
    alert_source TEXT NOT NULL,
    status TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    acknowledged_at TEXT,
    resolved_at TEXT,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_incidents_timestamp ON incidents(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents(status);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    architecture TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    split_name TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    accuracy REAL NOT NULL,
    precision_macro REAL NOT NULL,
    recall_macro REAL NOT NULL,
    f1_macro REAL NOT NULL,
    false_positives INTEGER NOT NULL,
    false_negatives INTEGER NOT NULL,
    false_alarms_per_hour REAL,
    completion_to_alert_ms REAL,
    confusion_matrix_json TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS operational_sessions (
    session_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    avg_camera_fps REAL NOT NULL DEFAULT 0.0,
    avg_inference_fps REAL NOT NULL DEFAULT 0.0,
    avg_latency_ms REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS evidence_records (
    evidence_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    detected_gesture TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Detected',
    image_path TEXT NOT NULL,
    manifest_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    location_accuracy_m REAL,
    location_source TEXT,
    acknowledged_at TEXT,
    gemini_summary TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_evidence_timestamp ON evidence_records(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_evidence_camera ON evidence_records(camera_id);
"""


class DatabaseManager:
    """Manages thread-safe SQLite access across UI, monitoring, and training threads."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _initialize(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(SCHEMA_SQL)
                conn.commit()

    def execute_lock(self):
        return self._lock

    def connect(self) -> sqlite3.Connection:
        return self._connect()
