"""SQLite repositories for incidents, offline model evaluations, and session telemetry."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.database.connection import DatabaseManager
from app.incidents.schemas import Incident, IncidentStatus


class IncidentRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _row_to_incident(row: Any) -> Incident:
        return Incident(
            incident_id=row["incident_id"],
            timestamp=row["timestamp"],
            detected_gesture=row["detected_gesture"],
            recognition_engine=row["recognition_engine"],
            alert_source=row["alert_source"],
            status=row["status"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            acknowledged_at=row["acknowledged_at"],
            resolved_at=row["resolved_at"],
            notes=row["notes"] or "",
        )

    def create(self, incident: Incident) -> Incident:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                conn.execute(
                    """
                    INSERT INTO incidents (
                        incident_id, timestamp, detected_gesture, recognition_engine,
                        alert_source, status, metadata_json, acknowledged_at, resolved_at, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        incident.incident_id,
                        incident.timestamp,
                        incident.detected_gesture,
                        incident.recognition_engine,
                        incident.alert_source,
                        incident.status,
                        json.dumps(incident.metadata),
                        incident.acknowledged_at,
                        incident.resolved_at,
                        incident.notes,
                    ),
                )
                conn.commit()
        return incident

    def get_by_id(self, incident_id: str) -> Optional[Incident]:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                row = conn.execute(
                    "SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)
                ).fetchone()
                return self._row_to_incident(row) if row else None

    def list_incidents(
        self,
        search: str = "",
        status_filter: str = "All",
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 500,
    ) -> List[Incident]:
        clauses = []
        params: List[Any] = []
        if search.strip():
            q = f"%{search.strip()}%"
            clauses.append(
                "(incident_id LIKE ? OR detected_gesture LIKE ? OR recognition_engine LIKE ? OR alert_source LIKE ?)"
            )
            params.extend([q, q, q, q])
        if status_filter and status_filter != "All":
            clauses.append("status = ?")
            params.append(status_filter)
        if date_from:
            clauses.append("timestamp >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("timestamp <= ?")
            params.append(date_to + "T23:59:59")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM incidents {where_sql} ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        with self.db.execute_lock():
            with self.db.connect() as conn:
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_incident(r) for r in rows]

    def update_status(
        self,
        incident_id: str,
        status: IncidentStatus,
        notes: Optional[str] = None,
    ) -> Optional[Incident]:
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self.db.execute_lock():
            with self.db.connect() as conn:
                existing = conn.execute(
                    "SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)
                ).fetchone()
                if not existing:
                    return None
                ack_at = existing["acknowledged_at"]
                res_at = existing["resolved_at"]
                if status == IncidentStatus.ACKNOWLEDGED and not ack_at:
                    ack_at = now_iso
                elif status in (IncidentStatus.RESOLVED, IncidentStatus.FALSE_ALARM):
                    if not ack_at:
                        ack_at = now_iso
                    res_at = now_iso
                new_notes = notes if notes is not None else existing["notes"]
                conn.execute(
                    """
                    UPDATE incidents
                    SET status = ?, acknowledged_at = ?, resolved_at = ?, notes = ?
                    WHERE incident_id = ?
                    """,
                    (status.value, ack_at, res_at, new_notes, incident_id),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)
                ).fetchone()
                return self._row_to_incident(row)

    def get_counts(self) -> Dict[str, int]:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                rows = conn.execute(
                    "SELECT status, alert_source, COUNT(*) AS cnt FROM incidents GROUP BY status, alert_source"
                ).fetchall()
        total = 0
        active = 0
        manual_sos = 0
        ai_alerts = 0
        false_alarms = 0
        for r in rows:
            cnt = int(r["cnt"])
            total += cnt
            if r["status"] == IncidentStatus.DETECTED.value:
                active += cnt
            if r["status"] == IncidentStatus.FALSE_ALARM.value:
                false_alarms += cnt
            if r["alert_source"] == "Manual SOS":
                manual_sos += cnt
            else:
                ai_alerts += cnt
        return {
            "total": total,
            "active": active,
            "manual_sos": manual_sos,
            "ai_alerts": ai_alerts,
            "false_alarms": false_alarms,
        }

    def purge_older_than(self, days: int) -> int:
        cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
        with self.db.execute_lock():
            with self.db.connect() as conn:
                cur = conn.execute("DELETE FROM incidents WHERE timestamp < ?", (cutoff,))
                conn.commit()
                return int(cur.rowcount)

    def delete_all(self) -> int:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                cur = conn.execute("DELETE FROM incidents")
                conn.commit()
                return int(cur.rowcount)

    def export_csv(self, dest_path: Path, incidents: Optional[List[Incident]] = None) -> Path:
        rows = incidents if incidents is not None else self.list_incidents(limit=10_000)
        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with dest_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "incident_id",
                "timestamp",
                "detected_gesture",
                "recognition_engine",
                "alert_source",
                "status",
                "acknowledged_at",
                "resolved_at",
                "metadata_json",
                "notes",
            ])
            for inc in rows:
                writer.writerow([
                    inc.incident_id,
                    inc.timestamp,
                    inc.detected_gesture,
                    inc.recognition_engine,
                    inc.alert_source,
                    inc.status,
                    inc.acknowledged_at or "",
                    inc.resolved_at or "",
                    json.dumps(inc.metadata),
                    inc.notes,
                ])
        return dest_path


class EvaluationRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def save_run(self, report: Dict[str, Any]) -> None:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO evaluation_runs (
                        run_id, created_at, model_name, architecture, dataset_name, split_name,
                        sample_count, accuracy, precision_macro, recall_macro, f1_macro,
                        false_positives, false_negatives, false_alarms_per_hour,
                        completion_to_alert_ms, confusion_matrix_json, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report["run_id"],
                        report["created_at"],
                        report["model_name"],
                        report["architecture"],
                        report["dataset_name"],
                        report["split_name"],
                        int(report["sample_count"]),
                        float(report["accuracy"]),
                        float(report["precision_macro"]),
                        float(report["recall_macro"]),
                        float(report["f1_macro"]),
                        int(report["false_positives"]),
                        int(report["false_negatives"]),
                        report.get("false_alarms_per_hour"),
                        report.get("completion_to_alert_ms"),
                        json.dumps(report["confusion_matrix"]),
                        report.get("notes", ""),
                    ),
                )
                conn.commit()

    def list_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM evaluation_runs ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["confusion_matrix"] = json.loads(item.pop("confusion_matrix_json"))
            results.append(item)
        return results


class SessionRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def upsert_session(
        self,
        session_id: str,
        started_at: str,
        ended_at: Optional[str],
        duration_sec: float,
        avg_camera_fps: float,
        avg_inference_fps: float,
        avg_latency_ms: float,
    ) -> None:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO operational_sessions (
                        session_id, started_at, ended_at, duration_sec,
                        avg_camera_fps, avg_inference_fps, avg_latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        started_at,
                        ended_at,
                        float(duration_sec),
                        float(avg_camera_fps),
                        float(avg_inference_fps),
                        float(avg_latency_ms),
                    ),
                )
                conn.commit()

    def get_total_monitoring_duration_sec(self) -> float:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                row = conn.execute(
                    "SELECT COALESCE(SUM(duration_sec), 0.0) AS total_sec FROM operational_sessions"
                ).fetchone()
                return float(row["total_sec"]) if row else 0.0


@dataclass
class EvidenceRecord:
    evidence_id: str
    incident_id: str
    camera_id: str
    timestamp: str
    detected_gesture: str
    status: str
    image_path: str
    manifest_path: str
    sha256: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    location_accuracy_m: Optional[float] = None
    location_source: Optional[str] = None
    acknowledged_at: Optional[str] = None
    gemini_summary: str = ""


class EvidenceRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _row_to_record(row: Any) -> EvidenceRecord:
        return EvidenceRecord(
            evidence_id=row["evidence_id"],
            incident_id=row["incident_id"],
            camera_id=row["camera_id"],
            timestamp=row["timestamp"],
            detected_gesture=row["detected_gesture"],
            status=row["status"],
            image_path=row["image_path"],
            manifest_path=row["manifest_path"],
            sha256=row["sha256"],
            latitude=row["latitude"],
            longitude=row["longitude"],
            location_accuracy_m=row["location_accuracy_m"],
            location_source=row["location_source"],
            acknowledged_at=row["acknowledged_at"],
            gemini_summary=row["gemini_summary"] or "",
        )

    def create(self, rec: EvidenceRecord) -> EvidenceRecord:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO evidence_records (
                        evidence_id, incident_id, camera_id, timestamp, detected_gesture,
                        status, image_path, manifest_path, sha256,
                        latitude, longitude, location_accuracy_m, location_source,
                        acknowledged_at, gemini_summary
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.evidence_id,
                        rec.incident_id,
                        rec.camera_id,
                        rec.timestamp,
                        rec.detected_gesture,
                        rec.status,
                        rec.image_path,
                        rec.manifest_path,
                        rec.sha256,
                        rec.latitude,
                        rec.longitude,
                        rec.location_accuracy_m,
                        rec.location_source,
                        rec.acknowledged_at,
                        rec.gemini_summary,
                    ),
                )
                conn.commit()
        return rec

    def list_records(
        self,
        camera_filter: str = "All",
        search: str = "",
        limit: int = 300,
    ) -> List[EvidenceRecord]:
        clauses = []
        params: List[Any] = []
        if camera_filter and camera_filter != "All":
            clauses.append("camera_id = ?")
            params.append(camera_filter)
        if search.strip():
            q = f"%{search.strip()}%"
            clauses.append("(incident_id LIKE ? OR camera_id LIKE ? OR detected_gesture LIKE ? OR gemini_summary LIKE ?)")
            params.extend([q, q, q, q])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM evidence_records {where_sql} ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        with self.db.execute_lock():
            with self.db.connect() as conn:
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_record(r) for r in rows]

    def update_acknowledgment(self, incident_id: str, acknowledged_at: str, status: str) -> None:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE evidence_records SET acknowledged_at = ?, status = ? WHERE incident_id = ?",
                    (acknowledged_at, status, incident_id),
                )
                conn.commit()

    def update_gemini_summary(self, evidence_id: str, summary: str) -> None:
        with self.db.execute_lock():
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE evidence_records SET gemini_summary = ? WHERE evidence_id = ?",
                    (summary, evidence_id),
                )
                conn.commit()
