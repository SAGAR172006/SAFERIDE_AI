"""Tests for SQLite incident persistence, cooldown, manual SOS, status updates, and CSV export."""

from __future__ import annotations

from pathlib import Path

from app.database.connection import DatabaseManager
from app.database.repositories import IncidentRepository
from app.incidents.manager import IncidentManager
from app.incidents.schemas import IncidentStatus


def test_incident_persistence_cooldown_manual_sos_and_export(tmp_path: Path):
    db_path = tmp_path / "test_saferide.db"
    db = DatabaseManager(db_path)
    repo = IncidentRepository(db)
    mgr = IncidentManager(repo=repo, cooldown_sec=15.0, sound_enabled=False)

    # 1. AI incident triggers and persists
    inc1 = mgr.trigger_ai_incident(
        detected_gesture="Complete Signal for Help",
        recognition_engine="Rule-Based (Engine A)",
        hand_id=1,
        monotonic_ts=10.0,
    )
    assert inc1 is not None
    assert inc1.status == IncidentStatus.DETECTED.value

    # 2. Duplicate within cooldown on SAME hand is suppressed
    dup = mgr.trigger_ai_incident(
        detected_gesture="Complete Signal for Help",
        recognition_engine="Rule-Based (Engine A)",
        hand_id=1,
        monotonic_ts=15.0,
    )
    assert dup is None

    # 3. Genuinely new incident on DIFFERENT hand is NOT blocked by unresolved inc1
    inc2 = mgr.trigger_ai_incident(
        detected_gesture="Complete Signal for Help",
        recognition_engine="Rule-Based (Engine A)",
        hand_id=2,
        monotonic_ts=16.0,
    )
    assert inc2 is not None

    # 4. Manual SOS works independently even with unresolved AI incidents
    sos = mgr.trigger_manual_sos()
    assert sos.alert_source == "Manual SOS"

    # 5. Re-open DB from disk to verify persistence after restart
    repo_reopened = IncidentRepository(DatabaseManager(db_path))
    all_rows = repo_reopened.list_incidents()
    assert len(all_rows) == 3

    # 6. Update status & export CSV
    updated = mgr.update_status(inc1.incident_id, IncidentStatus.FALSE_ALARM, notes="Test FP")
    assert updated is not None
    assert updated.status == IncidentStatus.FALSE_ALARM.value

    csv_path = repo_reopened.export_csv(tmp_path / "incidents.csv")
    assert csv_path.exists()
    content = csv_path.read_text(encoding="utf-8")
    assert inc1.incident_id in content
    assert "Manual SOS" in content
