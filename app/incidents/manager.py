"""Emergency incident manager with per-source cooldown and local alert handling."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional

from app.core.event_bus import EventBus
from app.database.repositories import IncidentRepository
from app.incidents.schemas import (
    AlertSource,
    Incident,
    IncidentStatus,
    Phase2AlertPayload,
    make_incident_id,
)

logger = logging.getLogger(__name__)


class IncidentManager:
    """
    Creates, persists, updates, and broadcasts local emergency incidents.
    Duplicate cooldown is enforced per hand/source key so an unresolved past incident
    NEVER suppresses a genuinely new incident or manual SOS.
    """

    def __init__(
        self,
        repo: IncidentRepository,
        event_bus: Optional[EventBus] = None,
        cooldown_sec: float = 15.0,
        sound_enabled: bool = False,
    ) -> None:
        self.repo = repo
        self.event_bus = event_bus
        self.cooldown_sec = cooldown_sec
        self.sound_enabled = sound_enabled
        self._last_trigger_by_key: Dict[str, float] = {}
        self._lock = threading.Lock()

    def configure(self, cooldown_sec: float, sound_enabled: bool) -> None:
        with self._lock:
            self.cooldown_sec = float(cooldown_sec)
            self.sound_enabled = bool(sound_enabled)

    def trigger_ai_incident(
        self,
        detected_gesture: str,
        recognition_engine: str,
        hand_id: int,
        metadata: Optional[Dict[str, Any]] = None,
        monotonic_ts: Optional[float] = None,
    ) -> Optional[Incident]:
        now_mono = monotonic_ts if monotonic_ts is not None else time.monotonic()
        dedup_key = f"hand:{hand_id}:{detected_gesture}"
        with self._lock:
            last_ts = self._last_trigger_by_key.get(dedup_key)
            if last_ts is not None and (now_mono - last_ts) < self.cooldown_sec:
                return None
            self._last_trigger_by_key[dedup_key] = now_mono

        meta = dict(metadata or {})
        meta["hand_id"] = hand_id
        meta["local_test_alert"] = True
        meta["note"] = "Potential distress signal detected locally; requires verification."
        return self._create_and_dispatch(
            detected_gesture=detected_gesture,
            recognition_engine=recognition_engine,
            alert_source=AlertSource.AI_GESTURE,
            metadata=meta,
        )

    def trigger_manual_sos(
        self,
        recognition_engine: str = "Manual Operator Trigger",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Incident:
        meta = dict(metadata or {})
        meta["local_test_alert"] = True
        meta["note"] = "Manual operator SOS triggered."
        return self._create_and_dispatch(
            detected_gesture="Manual SOS",
            recognition_engine=recognition_engine,
            alert_source=AlertSource.MANUAL_SOS,
            metadata=meta,
        )

    def _create_and_dispatch(
        self,
        detected_gesture: str,
        recognition_engine: str,
        alert_source: AlertSource,
        metadata: Dict[str, Any],
    ) -> Incident:
        now = datetime.now()
        incident = Incident(
            incident_id=make_incident_id(now),
            timestamp=now.isoformat(timespec="seconds"),
            detected_gesture=detected_gesture,
            recognition_engine=recognition_engine,
            alert_source=alert_source.value,
            status=IncidentStatus.DETECTED.value,
            metadata=metadata,
        )
        self.repo.create(incident)
        logger.warning(
            "INCIDENT CREATED | id=%s | source=%s | gesture=%s | engine=%s",
            incident.incident_id,
            incident.alert_source,
            incident.detected_gesture,
            incident.recognition_engine,
        )

        if self.sound_enabled:
            self._play_local_alert_tone()

        if self.event_bus is not None:
            self.event_bus.incident_created.emit(incident)
            payload = Phase2AlertPayload.from_incident(incident)
            self.event_bus.emit_phase2_event(payload.to_dict())

        return incident

    def update_status(
        self,
        incident_id: str,
        status: IncidentStatus,
        notes: Optional[str] = None,
    ) -> Optional[Incident]:
        updated = self.repo.update_status(incident_id, status, notes=notes)
        if updated is not None and self.event_bus is not None:
            self.event_bus.incident_updated.emit(updated)
        return updated

    @staticmethod
    def _play_local_alert_tone() -> None:
        def _beep() -> None:
            try:
                import winsound

                winsound.Beep(880, 180)
                winsound.Beep(1175, 220)
            except Exception:
                pass

        threading.Thread(target=_beep, daemon=True).start()
