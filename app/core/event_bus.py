"""Thread-safe Qt signal bus + Phase 2 event subscription hook."""

from __future__ import annotations

import logging
from typing import Callable, List

from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)


class EventBus(QObject):
    """Decouples background AI/training workers from PySide6 UI and future Phase 2 listeners."""

    monitoring_snapshot = Signal(object)   # MonitoringSnapshot
    incident_created = Signal(object)      # Incident
    incident_updated = Signal(object)      # Incident
    evidence_created = Signal(object)      # EvidenceRecord
    performance_updated = Signal(object)   # PerformanceSnapshot
    camera_error = Signal(str)
    training_progress = Signal(object)     # dict epoch metrics
    training_finished = Signal(object)     # dict summary
    training_failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._phase2_subscribers: List[Callable[[dict], None]] = []

    def subscribe_phase2(self, callback: Callable[[dict], None]) -> None:
        """Register an external Phase 2 consumer (GPS, remote dispatch, fleet sync)."""
        if callback not in self._phase2_subscribers:
            self._phase2_subscribers.append(callback)

    def emit_phase2_event(self, payload: dict) -> None:
        for cb in list(self._phase2_subscribers):
            try:
                cb(payload)
            except Exception as exc:
                logger.exception("Phase 2 subscriber error: %s", exc)
