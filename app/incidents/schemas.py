"""Typed incident schemas and Phase 2 compatibility payload contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional


class IncidentStatus(str, Enum):
    DETECTED = "Detected"
    ACKNOWLEDGED = "Acknowledged"
    RESOLVED = "Resolved"
    FALSE_ALARM = "False alarm"


class AlertSource(str, Enum):
    AI_GESTURE = "AI Gesture"
    AI_RESTRAINT_VLM = "AI Restraint / VLM"
    MANUAL_SOS = "Manual SOS"


@dataclass
class Incident:
    incident_id: str
    timestamp: str  # ISO-8601
    detected_gesture: str
    recognition_engine: str
    alert_source: str
    status: str = IncidentStatus.DETECTED.value
    metadata: Dict[str, Any] = field(default_factory=dict)
    acknowledged_at: Optional[str] = None
    resolved_at: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Phase2AlertPayload:
    """
    Transport-agnostic event contract for future Phase 2 extensions
    (GPS coordinates, remote dispatch, emergency contacts, fleet dashboard).
    """

    schema_version: str = "1.0"
    incident_id: str = ""
    timestamp: str = ""
    detected_gesture: str = ""
    recognition_engine: str = ""
    alert_source: str = ""
    is_potential_distress_only: bool = True
    local_test_alert: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Phase 2 extension placeholders (populated only by Phase 2 adapters)
    gps_coordinates: Optional[Dict[str, float]] = None
    vehicle_id: Optional[str] = None
    route_context: Optional[Dict[str, Any]] = None

    @classmethod
    def from_incident(cls, incident: Incident) -> "Phase2AlertPayload":
        return cls(
            incident_id=incident.incident_id,
            timestamp=incident.timestamp,
            detected_gesture=incident.detected_gesture,
            recognition_engine=incident.recognition_engine,
            alert_source=incident.alert_source,
            metadata=dict(incident.metadata),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_incident_id(now: Optional[datetime] = None) -> str:
    import uuid

    dt = now or datetime.now()
    return f"INC-{dt.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
