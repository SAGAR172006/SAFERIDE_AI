"""Prominent non-blocking emergency alert banner with acknowledgement control."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from app.incidents.schemas import Incident


class EmergencyAlertBanner(QFrame):
    acknowledge_requested = Signal(str)  # incident_id

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("AlertBanner")
        self._current_incident_id: str | None = None
        self.setVisible(False)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 9, 14, 9)
        layout.setSpacing(12)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        self.title_lbl = QLabel("POTENTIAL DISTRESS SIGNAL DETECTED — LOCAL OPERATOR ALERT")
        self.title_lbl.setStyleSheet(
            "color: #E05252; font-weight: 600; font-size: 13px; background: transparent;"
        )
        self.detail_lbl = QLabel("")
        self.detail_lbl.setStyleSheet("color: #F2F2F2; font-size: 12px; background: transparent;")
        text_col.addWidget(self.title_lbl)
        text_col.addWidget(self.detail_lbl)
        layout.addLayout(text_col, stretch=1)

        self.ack_btn = QPushButton("Acknowledge")
        self.ack_btn.setObjectName("DangerBtn")
        self.ack_btn.clicked.connect(self._on_ack)
        layout.addWidget(self.ack_btn)

        self.dismiss_btn = QPushButton("Dismiss")
        self.dismiss_btn.clicked.connect(lambda: self.setVisible(False))
        layout.addWidget(self.dismiss_btn)

    def show_incident(self, incident: Incident) -> None:
        self._current_incident_id = incident.incident_id
        self.detail_lbl.setText(
            f"ID: {incident.incident_id}  |  Time: {incident.timestamp}  |  "
            f"Gesture: {incident.detected_gesture}  |  Source: {incident.alert_source}  |  "
            f"Engine: {incident.recognition_engine}"
        )
        self.setVisible(True)

    def _on_ack(self) -> None:
        if self._current_incident_id:
            self.acknowledge_requested.emit(self._current_incident_id)
        self.setVisible(False)
