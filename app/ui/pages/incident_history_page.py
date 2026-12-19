"""Page 2: Incident History — Monochrome Data Management, Search, Filtering, Actions & CSV Export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from PySide6.QtCore import QDate, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.database.repositories import IncidentRepository
from app.incidents.manager import IncidentManager
from app.incidents.schemas import Incident, IncidentStatus


class IncidentHistoryPage(QWidget):
    status_changed = Signal()

    def __init__(self, repo: IncidentRepository, manager: IncidentManager) -> None:
        super().__init__()
        self.repo = repo
        self.manager = manager
        self._current_rows: List[Incident] = []
        self._build_ui()
        self.refresh_table()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        hdr = QLabel("INCIDENT HISTORY & AUDIT LOG")
        hdr.setObjectName("CardTitle")
        root.addWidget(hdr)

        # Filter bar
        filter_card = QFrame()
        filter_card.setObjectName("Card")
        fl = QHBoxLayout(filter_card)
        fl.setContentsMargins(12, 9, 12, 9)
        fl.setSpacing(8)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search ID, gesture, engine, source...")
        self.search_input.textChanged.connect(self.refresh_table)
        fl.addWidget(self.search_input, stretch=2)

        self.status_combo = QComboBox()
        self.status_combo.addItems(["All", "Detected", "Acknowledged", "Resolved", "False alarm"])
        self.status_combo.currentTextChanged.connect(self.refresh_table)
        fl.addWidget(self.status_combo)

        self.date_filter_chk = QCheckBox("Date Range")
        self.date_filter_chk.toggled.connect(self.refresh_table)
        fl.addWidget(self.date_filter_chk)

        self.from_date = QDateEdit(QDate.currentDate().addDays(-7))
        self.from_date.setCalendarPopup(True)
        self.from_date.dateChanged.connect(self.refresh_table)
        fl.addWidget(self.from_date)

        self.to_date = QDateEdit(QDate.currentDate())
        self.to_date.setCalendarPopup(True)
        self.to_date.dateChanged.connect(self.refresh_table)
        fl.addWidget(self.to_date)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh_table)
        fl.addWidget(self.refresh_btn)

        self.export_btn = QPushButton("Export CSV")
        self.export_btn.setObjectName("PrimaryBtn")
        self.export_btn.clicked.connect(self._export_csv)
        fl.addWidget(self.export_btn)

        root.addWidget(filter_card)

        # Compact Table
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            "Incident ID", "Timestamp", "Detected Gesture",
            "Recognition Engine", "Alert Source", "Status", "Metadata",
        ])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(32)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(True)
        self.table.setColumnWidth(0, 195)
        self.table.setColumnWidth(1, 155)
        self.table.setColumnWidth(2, 185)
        self.table.setColumnWidth(3, 185)
        self.table.setColumnWidth(4, 115)
        self.table.setColumnWidth(5, 110)
        root.addWidget(self.table, stretch=1)

        # Action bar
        act_card = QFrame()
        act_card.setObjectName("Card")
        act_lay = QHBoxLayout(act_card)
        act_lay.setContentsMargins(12, 9, 12, 9)
        act_lay.setSpacing(10)

        self.ack_btn = QPushButton("Acknowledge")
        self.ack_btn.clicked.connect(lambda: self._update_selected(IncidentStatus.ACKNOWLEDGED))
        act_lay.addWidget(self.ack_btn)

        self.res_btn = QPushButton("Resolve")
        self.res_btn.setObjectName("SuccessBtn")
        self.res_btn.clicked.connect(lambda: self._update_selected(IncidentStatus.RESOLVED))
        act_lay.addWidget(self.res_btn)

        self.fa_btn = QPushButton("Mark False Alarm")
        self.fa_btn.clicked.connect(lambda: self._update_selected(IncidentStatus.FALSE_ALARM))
        act_lay.addWidget(self.fa_btn)

        act_lay.addStretch(1)
        self.count_lbl = QLabel("0 incidents")
        self.count_lbl.setObjectName("SecondaryText")
        act_lay.addWidget(self.count_lbl)
        root.addWidget(act_card)

    def refresh_table(self) -> None:
        date_from = self.from_date.date().toString("yyyy-MM-dd") if self.date_filter_chk.isChecked() else None
        date_to = self.to_date.date().toString("yyyy-MM-dd") if self.date_filter_chk.isChecked() else None
        rows = self.repo.list_incidents(
            search=self.search_input.text(),
            status_filter=self.status_combo.currentText(),
            date_from=date_from,
            date_to=date_to,
        )
        self._current_rows = rows
        self.table.setRowCount(len(rows))
        mono_font = QFont("IBM Plex Mono")
        mono_font.setStyleHint(QFont.Monospace)
        for r_idx, inc in enumerate(rows):
            id_item = QTableWidgetItem(inc.incident_id)
            id_item.setFont(mono_font)
            ts_item = QTableWidgetItem(inc.timestamp)
            ts_item.setFont(mono_font)
            self.table.setItem(r_idx, 0, id_item)
            self.table.setItem(r_idx, 1, ts_item)
            self.table.setItem(r_idx, 2, QTableWidgetItem(inc.detected_gesture))
            self.table.setItem(r_idx, 3, QTableWidgetItem(inc.recognition_engine))
            self.table.setItem(r_idx, 4, QTableWidgetItem(inc.alert_source))
            status_item = QTableWidgetItem(inc.status)
            if inc.status == IncidentStatus.DETECTED.value:
                status_item.setForeground(QColor("#E05252"))
            elif inc.status == IncidentStatus.RESOLVED.value:
                status_item.setForeground(QColor("#35B779"))
            elif inc.status in (IncidentStatus.FALSE_ALARM.value, IncidentStatus.ACKNOWLEDGED.value):
                status_item.setForeground(QColor("#E5A83B"))
            else:
                status_item.setForeground(QColor("#A1A1A1"))
            self.table.setItem(r_idx, 5, status_item)
            self.table.setItem(r_idx, 6, QTableWidgetItem(json.dumps(inc.metadata)))
        self.count_lbl.setText(f"{len(rows)} incidents shown")

    def _update_selected(self, new_status: IncidentStatus) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._current_rows):
            QMessageBox.information(self, "Select Incident", "Select an incident row first.")
            return
        inc = self._current_rows[row]
        self.manager.update_status(inc.incident_id, new_status)
        self.refresh_table()
        self.status_changed.emit()

    def _export_csv(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Export Incidents CSV", "saferide_incidents.csv", "CSV Files (*.csv)"
        )
        if not path_str:
            return
        saved = self.repo.export_csv(Path(path_str), self._current_rows)
        QMessageBox.information(self, "Export Complete", f"Exported {len(self._current_rows)} rows to:\n{saved}")
