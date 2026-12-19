"""Page 4: Analytics — Monochrome Live Operational Telemetry + Offline Dataset Evaluation."""

from __future__ import annotations

import json
from collections import deque
from typing import Any, Deque, Dict, List

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.types import PerformanceSnapshot
from app.database.repositories import EvaluationRepository, IncidentRepository, SessionRepository


class _MonochromeTrendChart(QWidget):
    """Minimalist monochrome line chart with subtle gridlines for measured FPS & latency history."""

    def __init__(self, title: str, unit: str, max_points: int = 60) -> None:
        super().__init__()
        self._title = title
        self._unit = unit
        self._series: Deque[float] = deque(maxlen=max_points)
        self.setMinimumHeight(130)

    def append_value(self, value: float) -> None:
        self._series.append(float(value))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        p.fillRect(0, 0, w, h, QColor("#141516"))
        p.setPen(QPen(QColor("#343638"), 1))
        p.drawRoundedRect(0, 0, w - 1, h - 1, 6, 6)

        # Header & current value
        p.setPen(QColor("#A1A1A1"))
        p.drawText(12, 20, self._title)
        latest_txt = f"{self._series[-1]:.1f} {self._unit}" if self._series else "No live samples yet"
        p.setPen(QColor("#F2F2F2"))
        p.drawText(12, 20, w - 24, 20, Qt.AlignRight, latest_txt)

        plot_x, plot_y = 12, 34
        plot_w, plot_h = max(20, w - 24), max(20, h - 46)

        # Subtle horizontal gridlines
        grid_pen = QPen(QColor("#26282A"), 1, Qt.DotLine)
        p.setPen(grid_pen)
        for frac in (0.25, 0.5, 0.75, 1.0):
            gy = int(plot_y + plot_h * (1.0 - frac))
            p.drawLine(plot_x, gy, plot_x + plot_w, gy)

        vals: List[float] = list(self._series)
        if len(vals) < 2:
            p.setPen(QColor("#707478"))
            p.drawText(plot_x, plot_y, plot_w, plot_h, Qt.AlignCenter, "Waiting for live camera telemetry...")
            return

        vmax = max(max(vals), 1.0)
        vmin = min(min(vals), 0.0)
        span = max(vmax - vmin, 1.0)

        line_pen = QPen(QColor("#F2F2F2"), 1.6)
        p.setPen(line_pen)
        n = len(vals)
        prev_pt = None
        for idx, v in enumerate(vals):
            px = plot_x + (idx / max(1, n - 1)) * plot_w
            py = plot_y + plot_h - ((v - vmin) / span) * plot_h
            pt = (int(px), int(py))
            if prev_pt is not None:
                p.drawLine(prev_pt[0], prev_pt[1], pt[0], pt[1])
            prev_pt = pt


class AnalyticsPage(QWidget):
    def __init__(
        self,
        incident_repo: IncidentRepository,
        eval_repo: EvaluationRepository,
        session_repo: SessionRepository,
    ) -> None:
        super().__init__()
        self.incident_repo = incident_repo
        self.eval_repo = eval_repo
        self.session_repo = session_repo
        self._build_ui()
        self.refresh_all()

    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(14)

        top_bar = QHBoxLayout()
        hdr = QLabel("LIVE OPERATIONAL TELEMETRY (MEASURED RUNTIME DATA)")
        hdr.setObjectName("CardTitle")
        top_bar.addWidget(hdr)
        top_bar.addStretch(1)
        refresh_btn = QPushButton("Refresh Telemetry")
        refresh_btn.clicked.connect(self.refresh_all)
        top_bar.addWidget(refresh_btn)
        root.addLayout(top_bar)

        # Live Operational Telemetry Grid
        live_card = QFrame()
        live_card.setObjectName("Card")
        live_grid = QGridLayout(live_card)
        live_grid.setContentsMargins(12, 12, 12, 12)
        live_grid.setSpacing(10)

        self._live_labels: Dict[str, QLabel] = {}
        metrics = [
            ("duration", "Total Monitoring Duration"),
            ("total_inc", "Total Incidents"),
            ("manual_sos", "Manual SOS Incidents"),
            ("ai_inc", "AI-Generated Incidents"),
            ("false_alarms", "Operator-Marked False Alarms"),
            ("cam_fps", "Current / Avg Camera FPS"),
            ("inf_fps", "Current / Avg Inference FPS"),
            ("latency", "Average Inference Latency"),
            ("cpu", "CPU Utilization"),
            ("ram", "App RAM Usage"),
            ("gpu", "Compute Device / GPU"),
        ]
        for idx, (key, title) in enumerate(metrics):
            r, c = divmod(idx, 3)
            box = QFrame()
            box.setObjectName("SurfaceSubtle")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(10, 8, 10, 8)
            bl.setSpacing(3)
            t_lbl = QLabel(title)
            t_lbl.setObjectName("MutedText")
            v_lbl = QLabel("0")
            v_lbl.setObjectName("MetricValue")
            bl.addWidget(t_lbl)
            bl.addWidget(v_lbl)
            live_grid.addWidget(box, r, c)
            self._live_labels[key] = v_lbl

        root.addWidget(live_card)

        # Minimalist Monochrome Live Charts
        chart_row = QHBoxLayout()
        chart_row.setSpacing(12)
        self.inf_fps_chart = _MonochromeTrendChart("Inference Throughput History", "FPS")
        self.latency_chart = _MonochromeTrendChart("Inference Latency History", "ms")
        chart_row.addWidget(self.inf_fps_chart, stretch=1)
        chart_row.addWidget(self.latency_chart, stretch=1)
        root.addLayout(chart_row)

        # Offline Dataset Evaluation Section
        eval_hdr = QLabel("OFFLINE DATASET EVALUATION RESULTS (SEPARATE FROM LIVE TELEMETRY)")
        eval_hdr.setObjectName("CardTitle")
        root.addWidget(eval_hdr)

        self.eval_notice = QLabel(
            "No offline model evaluation runs recorded yet. Evaluate a trained/benchmark run to populate metrics here."
        )
        self.eval_notice.setObjectName("SecondaryText")
        self.eval_notice.setWordWrap(True)
        root.addWidget(self.eval_notice)

        self.eval_table = QTableWidget(0, 10)
        self.eval_table.setHorizontalHeaderLabels([
            "Run ID", "Model", "Arch", "Dataset / Split", "Samples",
            "Accuracy", "Precision", "Recall", "F1-Score", "FP / FN | FA/h | Alert ms",
        ])
        self.eval_table.setAlternatingRowColors(True)
        self.eval_table.setShowGrid(False)
        self.eval_table.verticalHeader().setVisible(False)
        self.eval_table.verticalHeader().setDefaultSectionSize(30)
        self.eval_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.eval_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.eval_table.horizontalHeader().setStretchLastSection(True)
        self.eval_table.itemSelectionChanged.connect(self._on_eval_selected)
        self.eval_table.setMinimumHeight(180)
        root.addWidget(self.eval_table)

        cm_card = QFrame()
        cm_card.setObjectName("Card")
        cm_lay = QVBoxLayout(cm_card)
        cm_lay.setContentsMargins(14, 12, 14, 12)
        cm_title = QLabel("CONFUSION MATRIX (PREDICTED VS ACTUAL)")
        cm_title.setObjectName("CardTitle")
        cm_lay.addWidget(cm_title)
        self.cm_table = QTableWidget(0, 0)
        self.cm_table.setMinimumHeight(130)
        self.cm_table.setShowGrid(True)
        cm_lay.addWidget(self.cm_table)
        root.addWidget(cm_card)

        root.addStretch(1)
        scroll.setWidget(container)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        self._eval_runs: list[Dict[str, Any]] = []

    def update_performance(self, perf: PerformanceSnapshot) -> None:
        self._live_labels["cam_fps"].setText(f"{perf.camera_fps:.1f} FPS")
        self._live_labels["inf_fps"].setText(f"{perf.inference_fps:.1f} FPS")
        self._live_labels["latency"].setText(f"{perf.avg_latency_ms:.2f} ms")
        self._live_labels["cpu"].setText(f"{perf.cpu_percent:.1f}%")
        self._live_labels["ram"].setText(f"{perf.ram_mb:.0f} MB ({perf.ram_percent:.0f}%)")
        gpu_txt = perf.gpu_name
        if perf.gpu_mem_mb is not None:
            gpu_txt += f" ({perf.gpu_mem_mb:.0f} MB)"
        self._live_labels["gpu"].setText(gpu_txt)
        self.inf_fps_chart.append_value(perf.inference_fps)
        self.latency_chart.append_value(perf.avg_latency_ms)

    def refresh_all(self) -> None:
        dur = self.session_repo.get_total_monitoring_duration_sec()
        mins, secs = divmod(int(dur), 60)
        hrs, mins = divmod(mins, 60)
        self._live_labels["duration"].setText(f"{hrs:02d}h {mins:02d}m {secs:02d}s")

        counts = self.incident_repo.get_counts()
        self._live_labels["total_inc"].setText(str(counts["total"]))
        self._live_labels["manual_sos"].setText(str(counts["manual_sos"]))
        self._live_labels["ai_inc"].setText(str(counts["ai_alerts"]))
        self._live_labels["false_alarms"].setText(str(counts["false_alarms"]))

        runs = self.eval_repo.list_runs(limit=50)
        self._eval_runs = runs
        self.eval_notice.setVisible(len(runs) == 0)
        self.eval_table.setRowCount(len(runs))
        for r_idx, run in enumerate(runs):
            fah = f"{run['false_alarms_per_hour']:.2f}" if run["false_alarms_per_hour"] is not None else "N/A"
            lat = f"{run['completion_to_alert_ms']:.1f}ms" if run["completion_to_alert_ms"] is not None else "N/A"
            self.eval_table.setItem(r_idx, 0, QTableWidgetItem(run["run_id"]))
            self.eval_table.setItem(r_idx, 1, QTableWidgetItem(run["model_name"]))
            self.eval_table.setItem(r_idx, 2, QTableWidgetItem(run["architecture"]))
            self.eval_table.setItem(r_idx, 3, QTableWidgetItem(f"{run['dataset_name']} / {run['split_name']}"))
            self.eval_table.setItem(r_idx, 4, QTableWidgetItem(str(run["sample_count"])))
            self.eval_table.setItem(r_idx, 5, QTableWidgetItem(f"{run['accuracy'] * 100:.2f}%"))
            self.eval_table.setItem(r_idx, 6, QTableWidgetItem(f"{run['precision_macro'] * 100:.2f}%"))
            self.eval_table.setItem(r_idx, 7, QTableWidgetItem(f"{run['recall_macro'] * 100:.2f}%"))
            self.eval_table.setItem(r_idx, 8, QTableWidgetItem(f"{run['f1_macro'] * 100:.2f}%"))
            self.eval_table.setItem(
                r_idx, 9,
                QTableWidgetItem(f"FP={run['false_positives']} / FN={run['false_negatives']} | FA/h={fah} | {lat}"),
            )
        if runs:
            self.eval_table.selectRow(0)
            self._render_confusion_matrix(runs[0]["confusion_matrix"])

    def _on_eval_selected(self) -> None:
        row = self.eval_table.currentRow()
        if 0 <= row < len(self._eval_runs):
            self._render_confusion_matrix(self._eval_runs[row]["confusion_matrix"])

    def _render_confusion_matrix(self, matrix: list[list[int]]) -> None:
        labels = ["Emergency SFH", "Normal", "Incomplete SFH"]
        n = len(matrix)
        self.cm_table.setRowCount(n)
        self.cm_table.setColumnCount(n)
        self.cm_table.setHorizontalHeaderLabels([f"Pred: {l}" for l in labels[:n]])
        self.cm_table.setVerticalHeaderLabels([f"True: {l}" for l in labels[:n]])
        for i in range(n):
            for j in range(len(matrix[i])):
                item = QTableWidgetItem(str(matrix[i][j]))
                item.setTextAlignment(Qt.AlignCenter)
                if i == j:
                    item.setBackground(QColor("#222426"))
                    item.setForeground(QColor("#F2F2F2"))
                self.cm_table.setItem(i, j, item)
