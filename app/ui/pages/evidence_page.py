"""Page 3: Evidence & Location Map — Camera/timestamped tiles + IDLE Leaflet/OSM map with device self-location pin."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable, List, Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.ai.gemini_assist import GeminiVisionAssistant
from app.core.config import AppConfig
from app.database.repositories import EvidenceRecord, EvidenceRepository
from app.evidence.storage import LocalEvidenceStore, compute_sha256
from app.location.gps_provider import LocationFix

LEAFLET_IDLE_HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <style>
    html, body, #map {
      height: 100%; width: 100%; margin: 0; padding: 0;
      background: #101112; color: #F2F2F2;
      font-family: "Inter", "Segoe UI", sans-serif;
    }
    .leaflet-container { background: #101112; }
    #overlay {
      position: absolute; top: 10px; left: 54px; right: 12px; z-index: 999;
      background: rgba(20, 21, 22, 0.92);
      border: 1px solid #343638; border-radius: 6px;
      padding: 7px 12px; font-size: 12px; color: #F2F2F2;
      pointer-events: none;
    }
    #offline-msg {
      display: none; padding: 28px; text-align: center;
      color: #A1A1A1; font-size: 13px;
    }
    .self-pin {
      width: 16px; height: 16px; border-radius: 50%;
      background: #35B779; border: 3px solid #F2F2F2;
      box-shadow: 0 0 0 2px #101112;
    }
    .evidence-pin {
      width: 16px; height: 16px; border-radius: 50%;
      background: #E05252; border: 3px solid #F2F2F2;
      box-shadow: 0 0 0 2px #101112;
    }
  </style>
</head>
<body>
  <div id="overlay">IDLE MAP — Fetching device location...</div>
  <div id="map"></div>
  <div id="offline-msg">Map tiles require internet access (OpenStreetMap). Coordinates remain visible below.</div>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script>
    var map = null;
    var activeMarker = null;
    var selfMarker = null;
    var selfCircle = null;
    var lastSelf = null;
    var streetLayer = null;
    var satLayer = null;
    var currentLayerMode = 'map';

    if (typeof L !== 'undefined') {
      map = L.map('map', { zoomControl: true }).setView([20.0, 0.0], 2);
      streetLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 19,
        attribution: '&copy; OpenStreetMap contributors'
      });
      satLayer = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
        maxZoom: 19,
        attribution: '&copy; Esri World Imagery'
      });
      streetLayer.addTo(map);

      if (typeof ResizeObserver !== 'undefined') {
        new ResizeObserver(function() {
          if (map) { map.invalidateSize(false); }
        }).observe(document.getElementById('map'));
      }
    } else {
      document.getElementById('map').style.display = 'none';
      document.getElementById('offline-msg').style.display = 'block';
    }

    window.setTileLayer = function(mode) {
      if (!map || !streetLayer || !satLayer) return;
      currentLayerMode = (mode === 'sat') ? 'sat' : 'map';
      if (currentLayerMode === 'sat') {
        if (map.hasLayer(streetLayer)) map.removeLayer(streetLayer);
        if (!map.hasLayer(satLayer)) satLayer.addTo(map);
      } else {
        if (map.hasLayer(satLayer)) map.removeLayer(satLayer);
        if (!map.hasLayer(streetLayer)) streetLayer.addTo(map);
      }
    };

    window.zoomInMap = function() { if (map) map.zoomIn(); };
    window.zoomOutMap = function() { if (map) map.zoomOut(); };

    function makeDivIcon(cls) {
      return L.divIcon({
        className: '',
        html: '<div class="' + cls + '"></div>',
        iconSize: [22, 22],
        iconAnchor: [11, 11],
        popupAnchor: [0, -10]
      });
    }

    window.invalidateMapSize = function() {
      if (map) {
        map.invalidateSize(true);
      }
    };

    window.setSelfLocation = function(lat, lon, accMeters, popupHtml, badgeText, centerMap) {
      lastSelf = { lat: lat, lon: lon, acc: accMeters };
      if (badgeText) {
        document.getElementById('overlay').innerText = badgeText;
      }
      if (!map) return;
      map.invalidateSize(false);
      if (selfMarker) { map.removeLayer(selfMarker); selfMarker = null; }
      if (selfCircle) { map.removeLayer(selfCircle); selfCircle = null; }

      if (accMeters && accMeters > 0) {
        selfCircle = L.circle([lat, lon], {
          radius: Math.min(accMeters, 2000),
          color: '#35B779',
          weight: 1,
          fillColor: '#35B779',
          fillOpacity: 0.12
        }).addTo(map);
      }
      selfMarker = L.marker([lat, lon], { icon: makeDivIcon('self-pin'), zIndexOffset: 500 }).addTo(map);
      if (popupHtml) {
        selfMarker.bindPopup(popupHtml);
      }
      if (centerMap !== false && !activeMarker) {
        map.setView([lat, lon], 14);
      }
    };

    window.focusSelfLocation = function() {
      if (!map || !lastSelf) return;
      map.invalidateSize(false);
      if (selfMarker) { selfMarker.openPopup(); }
      map.flyTo([lastSelf.lat, lastSelf.lon], 15, { duration: 0.7 });
      document.getElementById('overlay').innerText =
        'Self Location: ' + lastSelf.lat.toFixed(5) + ', ' + lastSelf.lon.toFixed(5);
    };

    window.resetIdleMap = function(statusText) {
      document.getElementById('overlay').innerText =
        statusText || 'IDLE MAP — Click an evidence tile on the left to inspect location.';
      if (!map) return;
      map.invalidateSize(false);
      if (activeMarker) { map.removeLayer(activeMarker); activeMarker = null; }
      if (lastSelf) {
        map.setView([lastSelf.lat, lastSelf.lon], 14);
      } else {
        map.setView([20.0, 0.0], 2);
      }
    };

    window.focusEvidencePin = function(lat, lon, popupHtml, badgeText) {
      document.getElementById('overlay').innerText =
        badgeText || ('Pinned: ' + lat.toFixed(5) + ', ' + lon.toFixed(5));
      if (!map) return;
      map.invalidateSize(false);
      if (activeMarker) { map.removeLayer(activeMarker); }
      activeMarker = L.marker([lat, lon], { icon: makeDivIcon('evidence-pin'), zIndexOffset: 1000 }).addTo(map);
      activeMarker.bindPopup(popupHtml).openPopup();
      map.flyTo([lat, lon], 16, { duration: 0.8 });
    };
  </script>
</body>
</html>
"""


class _EvidenceTileCard(QFrame):
    clicked = Signal(object)  # EvidenceRecord

    def __init__(self, record: EvidenceRecord, selected: bool = False) -> None:
        super().__init__()
        self.record = record
        self.setCursor(Qt.PointingHandCursor)
        self.setFrameShape(QFrame.StyledPanel)
        self.setFixedSize(236, 222)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        border = "#F2F2F2" if selected else "#343638"
        bg = "#303337" if selected else "#191A1C"
        self.setStyleSheet(
            f"QFrame {{ background-color: {bg}; border: 1px solid {border}; border-radius: 6px; }}"
            f"QFrame:hover {{ background-color: #2B2D30; }}"
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(4)

        img_lbl = QLabel()
        img_lbl.setAlignment(Qt.AlignCenter)
        img_lbl.setFixedSize(218, 118)
        img_lbl.setStyleSheet("background-color: #101112; border: 1px solid #26282A; border-radius: 4px;")
        p = Path(record.image_path)
        if p.exists():
            pix = QPixmap(str(p))
            if not pix.isNull():
                img_lbl.setPixmap(pix.scaled(216, 116, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            else:
                img_lbl.setText("Image unreadable")
        else:
            img_lbl.setText("File missing")
        lay.addWidget(img_lbl)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 2, 0, 0)
        top_row.setSpacing(6)
        cam_lbl = QLabel(record.camera_id)
        cam_lbl.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        cam_lbl.setStyleSheet(
            "background-color: #222426; color: #F2F2F2; border: 1px solid #343638; "
            "padding: 2px 7px; border-radius: 4px; font-weight: 600; font-size: 11px;"
        )
        top_row.addWidget(cam_lbl)
        top_row.addStretch(1)

        st_color = "#A1A1A1"
        if record.status == "Detected":
            st_color = "#E05252"
        elif record.status == "Acknowledged":
            st_color = "#E5A83B"
        elif record.status == "Resolved":
            st_color = "#35B779"
        st_lbl = QLabel(record.status)
        st_lbl.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        st_lbl.setStyleSheet(
            f"color: {st_color}; font-size: 11px; font-weight: 600; border: none; background: transparent;"
        )
        top_row.addWidget(st_lbl)
        lay.addLayout(top_row)

        time_lbl = QLabel(record.timestamp)
        time_lbl.setStyleSheet(
            "color: #F2F2F2; font-weight: 600; font-size: 11px; font-family: Consolas; border: none; background: transparent;"
        )
        lay.addWidget(time_lbl)

        gest_lbl = QLabel(f"{record.detected_gesture}")
        gest_lbl.setStyleSheet("color: #A1A1A1; font-size: 11px; border: none; background: transparent;")
        gest_lbl.setMaximumHeight(28)
        gest_lbl.setWordWrap(True)
        lay.addWidget(gest_lbl)

        loc_txt = (
            f"GPS: {record.latitude:.4f}, {record.longitude:.4f}"
            if record.latitude is not None and record.longitude is not None
            else "GPS: Unavailable"
        )
        loc_lbl = QLabel(loc_txt)
        loc_lbl.setStyleSheet("color: #707478; font-size: 10px; border: none; background: transparent;")
        lay.addWidget(loc_lbl)
        lay.addStretch(1)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.record)
        super().mousePressEvent(event)


class _EvidenceDetailDialog(QDialog):
    """Pop-up window displaying full captured frame, structured metadata, Prev/Next navigation, and zoomed Leaflet map."""

    def __init__(
        self,
        records: List[EvidenceRecord],
        current_index: int,
        self_fix: Optional[LocationFix],
        on_verify: Callable[[], None],
        on_gemini: Callable[[], None],
        on_copy_sha: Callable[[EvidenceRecord], None],
        on_select_record: Optional[Callable[[EvidenceRecord], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._records = records
        self._index = max(0, min(current_index, len(records) - 1))
        self.record = self._records[self._index]
        self._self_fix = self_fix
        self._on_select_record = on_select_record
        self._map_ready = False
        self.resize(940, 560)
        self.setMinimumSize(780, 480)
        self.setStyleSheet("background-color: #101112; color: #F2F2F2;")

        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        # Left column: Large image + details + actions
        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        img_frame = QFrame()
        img_frame.setObjectName("Card")
        img_lay = QVBoxLayout(img_frame)
        img_lay.setContentsMargins(8, 8, 8, 8)
        self.img_lbl = QLabel()
        self.img_lbl.setAlignment(Qt.AlignCenter)
        self.img_lbl.setMinimumSize(380, 240)
        self.img_lbl.setStyleSheet("background-color: #101112; border: 1px solid #26282A; border-radius: 4px;")
        img_lay.addWidget(self.img_lbl)
        left_col.addWidget(img_frame, stretch=1)

        meta_card = QFrame()
        meta_card.setObjectName("Card")
        ml = QVBoxLayout(meta_card)
        ml.setContentsMargins(12, 10, 12, 10)
        ml.setSpacing(6)

        self.meta_lbl = QLabel()
        self.meta_lbl.setWordWrap(True)
        self.meta_lbl.setStyleSheet("color: #F2F2F2; font-size: 12px; line-height: 1.4; background: transparent;")
        ml.addWidget(self.meta_lbl)

        btn_row = QHBoxLayout()
        verify_btn = QPushButton("Verify SHA-256")
        verify_btn.clicked.connect(on_verify)
        btn_row.addWidget(verify_btn)

        copy_btn = QPushButton("Copy SHA")
        copy_btn.clicked.connect(lambda: on_copy_sha(self.record))
        btn_row.addWidget(copy_btn)

        gemini_btn = QPushButton("Analyze Context (Gemini)")
        gemini_btn.setObjectName("PrimaryBtn")
        gemini_btn.clicked.connect(on_gemini)
        btn_row.addWidget(gemini_btn)
        btn_row.addStretch(1)
        ml.addLayout(btn_row)

        nav_row = QHBoxLayout()
        self.prev_btn = QPushButton("Previous")
        self.prev_btn.clicked.connect(lambda: self._step(-1))
        nav_row.addWidget(self.prev_btn)

        self.next_btn = QPushButton("Next")
        self.next_btn.clicked.connect(lambda: self._step(1))
        nav_row.addWidget(self.next_btn)

        self.pos_lbl = QLabel("")
        self.pos_lbl.setStyleSheet("color: #A1A1A1; font-size: 12px; background: transparent;")
        nav_row.addWidget(self.pos_lbl)
        nav_row.addStretch(1)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        nav_row.addWidget(close_btn)
        ml.addLayout(nav_row)

        left_col.addWidget(meta_card)
        root.addLayout(left_col, stretch=5)

        # Right column: Embedded Map focused on incident / self location
        right_card = QFrame()
        right_card.setObjectName("Card")
        rl = QVBoxLayout(right_card)
        rl.setContentsMargins(10, 10, 10, 10)
        rl.setSpacing(6)

        self.map_hdr = QLabel("")
        self.map_hdr.setObjectName("CardTitle")
        rl.addWidget(self.map_hdr)

        self.map_view = QWebEngineView()
        page = QWebEnginePage(self.map_view)
        page.profile().setHttpUserAgent("SafeRideAI/1.0 (Desktop Security Monitor)")
        self.map_view.setPage(page)
        self.map_view.loadFinished.connect(self._on_map_loaded)
        self.map_view.setHtml(LEAFLET_IDLE_HTML, QUrl("https://saferide.local/"))
        rl.addWidget(self.map_view, stretch=1)
        root.addWidget(right_card, stretch=6)

        self._render_current()

    def _step(self, delta: int) -> None:
        new_idx = self._index + delta
        if 0 <= new_idx < len(self._records):
            self._index = new_idx
            self.record = self._records[self._index]
            self._render_current()
            if self._on_select_record is not None:
                self._on_select_record(self.record)

    def _render_current(self) -> None:
        rec = self.record
        self.setWindowTitle(f"Evidence Inspection — {rec.incident_id} ({rec.camera_id})")
        self.map_hdr.setText(f"LOCATION MAP — {rec.camera_id} @ {rec.timestamp}")
        self.prev_btn.setEnabled(self._index > 0)
        self.next_btn.setEnabled(self._index < len(self._records) - 1)
        self.pos_lbl.setText(f"{self._index + 1} / {len(self._records)}")

        p = Path(rec.image_path)
        self.img_lbl.clear()
        if p.exists():
            pix = QPixmap(str(p))
            if not pix.isNull():
                self.img_lbl.setPixmap(pix.scaled(420, 260, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            else:
                self.img_lbl.setText("Image unreadable")
        else:
            self.img_lbl.setText("Evidence file missing")

        self.update_metadata_text(rec)
        if self._map_ready:
            self._sync_map_pin()

    def update_metadata_text(self, record: EvidenceRecord, loc_str: Optional[str] = None) -> None:
        if loc_str is None:
            loc_str = (
                f"{record.latitude:.5f}, {record.longitude:.5f} "
                f"({record.location_source or 'GNSS'}, ±{record.location_accuracy_m or '?'}m)"
                if record.latitude is not None and record.longitude is not None
                else "GPS unavailable"
            )
        gem_str = f"\nGemini Context: {record.gemini_summary}" if record.gemini_summary else ""
        self.meta_lbl.setText(
            f"Incident ID: {record.incident_id}\n"
            f"Camera: {record.camera_id}  |  Timestamp: {record.timestamp}\n"
            f"Detected Gesture: {record.detected_gesture}\n"
            f"Status: {record.status}  |  Acknowledged: {record.acknowledged_at or 'Pending'}\n"
            f"Location: {loc_str}\n"
            f"SHA-256: {record.sha256[:24]}...{gem_str}"
        )

    def _on_map_loaded(self, ok: bool) -> None:
        self._map_ready = ok
        if not ok:
            return
        self._sync_map_pin()

    def _sync_map_pin(self) -> None:
        if self._self_fix is not None:
            acc = float(self._self_fix.accuracy_m) if self._self_fix.accuracy_m is not None else 0.0
            self.map_view.page().runJavaScript(
                f"if (window.setSelfLocation) window.setSelfLocation("
                f"{self._self_fix.latitude}, {self._self_fix.longitude}, {acc}, "
                f"{json.dumps('<b>Current Device Location</b>')}, '', false);"
            )
        rec = self.record
        if rec.latitude is not None and rec.longitude is not None:
            popup = json.dumps(
                f"<b>{rec.incident_id}</b><br>Camera: {rec.camera_id}<br>{rec.timestamp}<br>{rec.detected_gesture}"
            )
            badge = json.dumps(f"{rec.camera_id} @ {rec.timestamp} — {rec.latitude:.5f}, {rec.longitude:.5f}")
            self.map_view.page().runJavaScript(
                f"if (window.focusEvidencePin) window.focusEvidencePin({rec.latitude}, {rec.longitude}, {popup}, {badge});"
            )
        elif self._self_fix is not None:
            msg = f"No GPS stored on {rec.incident_id}; centered on current device location."
            self.map_view.page().runJavaScript(
                f"if (window.setSelfLocation) window.setSelfLocation("
                f"{self._self_fix.latitude}, {self._self_fix.longitude}, {float(self._self_fix.accuracy_m or 0)}, "
                f"{json.dumps('<b>Current Device Location</b>')}, {json.dumps(msg)}, true);"
            )
        else:
            msg = f"GPS unavailable for {rec.incident_id} ({rec.camera_id})."
            self.map_view.page().runJavaScript(
                f"if (window.resetIdleMap) window.resetIdleMap({json.dumps(msg)});"
            )


class EvidencePage(QWidget):
    _gemini_done = Signal(str, object)  # evidence_id, result dict
    refresh_location_requested = Signal()

    def __init__(
        self,
        config: AppConfig,
        evidence_repo: EvidenceRepository,
        evidence_store: LocalEvidenceStore,
    ) -> None:
        super().__init__()
        self.config = config
        self.repo = evidence_repo
        self.store = evidence_store
        self._records: List[EvidenceRecord] = []
        self._selected_record: Optional[EvidenceRecord] = None
        self._self_fix: Optional[LocationFix] = None
        self._map_loaded = False
        self._sat_mode = False
        self._status_filter = "All"
        self._pending_js: List[str] = []
        self._detail_dialog: Optional[_EvidenceDetailDialog] = None
        self._gemini_done.connect(self._on_gemini_done)
        self._build_ui()
        self.refresh_tiles()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header & Incoming Counter
        hdr_bar = QHBoxLayout()
        title = QLabel("EVIDENCE ARCHIVE & INCIDENT LOCATION MAP")
        title.setObjectName("CardTitle")
        hdr_bar.addWidget(title)
        hdr_bar.addStretch(1)
        self.incoming_lbl = QLabel("2s Incoming Frames: 0")
        self.incoming_lbl.setStyleSheet("color: #A1A1A1; font-size: 12px; font-weight: 500;")
        hdr_bar.addWidget(self.incoming_lbl)
        root.addLayout(hdr_bar)

        splitter = QSplitter(Qt.Horizontal)

        # ── Left Half: Evidence Image Tiles + Metadata Inspector ──
        left_panel = QWidget()
        left_lay = QVBoxLayout(left_panel)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.setSpacing(8)

        filter_row = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Filter by ID, camera_id, gesture...")
        self.search_input.textChanged.connect(self.refresh_tiles)
        filter_row.addWidget(self.search_input, stretch=1)

        self.cam_filter = QComboBox()
        self.cam_filter.addItems(["All", "CAM_01", "CAM_02", "CAM_03", "CAM_04"])
        self.cam_filter.currentTextChanged.connect(self.refresh_tiles)
        filter_row.addWidget(self.cam_filter)

        ref_btn = QPushButton("Refresh")
        ref_btn.clicked.connect(self.refresh_tiles)
        filter_row.addWidget(ref_btn)
        left_lay.addLayout(filter_row)

        # Status Filter Tabs: All | Active | Acknowledged | Resolved
        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        self._status_btn_group = QButtonGroup(self)
        self._status_btn_group.setExclusive(True)
        for idx, tab_name in enumerate(("All", "Active", "Acknowledged", "Resolved")):
            tb = QPushButton(tab_name)
            tb.setCheckable(True)
            tb.setChecked(idx == 0)
            tb.clicked.connect(lambda _checked=False, name=tab_name: self._set_status_filter(name))
            self._status_btn_group.addButton(tb)
            status_row.addWidget(tb)
        status_row.addStretch(1)
        left_lay.addLayout(status_row)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_container = QWidget()
        self.grid = QGridLayout(self.grid_container)
        self.grid.setContentsMargins(6, 6, 6, 6)
        self.grid.setSpacing(10)
        self.grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.scroll.setWidget(self.grid_container)
        left_lay.addWidget(self.scroll, stretch=1)

        # Selected item details + SHA-256 / Gemini context actions
        detail_card = QFrame()
        detail_card.setObjectName("Card")
        dl = QVBoxLayout(detail_card)
        dl.setContentsMargins(12, 10, 12, 10)
        dl.setSpacing(8)

        self.detail_lbl = QLabel(
            "Select an evidence tile to inspect metadata, verify SHA-256 integrity, and zoom to its pin."
        )
        self.detail_lbl.setStyleSheet("color: #A1A1A1; font-size: 12px;")
        self.detail_lbl.setWordWrap(True)
        dl.addWidget(self.detail_lbl)

        btn_row = QHBoxLayout()
        self.verify_btn = QPushButton("Verify SHA-256")
        self.verify_btn.setEnabled(False)
        self.verify_btn.clicked.connect(self._verify_selected)
        btn_row.addWidget(self.verify_btn)

        self.copy_sha_btn = QPushButton("Copy")
        self.copy_sha_btn.setEnabled(False)
        self.copy_sha_btn.clicked.connect(lambda: self._copy_sha256(self._selected_record))
        btn_row.addWidget(self.copy_sha_btn)

        self.gemini_btn = QPushButton("Analyze Context (Gemini)")
        self.gemini_btn.setObjectName("PrimaryBtn")
        self.gemini_btn.setEnabled(False)
        self.gemini_btn.clicked.connect(self._analyze_with_gemini)
        btn_row.addWidget(self.gemini_btn)
        btn_row.addStretch(1)
        dl.addLayout(btn_row)

        left_lay.addWidget(detail_card)
        splitter.addWidget(left_panel)

        # ── Right Half: IDLE / Live Self-Location Leaflet + OSM Map ──
        right_panel = QFrame()
        right_panel.setObjectName("Card")
        right_lay = QVBoxLayout(right_panel)
        right_lay.setContentsMargins(10, 10, 10, 10)
        right_lay.setSpacing(8)

        map_hdr = QHBoxLayout()
        self.map_status_lbl = QLabel("IDLE MAP — Checking Windows device location...")
        self.map_status_lbl.setStyleSheet("color: #A1A1A1; font-size: 12px;")
        self.map_status_lbl.setWordWrap(True)
        map_hdr.addWidget(self.map_status_lbl, stretch=1)

        self.my_loc_btn = QPushButton("My Location")
        self.my_loc_btn.setEnabled(False)
        self.my_loc_btn.clicked.connect(self._focus_self_location)
        map_hdr.addWidget(self.my_loc_btn)

        self.refresh_gps_btn = QPushButton("Refresh GPS")
        self.refresh_gps_btn.clicked.connect(self.refresh_location_requested.emit)
        map_hdr.addWidget(self.refresh_gps_btn)

        self.map_sat_btn = QPushButton("Map / Sat")
        self.map_sat_btn.setCheckable(True)
        self.map_sat_btn.clicked.connect(self._toggle_map_layer)
        map_hdr.addWidget(self.map_sat_btn)

        zoom_in_btn = QPushButton("+")
        zoom_in_btn.setFixedWidth(28)
        zoom_in_btn.clicked.connect(lambda: self._run_map_js("if (window.zoomInMap) window.zoomInMap();"))
        map_hdr.addWidget(zoom_in_btn)

        zoom_out_btn = QPushButton("-")
        zoom_out_btn.setFixedWidth(28)
        zoom_out_btn.clicked.connect(lambda: self._run_map_js("if (window.zoomOutMap) window.zoomOutMap();"))
        map_hdr.addWidget(zoom_out_btn)

        reset_map_btn = QPushButton("Reset Map")
        reset_map_btn.clicked.connect(self._reset_map)
        map_hdr.addWidget(reset_map_btn)
        right_lay.addLayout(map_hdr)

        self.map_view = QWebEngineView()
        web_page = QWebEnginePage(self.map_view)
        web_page.profile().setHttpUserAgent("SafeRideAI/1.0 (Desktop Security Monitor)")
        self.map_view.setPage(web_page)
        self.map_view.loadFinished.connect(self._on_map_load_finished)
        # Provide an HTTP origin baseUrl so OSM tiles load cleanly under Chromium Referer rules
        self.map_view.setHtml(LEAFLET_IDLE_HTML, QUrl("https://saferide.local/"))
        right_lay.addWidget(self.map_view, stretch=1)

        splitter.addWidget(right_panel)
        splitter.setSizes([560, 560])
        root.addWidget(splitter, stretch=1)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._run_map_js("if (window.invalidateMapSize) window.invalidateMapSize();")

    def _on_map_load_finished(self, ok: bool) -> None:
        self._map_loaded = ok
        if not ok:
            self.map_status_lbl.setText("Map failed to initialize WebEngine content.")
            return
        if self._self_fix is not None:
            self.set_self_location(self._self_fix, center_map=(self._selected_record is None))
        for js in self._pending_js:
            self.map_view.page().runJavaScript(js)
        self._pending_js.clear()
        self.map_view.page().runJavaScript("if (window.invalidateMapSize) window.invalidateMapSize();")

    def _run_map_js(self, js: str) -> None:
        if self._map_loaded:
            self.map_view.page().runJavaScript(js)
        else:
            self._pending_js.append(js)

    def set_self_location(self, fix: Optional[LocationFix], center_map: bool = True) -> None:
        self._self_fix = fix
        if fix is None:
            self.my_loc_btn.setEnabled(False)
            if self._selected_record is None:
                msg = "IDLE MAP — Device location unavailable (check Windows Location access)."
                self.map_status_lbl.setText(msg)
                self._run_map_js(f"if (window.resetIdleMap) window.resetIdleMap({json.dumps(msg)});")
            return

        self.my_loc_btn.setEnabled(True)
        acc_txt = f" (±{fix.accuracy_m:.0f}m)" if fix.accuracy_m else ""
        badge = f"Device Location ({fix.source}): {fix.latitude:.5f}, {fix.longitude:.5f}{acc_txt}"
        popup = (
            f"<b>Current Device Location</b><br>"
            f"Source: {fix.source}<br>"
            f"Coords: {fix.latitude:.5f}, {fix.longitude:.5f}{acc_txt}<br>"
            f"Updated: {fix.timestamp}"
        )
        if self._selected_record is None:
            self.map_status_lbl.setText(badge)
        acc_val = float(fix.accuracy_m) if fix.accuracy_m is not None else 0.0
        self._run_map_js(
            f"if (window.setSelfLocation) window.setSelfLocation("
            f"{fix.latitude}, {fix.longitude}, {acc_val}, "
            f"{json.dumps(popup)}, {json.dumps(badge if self._selected_record is None else '')}, "
            f"{'true' if center_map else 'false'});"
        )

    def _focus_self_location(self) -> None:
        if self._self_fix is None:
            return
        self.map_status_lbl.setText(
            f"Self Location: {self._self_fix.latitude:.5f}, {self._self_fix.longitude:.5f}"
        )
        self._run_map_js("if (window.focusSelfLocation) window.focusSelfLocation();")

    def refresh_tiles(self) -> None:
        self.incoming_lbl.setText(
            f"2s Incoming Training Frames: {self.store.count_incoming_images()}"
        )
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        records = self.repo.list_records(
            camera_filter=self.cam_filter.currentText(),
            search=self.search_input.text(),
        )
        if self._status_filter == "Active":
            records = [r for r in records if r.status == "Detected"]
        elif self._status_filter in ("Acknowledged", "Resolved"):
            records = [r for r in records if r.status == self._status_filter]
        self._records = records

        if not records:
            empty = QLabel(
                "No incident evidence frames saved yet.\n"
                "Start Live Monitoring — detection frames (or Manual SOS) save immediately with camera_id, date/time, and location."
            )
            empty.setStyleSheet("color: #707478; padding: 20px;")
            empty.setWordWrap(True)
            self.grid.addWidget(empty, 0, 0)
            return

        sel_id = self._selected_record.evidence_id if self._selected_record else None
        avail_w = max(480, self.scroll.viewport().width())
        cols = max(2, (avail_w - 16) // 248)
        for idx, rec in enumerate(records):
            card = _EvidenceTileCard(rec, selected=(rec.evidence_id == sel_id))
            card.clicked.connect(self._on_tile_clicked)
            r, c = divmod(idx, cols)
            self.grid.addWidget(card, r, c, alignment=Qt.AlignTop | Qt.AlignLeft)

    def _set_status_filter(self, status_name: str) -> None:
        self._status_filter = status_name
        self.refresh_tiles()

    def _toggle_map_layer(self, checked: bool) -> None:
        self._sat_mode = checked
        mode = "sat" if checked else "map"
        self.map_sat_btn.setText("Sat" if checked else "Map / Sat")
        self._run_map_js(f"if (window.setTileLayer) window.setTileLayer('{mode}');")

    def _copy_sha256(self, rec: Optional[EvidenceRecord]) -> None:
        if rec is None:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(rec.sha256)
        self.copy_sha_btn.setText("Copied")

    def _on_tile_clicked(self, rec: EvidenceRecord, open_popup: bool = True) -> None:
        self._selected_record = rec
        self.verify_btn.setEnabled(True)
        self.copy_sha_btn.setEnabled(True)
        self.copy_sha_btn.setText("Copy")
        self.gemini_btn.setEnabled(True)

        loc_str = (
            f"{rec.latitude:.5f}, {rec.longitude:.5f} ({rec.location_source or 'GNSS'}, ±{rec.location_accuracy_m or '?'}m)"
            if rec.latitude is not None and rec.longitude is not None
            else "GPS unavailable"
        )
        gem_str = f"\nGemini Context: {rec.gemini_summary}" if rec.gemini_summary else ""
        self.detail_lbl.setText(
            f"Incident: {rec.incident_id} | Camera: {rec.camera_id} | Time: {rec.timestamp}\n"
            f"Gesture: {rec.detected_gesture} | Status: {rec.status} | Ack: {rec.acknowledged_at or 'Pending'}\n"
            f"Location: {loc_str} | SHA-256: {rec.sha256[:16]}...{gem_str}"
        )

        if rec.latitude is not None and rec.longitude is not None:
            popup = json.dumps(
                f"<b>{rec.incident_id}</b><br>Camera: {rec.camera_id}<br>{rec.timestamp}<br>{rec.detected_gesture}"
            )
            badge = json.dumps(f"{rec.camera_id} @ {rec.timestamp} — {rec.latitude:.5f}, {rec.longitude:.5f}")
            self.map_status_lbl.setText(
                f"Pinned {rec.incident_id} ({rec.camera_id}) at {rec.latitude:.5f}, {rec.longitude:.5f}"
            )
            self._run_map_js(
                f"if (window.focusEvidencePin) window.focusEvidencePin({rec.latitude}, {rec.longitude}, {popup}, {badge});"
            )
        else:
            msg = f"GPS unavailable for {rec.incident_id} ({rec.camera_id}) — showing idle/self map."
            self.map_status_lbl.setText(msg)
            self._run_map_js(f"if (window.resetIdleMap) window.resetIdleMap({json.dumps(msg)});")
        self.refresh_tiles()

        if open_popup:
            if self._detail_dialog is not None:
                self._detail_dialog.close()
            cur_idx = next(
                (i for i, r in enumerate(self._records) if r.evidence_id == rec.evidence_id),
                0,
            )
            self._detail_dialog = _EvidenceDetailDialog(
                records=self._records or [rec],
                current_index=cur_idx,
                self_fix=self._self_fix,
                on_verify=self._verify_selected,
                on_gemini=self._analyze_with_gemini,
                on_copy_sha=self._copy_sha256,
                on_select_record=lambda r: self._on_tile_clicked(r, open_popup=False),
                parent=self,
            )
            self._detail_dialog.show()

    def _reset_map(self) -> None:
        self._selected_record = None
        if self._self_fix is not None:
            msg = f"IDLE MAP — Centered on Device Location ({self._self_fix.latitude:.5f}, {self._self_fix.longitude:.5f})."
        else:
            msg = "IDLE MAP — Select an evidence tile on the left to inspect location."
        self.map_status_lbl.setText(msg)
        self._run_map_js(f"if (window.resetIdleMap) window.resetIdleMap({json.dumps(msg)});")
        self.refresh_tiles()

    def _verify_selected(self) -> None:
        rec = self._selected_record
        if not rec:
            return
        p = Path(rec.image_path)
        if not p.exists():
            QMessageBox.warning(self, "Evidence Integrity", f"MISSING: Evidence file not found:\n{p}")
            return
        actual = compute_sha256(p)
        if actual == rec.sha256:
            QMessageBox.information(
                self,
                "Evidence Integrity: VERIFIED",
                f"SHA-256 matches recorded manifest:\n{actual}",
            )
        else:
            QMessageBox.critical(
                self,
                "Evidence Integrity: MODIFIED",
                f"File hash mismatch!\nExpected: {rec.sha256}\nActual:   {actual}",
            )

    def _analyze_with_gemini(self) -> None:
        rec = self._selected_record
        if not rec:
            return
        assistant = GeminiVisionAssistant(
            api_key=self.config.gemini_api_key,
            model=self.config.gemini_model,
        )
        if not assistant.is_configured:
            QMessageBox.information(
                self,
                "Gemini API Key Required",
                "Set GEMINI_API_KEY in .env (or enter it in Settings) "
                "to run optional environment & situation context analysis.",
            )
            return
        self.gemini_btn.setEnabled(False)
        self.gemini_btn.setText("Analyzing...")

        def _worker() -> None:
            res = assistant.analyze_environment_and_situation(
                Path(rec.image_path),
                incident_context=f"{rec.detected_gesture} on {rec.camera_id}",
            )
            self._gemini_done.emit(rec.evidence_id, res)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_gemini_done(self, evidence_id: str, res: dict) -> None:
        self.gemini_btn.setEnabled(True)
        self.gemini_btn.setText("Analyze Context (Gemini)")
        if not res.get("ok"):
            QMessageBox.warning(self, "Gemini Analysis Failed", str(res.get("error")))
            return
        summary = json.dumps(res["data"])
        self.repo.update_gemini_summary(evidence_id, summary)
        if self._selected_record and self._selected_record.evidence_id == evidence_id:
            self._selected_record.gemini_summary = summary
            self._on_tile_clicked(self._selected_record, open_popup=False)
            if self._detail_dialog is not None and self._detail_dialog.isVisible():
                self._detail_dialog.update_metadata_text(self._selected_record)
        else:
            self.refresh_tiles()
