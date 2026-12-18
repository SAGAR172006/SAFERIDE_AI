"""SafeRide_Data local filesystem store for evidence frames and 2-second incoming training images."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from app.core.config import PROJECT_ROOT
from app.incidents.schemas import Incident

logger = logging.getLogger(__name__)

DEFAULT_SAFERIDE_DATA_DIR = PROJECT_ROOT / "SafeRide_Data"


@dataclass
class EvidenceFileResult:
    evidence_id: str
    incident_id: str
    camera_id: str
    timestamp: str
    image_path: Path
    manifest_path: Path
    sha256: str


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class LocalEvidenceStore:
    """
    Manages separated local directories under SafeRide_Data/:
      - Evidence/YYYY/MM/<INCIDENT_ID>/original/
      - Training_Data/incoming/   (every-2s capture when camera active & unpaused, capped)
      - Training_Data/reviewed/
      - Incident_Records/
      - Integrity_Logs/
      - Backups/
      - Exports/
    """

    def __init__(
        self,
        root_dir: Path = DEFAULT_SAFERIDE_DATA_DIR,
        max_incoming_images: int = 500,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.max_incoming_images = max(10, int(max_incoming_images))

        self.evidence_dir = self.root_dir / "Evidence"
        self.training_incoming_dir = self.root_dir / "Training_Data" / "incoming"
        self.training_reviewed_dir = self.root_dir / "Training_Data" / "reviewed"
        self.incident_records_dir = self.root_dir / "Incident_Records"
        self.integrity_logs_dir = self.root_dir / "Integrity_Logs"
        self.backups_dir = self.root_dir / "Backups"
        self.exports_dir = self.root_dir / "Exports"

        for d in (
            self.evidence_dir,
            self.training_incoming_dir,
            self.training_reviewed_dir,
            self.incident_records_dir,
            self.integrity_logs_dir,
            self.backups_dir,
            self.exports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self.incoming_index_csv = self.training_incoming_dir / "incoming_index.csv"

    def save_training_incoming_frame(
        self,
        camera_id: str,
        frame_bgr: np.ndarray,
        captured_at: Optional[datetime] = None,
    ) -> Optional[Path]:
        """Save an unpaused 2-second frame into SafeRide_Data/Training_Data/incoming/ with cap eviction."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        dt = captured_at or datetime.now()
        cam_dir = self.training_incoming_dir / camera_id
        cam_dir.mkdir(parents=True, exist_ok=True)

        fname = f"{camera_id}_{dt.strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:4]}.jpg"
        dest = cam_dir / fname
        ok = cv2.imwrite(str(dest), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            logger.warning("Failed to write incoming training image: %s", dest)
            return None

        write_hdr = not self.incoming_index_csv.exists()
        with self.incoming_index_csv.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if write_hdr:
                w.writerow(["timestamp", "camera_id", "rel_path", "reviewed"])
            w.writerow([
                dt.isoformat(timespec="seconds"),
                camera_id,
                str(dest.relative_to(self.training_incoming_dir)),
                "false",
            ])

        self._enforce_incoming_cap()
        return dest

    def _enforce_incoming_cap(self) -> None:
        """Keep at most max_incoming_images oldest-first evicted in incoming/."""
        all_imgs = sorted(
            self.training_incoming_dir.rglob("*.jpg"),
            key=lambda p: p.stat().st_mtime,
        )
        excess = len(all_imgs) - self.max_incoming_images
        if excess > 0:
            for old_p in all_imgs[:excess]:
                old_p.unlink(missing_ok=True)

    def count_incoming_images(self) -> int:
        return sum(1 for _ in self.training_incoming_dir.rglob("*.jpg"))

    def save_incident_evidence(
        self,
        incident: Incident,
        frame_bgr: np.ndarray,
        camera_id: str,
        location: Optional[Dict[str, Any]] = None,
    ) -> EvidenceFileResult:
        """
        Save original detection frame under SafeRide_Data/Evidence/YYYY/MM/<INCIDENT_ID>/original/
        with SHA-256 digest and metadata manifest. Never overwrites existing original evidence.
        """
        dt = datetime.fromisoformat(incident.timestamp)
        inc_dir = self.evidence_dir / dt.strftime("%Y") / dt.strftime("%m") / incident.incident_id
        orig_dir = inc_dir / "original"
        orig_dir.mkdir(parents=True, exist_ok=True)

        img_name = f"{incident.incident_id}_{camera_id}.jpg"
        img_path = orig_dir / img_name
        if not img_path.exists():
            ok = cv2.imwrite(str(img_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError(f"Failed to write evidence image: {img_path}")

        sha = compute_sha256(img_path)
        ev_id = f"EV-{incident.incident_id}"
        manifest_path = inc_dir / "manifest.json"
        manifest = {
            "evidence_id": ev_id,
            "incident_id": incident.incident_id,
            "camera_id": camera_id,
            "timestamp": incident.timestamp,
            "detected_gesture": incident.detected_gesture,
            "recognition_engine": incident.recognition_engine,
            "alert_source": incident.alert_source,
            "original_image": str(img_path.relative_to(inc_dir)),
            "sha256": sha,
            "location": location,
            "acknowledged_at": incident.acknowledged_at,
            "acknowledgment_location": None,
            "metadata": incident.metadata,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return EvidenceFileResult(
            evidence_id=ev_id,
            incident_id=incident.incident_id,
            camera_id=camera_id,
            timestamp=incident.timestamp,
            image_path=img_path,
            manifest_path=manifest_path,
            sha256=sha,
        )

    def record_acknowledgment(
        self,
        incident_id: str,
        acknowledged_at: str,
        ack_location: Optional[Dict[str, Any]] = None,
        ack_frame_bgr: Optional[np.ndarray] = None,
        camera_id: Optional[str] = None,
    ) -> None:
        """
        Update incident manifest on acknowledgment (and optionally store ack snapshot separately
        under snapshots/ without touching original/).
        """
        for manifest_path in self.evidence_dir.rglob(f"{incident_id}/manifest.json"):
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["acknowledged_at"] = acknowledged_at
            if ack_location is not None:
                data["acknowledgment_location"] = ack_location
            if ack_frame_bgr is not None and ack_frame_bgr.size > 0:
                snap_dir = manifest_path.parent / "snapshots"
                snap_dir.mkdir(parents=True, exist_ok=True)
                snap_path = snap_dir / f"{incident_id}_{camera_id or data.get('camera_id', 'CAM')}_ack.jpg"
                cv2.imwrite(str(snap_path), ack_frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                data["acknowledgment_snapshot"] = str(snap_path.relative_to(manifest_path.parent))
            manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            break
