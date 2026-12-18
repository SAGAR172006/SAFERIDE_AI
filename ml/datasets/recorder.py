"""Participant-grouped custom gesture sample storage (.npz landmarks + optional MP4) and manifest."""

from __future__ import annotations

import csv
import json
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.config import PROJECT_ROOT

DEFAULT_COLLECTED_DIR = PROJECT_ROOT / "data" / "collected"

COLLECTION_CLASSES: Tuple[str, ...] = (
    "signal_for_help",
    "normal_open_palm",
    "normal_closed_fist",
    "normal_thumbs_up",
    "normal_victory",
    "normal_pointing",
    "normal_casual_waving",
    "normal_everyday_activity",
    "incomplete_sfh_no_tuck",
    "incomplete_sfh_aborted",
    "repeated_waving",
)

# Maps detailed collection labels into 3 training targets
COARSE_CLASS_MAP: Dict[str, str] = {
    "signal_for_help": "emergency_sfh",
    "incomplete_sfh_no_tuck": "incomplete_sfh",
    "incomplete_sfh_aborted": "incomplete_sfh",
    "normal_open_palm": "normal",
    "normal_closed_fist": "normal",
    "normal_thumbs_up": "normal",
    "normal_victory": "normal",
    "normal_pointing": "normal",
    "normal_casual_waving": "normal",
    "normal_everyday_activity": "normal",
    "repeated_waving": "normal",
}


@dataclass
class RecordedSample:
    sample_id: str
    participant_id: str
    gesture_class: str
    coarse_class: str
    created_at: str
    duration_sec: float
    frame_count: int
    fps: float
    handedness: str
    npz_path: Path
    video_path: Optional[Path] = None


class DatasetRecorderStore:
    """Manages collected anonymized landmark samples and metadata CSV."""

    def __init__(self, root_dir: Path = DEFAULT_COLLECTED_DIR) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root_dir / "samples_manifest.csv"

    def save_sample(
        self,
        participant_id: str,
        gesture_class: str,
        features_seq: np.ndarray,      # (T, 86)
        landmarks_seq: np.ndarray,     # (T, 21, 3)
        timestamps: np.ndarray,        # (T,)
        handedness: str = "Right",
        fps: float = 30.0,
        frames_bgr: Optional[List[np.ndarray]] = None,
    ) -> RecordedSample:
        clean_pid = "".join(c for c in participant_id.strip() if c.isalnum() or c in "-_") or "P_ANON"
        if gesture_class not in COLLECTION_CLASSES:
            raise ValueError(f"Unsupported gesture_class: {gesture_class}")
        if features_seq.ndim != 2 or len(features_seq) < 5:
            raise ValueError("Recording contains too few valid tracked frames (minimum 5).")

        now = datetime.now()
        sample_id = f"{clean_pid}_{gesture_class}_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
        participant_dir = self.root_dir / clean_pid
        participant_dir.mkdir(parents=True, exist_ok=True)

        npz_path = participant_dir / f"{sample_id}.npz"
        np.savez_compressed(
            npz_path,
            features=features_seq.astype(np.float32),
            landmarks=landmarks_seq.astype(np.float32),
            timestamps=timestamps.astype(np.float64),
            handedness=np.array([handedness]),
            gesture_class=np.array([gesture_class]),
            participant_id=np.array([clean_pid]),
        )

        video_path: Optional[Path] = None
        if frames_bgr:
            video_path = participant_dir / f"{sample_id}.mp4"
            h, w = frames_bgr[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, max(1.0, fps), (w, h))
            try:
                for frm in frames_bgr:
                    writer.write(frm)
            finally:
                writer.release()

        duration = float(timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
        coarse = COARSE_CLASS_MAP[gesture_class]
        sample = RecordedSample(
            sample_id=sample_id,
            participant_id=clean_pid,
            gesture_class=gesture_class,
            coarse_class=coarse,
            created_at=now.isoformat(timespec="seconds"),
            duration_sec=duration,
            frame_count=int(len(features_seq)),
            fps=float(fps),
            handedness=handedness,
            npz_path=npz_path,
            video_path=video_path,
        )
        self._append_manifest(sample)
        return sample

    def _append_manifest(self, s: RecordedSample) -> None:
        write_header = not self.manifest_path.exists()
        with self.manifest_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow([
                    "sample_id", "participant_id", "gesture_class", "coarse_class",
                    "created_at", "duration_sec", "frame_count", "fps", "handedness",
                    "npz_rel_path", "video_rel_path",
                ])
            writer.writerow([
                s.sample_id,
                s.participant_id,
                s.gesture_class,
                s.coarse_class,
                s.created_at,
                f"{s.duration_sec:.3f}",
                s.frame_count,
                f"{s.fps:.2f}",
                s.handedness,
                str(s.npz_path.relative_to(self.root_dir)),
                str(s.video_path.relative_to(self.root_dir)) if s.video_path else "",
            ])

    def list_samples(self) -> List[RecordedSample]:
        if not self.manifest_path.exists():
            return []
        samples: List[RecordedSample] = []
        with self.manifest_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                npz_p = self.root_dir / row["npz_rel_path"]
                if not npz_p.exists():
                    continue
                vid_rel = row.get("video_rel_path", "").strip()
                vid_p = (self.root_dir / vid_rel) if vid_rel else None
                samples.append(
                    RecordedSample(
                        sample_id=row["sample_id"],
                        participant_id=row["participant_id"],
                        gesture_class=row["gesture_class"],
                        coarse_class=row["coarse_class"],
                        created_at=row["created_at"],
                        duration_sec=float(row["duration_sec"]),
                        frame_count=int(row["frame_count"]),
                        fps=float(row["fps"]),
                        handedness=row["handedness"],
                        npz_path=npz_p,
                        video_path=vid_p if (vid_p and vid_p.exists()) else None,
                    )
                )
        return samples

    def get_class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {cls: 0 for cls in COLLECTION_CLASSES}
        for s in self.list_samples():
            counts[s.gesture_class] = counts.get(s.gesture_class, 0) + 1
        return counts

    def get_coarse_counts(self) -> Dict[str, int]:
        counts = {"emergency_sfh": 0, "normal": 0, "incomplete_sfh": 0}
        for s in self.list_samples():
            counts[s.coarse_class] = counts.get(s.coarse_class, 0) + 1
        return counts

    def delete_sample(self, sample_id: str) -> bool:
        samples = self.list_samples()
        kept: List[RecordedSample] = []
        deleted = False
        for s in samples:
            if s.sample_id == sample_id:
                s.npz_path.unlink(missing_ok=True)
                if s.video_path:
                    s.video_path.unlink(missing_ok=True)
                deleted = True
            else:
                kept.append(s)
        if deleted:
            self._rewrite_manifest(kept)
        return deleted

    def _rewrite_manifest(self, samples: List[RecordedSample]) -> None:
        if self.manifest_path.exists():
            self.manifest_path.unlink()
        for s in samples:
            self._append_manifest(s)

    def export_dataset_archive(self, dest_zip_no_ext: Path) -> Path:
        dest_zip_no_ext.parent.mkdir(parents=True, exist_ok=True)
        archive = shutil.make_archive(str(dest_zip_no_ext), "zip", str(self.root_dir))
        return Path(archive)

    def import_npz_file(
        self,
        src_npz: Path,
        participant_id: str,
        gesture_class: str,
    ) -> RecordedSample:
        data = np.load(src_npz, allow_pickle=False)
        if "features" not in data or "landmarks" not in data:
            raise ValueError(f"Invalid landmark .npz file (missing 'features' or 'landmarks'): {src_npz}")
        feats = np.asarray(data["features"], dtype=np.float32)
        lms = np.asarray(data["landmarks"], dtype=np.float32)
        ts = (
            np.asarray(data["timestamps"], dtype=np.float64)
            if "timestamps" in data
            else np.linspace(0.0, len(feats) / 30.0, num=len(feats), dtype=np.float64)
        )
        handed = str(data["handedness"][0]) if "handedness" in data else "Right"
        return self.save_sample(
            participant_id=participant_id,
            gesture_class=gesture_class,
            features_seq=feats,
            landmarks_seq=lms,
            timestamps=ts,
            handedness=handed,
            fps=30.0,
        )
