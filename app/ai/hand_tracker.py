"""MediaPipe Hand Landmarker wrapper (decoupled from UI)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from app.core.types import RawHandDetection

logger = logging.getLogger(__name__)


class HandLandmarkerModelError(RuntimeError):
    """Raised when the MediaPipe Hand Landmarker task bundle is missing or invalid."""


class HandTracker:
    """Wraps MediaPipe Tasks HandLandmarker for 21-point 3D hand tracking."""

    def __init__(
        self,
        model_path: Path,
        max_num_hands: int = 2,
        min_hand_detection_confidence: float = 0.7,
        min_hand_presence_confidence: float = 0.65,
        min_tracking_confidence: float = 0.7,
        running_mode: str = "VIDEO",
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists() or self.model_path.stat().st_size < 100_000:
            raise HandLandmarkerModelError(
                f"MediaPipe HandLandmarker model not found or invalid at: {self.model_path}. "
                "Run .\\setup.ps1 or python scripts\\download_model.py to obtain it."
            )

        self._mode = (
            mp_vision.RunningMode.VIDEO
            if running_mode.upper() == "VIDEO"
            else mp_vision.RunningMode.IMAGE
        )
        self._last_timestamp_ms = -1

        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=self._mode,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        try:
            self._detector = mp_vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            raise HandLandmarkerModelError(
                f"Failed to initialize MediaPipe HandLandmarker ({self.model_path}): {exc}"
            ) from exc

    def detect(self, frame_bgr: np.ndarray, timestamp_sec: float) -> List[RawHandDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._mode == mp_vision.RunningMode.VIDEO:
            ts_ms = int(timestamp_sec * 1000.0)
            if ts_ms <= self._last_timestamp_ms:
                ts_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts_ms
            result = self._detector.detect_for_video(mp_image, ts_ms)
        else:
            result = self._detector.detect(mp_image)

        detections: List[RawHandDetection] = []
        if not result.hand_landmarks:
            return detections

        for idx, lm_list in enumerate(result.hand_landmarks):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
            if not np.all(np.isfinite(coords)):
                continue

            if result.hand_world_landmarks and idx < len(result.hand_world_landmarks):
                world = np.array(
                    [[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[idx]],
                    dtype=np.float32,
                )
            else:
                world = coords.copy()

            handedness_label = "Right"
            handedness_score = 0.75
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                handedness_label = str(cat.category_name or "Right")
                handedness_score = float(cat.score or 0.75)

            xs = coords[:, 0]
            ys = coords[:, 1]
            xmin, xmax = float(np.clip(xs.min(), 0.0, 1.0)), float(np.clip(xs.max(), 0.0, 1.0))
            ymin, ymax = float(np.clip(ys.min(), 0.0, 1.0)), float(np.clip(ys.max(), 0.0, 1.0))
            box_area = max(0.0, (xmax - xmin) * (ymax - ymin))

            # Quality combines handedness confidence and non-degenerate hand scale
            scale_quality = float(np.clip(box_area / 0.01, 0.2, 1.0))
            quality = float(np.clip(0.7 * handedness_score + 0.3 * scale_quality, 0.0, 1.0))

            detections.append(
                RawHandDetection(
                    landmarks_norm=coords,
                    world_landmarks=world,
                    handedness=handedness_label,
                    handedness_score=handedness_score,
                    presence_score=handedness_score,
                    bbox_norm=(xmin, ymin, xmax, ymax),
                    quality_score=quality,
                )
            )

        return detections

    def close(self) -> None:
        detector: Optional[mp_vision.HandLandmarker] = getattr(self, "_detector", None)
        if detector is not None:
            try:
                detector.close()
            except Exception:
                pass
            self._detector = None
