"""Lightweight YOLO person detector for SafeRide AI Phase 2A."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from app.core.config import PROJECT_ROOT
from app.core.types import PersonDetection

logger = logging.getLogger(__name__)


class PersonDetectorError(RuntimeError):
    """Raised when the YOLO person detector cannot be initialized."""


class PersonDetector:
    """
    Wraps Ultralytics lightweight YOLO (e.g. yolo11n.pt / yolov8n.pt) restricted to
    COCO class 0 ('person'), returning normalized bounding boxes.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        conf_threshold: float = 0.30,
        low_conf_threshold: float = 0.15,
        imgsz: int = 416,
        device: str = "auto",
    ) -> None:
        self.conf_threshold = float(conf_threshold)
        self.low_conf_threshold = float(low_conf_threshold)
        self.imgsz = int(imgsz)
        self.device = self._resolve_device(device)
        self.model_path = Path(model_path) if model_path else (PROJECT_ROOT / "models" / "pretrained" / "yolo11n.pt")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self._model = self._load_model()

    @staticmethod
    def _resolve_device(requested: str) -> str:
        req = requested.lower()
        if req == "cuda":
            import torch

            if torch.cuda.is_available():
                return "0"
            logger.warning("CUDA requested for PersonDetector but unavailable; falling back to CPU.")
            return "cpu"
        if req == "auto":
            try:
                import torch

                if torch.cuda.is_available():
                    return "0"
            except Exception:
                pass
        return "cpu"

    def _load_model(self):
        try:
            from ultralytics import YOLO

            target = str(self.model_path) if self.model_path.exists() else self.model_path.name
            model = YOLO(target)
            # If Ultralytics downloaded to CWD or cache, keep reference cleanly
            return model
        except Exception as exc:
            raise PersonDetectorError(f"Failed to load YOLO person detector ({self.model_path}): {exc}") from exc

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        camera_id: str = "CAM_01",
    ) -> List[PersonDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        # Query down to low_conf_threshold so ByteTrack's 2nd-stage association can match occluded detections
        results = self._model.predict(
            source=frame_bgr,
            classes=[0],  # COCO person only
            conf=self.low_conf_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        detections: List[PersonDetection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        for box, conf in zip(xyxy, confs):
            x1 = float(np.clip(box[0] / w, 0.0, 1.0))
            y1 = float(np.clip(box[1] / h, 0.0, 1.0))
            x2 = float(np.clip(box[2] / w, 0.0, 1.0))
            y2 = float(np.clip(box[3] / h, 0.0, 1.0))
            if (x2 - x1) < 0.02 or (y2 - y1) < 0.04:
                continue
            detections.append(
                PersonDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=float(conf),
                    timestamp=timestamp,
                    camera_id=camera_id,
                )
            )
        return detections
