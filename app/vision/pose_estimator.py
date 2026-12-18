"""Whole-body pose estimator supporting RTMPose (ONNX via rtmlib) and YOLO-pose."""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np

from app.core.config import PROJECT_ROOT
from app.core.types import PoseObservation

logger = logging.getLogger(__name__)


class PoseBackend(str, Enum):
    DISABLED = "disabled"
    RTMPOSE = "rtmpose"
    YOLO_POSE = "yolo_pose"


class PoseEstimator:
    """
    Runs whole-body 17-keypoint COCO pose estimation inside a tracked person crop,
    translating keypoints back into full-frame normalized [0, 1] coordinates.
    """

    def __init__(
        self,
        backend: PoseBackend = PoseBackend.DISABLED,
        device: str = "cpu",
        yolo_pose_model: Optional[Path] = None,
    ) -> None:
        self.backend = backend
        self.device = device
        self.yolo_pose_model = yolo_pose_model or (PROJECT_ROOT / "models" / "pretrained" / "yolo11n-pose.pt")
        self._rtmpose = None
        self._yolo = None
        self._init_error: Optional[str] = None

        if self.backend != PoseBackend.DISABLED:
            self._initialize()

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    @property
    def active_label(self) -> str:
        if self._init_error:
            return f"Disabled ({self._init_error})"
        return self.backend.value

    def _initialize(self) -> None:
        if self.backend == PoseBackend.RTMPOSE:
            try:
                from rtmlib import RTMPose

                # Use lightweight RTMPose-tiny/s ONNX directly on person crops (skip redundant detector!)
                self._rtmpose = RTMPose(
                    onnx_model="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip",
                    model_input_size=(192, 256),
                    backend="onnxruntime",
                    device="cpu" if self.device == "cpu" else "cuda",
                )
            except Exception as exc:
                self._init_error = f"RTMPose init failed: {exc}"
                logger.warning(self._init_error)
                self.backend = PoseBackend.DISABLED
        elif self.backend == PoseBackend.YOLO_POSE:
            try:
                from ultralytics import YOLO

                target = str(self.yolo_pose_model) if self.yolo_pose_model.exists() else self.yolo_pose_model.name
                self._yolo = YOLO(target)
            except Exception as exc:
                self._init_error = f"YOLO-pose init failed: {exc}"
                logger.warning(self._init_error)
                self.backend = PoseBackend.DISABLED

    def estimate_on_crop(
        self,
        crop_bgr: np.ndarray,
        crop_box_norm: tuple[float, float, float, float],
    ) -> Optional[PoseObservation]:
        """Run pose estimation on a BGR person crop and map keypoints to full-frame [0, 1]."""
        if self.backend == PoseBackend.DISABLED or crop_bgr is None or crop_bgr.size == 0:
            return None

        ch, cw = crop_bgr.shape[:2]
        x1, y1, x2, y2 = crop_box_norm
        bw = max(1e-5, x2 - x1)
        bh = max(1e-5, y2 - y1)

        if self.backend == PoseBackend.RTMPOSE and self._rtmpose is not None:
            try:
                keypoints, scores = self._rtmpose(crop_bgr, bboxes=[[0, 0, cw, ch]])
                if keypoints is None or len(keypoints) == 0:
                    return None
                kpts = np.asarray(keypoints[0], dtype=np.float32)[:17, :2]
                sc = np.asarray(scores[0], dtype=np.float32)[:17]
                norm_xy = np.empty((17, 2), dtype=np.float32)
                norm_xy[:, 0] = np.clip(x1 + (kpts[:, 0] / cw) * bw, 0.0, 1.0)
                norm_xy[:, 1] = np.clip(y1 + (kpts[:, 1] / ch) * bh, 0.0, 1.0)
                return PoseObservation(
                    keypoints_xy=norm_xy,
                    keypoint_scores=sc,
                    backend="rtmpose",
                    confidence=float(np.mean(sc)),
                )
            except Exception as exc:
                logger.debug("RTMPose crop error: %s", exc)
                return None

        if self.backend == PoseBackend.YOLO_POSE and self._yolo is not None:
            try:
                res = self._yolo.predict(
                    source=crop_bgr,
                    imgsz=256,
                    conf=0.25,
                    device="cpu" if self.device == "cpu" else "0",
                    verbose=False,
                )
                if not res or res[0].keypoints is None or len(res[0].keypoints.xy) == 0:
                    return None
                kpts = res[0].keypoints.xy[0].cpu().numpy()[:17, :2]
                sc = (
                    res[0].keypoints.conf[0].cpu().numpy()[:17]
                    if res[0].keypoints.conf is not None
                    else np.ones(17, dtype=np.float32)
                )
                norm_xy = np.empty((17, 2), dtype=np.float32)
                norm_xy[:, 0] = np.clip(x1 + (kpts[:, 0] / cw) * bw, 0.0, 1.0)
                norm_xy[:, 1] = np.clip(y1 + (kpts[:, 1] / ch) * bh, 0.0, 1.0)
                return PoseObservation(
                    keypoints_xy=norm_xy,
                    keypoint_scores=sc.astype(np.float32),
                    backend="yolo_pose",
                    confidence=float(np.mean(sc)),
                )
            except Exception as exc:
                logger.debug("YOLO-pose crop error: %s", exc)
                return None

        return None
