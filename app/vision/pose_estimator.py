"""Whole-body pose estimator supporting RTMPose (ONNX via rtmlib) and YOLO-pose."""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np

from app.core.config import PROJECT_ROOT
from app.core.types import PersonTrack, PoseObservation, TrackVisibilityState

logger = logging.getLogger(__name__)


class PoseBackend(str, Enum):
    DISABLED = "disabled"
    RTMPOSE = "rtmpose"
    YOLO_POSE = "yolo_pose"
    RTMW_WHOLEBODY = "rtmw_wholebody"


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
        self._rtmw = None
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
        elif self.backend == PoseBackend.RTMW_WHOLEBODY:
            try:
                from rtmlib import Wholebody

                dev = self._resolve_onnx_device(self.device)
                self._rtmw = Wholebody(
                    to_openpose=False,
                    mode="balanced",
                    backend="onnxruntime",
                    device=dev,
                )
            except Exception as exc:
                self._init_error = f"RTMW Wholebody init failed: {exc}"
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

    @staticmethod
    def _resolve_onnx_device(requested: str) -> str:
        req = (requested or "auto").lower()
        if req == "cpu":
            return "cpu"
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                return "cuda"
        except Exception:
            pass
        return "cpu"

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

        if self.backend == PoseBackend.RTMW_WHOLEBODY and self._rtmw is not None:
            try:
                pose_model = getattr(self._rtmw, "pose_model", None)
                if pose_model is not None:
                    keypoints, scores = pose_model(crop_bgr, bboxes=[[0, 0, cw, ch]])
                else:
                    keypoints, scores = self._rtmw(crop_bgr)
                if keypoints is None or len(keypoints) == 0:
                    return None
                kpts = np.asarray(keypoints[0], dtype=np.float32)
                sc = np.asarray(scores[0], dtype=np.float32)
                if kpts.shape[0] < 133 or sc.shape[0] < 133:
                    return None
                kpts = kpts[:133, :2]
                sc = sc[:133]
                wb_xy = np.empty((133, 2), dtype=np.float32)
                wb_xy[:, 0] = np.clip(x1 + (kpts[:, 0] / cw) * bw, 0.0, 1.0)
                wb_xy[:, 1] = np.clip(y1 + (kpts[:, 1] / ch) * bh, 0.0, 1.0)
                face_mean = float(np.mean(sc[23:91]))
                return PoseObservation(
                    keypoints_xy=wb_xy[:17].copy(),
                    keypoint_scores=sc[:17].copy(),
                    backend="rtmw_wholebody",
                    confidence=float(np.mean(sc[:17])),
                    wholebody_xy=wb_xy,
                    wholebody_scores=sc.copy(),
                    face_binding_status="verified" if face_mean >= 0.25 else "unverified_or_occluded",
                    left_hand_tethered=True,
                    right_hand_tethered=True,
                )
            except Exception as exc:
                logger.debug("RTMW Wholebody crop error: %s", exc)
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


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _shoulder_width(pose: PoseObservation, bbox_xyxy: tuple[float, float, float, float]) -> float:
    k = pose.keypoints_xy
    sc = pose.keypoint_scores
    if sc[5] > 0.25 and sc[6] > 0.25:
        sw = float(np.hypot(k[5, 0] - k[6, 0], k[5, 1] - k[6, 1]))
        if sw > 0.02:
            return sw
    return max(0.03, 0.35 * (bbox_xyxy[2] - bbox_xyxy[0]))


def _arm_chain_consistent(k: np.ndarray, sc: np.ndarray, side: str, hand_wrist_xy: np.ndarray, sw: float) -> bool:
    s_idx, e_idx, w_idx = (5, 7, 9) if side == "left" else (6, 8, 10)
    if sc[w_idx] < 0.15:
        return False
    dist_w = float(np.hypot(hand_wrist_xy[0] - k[w_idx, 0], hand_wrist_xy[1] - k[w_idx, 1]))
    if dist_w > 0.25 * sw:
        return False
    # If elbow is visible, ensure hand wrist is not wildly closer to shoulder than elbow->wrist chain allows
    if sc[s_idx] > 0.20 and sc[e_idx] > 0.20:
        upper = float(np.hypot(k[e_idx, 0] - k[s_idx, 0], k[e_idx, 1] - k[s_idx, 1]))
        forearm = float(np.hypot(k[w_idx, 0] - k[e_idx, 0], k[w_idx, 1] - k[e_idx, 1]))
        reach = max(0.30 * sw, upper + forearm + 0.25 * sw)
        if float(np.hypot(hand_wrist_xy[0] - k[s_idx, 0], hand_wrist_xy[1] - k[s_idx, 1])) > reach:
            return False
    return True


def verify_anatomical_tethering(tracks: list[PersonTrack], iou_threshold: float = 0.15) -> None:
    """
    Enforce strict anatomical tethering for 133-keypoint whole-body pose observations:
    when two OBSERVED tracks overlap (IoU > 0.15), reject hand/face keypoint clusters that
    do not align with the track's own shoulder->elbow->wrist chain or neck/shoulder head region.
    """
    observed = [
        t for t in tracks
        if t.visibility_state == TrackVisibilityState.OBSERVED
        and t.pose is not None
        and t.pose.wholebody_xy is not None
        and t.pose.wholebody_scores is not None
    ]
    if not observed:
        return

    # Base face head-region sanity check on every observed track
    for t in observed:
        pose = t.pose
        assert pose is not None and pose.wholebody_xy is not None and pose.wholebody_scores is not None
        wb_xy = pose.wholebody_xy
        wb_sc = pose.wholebody_scores
        sw = _shoulder_width(pose, t.bbox_xyxy)
        k = pose.keypoints_xy
        sc = pose.keypoint_scores

        face_sc = wb_sc[23:91]
        valid_mask = face_sc > 0.15
        if float(np.mean(face_sc)) < 0.25 or not np.any(valid_mask):
            pose.face_binding_status = "unverified_or_occluded"
        elif sc[5] > 0.25 and sc[6] > 0.25:
            shoulder_mid = 0.5 * (k[5] + k[6])
            centroid = np.mean(wb_xy[23:91][valid_mask], axis=0)
            torso_h = max(0.05, t.bbox_xyxy[3] - float(shoulder_mid[1]))
            above_shoulders = float(centroid[1]) <= float(shoulder_mid[1]) + 0.05 * torso_h
            neck_x = float(k[0, 0]) if sc[0] > 0.25 else float(shoulder_mid[0])
            aligned_x = abs(float(centroid[0]) - neck_x) <= 0.65 * sw
            if above_shoulders and aligned_x:
                pose.face_binding_status = "verified"
            else:
                pose.face_binding_status = "unverified_or_occluded"
                wb_sc[23:91] = 0.0
        else:
            pose.face_binding_status = "verified"

    # Pairwise overlap arbitration (IoU > 0.15)
    n = len(observed)
    for i in range(n):
        ti = observed[i]
        pi = ti.pose
        assert pi is not None and pi.wholebody_xy is not None and pi.wholebody_scores is not None
        sw_i = _shoulder_width(pi, ti.bbox_xyxy)
        for j in range(i + 1, n):
            tj = observed[j]
            if _bbox_iou(ti.bbox_xyxy, tj.bbox_xyxy) <= iou_threshold:
                continue
            pj = tj.pose
            assert pj is not None and pj.wholebody_xy is not None and pj.wholebody_scores is not None
            sw_j = _shoulder_width(pj, tj.bbox_xyxy)

            # Arbitrate left & right hand clusters (91..111 and 112..132)
            for side, sl_start, sl_end, w_idx, attr in (
                ("left", 91, 112, 9, "left_hand_tethered"),
                ("right", 112, 133, 10, "right_hand_tethered"),
            ):
                for trk, p_self, sw_self, p_other, sw_other in (
                    (ti, pi, sw_i, pj, sw_j),
                    (tj, pj, sw_j, pi, sw_i),
                ):
                    wb_xy = p_self.wholebody_xy
                    wb_sc = p_self.wholebody_scores
                    if wb_xy is None or wb_sc is None:
                        continue
                    if float(np.mean(wb_sc[sl_start:sl_end])) < 0.10:
                        continue
                    hw = wb_xy[sl_start]
                    self_ok = _arm_chain_consistent(p_self.keypoints_xy, p_self.keypoint_scores, side, hw, sw_self)
                    # Check if overlapping track's own wrist is closer & higher confidence
                    other_w_dist_l = float(np.hypot(hw[0] - p_other.keypoints_xy[9, 0], hw[1] - p_other.keypoints_xy[9, 1]))
                    other_w_dist_r = float(np.hypot(hw[0] - p_other.keypoints_xy[10, 0], hw[1] - p_other.keypoints_xy[10, 1]))
                    self_w_dist = float(np.hypot(hw[0] - p_self.keypoints_xy[w_idx, 0], hw[1] - p_self.keypoints_xy[w_idx, 1]))
                    other_min_dist = min(other_w_dist_l, other_w_dist_r)
                    other_best_conf = max(
                        float(np.mean(p_other.wholebody_scores[91:112])) if p_other.wholebody_scores is not None else 0.0,
                        float(np.mean(p_other.wholebody_scores[112:133])) if p_other.wholebody_scores is not None else 0.0,
                    )
                    self_conf = float(np.mean(wb_sc[sl_start:sl_end]))
                    if not self_ok or (other_min_dist < self_w_dist * 0.85 and other_best_conf > self_conf):
                        wb_sc[sl_start:sl_end] = 0.0
                        setattr(p_self, attr, False)

            # Arbitrate face cluster if both tracks claim overlapping face centroids
            if (
                pi.face_binding_status == "verified"
                and pj.face_binding_status == "verified"
                and pi.wholebody_xy is not None
                and pj.wholebody_xy is not None
                and pi.wholebody_scores is not None
                and pj.wholebody_scores is not None
            ):
                ci = np.mean(pi.wholebody_xy[23:91][pi.wholebody_scores[23:91] > 0.15], axis=0)
                cj = np.mean(pj.wholebody_xy[23:91][pj.wholebody_scores[23:91] > 0.15], axis=0)
                if float(np.hypot(ci[0] - cj[0], ci[1] - cj[1])) < 0.35 * min(sw_i, sw_j):
                    conf_i = float(np.mean(pi.wholebody_scores[23:91]))
                    conf_j = float(np.mean(pj.wholebody_scores[23:91]))
                    if conf_i < conf_j:
                        pi.face_binding_status = "unverified_or_occluded"
                        pi.wholebody_scores[23:91] = 0.0
                    else:
                        pj.face_binding_status = "unverified_or_occluded"
                        pj.wholebody_scores[23:91] = 0.0
