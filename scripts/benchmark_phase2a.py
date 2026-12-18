"""Phase 2A Hardware Benchmark: YOLO11n, ByteTrack vs BoT-SORT, Pose (RTMPose vs YOLO-pose), and Multi-Person Crops."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.hand_tracker import HandTracker
from app.camera.usb_discovery import discover_usb_cameras
from app.core.config import ConfigManager
from app.core.types import PersonDetection
from app.vision.multi_person_tracker import MultiPersonTracker, TrackerAlgorithm
from app.vision.person_detector import PersonDetector
from app.vision.person_pipeline import MultiPersonVisionPipeline
from app.vision.pose_estimator import PoseBackend, PoseEstimator


def bench_callable(fn, warmup: int = 2, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.mean(times)), 2)


def run() -> dict:
    cfg = ConfigManager().config
    proc = psutil.Process(os.getpid())
    frame_480p = np.random.randint(40, 200, (480, 640, 3), dtype=np.uint8)
    crop_bgr = frame_480p[40:440, 120:360]

    devices = discover_usb_cameras(max_probe=3)

    det_416 = PersonDetector(model_path=cfg.resolve_yolo_model(), imgsz=416, device="cpu")
    det_640 = PersonDetector(model_path=cfg.resolve_yolo_model(), imgsz=640, device="cpu")
    yolo_416_ms = bench_callable(lambda: det_416.detect(frame_480p, 0.1), warmup=2, iters=10)
    yolo_640_ms = bench_callable(lambda: det_640.detect(frame_480p, 0.1), warmup=2, iters=10)

    # Tracker overhead with 5 synthetic people
    dets_5 = [
        PersonDetection(bbox_xyxy=(0.05 + i * 0.17, 0.15, 0.20 + i * 0.17, 0.90), confidence=0.88, timestamp=0.0)
        for i in range(5)
    ]
    bt = MultiPersonTracker(algorithm=TrackerAlgorithm.BYTETRACK, max_people=5)
    bs = MultiPersonTracker(algorithm=TrackerAlgorithm.BOTSORT, max_people=5)
    bytetrack_5p_ms = bench_callable(lambda: bt.update(dets_5, time.monotonic(), frame_480p), warmup=3, iters=30)
    botsort_5p_ms = bench_callable(lambda: bs.update(dets_5, time.monotonic(), frame_480p), warmup=3, iters=30)

    # HandTracker IMAGE mode on single person crop
    ht = HandTracker(model_path=cfg.resolve_mediapipe_model(), running_mode="IMAGE")
    hand_crop_ms = bench_callable(lambda: ht.detect(crop_bgr, 0.1), warmup=2, iters=15)

    # Pose estimators evaluation (YOLO-pose & RTMPose ONNX)
    pose_yolo = PoseEstimator(backend=PoseBackend.YOLO_POSE, device="cpu")
    yolo_pose_ms = (
        bench_callable(lambda: pose_yolo.estimate_on_crop(crop_bgr, (0.2, 0.1, 0.6, 0.9)), warmup=2, iters=8)
        if pose_yolo.backend != PoseBackend.DISABLED
        else None
    )

    pose_rtm = PoseEstimator(backend=PoseBackend.RTMPOSE, device="cpu")
    rtmpose_ms = (
        bench_callable(lambda: pose_rtm.estimate_on_crop(crop_bgr, (0.2, 0.1, 0.6, 0.9)), warmup=2, iters=8)
        if pose_rtm.backend != PoseBackend.DISABLED
        else None
    )

    # Full pipeline smoke (0 people vs 1 person crop estimate)
    pipeline = MultiPersonVisionPipeline(
        camera_id="CAM_01",
        hand_tracker=ht,
        person_detector=det_416,
        pose_estimator=PoseEstimator(backend=PoseBackend.DISABLED),
    )
    pipeline_empty_ms = bench_callable(lambda: pipeline.process_frame(frame_480p, time.monotonic()), warmup=2, iters=8)
    ht.close()

    ram_mb = round(proc.memory_info().rss / (1024.0 * 1024.0), 1)
    return {
        "cpu_only_note": "NVIDIA GPU intentionally disabled by user; benchmark reflects Ryzen 7 7735HS CPU.",
        "usb_cameras": [{"index": d.index, "name": d.name, "backend": d.backend} for d in devices],
        "yolo11n_416_ms": yolo_416_ms,
        "yolo11n_640_ms": yolo_640_ms,
        "bytetrack_5people_ms": bytetrack_5p_ms,
        "botsort_5people_ms": botsort_5p_ms,
        "mediapipe_hand_crop_ms": hand_crop_ms,
        "yolo11n_pose_crop_ms": yolo_pose_ms,
        "yolo_pose_error": pose_yolo.init_error,
        "rtmpose_crop_ms": rtmpose_ms,
        "rtmpose_error": pose_rtm.init_error,
        "pipeline_yolo416_plus_mediapipe_ms": pipeline_empty_ms,
        "estimated_1person_cpu_fps": round(1000.0 / (yolo_416_ms + bytetrack_5p_ms + hand_crop_ms), 1),
        "estimated_5person_cpu_fps_no_pose": round(1000.0 / (yolo_416_ms + bytetrack_5p_ms + 5 * hand_crop_ms), 1),
        "process_ram_mb": ram_mb,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
