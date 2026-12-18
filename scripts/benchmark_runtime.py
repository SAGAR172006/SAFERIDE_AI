"""Benchmark real webcam discovery, MediaPipe HandLandmarker inference, and ONNX latency."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.feature_extractor import FeatureExtractor
from app.ai.hand_tracker import HandTracker
from app.ai.identity_tracker import HandIdentityTracker
from app.ai.state_machine import GestureStateMachine
from app.core.camera import CameraService
from app.core.config import ConfigManager


def run_benchmark() -> dict:
    cfg = ConfigManager().config
    proc = psutil.Process(os.getpid())

    devices = CameraService.discover_cameras(max_probe=3)
    cam_info = [{"index": d.index, "name": d.name, "backend": d.backend} for d in devices]

    tracker = HandTracker(
        model_path=cfg.resolve_mediapipe_model(),
        max_num_hands=cfg.max_num_hands,
        min_hand_detection_confidence=cfg.min_hand_detection_confidence,
        min_hand_presence_confidence=cfg.min_hand_presence_confidence,
        min_tracking_confidence=cfg.min_tracking_confidence,
        running_mode="VIDEO",
    )
    id_tracker = HandIdentityTracker()
    feat_ext = FeatureExtractor()
    fsm = GestureStateMachine()

    # Try real webcam capture for 60 frames if accessible; otherwise report camera access status
    cam_cap_fps = None
    cam_res = None
    cam_inf_latencies = []
    cam_status = "unavailable"

    if devices:
        cam = CameraService(max_queue_size=2)
        cam.start(devices[0].index, width=cfg.resolution_width, height=cfg.resolution_height, target_fps=30, mirror=True)
        t_wait = time.monotonic()
        frames_read = 0
        t_start_read = None
        while (time.monotonic() - t_wait) < 10.0 and frames_read < 45:
            pkt = cam.get_latest_frame()
            if pkt is None:
                time.sleep(0.01)
                continue
            if t_start_read is None:
                t_start_read = time.monotonic()
            t0 = time.perf_counter()
            dets = tracker.detect(pkt.frame_bgr, pkt.timestamp)
            tracked = id_tracker.update(dets, pkt.timestamp)
            feats = [feat_ext.extract(th.hand_id, th.detection, pkt.timestamp) for th in tracked]
            for f in feats:
                fsm.update(f, pkt.timestamp)
            cam_inf_latencies.append((time.perf_counter() - t0) * 1000.0)
            frames_read += 1
            cam_res = f"{pkt.width}x{pkt.height}"
        if frames_read > 0 and t_start_read is not None:
            cam_cap_fps = cam.measured_fps
            cam_status = f"ok ({frames_read} frames)"
        else:
            cam_status = f"failed ({cam.last_error or cam.health.value})"
        cam.stop()

    # Deterministic 100-frame synthetic 1280x720 MediaPipe + FSM benchmark
    tracker_bench = HandTracker(model_path=cfg.resolve_mediapipe_model(), running_mode="VIDEO")
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    syn_latencies = []
    for i in range(60):
        ts = 100.0 + i * (1.0 / 30.0)
        t0 = time.perf_counter()
        tracker_bench.detect(blank, ts)
        syn_latencies.append((time.perf_counter() - t0) * 1000.0)
    tracker_bench.close()
    tracker.close()

    ram_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    return {
        "discovered_cameras": cam_info,
        "live_camera_test": cam_status,
        "live_camera_resolution": cam_res,
        "live_camera_fps": round(cam_cap_fps, 2) if cam_cap_fps else None,
        "live_pipeline_avg_ms": round(float(np.mean(cam_inf_latencies)), 2) if cam_inf_latencies else None,
        "live_pipeline_fps_equiv": round(1000.0 / float(np.mean(cam_inf_latencies)), 1) if cam_inf_latencies else None,
        "synthetic_720p_mediapipe_avg_ms": round(float(np.mean(syn_latencies)), 2),
        "synthetic_720p_mediapipe_fps_equiv": round(1000.0 / float(np.mean(syn_latencies)), 1),
        "process_ram_mb": round(ram_mb, 1),
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
