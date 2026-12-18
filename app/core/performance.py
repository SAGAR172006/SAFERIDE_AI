"""System resource and AI latency performance monitor."""

from __future__ import annotations

import collections
import os
from typing import Deque, Optional

import psutil

from app.core.types import PerformanceSnapshot


class PerformanceMonitor:
    """Tracks CPU, RAM, optional PyTorch CUDA GPU, FPS, and inference latency."""

    def __init__(self, window: int = 60) -> None:
        self._process = psutil.Process(os.getpid())
        self._process.cpu_percent(interval=None)
        self._latencies: Deque[float] = collections.deque(maxlen=window)
        self._cam_fps_hist: Deque[float] = collections.deque(maxlen=window)
        self._inf_fps_hist: Deque[float] = collections.deque(maxlen=window)
        self._gpu_name = self._detect_gpu_name()

    @staticmethod
    def _detect_gpu_name() -> str:
        try:
            import torch

            if torch.cuda.is_available():
                return str(torch.cuda.get_device_name(0))
        except Exception:
            pass
        return "CPU Mode (No active CUDA runtime)"

    def record_step(self, camera_fps: float, inference_fps: float, latency_ms: float) -> None:
        self._cam_fps_hist.append(camera_fps)
        self._inf_fps_hist.append(inference_fps)
        self._latencies.append(latency_ms)

    def snapshot(self) -> PerformanceSnapshot:
        mem_info = self._process.memory_info()
        ram_mb = mem_info.rss / (1024.0 * 1024.0)
        ram_percent = psutil.virtual_memory().percent
        cpu_percent = psutil.cpu_percent(interval=None)

        gpu_util: Optional[float] = None
        gpu_mem_mb: Optional[float] = None
        try:
            import torch

            if torch.cuda.is_available():
                gpu_mem_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)
        except Exception:
            pass

        avg_cam = sum(self._cam_fps_hist) / len(self._cam_fps_hist) if self._cam_fps_hist else 0.0
        avg_inf = sum(self._inf_fps_hist) / len(self._inf_fps_hist) if self._inf_fps_hist else 0.0
        avg_lat = sum(self._latencies) / len(self._latencies) if self._latencies else 0.0

        return PerformanceSnapshot(
            cpu_percent=float(cpu_percent),
            ram_mb=float(ram_mb),
            ram_percent=float(ram_percent),
            gpu_name=self._gpu_name,
            gpu_util_percent=gpu_util,
            gpu_mem_mb=gpu_mem_mb,
            camera_fps=float(avg_cam),
            inference_fps=float(avg_inf),
            avg_latency_ms=float(avg_lat),
        )
