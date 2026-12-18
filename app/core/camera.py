"""OpenCV camera discovery, bounded frame queue, and disconnect recovery."""

from __future__ import annotations

import collections
import logging
import threading
import time
from datetime import datetime
from typing import Deque, List, Optional, Tuple

import cv2

from app.core.types import CameraDeviceInfo, CameraHealthStatus, FramePacket

logger = logging.getLogger(__name__)


class CameraService:
    """Thread-safe camera capture with bounded queue (drops stale frames) and reconnect logic."""

    PROLONGED_LOSS_SEC = 2.5
    RECONNECT_INTERVAL_SEC = 2.0

    def __init__(self, max_queue_size: int = 2) -> None:
        self._max_queue_size = max(1, max_queue_size)
        self._queue: Deque[FramePacket] = collections.deque(maxlen=self._max_queue_size)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_index = 0
        self._width = 1280
        self._height = 720
        self._target_fps = 30
        self._mirror = True

        self._health = CameraHealthStatus.STOPPED
        self._last_error: Optional[str] = None
        self._frame_index = 0
        self._last_good_frame_ts = 0.0
        self._fps_timestamps: Deque[float] = collections.deque(maxlen=45)
        self._measured_fps = 0.0
        self._actual_resolution: Tuple[int, int] = (0, 0)

    @staticmethod
    def discover_cameras(max_probe: int = 4) -> List[CameraDeviceInfo]:
        """Probe indices 0..max_probe-1 cleanly without stalling."""
        devices: List[CameraDeviceInfo] = []
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        backend_name = "DSHOW" if backend == cv2.CAP_DSHOW else "ANY"
        for idx in range(max_probe):
            cap = cv2.VideoCapture(idx, backend)
            try:
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                    devices.append(
                        CameraDeviceInfo(
                            index=idx,
                            name=f"Camera {idx} ({w}x{h})",
                            backend=backend_name,
                            supported_resolutions=[(640, 480), (1280, 720), (1920, 1080)],
                        )
                    )
            finally:
                cap.release()
        return devices

    @property
    def health(self) -> CameraHealthStatus:
        with self._lock:
            return self._health

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    @property
    def measured_fps(self) -> float:
        with self._lock:
            return self._measured_fps

    @property
    def actual_resolution(self) -> Tuple[int, int]:
        with self._lock:
            return self._actual_resolution

    def set_mirror(self, mirror: bool) -> None:
        with self._lock:
            self._mirror = bool(mirror)

    def start(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
        mirror: bool = True,
    ) -> None:
        self.stop()
        self._camera_index = camera_index
        self._width = width
        self._height = height
        self._target_fps = target_fps
        self._mirror = mirror
        self._stop_event.clear()
        self._pause_event.clear()
        with self._lock:
            self._queue.clear()
            self._fps_timestamps.clear()
            self._measured_fps = 0.0
            self._last_error = None
            self._health = CameraHealthStatus.STARTING

        self._thread = threading.Thread(
            target=self._capture_loop, name="SafeRideCameraThread", daemon=True
        )
        self._thread.start()

    def pause(self) -> None:
        self._pause_event.set()
        with self._lock:
            if self._health in (CameraHealthStatus.HEALTHY, CameraHealthStatus.DEGRADED):
                self._health = CameraHealthStatus.PAUSED

    def resume(self) -> None:
        self._pause_event.clear()
        with self._lock:
            if self._health == CameraHealthStatus.PAUSED:
                self._last_good_frame_ts = time.monotonic()
                self._health = CameraHealthStatus.HEALTHY

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._thread = None
        self._release_capture()
        with self._lock:
            self._queue.clear()
            self._fps_timestamps.clear()
            self._measured_fps = 0.0
            self._health = CameraHealthStatus.STOPPED

    def get_latest_frame(self) -> Optional[FramePacket]:
        """Return newest available frame and discard older buffered frames."""
        with self._lock:
            if not self._queue:
                return None
            packet = self._queue[-1]
            self._queue.clear()
            return packet

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if hasattr(cv2, "CAP_DSHOW") else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(self._camera_index, backend)
            if cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if self._target_fps >= 60:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
                    cap.set(cv2.CAP_PROP_FPS, self._target_fps)
                    t_read0 = time.perf_counter()
                    ok, frm = cap.read()
                    read_dt = time.perf_counter() - t_read0
                    # Some 480p laptop UVC drivers accept 720p/1080p but emit 1-FPS black frames
                    if ok and frm is not None and (self._width > 640 or self._height > 480):
                        if float(frm.mean()) < 1.0 or read_dt > 0.75:
                            logger.warning(
                                "Camera %d returned dark/slow frame at %dx%d (luma=%.1f, dt=%.2fs); "
                                "falling back to 640x480.",
                                self._camera_index,
                                self._width,
                                self._height,
                                float(frm.mean()),
                                read_dt,
                            )
                            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                            ok, frm = cap.read()
                    if ok and frm is not None:
                        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        with self._lock:
                            self._actual_resolution = (actual_w, actual_h)
                        logger.info(
                            "Opened camera %d via backend %s (%dx%d @ target %d FPS)",
                            self._camera_index,
                            backend,
                            actual_w,
                            actual_h,
                            self._target_fps,
                        )
                        return cap
                except Exception as exc:
                    logger.warning("Camera config failed on backend %s: %s", backend, exc)
                cap.release()
            else:
                cap.release()
        return None

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _capture_loop(self) -> None:
        self._cap = self._open_capture()
        if self._cap is None:
            msg = (
                f"Unable to open camera index {self._camera_index}. "
                "Verify the webcam is connected, enabled in Windows Privacy settings, "
                "and not in use by another application."
            )
            logger.error(msg)
            with self._lock:
                self._health = CameraHealthStatus.ERROR
                self._last_error = msg
            return

        self._last_good_frame_ts = time.monotonic()
        with self._lock:
            self._health = CameraHealthStatus.HEALTHY

        last_reconnect_attempt = 0.0
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                time.sleep(0.03)
                continue

            if self._cap is None or not self._cap.isOpened():
                now = time.monotonic()
                if now - last_reconnect_attempt >= self.RECONNECT_INTERVAL_SEC:
                    last_reconnect_attempt = now
                    logger.info("Attempting camera %d reconnection...", self._camera_index)
                    self._cap = self._open_capture()
                    if self._cap is not None:
                        self._last_good_frame_ts = time.monotonic()
                        with self._lock:
                            self._health = CameraHealthStatus.HEALTHY
                            self._last_error = None
                        continue
                time.sleep(0.1)
                continue

            ok, frame = self._cap.read()
            now = time.monotonic()
            if not ok or frame is None:
                loss_dur = now - self._last_good_frame_ts
                with self._lock:
                    if loss_dur >= self.PROLONGED_LOSS_SEC:
                        self._health = CameraHealthStatus.DISCONNECTED
                        self._last_error = (
                            f"Camera stream lost for {loss_dur:.1f}s. Attempting automatic recovery."
                        )
                    else:
                        self._health = CameraHealthStatus.DEGRADED
                if loss_dur >= self.PROLONGED_LOSS_SEC:
                    self._release_capture()
                time.sleep(0.02)
                continue

            self._last_good_frame_ts = now
            with self._lock:
                mirror = self._mirror
            if mirror:
                frame = cv2.flip(frame, 1)

            self._frame_index += 1
            h, w = frame.shape[:2]
            packet = FramePacket(
                frame_bgr=frame,
                timestamp=now,
                wall_time=datetime.now(),
                frame_index=self._frame_index,
                width=w,
                height=h,
            )

            with self._lock:
                self._queue.append(packet)
                self._fps_timestamps.append(now)
                if len(self._fps_timestamps) >= 2:
                    span = self._fps_timestamps[-1] - self._fps_timestamps[0]
                    self._measured_fps = (len(self._fps_timestamps) - 1) / span if span > 0 else 0.0
                if self._health != CameraHealthStatus.PAUSED:
                    self._health = CameraHealthStatus.HEALTHY
                    self._last_error = None

        self._release_capture()
