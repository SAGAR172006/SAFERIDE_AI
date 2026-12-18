"""Multi-USB camera manager assigning unique camera_id values and per-camera health."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.camera.usb_discovery import discover_usb_cameras
from app.core.camera import CameraService
from app.core.types import CameraDeviceInfo, CameraHealthStatus, FramePacket

logger = logging.getLogger(__name__)


@dataclass
class CameraProfile:
    camera_id: str
    device_index: int
    label: str = "Cabin Camera"
    environment_profile: str = "vehicle_cabin"
    width: int = 640
    height: int = 480
    target_fps: int = 30
    mirror: bool = True
    enabled: bool = True


@dataclass
class CameraChannelState:
    profile: CameraProfile
    service: CameraService = field(default_factory=lambda: CameraService(max_queue_size=2))


class CameraManager:
    """
    Coordinates 1..N USB cameras concurrently, each identified by a unique camera_id
    (e.g., CAM_01, CAM_02) with independent capture queues and disconnect recovery.
    """

    def __init__(self) -> None:
        self._channels: Dict[str, CameraChannelState] = {}

    @staticmethod
    def make_camera_id(index: int) -> str:
        return f"CAM_{index + 1:02d}"

    def discover_devices(self, max_probe: int = 6) -> List[CameraDeviceInfo]:
        active_indices = {
            ch.profile.device_index
            for ch in self._channels.values()
            if ch.service.health not in (CameraHealthStatus.STOPPED, CameraHealthStatus.ERROR)
        }
        active_names = {
            ch.profile.device_index: ch.profile.label
            for ch in self._channels.values()
        }
        return discover_usb_cameras(
            max_probe=max_probe,
            active_indices=active_indices,
            active_names=active_names,
        )

    def configure_cameras(self, profiles: List[CameraProfile]) -> None:
        """Replace configured camera profiles cleanly, stopping removed channels."""
        desired_ids = {p.camera_id for p in profiles if p.enabled}
        for cid in list(self._channels.keys()):
            if cid not in desired_ids:
                self._channels[cid].service.stop()
                del self._channels[cid]

        for p in profiles:
            if not p.enabled:
                continue
            if p.camera_id in self._channels:
                existing = self._channels[p.camera_id]
                existing.profile = p
            else:
                self._channels[p.camera_id] = CameraChannelState(profile=p)

    def add_or_update_camera(self, profile: CameraProfile) -> None:
        if profile.camera_id in self._channels:
            self._channels[profile.camera_id].profile = profile
        else:
            self._channels[profile.camera_id] = CameraChannelState(profile=profile)

    def start_all(self) -> None:
        for cid, ch in self._channels.items():
            p = ch.profile
            if not p.enabled:
                continue
            logger.info("Starting camera %s (device index=%d, %dx%d)", cid, p.device_index, p.width, p.height)
            ch.service.start(
                camera_index=p.device_index,
                width=p.width,
                height=p.height,
                target_fps=p.target_fps,
                mirror=p.mirror,
            )

    def pause_all(self) -> None:
        for ch in self._channels.values():
            ch.service.pause()

    def resume_all(self) -> None:
        for ch in self._channels.values():
            ch.service.resume()

    def stop_all(self) -> None:
        for ch in self._channels.values():
            ch.service.stop()

    def set_mirror_all(self, mirror: bool) -> None:
        for ch in self._channels.values():
            ch.profile.mirror = mirror
            ch.service.set_mirror(mirror)

    def get_camera_ids(self) -> List[str]:
        return list(self._channels.keys())

    def get_profile(self, camera_id: str) -> Optional[CameraProfile]:
        ch = self._channels.get(camera_id)
        return ch.profile if ch else None

    def get_health(self, camera_id: str) -> CameraHealthStatus:
        ch = self._channels.get(camera_id)
        return ch.service.health if ch else CameraHealthStatus.STOPPED

    def get_last_error(self, camera_id: str) -> Optional[str]:
        ch = self._channels.get(camera_id)
        return ch.service.last_error if ch else None

    def get_measured_fps(self, camera_id: str) -> float:
        ch = self._channels.get(camera_id)
        return ch.service.measured_fps if ch else 0.0

    def get_latest_frames(self) -> Dict[str, Optional[FramePacket]]:
        return {
            cid: ch.service.get_latest_frame()
            for cid, ch in self._channels.items()
        }
