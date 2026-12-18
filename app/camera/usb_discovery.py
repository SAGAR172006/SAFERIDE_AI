"""Safe Windows USB camera discovery without disrupting active streams."""

from __future__ import annotations

import logging
import subprocess
from typing import Dict, List, Optional, Set

import cv2

from app.core.types import CameraDeviceInfo

logger = logging.getLogger(__name__)


def _query_windows_camera_names() -> List[str]:
    """Query friendly Windows camera device names via PowerShell CIM/PnP without opening streams."""
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPClass -in @('Camera','Image') -and $_.Status -eq 'OK' } | Select-Object -ExpandProperty Name",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=4, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return [line.strip() for line in res.stdout.splitlines() if line.strip()]
    except Exception:
        pass
    return []


def discover_usb_cameras(
    max_probe: int = 6,
    active_indices: Optional[Set[int]] = None,
    active_names: Optional[Dict[int, str]] = None,
) -> List[CameraDeviceInfo]:
    """
    Enumerate available USB cameras safely.
    Skips probing indices that are already open in CameraManager so active DirectShow
    capture handles are never interrupted.
    """
    skip = active_indices or set()
    known_names = active_names or {}
    friendly_names = _query_windows_camera_names()

    devices: List[CameraDeviceInfo] = []
    backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
    backend_name = "DSHOW" if backend == cv2.CAP_DSHOW else "ANY"

    for idx in range(max_probe):
        if idx in skip:
            label = known_names.get(
                idx,
                friendly_names[idx] if idx < len(friendly_names) else f"USB Camera {idx}",
            )
            devices.append(
                CameraDeviceInfo(
                    index=idx,
                    name=label,
                    backend=backend_name,
                    supported_resolutions=[(640, 480), (1280, 720), (1920, 1080)],
                )
            )
            continue

        cap = cv2.VideoCapture(idx, backend)
        try:
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                friendly = (
                    friendly_names[idx]
                    if idx < len(friendly_names)
                    else f"USB Camera {idx}"
                )
                devices.append(
                    CameraDeviceInfo(
                        index=idx,
                        name=f"{friendly} ({w}x{h})",
                        backend=backend_name,
                        supported_resolutions=[(640, 480), (1280, 720), (1920, 1080)],
                    )
                )
        finally:
            cap.release()

    return devices
