"""Asynchronous/local GPS and Windows OS location provider interface."""

from __future__ import annotations

import base64
import logging
import math
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

_PS_WINDOWS_LOCATION = r"""
Add-Type -AssemblyName System.Device
$w = New-Object System.Device.Location.GeoCoordinateWatcher([System.Device.Location.GeoPositionAccuracy]::Default)
$ok = $w.TryStart($false, [TimeSpan]::FromMilliseconds(4000))
for ($i = 0; $i -lt 25; $i++) {
    if (-not $w.Position.Location.IsUnknown) { break }
    if ($w.Permission -eq 'Denied' -or $w.Status -eq 'Disabled') { break }
    Start-Sleep -Milliseconds 200
}
$loc = $w.Position.Location
Write-Output ("SYSDEV_OK:" + $ok + "|STATUS:" + $w.Status + "|PERM:" + $w.Permission + "|UNK:" + $loc.IsUnknown + "|LAT:" + $loc.Latitude + "|LON:" + $loc.Longitude + "|ACC:" + $loc.HorizontalAccuracy)
$w.Stop()
"""


@dataclass(slots=True)
class LocationFix:
    latitude: float
    longitude: float
    accuracy_m: Optional[float]
    source: str
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_windows_location_output(stdout: str) -> Optional[LocationFix]:
    """Parse structured GeoCoordinateWatcher output into a LocationFix, or None if unavailable."""
    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if "SYSDEV_OK:" not in line:
            continue
        fields: Dict[str, str] = {}
        for part in line.split("|"):
            if ":" in part:
                k, v = part.split(":", 1)
                fields[k.strip()] = v.strip()
        if fields.get("UNK", "True").lower() == "true":
            return None
        if fields.get("PERM", "") == "Denied":
            return None
        try:
            lat = float(fields["LAT"])
            lon = float(fields["LON"])
            acc_raw = fields.get("ACC", "")
            acc = float(acc_raw) if acc_raw and acc_raw.lower() != "nan" else None
        except (KeyError, ValueError):
            return None
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return None
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return None
        if acc is not None and not math.isfinite(acc):
            acc = None
        return LocationFix(
            latitude=lat,
            longitude=lon,
            accuracy_m=acc,
            source="Windows Location",
            timestamp=datetime.now().isoformat(timespec="seconds"),
        )
    return None


class LocationService:
    """
    Provides location fixes from a configured GNSS/manual/Windows OS location source.
    Returns None when no valid fix is available (never invents coordinates).
    """

    def __init__(
        self,
        static_test_fix: Optional[LocationFix] = None,
        fixed_override_enabled: bool = False,
        fixed_lat: Optional[float] = None,
        fixed_lon: Optional[float] = None,
    ) -> None:
        self._static_test_fix = static_test_fix
        self._cached_os_fix: Optional[LocationFix] = None
        self._lock = threading.Lock()
        self._fetching = False
        self._fixed_override_enabled = False
        self._fixed_lat: Optional[float] = None
        self._fixed_lon: Optional[float] = None
        self.configure_static_override(fixed_override_enabled, fixed_lat, fixed_lon)

    def configure_static_override(
        self,
        enabled: bool,
        lat: Optional[float],
        lon: Optional[float],
    ) -> None:
        with self._lock:
            self._fixed_override_enabled = bool(enabled)
            self._fixed_lat = float(lat) if lat is not None else None
            self._fixed_lon = float(lon) if lon is not None else None

    def set_manual_or_gnss_fix(
        self,
        latitude: float,
        longitude: float,
        accuracy_m: Optional[float] = 15.0,
        source: str = "GNSS",
    ) -> LocationFix:
        fix = LocationFix(
            latitude=float(latitude),
            longitude=float(longitude),
            accuracy_m=accuracy_m,
            source=source,
            timestamp=datetime.now().isoformat(timespec="seconds"),
        )
        with self._lock:
            self._static_test_fix = fix
        return fix

    def clear_fix(self) -> None:
        with self._lock:
            self._static_test_fix = None
            self._cached_os_fix = None

    def get_current_location(self) -> Optional[LocationFix]:
        with self._lock:
            if (
                self._fixed_override_enabled
                and self._fixed_lat is not None
                and self._fixed_lon is not None
                and math.isfinite(self._fixed_lat)
                and math.isfinite(self._fixed_lon)
                and -90.0 <= self._fixed_lat <= 90.0
                and -180.0 <= self._fixed_lon <= 180.0
            ):
                return LocationFix(
                    latitude=self._fixed_lat,
                    longitude=self._fixed_lon,
                    accuracy_m=5.0,
                    source="Static Camera Override",
                    timestamp=datetime.now().isoformat(timespec="seconds"),
                )
            return self._static_test_fix or self._cached_os_fix

    def fetch_os_location(self, timeout_sec: float = 8.0) -> Optional[LocationFix]:
        """Query Windows Location Service synchronously. Returns None cleanly if unavailable."""
        if not sys.platform.startswith("win"):
            return self.get_current_location()
        enc = base64.b64encode(_PS_WINDOWS_LOCATION.encode("utf-16le")).decode("ascii")
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-EncodedCommand", enc],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                creationflags=creation_flags,
            )
            fix = parse_windows_location_output(proc.stdout)
            if fix is not None:
                with self._lock:
                    self._cached_os_fix = fix
                logger.info(
                    "Device location acquired via %s: %.5f, %.5f (±%sm)",
                    fix.source,
                    fix.latitude,
                    fix.longitude,
                    fix.accuracy_m,
                )
            else:
                logger.info(
                    "Windows device location unavailable (%s).",
                    (proc.stdout or "").strip() or "no output",
                )
            return self.get_current_location()
        except Exception as exc:
            logger.warning("Device location lookup failed: %s", exc)
            return self.get_current_location()

    def refresh_async(
        self,
        on_result: Optional[Callable[[Optional[LocationFix]], None]] = None,
        timeout_sec: float = 8.0,
    ) -> None:
        """Non-blocking background query for Windows device location."""
        with self._lock:
            if self._fetching:
                return
            self._fetching = True

        def _worker() -> None:
            fix: Optional[LocationFix] = None
            try:
                fix = self.fetch_os_location(timeout_sec=timeout_sec)
            finally:
                with self._lock:
                    self._fetching = False
            if on_result is not None:
                try:
                    on_result(fix)
                except Exception as exc:
                    logger.debug("Location callback failed: %s", exc)

        threading.Thread(target=_worker, daemon=True, name="LocationLookup").start()
