"""Tests for configuration validation/persistence and camera failure handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.camera import CameraService
from app.core.config import AppConfig, ConfigManager
from app.core.types import CameraHealthStatus


def test_config_validation_and_persistence(tmp_path: Path):
    cfg_file = tmp_path / "user_config.json"
    mgr = ConfigManager(user_config_path=cfg_file)
    cfg = mgr.config
    cfg.target_fps = 60
    cfg.duplicate_alert_cooldown_sec = 20.0
    mgr.save(cfg)

    mgr2 = ConfigManager(user_config_path=cfg_file)
    assert mgr2.config.target_fps == 60
    assert mgr2.config.duplicate_alert_cooldown_sec == 20.0

    # Invalid configuration rejected cleanly
    bad = AppConfig(resolution_width=999, resolution_height=999)
    with pytest.raises(ValueError):
        mgr2.save(bad)

    restored = mgr2.restore_defaults()
    assert restored.target_fps == 30


def test_camera_invalid_index_fails_gracefully():
    cam = CameraService()
    cam.start(camera_index=99, width=640, height=480, target_fps=30)
    import time

    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        if cam.health == CameraHealthStatus.ERROR:
            break
        time.sleep(0.1)
    assert cam.health == CameraHealthStatus.ERROR
    assert cam.last_error is not None
    cam.stop()
    assert cam.health == CameraHealthStatus.STOPPED
