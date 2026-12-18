"""SafeRide AI — Entry Point for Offline Real-Time Emergency Hand Gesture Detection."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from app.core.config import PROJECT_ROOT, ConfigManager
from app.core.env_loader import load_dotenv_file
from app.core.logging_setup import setup_logging
from app.database.connection import DatabaseManager
from app.ui.main_window import SafeRideMainWindow


def main() -> int:
    setup_logging()
    load_dotenv_file()
    logger = logging.getLogger(__name__)
    logger.info("Starting SafeRide AI...")

    app = QApplication(sys.argv)
    app.setApplicationName("SafeRide AI")
    app.setOrganizationName("SafeRideAI-Phase1")

    qss_path = Path(PROJECT_ROOT) / "app" / "ui" / "styles" / "dark_theme.qss"
    if qss_path.exists():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))

    config_manager = ConfigManager()
    db_manager = DatabaseManager()
    window = SafeRideMainWindow(config_manager=config_manager, db=db_manager)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
