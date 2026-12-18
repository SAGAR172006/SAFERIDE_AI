"""Zero-dependency .env loader for SafeRide AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict

from app.core.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


def parse_dotenv(dotenv_path: Path) -> Dict[str, str]:
    """Parse KEY=VALUE lines from a .env file without shell execution."""
    parsed: Dict[str, str] = {}
    if not dotenv_path.exists() or not dotenv_path.is_file():
        return parsed
    for raw_line in dotenv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1]
        parsed[key] = val
    return parsed


def load_dotenv_file(dotenv_path: Path | None = None, override: bool = False) -> Path:
    """Load environment variables from project root .env into os.environ."""
    path = Path(dotenv_path) if dotenv_path is not None else (PROJECT_ROOT / ".env")
    values = parse_dotenv(path)
    loaded = 0
    for key, val in values.items():
        existing = os.environ.get(key, "")
        if override or not existing:
            if val:
                os.environ[key] = val
                loaded += 1
    if loaded:
        logger.info("Loaded %d non-empty variable(s) from %s", loaded, path.name)
    return path


def save_env_key(key: str, value: str, dotenv_path: Path | None = None) -> Path:
    """Persist a single KEY=VALUE into .env while preserving unrelated lines and comments."""
    path = Path(dotenv_path) if dotenv_path is not None else (PROJECT_ROOT / ".env")
    clean_val = value.strip().replace("\r", "").replace("\n", "")
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    updated = False
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k == key:
                new_lines.append(f"{key}={clean_val}")
                updated = True
                continue
        new_lines.append(line)
    if not updated:
        new_lines.append(f"{key}={clean_val}")
    path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")
    if clean_val:
        os.environ[key] = clean_val
    return path
