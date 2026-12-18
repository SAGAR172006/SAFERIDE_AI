"""Dataset registry loader and manager backed by data/dataset_registry.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from app.core.config import PROJECT_ROOT

DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "data" / "dataset_registry.json"


@dataclass
class DatasetEntry:
    name: str
    category: str
    contains_emergency_gestures: bool
    source_url: str
    license: str
    available_classes: List[str]
    sample_count: str
    download_status: str
    local_storage_location: str
    purpose: str


class DatasetRegistry:
    def __init__(self, registry_path: Path = DEFAULT_REGISTRY_PATH) -> None:
        self.registry_path = Path(registry_path)

    def load(self) -> List[DatasetEntry]:
        if not self.registry_path.exists():
            return []
        raw: Dict[str, Any] = json.loads(self.registry_path.read_text(encoding="utf-8"))
        entries: List[DatasetEntry] = []
        for item in raw.get("datasets", []):
            entries.append(
                DatasetEntry(
                    name=str(item.get("name", "")),
                    category=str(item.get("category", "")),
                    contains_emergency_gestures=bool(item.get("contains_emergency_gestures", False)),
                    source_url=str(item.get("source_url", "")),
                    license=str(item.get("license", "")),
                    available_classes=list(item.get("available_classes", [])),
                    sample_count=str(item.get("sample_count", "")),
                    download_status=str(item.get("download_status", "not_downloaded")),
                    local_storage_location=str(item.get("local_storage_location", "")),
                    purpose=str(item.get("purpose", "")),
                )
            )
        return entries

    def save_entries(self, entries: List[DatasetEntry]) -> None:
        payload = {
            "schema_version": "1.0",
            "datasets": [
                {
                    "name": e.name,
                    "category": e.category,
                    "contains_emergency_gestures": e.contains_emergency_gestures,
                    "source_url": e.source_url,
                    "license": e.license,
                    "available_classes": e.available_classes,
                    "sample_count": e.sample_count,
                    "download_status": e.download_status,
                    "local_storage_location": e.local_storage_location,
                    "purpose": e.purpose,
                }
                for e in entries
            ],
        }
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
