"""Download official pretrained models (MediaPipe HandLandmarker + YOLO11n person detector)."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
PRETRAINED_DIR = Path(__file__).resolve().parent.parent / "models" / "pretrained"
DEFAULT_DEST = PRETRAINED_DIR / "hand_landmarker.task"
MIN_EXPECTED_BYTES = 1_000_000  # ~7.5-7.8 MB expected


def download_hand_landmarker(dest: Path = DEFAULT_DEST, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size >= MIN_EXPECTED_BYTES:
        print(f"[OK] MediaPipe HandLandmarker already present: {dest} ({dest.stat().st_size:,} bytes)")
        return dest

    print(f"[->] Downloading MediaPipe HandLandmarker from:\n     {MODEL_URL}")
    tmp_path = dest.with_suffix(".task.tmp")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp_path)
        size = tmp_path.stat().st_size
        if size < MIN_EXPECTED_BYTES:
            raise RuntimeError(f"Downloaded file unexpectedly small ({size} bytes).")
        tmp_path.replace(dest)
        print(f"[OK] Saved {dest} ({size:,} bytes)")
        return dest
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        print(f"[ERR] Failed to download HandLandmarker: {exc}", file=sys.stderr)
        raise


def download_yolo_person_model(dest: Path = PRETRAINED_DIR / "yolo11n.pt") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[OK] YOLO11n person model already present: {dest} ({dest.stat().st_size:,} bytes)")
        return dest

    print("[->] Downloading YOLO11n lightweight person model via Ultralytics...")
    import shutil
    from ultralytics import YOLO

    YOLO("yolo11n.pt")
    cwd_file = Path("yolo11n.pt")
    if cwd_file.exists():
        shutil.move(str(cwd_file), str(dest))
    print(f"[OK] Saved {dest}")
    return dest


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    download_hand_landmarker(force=force_flag)
    if "--with-yolo" in sys.argv:
        download_yolo_person_model()
