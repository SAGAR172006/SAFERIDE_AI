"""Download, cache, and verify Option A models under models/pretrained/."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_PRETRAINED = PROJECT_ROOT / "models" / "pretrained"
RTMLIB_DIR = MODELS_PRETRAINED / "rtmlib"
EMOTIEFF_DIR = MODELS_PRETRAINED / "emotiefflib"
VLM_DIR = MODELS_PRETRAINED / "vlm"

VLM_REPO_CPU = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_REPO_GPU = "Qwen/Qwen3-VL-2B-Instruct"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("download_option_a")


def detect_onnx_device() -> str:
    try:
        import onnxruntime as ort

        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def detect_torch_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _cache_rtmlib_onnx(dest_dir: Path, verify_only: bool) -> Dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    device = detect_onnx_device()
    try:
        from rtmlib import Wholebody
    except ImportError as exc:
        return {"ok": False, "error": f"rtmlib not installed: {exc}", "device": device}

    # Check if local cached ONNX already exists in models/pretrained/rtmlib/
    cached_onnx = sorted(dest_dir.glob("*.onnx"))
    if verify_only and not cached_onnx:
        return {"ok": False, "error": f"No cached ONNX files in {dest_dir}", "device": device}

    try:
        # rtmlib caches downloaded ONNX files under ~/.cache/rtmlib/hub/checkpoints
        os.environ.setdefault("RTMLIB_CACHE_DIR", str(dest_dir))
        wb = Wholebody(
            to_openpose=False,
            mode="balanced",
            backend="onnxruntime",
            device=device,
        )
        # Copy any newly downloaded rtmlib hub checkpoints into models/pretrained/rtmlib/
        hub_dir = Path.home() / ".cache" / "rtmlib" / "hub" / "checkpoints"
        if hub_dir.exists():
            for p in hub_dir.glob("*.onnx"):
                target = dest_dir / p.name
                if not target.exists():
                    shutil.copy2(p, target)
        cached_onnx = sorted(dest_dir.glob("*.onnx"))
        # Quick synthetic smoke test on 256x192 image
        import numpy as np

        dummy = np.zeros((256, 192, 3), dtype=np.uint8)
        kpts, scores = wb(dummy)
        return {
            "ok": True,
            "device": device,
            "cached_files": [p.name for p in cached_onnx],
            "smoke_shape": tuple(kpts.shape) if hasattr(kpts, "shape") else str(type(kpts)),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "device": device}


def _cache_emotiefflib_onnx(dest_dir: Path, verify_only: bool) -> Dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        from emotiefflib.facial_analysis import EmotiEffLibRecognizer, get_model_list
    except ImportError as exc:
        return {"ok": False, "error": f"emotiefflib not installed: {exc}"}

    model_name = "enet_b0_8_best_vgaf"
    if model_name not in get_model_list():
        return {"ok": False, "error": f"{model_name} not in emotiefflib model list"}

    try:
        # Redirect emotiefflib cache/download if supported or copy from ~/.emotiefflib
        os.environ.setdefault("EMOTIEFFLIB_CACHE_DIR", str(dest_dir))
        if verify_only:
            local_files = list(dest_dir.glob("*.onnx")) + list((Path.home() / ".emotiefflib").glob("*.onnx"))
            if not local_files:
                return {"ok": False, "error": f"No cached emotiefflib ONNX found in {dest_dir}"}

        fer = EmotiEffLibRecognizer(engine="onnx", model_name=model_name)
        home_cache = Path.home() / ".emotiefflib"
        if home_cache.exists():
            for p in home_cache.glob("*.onnx"):
                target = dest_dir / p.name
                if not target.exists():
                    shutil.copy2(p, target)

        import numpy as np

        dummy_face = np.zeros((224, 224, 3), dtype=np.uint8)
        emotion, scores = fer.predict_emotions(dummy_face, logits=False)
        return {
            "ok": True,
            "model_name": model_name,
            "cached_files": [p.name for p in sorted(dest_dir.glob("*.onnx"))],
            "sample_emotion": str(emotion[0]) if len(emotion) else "unknown",
            "num_classes": int(len(scores[0])) if len(scores) else 0,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _cache_vlm_snapshot(
    dest_dir: Path,
    profile: str,
    verify_only: bool,
) -> Dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    repo_id = VLM_REPO_GPU if profile == "gpu" else VLM_REPO_CPU
    local_dir = dest_dir / repo_id.split("/")[-1]
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        return {"ok": False, "repo_id": repo_id, "error": f"huggingface_hub not installed: {exc}"}

    if verify_only:
        cfg_file = local_dir / "config.json"
        if not cfg_file.exists():
            return {"ok": False, "repo_id": repo_id, "error": f"Missing {cfg_file}"}
        return {"ok": True, "repo_id": repo_id, "local_dir": str(local_dir), "verified": True}

    try:
        path = snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
        )
        return {"ok": True, "repo_id": repo_id, "local_dir": str(path)}
    except Exception as exc:
        return {"ok": False, "repo_id": repo_id, "error": str(exc)}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify SafeRide AI Option A models.")
    parser.add_argument("--skip-vlm", action="store_true", help="Skip Hugging Face VLM download/verification.")
    parser.add_argument(
        "--vlm-profile",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Select VLM profile (cpu=SmolVLM2-500M, gpu=Qwen3-VL-2B, auto=detect CUDA).",
    )
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-cached models.")
    args = parser.parse_args(argv)

    profile = args.vlm_profile
    if profile == "auto":
        profile = "gpu" if detect_torch_cuda() else "cpu"

    logger.info("Option A model setup | verify_only=%s | vlm_profile=%s", args.verify_only, profile)

    rtm_res = _cache_rtmlib_onnx(RTMLIB_DIR, verify_only=args.verify_only)
    logger.info("RTMW Wholebody (133 kpts): %s", rtm_res)

    fer_res = _cache_emotiefflib_onnx(EMOTIEFF_DIR, verify_only=args.verify_only)
    logger.info("EmotiEffLib (enet_b0_8_best_vgaf): %s", fer_res)

    vlm_res: Dict[str, Any] = {"skipped": True}
    if not args.skip_vlm:
        vlm_res = _cache_vlm_snapshot(VLM_DIR, profile=profile, verify_only=args.verify_only)
        logger.info("Local VLM (%s): %s", profile, vlm_res)

    all_ok = bool(rtm_res.get("ok")) and bool(fer_res.get("ok")) and (args.skip_vlm or bool(vlm_res.get("ok")))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
