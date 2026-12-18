"""Engine B: Trained temporal model inference (ONNX Runtime / PyTorch) with strict validation."""

from __future__ import annotations

import collections
import json
import logging
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from app.core.types import HandFeatures

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when model weights or manifest metadata are missing or corrupted."""


class TrainedGestureModel:
    """
    Loads a validated ONNX or PyTorch checkpoint + manifest and evaluates
    per-hand temporal landmark feature buffers.
    """

    def __init__(self, model_path: Path, confidence_threshold: float = 0.85) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.seq_len: int = 30
        self.feature_dim: int = 86
        self.class_names: List[str] = ["emergency_sfh", "normal", "incomplete_sfh"]
        self.temperature: float = 1.0
        self.backend: str = ""
        self._ort_session = None
        self._torch_model = None
        self._torch_device = None
        self._buffers: Dict[int, Deque[Tuple[float, np.ndarray]]] = {}

        self._load()

    def _load(self) -> None:
        if not self.model_path.exists() or self.model_path.stat().st_size == 0:
            raise ModelLoadError(f"Trained model file not found or empty: {self.model_path}")

        manifest_path = self.model_path.with_suffix(".manifest.json")
        if not manifest_path.exists():
            raise ModelLoadError(
                f"Missing preprocessing manifest ({manifest_path.name}) for model {self.model_path.name}"
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.seq_len = int(manifest["seq_len"])
            self.feature_dim = int(manifest["feature_dim"])
            self.class_names = list(manifest["class_names"])
            self.temperature = float(manifest.get("temperature", 1.0))
        except Exception as exc:
            raise ModelLoadError(f"Corrupted model manifest {manifest_path}: {exc}") from exc

        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            try:
                import onnxruntime as ort

                self._ort_session = ort.InferenceSession(
                    str(self.model_path),
                    providers=["CPUExecutionProvider"],
                )
                self.backend = "onnxruntime"
            except Exception as exc:
                raise ModelLoadError(f"Failed to load ONNX model {self.model_path}: {exc}") from exc
        elif suffix in (".pt", ".pth"):
            try:
                import torch
                from ml.architectures.temporal_models import build_temporal_model

                ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
                arch = ckpt["architecture"]
                hidden_dim = int(ckpt.get("hidden_dim", 64))
                num_layers = int(ckpt.get("num_layers", 2))
                dropout = float(ckpt.get("dropout", 0.25))
                model = build_temporal_model(
                    architecture=arch,
                    input_dim=self.feature_dim,
                    num_classes=len(self.class_names),
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    dropout=dropout,
                )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                self._torch_model = model
                self._torch_device = torch.device("cpu")
                self.backend = f"pytorch-{arch}"
            except Exception as exc:
                raise ModelLoadError(f"Failed to load PyTorch model {self.model_path}: {exc}") from exc
        else:
            raise ModelLoadError(f"Unsupported model extension: {suffix}")

    def reset(self) -> None:
        self._buffers.clear()

    def prune_stale(self, active_ids: set[int]) -> None:
        for hid in list(self._buffers.keys()):
            if hid not in active_ids:
                del self._buffers[hid]

    def _resample_sequence(self, items: List[Tuple[float, np.ndarray]]) -> np.ndarray:
        """Resample variable-FPS sequence to uniform seq_len steps over recent window."""
        arr = np.stack([x[1] for x in items], axis=0)  # (N, F)
        if len(arr) == self.seq_len:
            return arr.astype(np.float32)
        src_idx = np.linspace(0.0, len(arr) - 1, num=len(arr), dtype=np.float32)
        dst_idx = np.linspace(0.0, len(arr) - 1, num=self.seq_len, dtype=np.float32)
        out = np.empty((self.seq_len, arr.shape[1]), dtype=np.float32)
        for col in range(arr.shape[1]):
            out[:, col] = np.interp(dst_idx, src_idx, arr[:, col])
        return out

    def predict_hand(self, features: HandFeatures, timestamp: float) -> Tuple[Optional[str], Optional[float]]:
        buf = self._buffers.setdefault(features.hand_id, collections.deque(maxlen=max(60, self.seq_len * 2)))
        vec = features.to_feature_vector()
        if vec.shape[0] != self.feature_dim:
            return None, None
        buf.append((timestamp, vec))

        # Wait until at least ~0.8s or half sequence length is accumulated
        recent = [item for item in buf if (timestamp - item[0]) <= 2.5]
        if len(recent) < max(10, self.seq_len // 2):
            return None, None

        seq = self._resample_sequence(recent)[None, :, :]  # (1, T, F)
        logits = self._forward_logits(seq)
        scaled = logits / max(0.05, self.temperature)
        exp = np.exp(scaled - np.max(scaled, axis=-1, keepdims=True))
        probs = (exp / np.sum(exp, axis=-1, keepdims=True))[0]

        best_idx = int(np.argmax(probs))
        best_prob = float(probs[best_idx])
        best_cls = self.class_names[best_idx]
        if best_prob < self.confidence_threshold and best_cls == "emergency_sfh":
            return "unknown_rejected", best_prob
        return best_cls, best_prob

    def _forward_logits(self, seq: np.ndarray) -> np.ndarray:
        if self._ort_session is not None:
            input_name = self._ort_session.get_inputs()[0].name
            outputs = self._ort_session.run(None, {input_name: seq.astype(np.float32)})
            return np.asarray(outputs[0], dtype=np.float32)
        if self._torch_model is not None:
            import torch

            with torch.no_grad():
                tensor = torch.from_numpy(seq).to(self._torch_device)
                out = self._torch_model(tensor)
                return out.cpu().numpy().astype(np.float32)
        raise ModelLoadError("No active inference backend loaded.")
