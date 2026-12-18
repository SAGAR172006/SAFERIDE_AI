"""Reproducible PyTorch trainer with participant-disjoint splits, calibration, and ONNX export."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.core.config import PROJECT_ROOT
from ml.architectures.temporal_models import build_temporal_model
from ml.datasets.recorder import RecordedSample
from ml.datasets.sequence_dataset import CLASS_NAMES, CLASS_TO_IDX, LandmarkSequenceDataset
from ml.datasets.splitter import split_by_participant
from ml.evaluation.evaluator import evaluate_predictions, fit_temperature_scalar
from ml.export.onnx_exporter import export_to_onnx

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    architecture: str = "GRU"
    seq_len: int = 30
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.25
    epochs: int = 40
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    seed: int = 42
    dataset_name: str = "Custom SafeRide Dataset"
    model_name: str = ""
    export_onnx: bool = True


def resolve_device(requested: str) -> torch.device:
    req = requested.lower()
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if req == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class GestureTrainer:
    """Trains GRU/LSTM/TCN models on participant-disjoint landmark sequences."""

    def __init__(
        self,
        checkpoints_dir: Path = PROJECT_ROOT / "models" / "checkpoints",
        exported_dir: Path = PROJECT_ROOT / "models" / "exported",
    ) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.exported_dir = Path(exported_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.exported_dir.mkdir(parents=True, exist_ok=True)

    def train(
        self,
        samples: List[RecordedSample],
        cfg: TrainingConfig,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        if len(samples) < 12:
            raise ValueError(
                f"Insufficient training samples ({len(samples)}). Collect at least 12 samples across 3+ participants."
            )

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        train_samples, val_samples, test_samples = split_by_participant(
            samples, val_ratio=cfg.val_ratio, test_ratio=cfg.test_ratio, seed=cfg.seed
        )

        train_ds = LandmarkSequenceDataset(train_samples, seq_len=cfg.seq_len, augment=True, seed=cfg.seed)
        val_ds = LandmarkSequenceDataset(val_samples, seq_len=cfg.seq_len, augment=False, seed=cfg.seed)
        test_ds = LandmarkSequenceDataset(test_samples, seq_len=cfg.seq_len, augment=False, seed=cfg.seed)

        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

        device = resolve_device(cfg.device)
        feature_dim = int(train_ds[0][0].shape[-1])
        model = build_temporal_model(
            architecture=cfg.architecture,
            input_dim=feature_dim,
            num_classes=len(CLASS_NAMES),
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
        ).to(device)

        # Class weighting to handle imbalanced emergency/incomplete/normal splits
        counts = np.zeros(len(CLASS_NAMES), dtype=np.float32)
        for s in train_samples:
            counts[CLASS_TO_IDX[s.coarse_class]] += 1.0
        counts = np.maximum(counts, 1.0)
        weights = counts.sum() / (len(CLASS_NAMES) * counts)
        weights = np.clip(weights, 0.5, 5.0)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

        best_val_loss = float("inf")
        best_state_dict = None
        history: List[Dict[str, float]] = []
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_slug = cfg.model_name.strip() or f"saferide_{cfg.architecture.lower()}_{stamp}"

        for epoch in range(1, cfg.epochs + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Training cancelled by operator.")

            model.train()
            train_loss_sum = 0.0
            train_total = 0
            for x_batch, y_batch in train_loader:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Training cancelled by operator.")
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                optimizer.zero_grad()
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(y_batch)
                train_total += len(y_batch)

            train_loss = train_loss_sum / max(1, train_total)

            model.eval()
            val_loss_sum = 0.0
            val_total = 0
            val_correct = 0
            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    x_batch = x_batch.to(device)
                    y_batch = y_batch.to(device)
                    logits = model(x_batch)
                    loss = criterion(logits, y_batch)
                    val_loss_sum += float(loss.item()) * len(y_batch)
                    val_total += len(y_batch)
                    val_correct += int((logits.argmax(dim=1) == y_batch).sum().item())

            val_loss = val_loss_sum / max(1, val_total)
            val_acc = val_correct / max(1, val_total)
            scheduler.step(val_loss)

            epoch_rec = {
                "epoch": epoch,
                "epochs": cfg.epochs,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
            history.append(epoch_rec)
            if progress_cb is not None:
                progress_cb(epoch_rec)

            if val_loss <= best_val_loss:
                best_val_loss = val_loss
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
        model.to("cpu").eval()

        # Fit calibration temperature on validation logits
        val_logits_list, val_labels_list = [], []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                val_logits_list.append(model(x_batch).numpy())
                val_labels_list.append(y_batch.numpy())
        val_logits = np.concatenate(val_logits_list, axis=0)
        val_labels = np.concatenate(val_labels_list, axis=0)
        temperature = fit_temperature_scalar(val_logits, val_labels)

        # Evaluate on independent participant-disjoint test split + measure inference latency
        test_preds, test_labels = [], []
        latencies_ms = []
        with torch.no_grad():
            for x_batch, y_batch in test_loader:
                for i in range(len(x_batch)):
                    t0 = time.perf_counter()
                    out = model(x_batch[i : i + 1])
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    test_preds.append(int(out.argmax(dim=1).item()))
                    test_labels.append(int(y_batch[i].item()))

        eval_report = evaluate_predictions(
            y_true=test_labels,
            y_pred=test_preds,
            model_name=model_slug,
            architecture=cfg.architecture.upper(),
            dataset_name=cfg.dataset_name,
            split_name=f"participant_disjoint_test ({len(test_samples)} samples)",
            completion_to_alert_ms=float(np.mean(latencies_ms)) if latencies_ms else None,
            notes=f"Train={len(train_samples)}, Val={len(val_samples)}, Test={len(test_samples)}",
        )

        # Save PyTorch checkpoint + manifest
        ckpt_path = self.checkpoints_dir / f"{model_slug}.pt"
        manifest = {
            "model_name": model_slug,
            "architecture": cfg.architecture.upper(),
            "seq_len": cfg.seq_len,
            "feature_dim": feature_dim,
            "class_names": list(CLASS_NAMES),
            "temperature": temperature,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "training_config": asdict(cfg),
            "evaluation": eval_report,
        }
        torch.save(
            {
                "architecture": cfg.architecture.upper(),
                "hidden_dim": cfg.hidden_dim,
                "num_layers": cfg.num_layers,
                "dropout": cfg.dropout,
                "state_dict": model.state_dict(),
                "manifest": manifest,
            },
            ckpt_path,
        )
        ckpt_path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        exported_path: Optional[Path] = None
        if cfg.export_onnx:
            onnx_dest = self.exported_dir / f"{model_slug}.onnx"
            exported_path = export_to_onnx(
                model=model,
                dest_onnx_path=onnx_dest,
                seq_len=cfg.seq_len,
                feature_dim=feature_dim,
                manifest_metadata=manifest,
            )

        return {
            "model_name": model_slug,
            "checkpoint_path": str(ckpt_path),
            "exported_path": str(exported_path) if exported_path else str(ckpt_path),
            "device_used": str(device),
            "history": history,
            "evaluation": eval_report,
            "temperature": temperature,
        }
