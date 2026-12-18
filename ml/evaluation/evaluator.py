"""Scientific evaluation metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, FA/h."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from ml.datasets.sequence_dataset import CLASS_NAMES


def evaluate_predictions(
    y_true: List[int] | np.ndarray,
    y_pred: List[int] | np.ndarray,
    model_name: str,
    architecture: str,
    dataset_name: str,
    split_name: str = "test",
    emergency_class_idx: int = 0,
    false_alarms_per_hour: Optional[float] = None,
    completion_to_alert_ms: Optional[float] = None,
    notes: str = "",
) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if len(y_t) == 0:
        raise ValueError("Cannot evaluate empty prediction set.")

    labels = list(range(len(CLASS_NAMES)))
    acc = float(accuracy_score(y_t, y_p))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_t, y_p, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_t, y_p, labels=labels)

    # Emergency-specific FP and FN
    fp = int(np.sum((y_p == emergency_class_idx) & (y_t != emergency_class_idx)))
    fn = int(np.sum((y_p != emergency_class_idx) & (y_t == emergency_class_idx)))

    return {
        "run_id": f"EVAL-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:5].upper()}",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_name": model_name,
        "architecture": architecture,
        "dataset_name": dataset_name,
        "split_name": split_name,
        "sample_count": int(len(y_t)),
        "accuracy": acc,
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
        "false_positives": fp,
        "false_negatives": fn,
        "false_alarms_per_hour": false_alarms_per_hour,
        "completion_to_alert_ms": completion_to_alert_ms,
        "confusion_matrix": cm.tolist(),
        "class_names": list(CLASS_NAMES),
        "notes": notes,
    }


def fit_temperature_scalar(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit post-hoc temperature scaling scalar T > 0 on validation logits (NLL minimization)."""
    if len(logits) < 5:
        return 1.0
    try:
        import torch
        import torch.nn as nn

        logits_t = torch.tensor(logits, dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.long)
        log_temp = nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)
        criterion = nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            temp = torch.exp(log_temp).clamp(0.1, 10.0)
            loss = criterion(logits_t / temp, labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(torch.exp(log_temp).clamp(0.1, 10.0).item())
    except Exception:
        return 1.0
