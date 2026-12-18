"""PyTorch Dataset for temporal landmark sequences with train-only augmentation."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ml.datasets.recorder import RecordedSample

CLASS_NAMES: Tuple[str, ...] = ("emergency_sfh", "normal", "incomplete_sfh")
CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}


def resample_sequence(features: np.ndarray, target_len: int = 30) -> np.ndarray:
    """Resample (T, F) array to (target_len, F) via linear interpolation."""
    if len(features) == target_len:
        return features.astype(np.float32)
    src_x = np.linspace(0.0, len(features) - 1, num=len(features), dtype=np.float32)
    dst_x = np.linspace(0.0, len(features) - 1, num=target_len, dtype=np.float32)
    out = np.empty((target_len, features.shape[1]), dtype=np.float32)
    for c in range(features.shape[1]):
        out[:, c] = np.interp(dst_x, src_x, features[:, c])
    return out


class LandmarkSequenceDataset(Dataset):
    """Loads participant-split .npz feature sequences. Applies augmentation ONLY if augment=True."""

    def __init__(
        self,
        samples: List[RecordedSample],
        seq_len: int = 30,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.seq_len = seq_len
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, seq: np.ndarray) -> np.ndarray:
        out = seq.copy()
        # 1. Temporal speed warp (crop/stretch 80%-100% of sequence)
        if self.rng.random() < 0.5 and len(out) >= 12:
            keep = max(10, int(len(out) * self.rng.uniform(0.82, 1.0)))
            start = int(self.rng.integers(0, len(out) - keep + 1))
            out = resample_sequence(out[start : start + keep], self.seq_len)

        # 2. Small Gaussian jitter on normalized 3D coordinates (cols 0..62)
        if self.rng.random() < 0.7:
            noise = self.rng.normal(0.0, 0.012, size=(out.shape[0], 63)).astype(np.float32)
            out[:, :63] += noise

        # 3. Random 1-2 frame dropout (simulates brief motion blur)
        if self.rng.random() < 0.35 and out.shape[0] > 6:
            drop_idx = int(self.rng.integers(1, out.shape[0] - 1))
            out[drop_idx] = out[drop_idx - 1]

        return out

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        data = np.load(sample.npz_path, allow_pickle=False)
        feats = np.asarray(data["features"], dtype=np.float32)
        seq = resample_sequence(feats, self.seq_len)
        if self.augment:
            seq = self._augment(seq)
        label = CLASS_TO_IDX[sample.coarse_class]
        return torch.from_numpy(seq), torch.tensor(label, dtype=torch.long)
