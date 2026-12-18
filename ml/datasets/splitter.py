"""Participant-disjoint train/validation/test splitting to prevent data leakage."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

from ml.datasets.recorder import RecordedSample


def split_by_participant(
    samples: List[RecordedSample],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[RecordedSample], List[RecordedSample], List[RecordedSample]]:
    """
    Split samples strictly by participant_id so no participant's recordings
    ever appear in more than one split.
    """
    if not samples:
        raise ValueError("Dataset is empty; cannot create splits.")

    by_pid: Dict[str, List[RecordedSample]] = {}
    for s in samples:
        by_pid.setdefault(s.participant_id, []).append(s)

    pids = sorted(by_pid.keys())
    if len(pids) < 3:
        raise ValueError(
            f"Participant-disjoint train/val/test split requires at least 3 distinct participants "
            f"(found {len(pids)}: {pids}). Collect samples from additional anonymized participant IDs."
        )

    # Deterministic seeded shuffle by hashing participant_id + seed
    pids.sort(key=lambda pid: hashlib.sha256(f"{seed}:{pid}".encode("utf-8")).hexdigest())

    n = len(pids)
    n_test = max(1, round(n * test_ratio))
    n_val = max(1, round(n * val_ratio))
    if n_test + n_val >= n:
        n_test = 1
        n_val = 1

    test_pids = set(pids[:n_test])
    val_pids = set(pids[n_test : n_test + n_val])
    train_pids = set(pids[n_test + n_val :])

    assert train_pids.isdisjoint(val_pids)
    assert train_pids.isdisjoint(test_pids)
    assert val_pids.isdisjoint(test_pids)

    train = [s for s in samples if s.participant_id in train_pids]
    val = [s for s in samples if s.participant_id in val_pids]
    test = [s for s in samples if s.participant_id in test_pids]
    return train, val, test
