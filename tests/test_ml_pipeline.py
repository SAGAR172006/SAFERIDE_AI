"""Tests for participant-disjoint splitting, PyTorch GRU training, ONNX export, and corrupted model fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.ai.hand_tracker import HandLandmarkerModelError, HandTracker
from app.ai.hybrid_classifier import HybridGestureClassifier
from app.ai.model_inference import ModelLoadError, TrainedGestureModel
from app.core.types import RecognitionEngineMode
from ml.datasets.recorder import DatasetRecorderStore
from ml.datasets.splitter import split_by_participant
from ml.training.trainer import GestureTrainer, TrainingConfig
from tests.synthetic_landmarks import make_detection


def _build_fixture_dataset(root: Path) -> DatasetRecorderStore:
    """Create minimal synthetic fixture samples strictly for pipeline mechanics verification."""
    from app.ai.feature_extractor import FeatureExtractor

    store = DatasetRecorderStore(root_dir=root)
    ext = FeatureExtractor()
    participants = ["P01", "P02", "P03", "P04", "P05"]
    class_poses = {
        "signal_for_help": ["open_palm", "thumb_tucked", "fingers_closed_sfh"],
        "normal_open_palm": ["open_palm", "open_palm", "open_palm"],
        "incomplete_sfh_no_tuck": ["open_palm", "open_palm", "closed_fist_outside"],
    }
    for pid in participants:
        for cls_name, poses in class_poses.items():
            feats, lms, ts_list = [], [], []
            for step in range(18):
                pose = poses[min(2, step // 6)]
                ts = step * 0.05
                det = make_detection(pose)
                hf = ext.extract(1, det, ts)
                feats.append(hf.to_feature_vector())
                lms.append(det.landmarks_norm)
                ts_list.append(ts)
            store.save_sample(
                participant_id=pid,
                gesture_class=cls_name,
                features_seq=np.stack(feats, axis=0),
                landmarks_seq=np.stack(lms, axis=0),
                timestamps=np.asarray(ts_list, dtype=np.float64),
            )
    return store


def test_participant_disjoint_split_zero_leakage(tmp_path: Path):
    store = _build_fixture_dataset(tmp_path / "collected")
    samples = store.list_samples()
    train, val, test = split_by_participant(samples, val_ratio=0.2, test_ratio=0.2, seed=42)
    train_pids = {s.participant_id for s in train}
    val_pids = {s.participant_id for s in val}
    test_pids = {s.participant_id for s in test}
    assert train_pids.isdisjoint(val_pids)
    assert train_pids.isdisjoint(test_pids)
    assert val_pids.isdisjoint(test_pids)

    # Fewer than 3 participants must fail cleanly
    with pytest.raises(ValueError):
        split_by_participant([s for s in samples if s.participant_id in ("P01", "P02")])


def test_training_onnx_export_and_inference_pipeline(tmp_path: Path):
    store = _build_fixture_dataset(tmp_path / "collected")
    samples = store.list_samples()
    trainer = GestureTrainer(
        checkpoints_dir=tmp_path / "ckpts",
        exported_dir=tmp_path / "exported",
    )
    res = trainer.train(
        samples,
        TrainingConfig(
            architecture="GRU",
            seq_len=16,
            hidden_dim=16,
            num_layers=1,
            epochs=3,
            batch_size=4,
            device="cpu",
            export_onnx=True,
            model_name="fixture_test_gru",
        ),
    )
    onnx_path = Path(res["exported_path"])
    assert onnx_path.exists()
    assert onnx_path.with_suffix(".manifest.json").exists()

    loaded = TrainedGestureModel(onnx_path)
    assert loaded.backend == "onnxruntime"


def test_missing_or_corrupted_models_trigger_safe_errors_and_fallback(tmp_path: Path):
    with pytest.raises(HandLandmarkerModelError):
        HandTracker(model_path=tmp_path / "nonexistent.task")

    bad_onnx = tmp_path / "broken.onnx"
    bad_onnx.write_bytes(b"not-valid-onnx")
    with pytest.raises(ModelLoadError):
        TrainedGestureModel(bad_onnx)

    clf = HybridGestureClassifier(
        mode=RecognitionEngineMode.HYBRID,
        model_path=bad_onnx,
    )
    assert clf.trained_model is None
    assert clf.fallback_reason is not None
    assert "Rule-Based" in clf.effective_mode_label
