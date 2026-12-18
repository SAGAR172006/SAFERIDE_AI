"""QThread background worker for PyTorch dataset training and ONNX export."""

from __future__ import annotations

import logging
import threading
from typing import List

from PySide6.QtCore import QThread

from app.core.event_bus import EventBus
from app.database.repositories import EvaluationRepository
from ml.datasets.recorder import RecordedSample
from ml.training.trainer import GestureTrainer, TrainingConfig

logger = logging.getLogger(__name__)


class TrainingWorker(QThread):
    """Runs PyTorch training off the UI thread with safe cancellation."""

    def __init__(
        self,
        samples: List[RecordedSample],
        train_config: TrainingConfig,
        event_bus: EventBus,
        eval_repo: EvaluationRepository,
    ) -> None:
        super().__init__()
        self._samples = samples
        self._cfg = train_config
        self._event_bus = event_bus
        self._eval_repo = eval_repo
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        trainer = GestureTrainer()
        try:
            result = trainer.train(
                samples=self._samples,
                cfg=self._cfg,
                progress_cb=lambda rec: self._event_bus.training_progress.emit(rec),
                cancel_event=self._cancel_event,
            )
            self._eval_repo.save_run(result["evaluation"])
            self._event_bus.training_finished.emit(result)
        except InterruptedError as exc:
            logger.info("Training cancelled: %s", exc)
            self._event_bus.training_failed.emit(str(exc))
        except Exception as exc:
            logger.exception("Training failed: %s", exc)
            self._event_bus.training_failed.emit(str(exc))
