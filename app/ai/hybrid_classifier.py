"""Hybrid decision engine orchestrating Engine A (Rule-Based FSM) and Engine B (Trained Model)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.ai.model_inference import ModelLoadError, TrainedGestureModel
from app.ai.state_machine import GestureStateMachine, StateMachineConfig
from app.core.types import (
    FSMState,
    GestureClassification,
    HandFeatures,
    HandGestureStateSnapshot,
    RecognitionEngineMode,
)

logger = logging.getLogger(__name__)


class HybridGestureClassifier:
    """
    Supports three recognition modes:
      - rule_based:    Engine A only
      - trained_model: Engine B (calibrated) + cooldown gate; falls back to Engine A if unavailable
      - hybrid:        Engine B emergency prediction MUST be corroborated by Engine A stage progression
    """

    def __init__(
        self,
        mode: RecognitionEngineMode = RecognitionEngineMode.RULE_BASED,
        fsm_config: Optional[StateMachineConfig] = None,
        model_path: Optional[Path] = None,
        confidence_threshold: float = 0.85,
    ) -> None:
        self.requested_mode = mode
        self.fsm = GestureStateMachine(fsm_config)
        self.trained_model: Optional[TrainedGestureModel] = None
        self.fallback_reason: Optional[str] = None
        self._model_cooldown_until: Dict[int, float] = {}
        self.confidence_threshold = confidence_threshold

        if mode in (RecognitionEngineMode.TRAINED_MODEL, RecognitionEngineMode.HYBRID):
            self.load_model(model_path, confidence_threshold)

    def load_model(self, model_path: Optional[Path], confidence_threshold: float = 0.85) -> bool:
        self.confidence_threshold = confidence_threshold
        self.trained_model = None
        self.fallback_reason = None
        if model_path is None:
            if self.requested_mode != RecognitionEngineMode.RULE_BASED:
                self.fallback_reason = "No trained model selected; using rule-based Engine A."
            return False
        try:
            self.trained_model = TrainedGestureModel(model_path, confidence_threshold)
            return True
        except ModelLoadError as exc:
            self.fallback_reason = f"Model unavailable ({exc}); fell back to rule-based Engine A."
            logger.warning(self.fallback_reason)
            return False

    def configure(
        self,
        mode: RecognitionEngineMode,
        fsm_config: StateMachineConfig,
        model_path: Optional[Path],
        confidence_threshold: float,
    ) -> None:
        self.requested_mode = mode
        self.fsm.update_config(fsm_config)
        if mode == RecognitionEngineMode.RULE_BASED:
            self.trained_model = None
            self.fallback_reason = None
        else:
            self.load_model(model_path, confidence_threshold)

    @property
    def effective_mode_label(self) -> str:
        if self.requested_mode == RecognitionEngineMode.RULE_BASED or self.trained_model is None:
            return "Rule-Based (Engine A)"
        if self.requested_mode == RecognitionEngineMode.TRAINED_MODEL:
            return f"Trained Model ({self.trained_model.backend})"
        return f"Hybrid (FSM + {self.trained_model.backend})"

    def reset(self) -> None:
        self.fsm.reset()
        self._model_cooldown_until.clear()
        if self.trained_model is not None:
            self.trained_model.reset()

    def prune_stale(self, active_ids: set[int], timestamp: float) -> None:
        self.fsm.prune_stale(active_ids, timestamp)
        if self.trained_model is not None:
            self.trained_model.prune_stale(active_ids)

    def evaluate(
        self,
        hand_features_list: List[HandFeatures],
        timestamp: float,
    ) -> Tuple[List[HandGestureStateSnapshot], str, GestureClassification, int]:
        snapshots: List[HandGestureStateSnapshot] = []

        for feat in hand_features_list:
            fsm_snap = self.fsm.update(feat, timestamp)

            if self.requested_mode == RecognitionEngineMode.RULE_BASED or self.trained_model is None:
                snapshots.append(fsm_snap)
                continue

            model_cls, model_prob = self.trained_model.predict_hand(feat, timestamp)
            fsm_snap.model_class = model_cls
            fsm_snap.model_probability = model_prob

            if self.requested_mode == RecognitionEngineMode.TRAINED_MODEL:
                in_cooldown = timestamp < self._model_cooldown_until.get(feat.hand_id, 0.0)
                if (
                    model_cls == "emergency_sfh"
                    and (model_prob or 0.0) >= self.confidence_threshold
                    and not in_cooldown
                ):
                    fsm_snap.gesture_name = "Complete Signal for Help (Model)"
                    fsm_snap.classification = GestureClassification.EMERGENCY
                    fsm_snap.emergency_triggered = True
                    fsm_snap.stage_progress = 3
                    fsm_snap.rule_agreement = "Trained model trigger"
                    self._model_cooldown_until[feat.hand_id] = (
                        timestamp + self.fsm.config.duplicate_alert_cooldown_sec
                    )
                elif model_cls == "incomplete_sfh":
                    fsm_snap.gesture_name = "Incomplete Signal for Help"
                    fsm_snap.classification = GestureClassification.UNCONFIRMED
                    fsm_snap.emergency_triggered = False
                elif model_cls == "unknown_rejected":
                    fsm_snap.gesture_name = "Uncertain / Unknown Gesture"
                    fsm_snap.classification = GestureClassification.UNKNOWN
                    fsm_snap.emergency_triggered = False
                elif fsm_snap.emergency_triggered:
                    # In pure trained_model mode, suppress rule-only trigger
                    fsm_snap.emergency_triggered = False

            elif self.requested_mode == RecognitionEngineMode.HYBRID:
                # Hybrid requires temporal rule stage agreement with trained model emergency prediction
                rule_agrees = fsm_snap.emergency_triggered or (
                    fsm_snap.fsm_state in (FSMState.THUMB_TUCKED, FSMState.FINGERS_CLOSED, FSMState.EMERGENCY_CONFIRMED)
                    and "stage_2_thumb" in fsm_snap.stage_timestamps
                )
                if fsm_snap.emergency_triggered and model_cls is not None and model_cls != "emergency_sfh":
                    # Trained model strongly disagrees (e.g., classifies as incomplete/normal) -> downgrade to Unconfirmed
                    if (model_prob or 0.0) >= 0.75:
                        fsm_snap.emergency_triggered = False
                        fsm_snap.classification = GestureClassification.UNCONFIRMED
                        fsm_snap.gesture_name = "Unconfirmed (Model/Rule Disagreement)"
                        fsm_snap.rule_agreement = f"Rejected by {self.trained_model.backend}: {model_cls}"
                elif (
                    model_cls == "emergency_sfh"
                    and (model_prob or 0.0) >= self.confidence_threshold
                    and rule_agrees
                    and not fsm_snap.emergency_triggered
                    and timestamp >= self._model_cooldown_until.get(feat.hand_id, 0.0)
                ):
                    fsm_snap.emergency_triggered = True
                    fsm_snap.classification = GestureClassification.EMERGENCY
                    fsm_snap.gesture_name = "Complete Signal for Help (Hybrid)"
                    fsm_snap.stage_progress = 3
                    fsm_snap.rule_agreement = "Hybrid consensus: FSM stage order + Trained model"
                    self._model_cooldown_until[feat.hand_id] = (
                        timestamp + self.fsm.config.duplicate_alert_cooldown_sec
                    )

            snapshots.append(fsm_snap)

        if not snapshots:
            return snapshots, "No hand detected", GestureClassification.MONITORING, 0

        # Prioritize Emergency > Unconfirmed > Experimental > Normal > Unknown
        priority = {
            GestureClassification.EMERGENCY: 5,
            GestureClassification.UNCONFIRMED: 4,
            GestureClassification.EXPERIMENTAL_CUE: 3,
            GestureClassification.NORMAL: 2,
            GestureClassification.UNKNOWN: 1,
            GestureClassification.MONITORING: 0,
        }
        primary = max(snapshots, key=lambda s: (priority.get(s.classification, 0), s.stage_progress))
        return snapshots, primary.gesture_name, primary.classification, primary.stage_progress
