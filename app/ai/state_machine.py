"""Engine A: Timestamped Finite-State Machine for Signal for Help & normal gesture classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from app.core.types import (
    FSMState,
    GestureClassification,
    HandFeatures,
    HandGestureStateSnapshot,
)


@dataclass
class StateMachineConfig:
    gesture_sequence_window_sec: float = 3.0
    min_stage_stability_sec: float = 0.12
    max_tracking_interruption_sec: float = 0.35
    duplicate_alert_cooldown_sec: float = 15.0
    min_quality_score: float = 0.45


@dataclass
class _HandFSMContext:
    state: FSMState = FSMState.IDLE
    sequence_start_ts: float = 0.0
    last_seen_ts: float = 0.0
    cooldown_until_ts: float = 0.0
    candidate_stage: Optional[str] = None
    candidate_since_ts: float = 0.0
    incomplete_until_ts: float = 0.0
    stage_timestamps: Dict[str, float] = field(default_factory=dict)


class GestureStateMachine:
    """
    Validates the 3-stage Canadian Signal for Help per tracked hand:
      1. PALM_DETECTED   (open palm, thumb un-tucked)
      2. THUMB_TUCKED    (thumb tucked across palm, 4 fingers still extended)
      3. FINGERS_CLOSED  (4 fingers closed over tucked thumb) -> EMERGENCY_CONFIRMED -> COOLDOWN
    """

    def __init__(self, config: Optional[StateMachineConfig] = None) -> None:
        self.config = config or StateMachineConfig()
        self._contexts: Dict[int, _HandFSMContext] = {}

    def update_config(self, config: StateMachineConfig) -> None:
        self.config = config

    def reset(self) -> None:
        self._contexts.clear()

    def prune_stale(self, active_hand_ids: set[int], timestamp: float) -> None:
        for hid in list(self._contexts.keys()):
            ctx = self._contexts[hid]
            if hid not in active_hand_ids:
                if (timestamp - ctx.last_seen_ts) > self.config.max_tracking_interruption_sec:
                    # Keep cooldown record briefly only if in cooldown? Safe to retire context after interruption
                    if ctx.state != FSMState.COOLDOWN or timestamp >= ctx.cooldown_until_ts:
                        del self._contexts[hid]

    @staticmethod
    def _finger_states(f: HandFeatures) -> Tuple[bool, bool, bool, bool, bool, bool, bool, bool]:
        """Return (idx_ext, mid_ext, rng_ext, pnk_ext, idx_curled, mid_curled, rng_curled, pnk_curled)."""
        # Extension ratios indices: 0=thumb, 1=index, 2=middle, 3=ring, 4=pinky
        # Joint angles indices:
        #   index:  3,4,5   | middle: 6,7,8 | ring: 9,10,11 | pinky: 12,13,14
        ext = f.finger_extension_ratios
        ang = f.joint_angles_deg

        def is_ext(tip_i: int, pip_a: int, dip_a: int) -> bool:
            return (ext[tip_i] >= 1.38 and ang[pip_a] >= 135.0) or (
                ext[tip_i] >= 1.52 and ang[pip_a] >= 120.0 and ang[dip_a] >= 120.0
            )

        def is_curled(tip_i: int, pip_a: int) -> bool:
            return ext[tip_i] <= 1.22 or ang[pip_a] <= 112.0

        return (
            is_ext(1, 4, 5),
            is_ext(2, 7, 8),
            is_ext(3, 10, 11),
            is_ext(4, 13, 14),
            is_curled(1, 4),
            is_curled(2, 7),
            is_curled(3, 10),
            is_curled(4, 13),
        )

    @classmethod
    def classify_static_pose(cls, f: HandFeatures) -> Tuple[str, GestureClassification]:
        """Classify single-frame pose using invariant ratios and angles."""
        idx_e, mid_e, rng_e, pnk_e, idx_c, mid_c, rng_c, pnk_c = cls._finger_states(f)
        ext_count = int(idx_e) + int(mid_e) + int(rng_e) + int(pnk_e)
        curled_count = int(idx_c) + int(mid_c) + int(rng_c) + int(pnk_c)

        thumb_ext_ratio = float(f.finger_extension_ratios[0])
        thumb_ip_angle = float(f.joint_angles_deg[2])
        thumb_untucked = f.thumb_tuck_ratio >= 0.70 and thumb_ext_ratio >= 0.85
        thumb_tucked = f.thumb_tuck_ratio <= 0.78

        # Stage 1: Open palm (4 fingers extended, thumb untucked)
        if ext_count >= 4 and thumb_untucked:
            if f.waving_score >= 0.75:
                return "Repeated waving", GestureClassification.EXPERIMENTAL_CUE
            if f.waving_score >= 0.40:
                return "Casual waving", GestureClassification.NORMAL
            return "Open palm", GestureClassification.NORMAL

        # Stage 2: Thumb tucked into palm while fingers stay mostly extended
        if ext_count >= 3 and curled_count <= 1 and thumb_tucked:
            return "Thumb tucked (Stage 2)", GestureClassification.UNCONFIRMED

        # Thumbs up: thumb extended upward (y < index_mcp y) and 4 fingers curled
        thumb_tip_y = float(f.normalized_coords[4, 1])
        index_mcp_y = float(f.normalized_coords[5, 1])
        if (
            curled_count >= 3
            and thumb_ext_ratio >= 1.05
            and thumb_ip_angle >= 135.0
            and thumb_tip_y < index_mcp_y - 0.15
            and f.thumb_tuck_ratio > 0.72
        ):
            return "Thumbs up", GestureClassification.NORMAL

        # Victory sign: index + middle extended, ring + pinky curled
        if idx_e and mid_e and rng_c and pnk_c:
            return "Victory sign", GestureClassification.NORMAL

        # Pointing: index extended, middle + ring + pinky curled
        if idx_e and mid_c and rng_c and pnk_c:
            return "Pointing", GestureClassification.NORMAL

        # Stage 3 candidate / Closed fist
        if curled_count >= 3:
            if thumb_tucked or f.thumb_tuck_ratio <= 0.70:
                return "Closed fist (thumb inward)", GestureClassification.NORMAL
            return "Closed fist", GestureClassification.NORMAL

        if f.waving_score >= 0.75:
            return "Repeated waving", GestureClassification.EXPERIMENTAL_CUE
        if f.waving_score >= 0.40:
            return "Casual waving", GestureClassification.NORMAL

        return "Random hand movement", GestureClassification.NORMAL

    def _stage_stable(
        self,
        ctx: _HandFSMContext,
        stage_key: str,
        timestamp: float,
        required_sec: Optional[float] = None,
    ) -> bool:
        req = self.config.min_stage_stability_sec if required_sec is None else required_sec
        if ctx.candidate_stage != stage_key:
            ctx.candidate_stage = stage_key
            ctx.candidate_since_ts = timestamp
            return req <= 0.0
        return (timestamp - ctx.candidate_since_ts) >= req

    def update(self, features: HandFeatures, timestamp: float) -> HandGestureStateSnapshot:
        ctx = self._contexts.setdefault(features.hand_id, _HandFSMContext())
        ctx.last_seen_ts = timestamp

        pose_name, pose_cls = self.classify_static_pose(features)
        waving_cue = pose_name == "Repeated waving"

        # Check active cooldown first
        if ctx.state == FSMState.COOLDOWN:
            if timestamp < ctx.cooldown_until_ts:
                return HandGestureStateSnapshot(
                    hand_id=features.hand_id,
                    handedness=features.handedness,
                    fsm_state=FSMState.COOLDOWN,
                    gesture_name=pose_name,
                    classification=GestureClassification.NORMAL
                    if pose_cls != GestureClassification.EXPERIMENTAL_CUE
                    else pose_cls,
                    stage_progress=0,
                    rule_agreement="Cooldown active (duplicate suppression)",
                    waving_cue=waving_cue,
                    emergency_triggered=False,
                    stage_timestamps=dict(ctx.stage_timestamps),
                )
            ctx.state = FSMState.IDLE
            ctx.stage_timestamps.clear()
            ctx.candidate_stage = None

        # Require sufficient landmark quality before accepting stage transitions
        if features.quality_score < self.config.min_quality_score:
            return HandGestureStateSnapshot(
                hand_id=features.hand_id,
                handedness=features.handedness,
                fsm_state=ctx.state,
                gesture_name="Low quality landmarks",
                classification=GestureClassification.UNKNOWN,
                stage_progress=self._progress_for_state(ctx.state),
                rule_agreement="Held (low landmark quality)",
                waving_cue=False,
                emergency_triggered=False,
                stage_timestamps=dict(ctx.stage_timestamps),
            )

        # Expire incomplete sequences beyond total gesture window
        if (
            ctx.state in (FSMState.PALM_DETECTED, FSMState.THUMB_TUCKED)
            and (timestamp - ctx.sequence_start_ts) > self.config.gesture_sequence_window_sec
        ):
            ctx.state = FSMState.IDLE
            ctx.stage_timestamps.clear()
            ctx.candidate_stage = None
            ctx.incomplete_until_ts = timestamp + 0.8

        idx_e, mid_e, rng_e, pnk_e, idx_c, mid_c, rng_c, pnk_c = self._finger_states(features)
        ext_count = int(idx_e) + int(mid_e) + int(rng_e) + int(pnk_e)
        curled_count = int(idx_c) + int(mid_c) + int(rng_c) + int(pnk_c)
        thumb_untucked = features.thumb_tuck_ratio >= 0.70 and features.finger_extension_ratios[0] >= 0.85
        thumb_tucked = features.thumb_tuck_ratio <= 0.78

        is_stage1 = ext_count >= 4 and thumb_untucked and not waving_cue
        is_stage2 = ext_count >= 3 and curled_count <= 1 and thumb_tucked
        is_stage3 = curled_count >= 3 and features.thumb_tuck_ratio <= 0.78

        emergency_triggered = False
        rule_agreement = f"Monitoring ({pose_name})"

        if ctx.state == FSMState.IDLE:
            if is_stage1 and self._stage_stable(ctx, "S1", timestamp):
                ctx.state = FSMState.PALM_DETECTED
                ctx.sequence_start_ts = timestamp
                ctx.stage_timestamps = {"stage_1_palm": timestamp}
                ctx.candidate_stage = None
                rule_agreement = "Stage 1/3: Open palm detected"

        elif ctx.state == FSMState.PALM_DETECTED:
            s2_req = min(self.config.min_stage_stability_sec, 0.05)
            if is_stage2 and self._stage_stable(ctx, "S2", timestamp, required_sec=s2_req):
                ctx.state = FSMState.THUMB_TUCKED
                ctx.stage_timestamps["stage_2_thumb"] = timestamp
                ctx.candidate_stage = None
                pose_name = "Stage 2 Cleared — Close Fingers"
                pose_cls = GestureClassification.UNCONFIRMED
                rule_agreement = "STAGE 2 CLEARED: Thumb tucked — close fingers over thumb"
            elif is_stage3 and not is_stage2:
                # Require brief stability before rejecting as skipped thumb tuck so a 1-frame transition doesn't abort
                if self._stage_stable(ctx, "S3_SKIP", timestamp):
                    ctx.state = FSMState.IDLE
                    ctx.stage_timestamps.clear()
                    ctx.candidate_stage = None
                    ctx.incomplete_until_ts = timestamp + 1.0
                    pose_name = "Incomplete Signal for Help"
                    pose_cls = GestureClassification.UNCONFIRMED
                    rule_agreement = "Rejected: closed fist skipped thumb tuck"
            elif is_stage1:
                # Refresh sequence start while cleanly holding open palm
                ctx.sequence_start_ts = timestamp
                ctx.stage_timestamps["stage_1_palm"] = timestamp
                rule_agreement = "Stage 1/3: Open palm held"

        elif ctx.state == FSMState.THUMB_TUCKED:
            s3_req = min(self.config.min_stage_stability_sec, 0.06)
            if is_stage3 and self._stage_stable(ctx, "S3", timestamp, required_sec=s3_req):
                ctx.stage_timestamps["stage_3_closed"] = timestamp
                ctx.state = FSMState.EMERGENCY_CONFIRMED
                emergency_triggered = True
                pose_name = "Complete Signal for Help"
                pose_cls = GestureClassification.EMERGENCY
                rule_agreement = "Stage 3/3: Complete 3-stage sequence verified"
            elif is_stage1:
                # Thumb un-tucked back to open palm -> reset to stage 1 (incomplete attempt)
                ctx.state = FSMState.PALM_DETECTED
                ctx.sequence_start_ts = timestamp
                ctx.stage_timestamps = {"stage_1_palm": timestamp}
                ctx.candidate_stage = None
                ctx.incomplete_until_ts = timestamp + 0.8
                pose_name = "Incomplete Signal for Help"
                pose_cls = GestureClassification.UNCONFIRMED
                rule_agreement = "Reset: thumb opened before finger closure"
            else:
                pose_name = "Stage 2 Cleared — Close Fingers"
                pose_cls = GestureClassification.UNCONFIRMED
                rule_agreement = "STAGE 2 CLEARED: Thumb tucked — close fingers over thumb"

        # Immediately transition EMERGENCY_CONFIRMED -> COOLDOWN so next frame won't re-trigger
        snapshot_state = ctx.state
        if ctx.state == FSMState.EMERGENCY_CONFIRMED:
            ctx.state = FSMState.COOLDOWN
            ctx.cooldown_until_ts = timestamp + self.config.duplicate_alert_cooldown_sec
            ctx.candidate_stage = None

        if not emergency_triggered and timestamp < ctx.incomplete_until_ts and ctx.state == FSMState.IDLE:
            pose_name = "Incomplete Signal for Help"
            pose_cls = GestureClassification.UNCONFIRMED

        return HandGestureStateSnapshot(
            hand_id=features.hand_id,
            handedness=features.handedness,
            fsm_state=snapshot_state,
            gesture_name=pose_name,
            classification=pose_cls,
            stage_progress=self._progress_for_state(snapshot_state),
            rule_agreement=rule_agreement,
            waving_cue=waving_cue,
            emergency_triggered=emergency_triggered,
            stage_timestamps=dict(ctx.stage_timestamps),
        )

    @staticmethod
    def _progress_for_state(state: FSMState) -> int:
        if state == FSMState.PALM_DETECTED:
            return 1
        if state == FSMState.THUMB_TUCKED:
            return 2
        if state in (FSMState.FINGERS_CLOSED, FSMState.EMERGENCY_CONFIRMED):
            return 3
        return 0
