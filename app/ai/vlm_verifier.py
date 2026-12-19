"""Async Set-of-Mark VLM Kidnapping & Surroundings Verifier with deterministic >=4s fallback."""

from __future__ import annotations

import collections
import concurrent.futures
import json
import logging
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.config import PROJECT_ROOT
from app.core.types import PersonTrack, TrackVisibilityState

logger = logging.getLogger(__name__)

_SOM_COLORS = [
    (60, 200, 90),    # green
    (60, 140, 240),   # orange-red
    (230, 180, 50),   # cyan-blue
    (180, 90, 230),   # magenta
    (80, 220, 220),   # yellow
]


@dataclass(slots=True)
class VLMVerificationResult:
    camera_id: str
    track_id: str
    affected_track_id: str
    hands_tied_or_bound: bool
    face_covered_or_gagged: bool
    kidnapping_or_coercion_detected: bool
    bystander_actions: List[Dict[str, str]]
    confidence: float
    severity: str
    scene_summary: str
    som_frame_bgr: np.ndarray
    raw_trigger_frame_bgr: np.ndarray
    pre_event_frames_bgr: List[np.ndarray] = field(default_factory=list)
    used_fallback: bool = False
    fallback_reason: Optional[str] = None
    latency_ms: float = 0.0

    def to_manifest_dict(self) -> Dict[str, Any]:
        return {
            "affected_track_id": self.affected_track_id,
            "hands_tied_or_bound": self.hands_tied_or_bound,
            "face_covered_or_gagged": self.face_covered_or_gagged,
            "kidnapping_or_coercion_detected": self.kidnapping_or_coercion_detected,
            "bystander_actions": self.bystander_actions,
            "confidence": round(float(self.confidence), 3),
            "severity": self.severity,
            "scene_summary": self.scene_summary,
            "used_fallback": self.used_fallback,
            "fallback_reason": self.fallback_reason,
            "latency_ms": round(float(self.latency_ms), 1),
        }


def render_set_of_mark(frame_bgr: np.ndarray, tracks: List[PersonTrack]) -> np.ndarray:
    """Render crisp color-coded [TRACK_001] boxes onto a copy of frame_bgr without mutating the raw frame."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    for idx, trk in enumerate(tracks):
        if trk.visibility_state != TrackVisibilityState.OBSERVED:
            continue
        color = _SOM_COLORS[idx % len(_SOM_COLORS)]
        x1, y1, x2, y2 = trk.bbox_xyxy
        p1 = (max(0, int(x1 * w)), max(0, int(y1 * h)))
        p2 = (min(w - 1, int(x2 * w)), min(h - 1, int(y2 * h)))
        cv2.rectangle(canvas, p1, p2, color, 2)
        label = f"[{trk.track_id}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ly = max(th + 6, p1[1])
        cv2.rectangle(canvas, (p1[0], ly - th - 6), (p1[0] + tw + 8, ly), color, -1)
        cv2.putText(canvas, label, (p1[0] + 4, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2, cv2.LINE_AA)
    return canvas


def parse_vlm_json_response(raw_text: str, default_track_id: str) -> Optional[Dict[str, Any]]:
    """Extract and validate strict JSON schema from VLM output."""
    if not raw_text:
        return None
    m = re.search(r"\{[\s\S]*\}", raw_text)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return {
        "affected_track_id": str(data.get("affected_track_id") or default_track_id),
        "hands_tied_or_bound": bool(data.get("hands_tied_or_bound", False)),
        "face_covered_or_gagged": bool(data.get("face_covered_or_gagged", False)),
        "kidnapping_or_coercion_detected": bool(data.get("kidnapping_or_coercion_detected", False)),
        "bystander_actions": list(data.get("bystander_actions") or []),
        "confidence": float(np.clip(float(data.get("confidence", 0.0)), 0.0, 1.0)),
        "severity": str(data.get("severity") or "HIGH").upper(),
        "scene_summary": str(data.get("scene_summary") or f"Observed [{default_track_id}]"),
    }


@dataclass(slots=True)
class _VLMJob:
    camera_id: str
    track_id: str
    keyframes_som: List[np.ndarray]
    raw_trigger_frame: np.ndarray
    pre_event_frames: List[np.ndarray]
    surroundings_summary: Dict[str, Any]
    reasons: List[str]


class AsyncVLMVerifier:
    """
    Background Set-of-Mark VLM verifier with:
      - per-camera 10-second rolling raw frame ring buffer (~2-5 FPS sampled)
      - bounded job queue (maxsize=2) + ThreadPoolExecutor(max_workers=1)
      - deterministic >= 4.0s fallback when VLM is disabled, times out (>15s), or errors
    """

    def __init__(
        self,
        enabled: bool = True,
        profile: str = "auto",
        timeout_sec: float = 15.0,
        dispatch_cooldown_sec: float = 12.0,
        fallback_duration_sec: float = 4.0,
        vlm_infer_fn: Optional[Callable[[List[np.ndarray], Dict[str, Any], str], str]] = None,
        on_verified: Optional[Callable[[VLMVerificationResult], None]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.profile = profile
        self.timeout_sec = max(0.01, float(timeout_sec))
        self.dispatch_cooldown_sec = max(1.0, float(dispatch_cooldown_sec))
        self.fallback_duration_sec = max(1.0, float(fallback_duration_sec))
        self._custom_infer_fn = vlm_infer_fn
        self._on_verified = on_verified

        self._ring_buffers: Dict[str, Deque[Tuple[float, np.ndarray, List[PersonTrack]]]] = {}
        self._last_sample_ts: Dict[str, float] = {}
        self._last_dispatch_ts: Dict[Tuple[str, str], float] = {}
        self._sustained_since: Dict[Tuple[str, str], float] = {}
        self._fallback_fired_ts: Dict[Tuple[str, str], float] = {}

        self._queue: queue.Queue[_VLMJob] = queue.Queue(maxsize=2)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="VLMInfer")
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._status = "Idle"

        self._hf_model = None
        self._hf_processor = None
        self._hf_load_attempted = False

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._run_loop, daemon=True, name="AsyncVLMVerifier")
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._executor.shutdown(wait=False)

    def push_frame(self, camera_id: str, frame_bgr: np.ndarray, tracks: List[PersonTrack], ts: float) -> None:
        """Maintain a bounded 10-second rolling raw frame ring buffer (~3 FPS sampled)."""
        last_s = self._last_sample_ts.get(camera_id, 0.0)
        if (ts - last_s) < 0.33:
            return
        self._last_sample_ts[camera_id] = ts
        buf = self._ring_buffers.setdefault(camera_id, collections.deque(maxlen=32))
        buf.append((ts, frame_bgr.copy(), list(tracks)))
        # Evict frames older than 10s
        while buf and (ts - buf[0][0]) > 10.0:
            buf.popleft()

    def _sample_keyframes(self, camera_id: str, fallback_frame: np.ndarray, tracks: List[PersonTrack], ts: float) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        buf = self._ring_buffers.get(camera_id)
        recent = [(t, f, trks) for (t, f, trks) in (buf or []) if (ts - t) <= 2.0]
        if len(recent) >= 3:
            picks = [recent[0], recent[len(recent) // 2], recent[-1]]
            soms = [render_set_of_mark(f, trks) for (_, f, trks) in picks]
        else:
            soms = [render_set_of_mark(fallback_frame, tracks)]
        pre_frames = [f for (_, f, _) in list(buf or [])[-10:]]
        return soms, pre_frames

    def evaluate_and_dispatch(
        self,
        camera_id: str,
        frame_bgr: np.ndarray,
        tracks: List[PersonTrack],
        surroundings_snapshot: Dict[str, Any],
        ts: float,
    ) -> Optional[VLMVerificationResult]:
        """
        Check pre-trigger conditions for all OBSERVED tracks.
        Dispatches async VLM job when warranted, or returns immediate deterministic fallback
        result when VLM is disabled and sustained restraint/coercion >= fallback_duration_sec.
        """
        self.push_frame(camera_id, frame_bgr, tracks, ts)
        observed = [t for t in tracks if t.visibility_state == TrackVisibilityState.OBSERVED]
        active_keys = {(camera_id, t.track_id) for t in observed}

        for k in list(self._sustained_since.keys()):
            if k[0] == camera_id and k not in active_keys:
                self._sustained_since.pop(k, None)

        immediate_fallback: Optional[VLMVerificationResult] = None

        for trk in observed:
            key = (camera_id, trk.track_id)
            reasons: List[str] = []

            bound = bool(trk.restraint and trk.restraint.hands_bound_candidate)
            face_cov = bool(
                trk.face_distress
                and trk.face_distress.face_covered_candidate
                and trk.face_distress.face_covered_reason != "possible_back_turned"
            )
            coercion = any(r.physical_intrusion or r.lockstep_dragging or r.approach_velocity > 0.35 for r in trk.coercion_context)
            distress_high = bool(trk.face_distress and trk.face_distress.distress_score >= 0.70)
            signal_help = any(s.emergency_triggered for s in trk.hand_states)

            if bound:
                reasons.append(f"hands_bound:{trk.restraint.restraint_mode}")  # type: ignore[union-attr]
            if face_cov:
                reasons.append(f"face_covered:{trk.face_distress.face_covered_reason}")  # type: ignore[union-attr]
            if bound and coercion:
                reasons.append("restraint_with_coercion")
            if signal_help:
                reasons.append("signal_for_help_confirmed")
            if distress_high and coercion:
                reasons.append("high_distress_with_intrusion")

            if not reasons:
                self._sustained_since.pop(key, None)
                continue

            since = self._sustained_since.setdefault(key, ts)
            sustained_sec = ts - since

            # Deterministic >=4.0s fallback when VLM is disabled
            if not self.enabled:
                if (bound or (face_cov and coercion)) and sustained_sec >= self.fallback_duration_sec:
                    last_fb = self._fallback_fired_ts.get(key, -1e9)
                    if (ts - last_fb) >= self.dispatch_cooldown_sec:
                        self._fallback_fired_ts[key] = ts
                        soms, pre_frames = self._sample_keyframes(camera_id, frame_bgr, tracks, ts)
                        immediate_fallback = self._build_fallback_result(
                            camera_id=camera_id,
                            track_id=trk.track_id,
                            som_frame=soms[-1],
                            raw_frame=frame_bgr.copy(),
                            pre_frames=pre_frames,
                            bound=bound,
                            face_cov=face_cov,
                            coercion=coercion,
                            fallback_reason="vlm_disabled_deterministic_fallback",
                            reasons=reasons,
                        )
                        if self._on_verified is not None:
                            self._on_verified(immediate_fallback)
                continue

            # Dispatch async VLM verification with cooldown
            last_disp = self._last_dispatch_ts.get(key, -1e9)
            if (ts - last_disp) >= self.dispatch_cooldown_sec:
                self._last_dispatch_ts[key] = ts
                soms, pre_frames = self._sample_keyframes(camera_id, frame_bgr, tracks, ts)
                job = _VLMJob(
                    camera_id=camera_id,
                    track_id=trk.track_id,
                    keyframes_som=soms,
                    raw_trigger_frame=frame_bgr.copy(),
                    pre_event_frames=pre_frames,
                    surroundings_summary=surroundings_snapshot,
                    reasons=reasons,
                )
                try:
                    self._queue.put_nowait(job)
                except queue.Full:
                    # Drop oldest to keep queue bounded at maxsize=2
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._queue.put_nowait(job)
                    except queue.Full:
                        pass

        return immediate_fallback

    def _build_fallback_result(
        self,
        camera_id: str,
        track_id: str,
        som_frame: np.ndarray,
        raw_frame: np.ndarray,
        pre_frames: List[np.ndarray],
        bound: bool,
        face_cov: bool,
        coercion: bool,
        fallback_reason: str,
        reasons: List[str],
    ) -> VLMVerificationResult:
        return VLMVerificationResult(
            camera_id=camera_id,
            track_id=track_id,
            affected_track_id=track_id,
            hands_tied_or_bound=bound,
            face_covered_or_gagged=face_cov,
            kidnapping_or_coercion_detected=bool(bound or (face_cov and coercion)),
            bystander_actions=[],
            confidence=0.82 if (bound and coercion) else 0.75,
            severity="CRITICAL" if (bound and (face_cov or coercion)) else "HIGH",
            scene_summary=f"Deterministic >=4s fallback for [{track_id}]: {', '.join(reasons)}.",
            som_frame_bgr=som_frame,
            raw_trigger_frame_bgr=raw_frame,
            pre_event_frames_bgr=pre_frames,
            used_fallback=True,
            fallback_reason=fallback_reason,
            latency_ms=0.0,
        )

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue

            with self._lock:
                self._status = f"Verifying [{job.track_id}]"
            t0 = time.perf_counter()
            result = self._process_job(job, t0)
            with self._lock:
                self._status = f"Last: {result.severity} ({result.affected_track_id})"

            if result.kidnapping_or_coercion_detected and self._on_verified is not None:
                try:
                    self._on_verified(result)
                except Exception as exc:
                    logger.exception("VLM on_verified callback failed: %s", exc)

    def _process_job(self, job: _VLMJob, t0: float) -> VLMVerificationResult:
        bound = any(r.startswith("hands_bound") for r in job.reasons)
        face_cov = any(r.startswith("face_covered") for r in job.reasons)
        coercion = any("coercion" in r or "intrusion" in r for r in job.reasons)

        try:
            future = self._executor.submit(
                self._run_vlm_inference,
                job.keyframes_som,
                job.surroundings_summary,
                job.track_id,
            )
            raw_text = future.result(timeout=self.timeout_sec)
            parsed = parse_vlm_json_response(raw_text, default_track_id=job.track_id)
            if parsed is None:
                raise ValueError("VLM returned non-JSON or unparseable response")
            return VLMVerificationResult(
                camera_id=job.camera_id,
                track_id=job.track_id,
                affected_track_id=parsed["affected_track_id"],
                hands_tied_or_bound=parsed["hands_tied_or_bound"],
                face_covered_or_gagged=parsed["face_covered_or_gagged"],
                kidnapping_or_coercion_detected=parsed["kidnapping_or_coercion_detected"],
                bystander_actions=parsed["bystander_actions"],
                confidence=parsed["confidence"],
                severity=parsed["severity"],
                scene_summary=parsed["scene_summary"],
                som_frame_bgr=job.keyframes_som[-1],
                raw_trigger_frame_bgr=job.raw_trigger_frame,
                pre_event_frames_bgr=job.pre_event_frames,
                used_fallback=False,
                fallback_reason=None,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except concurrent.futures.TimeoutError:
            logger.warning("VLM verification timed out (>%.1fs) for %s; using deterministic fallback.", self.timeout_sec, job.track_id)
            res = self._build_fallback_result(
                camera_id=job.camera_id,
                track_id=job.track_id,
                som_frame=job.keyframes_som[-1],
                raw_frame=job.raw_trigger_frame,
                pre_frames=job.pre_event_frames,
                bound=bound,
                face_cov=face_cov,
                coercion=coercion,
                fallback_reason=f"vlm_timeout_>{self.timeout_sec:.1f}s",
                reasons=job.reasons,
            )
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            return res
        except Exception as exc:
            logger.warning("VLM inference failed (%s) for %s; using deterministic fallback.", exc, job.track_id)
            res = self._build_fallback_result(
                camera_id=job.camera_id,
                track_id=job.track_id,
                som_frame=job.keyframes_som[-1],
                raw_frame=job.raw_trigger_frame,
                pre_frames=job.pre_event_frames,
                bound=bound,
                face_cov=face_cov,
                coercion=coercion,
                fallback_reason=f"vlm_error:{exc}",
                reasons=job.reasons,
            )
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            return res

    def _run_vlm_inference(
        self,
        keyframes_som: List[np.ndarray],
        surroundings_summary: Dict[str, Any],
        track_id: str,
    ) -> str:
        if self._custom_infer_fn is not None:
            return self._custom_infer_fn(keyframes_som, surroundings_summary, track_id)

        # Attempt local Hugging Face VLM if cached under models/pretrained/vlm/
        vlm_root = PROJECT_ROOT / "models" / "pretrained" / "vlm"
        candidates = [p for p in vlm_root.iterdir() if p.is_dir() and (p / "config.json").exists()] if vlm_root.exists() else []
        if not candidates:
            raise FileNotFoundError(f"No cached VLM model under {vlm_root}")

        model_dir = candidates[0]
        if not self._hf_load_attempted:
            self._hf_load_attempted = True
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            self._hf_processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
            self._hf_model = AutoModelForImageTextToText.from_pretrained(
                str(model_dir),
                torch_dtype=dtype,
                local_files_only=True,
            ).to(device)

        if self._hf_model is None or self._hf_processor is None:
            raise RuntimeError("Local VLM model not loaded")

        from PIL import Image
        import torch

        pil_images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in keyframes_som]
        prompt = (
            f"Analyze the Set-of-Mark labeled people in these frames. Focus on [{track_id}]. "
            "Respond ONLY with valid JSON matching keys: affected_track_id, hands_tied_or_bound, "
            "face_covered_or_gagged, kidnapping_or_coercion_detected, bystander_actions, "
            "confidence, severity, scene_summary."
        )
        messages = [
            {
                "role": "user",
                "content": ([{"type": "image"} for _ in pil_images] + [{"type": "text", "text": prompt}]),
            }
        ]
        text_input = self._hf_processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self._hf_processor(text=text_input, images=pil_images, return_tensors="pt").to(self._hf_model.device)
        with torch.no_grad():
            out_ids = self._hf_model.generate(**inputs, max_new_tokens=220, do_sample=False)
        decoded = self._hf_processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return str(decoded[0]) if decoded else ""
