"""Optional Gemini API helper for environment/situation context analysis & dataset review."""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from app.core.env_loader import load_dotenv_file

logger = logging.getLogger(__name__)


_FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-flash-latest")


class GeminiVisionAssistant:
    """
    Opt-in Gemini REST client using user-supplied GEMINI_API_KEY (.env, env, or Settings).
    Real-time camera detection remains 100% local and never blocks on this service.
    """

    def __init__(self, api_key: str = "", model: str = "gemini-3.5-flash-lite") -> None:
        load_dotenv_file()
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        env_model = os.environ.get("GEMINI_MODEL", "").strip()
        self.api_key = api_key.strip() or env_key
        self.model = model.strip() or env_model or "gemini-3.5-flash-lite"

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _call_vision(self, image_path: Path, prompt: str, timeout_sec: float = 20.0) -> Dict[str, Any]:
        if not self.is_configured:
            return {
                "ok": False,
                "error": "Gemini API key not configured. Set GEMINI_API_KEY or enter it in Settings.",
            }
        image_path = Path(image_path)
        if not image_path.exists():
            return {"ok": False, "error": f"Image not found: {image_path}"}

        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"response_mime_type": "application/json"},
        }
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        candidates = [self.model] + [m for m in _FALLBACK_MODELS if m != self.model]

        last_error = "Gemini API request failed"
        for model_name in candidates:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
                if resp.status_code == 404:
                    try:
                        last_error = resp.json().get("error", {}).get("message", f"404 Not Found ({model_name})")
                    except Exception:
                        last_error = f"404 Not Found ({model_name})"
                    logger.info("Gemini model %s unavailable (404); trying fallback.", model_name)
                    continue
                resp.raise_for_status()
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if text.startswith("```"):
                    text = text.strip("`").removeprefix("json").strip()
                parsed = json.loads(text)
                self.model = model_name
                return {"ok": True, "data": parsed, "model": model_name}
            except Exception as exc:
                last_error = str(exc)
                logger.warning("Gemini API request failed (%s): %s", model_name, exc)
                break

        return {"ok": False, "error": last_error}

    def analyze_environment_and_situation(
        self,
        image_path: Path,
        incident_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        prompt = (
            "You are assisting a passenger-safety operator reviewing a single captured camera frame. "
            "Do NOT identify any person's identity or assume guilt. "
            "Return JSON with keys: environment_type (string), lighting_condition (string), "
            "visible_people_count (integer), observable_cues (list of short strings), "
            "situation_summary (1 concise sentence noting uncertainty)."
        )
        if incident_context:
            prompt += f" Trigger context: {incident_context}."
        return self._call_vision(image_path, prompt)

    def suggest_training_label(self, image_path: Path) -> Dict[str, Any]:
        prompt = (
            "Review this frame from SafeRide_Data/Training_Data/incoming for dataset curation. "
            "Return JSON with keys: suggested_class (one of: 'normal', 'distress_cue', 'incomplete_or_uncertain', 'no_person'), "
            "visible_people_count (integer), quality_note (string)."
        )
        return self._call_vision(image_path, prompt)
