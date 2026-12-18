"""Status badge helper for Normal (Green), Unconfirmed (Amber), Emergency (Red), and Neutral."""

from __future__ import annotations

from PySide6.QtWidgets import QLabel


def apply_badge_style(label: QLabel, level: str, text: str) -> None:
    """level in {'normal', 'warning', 'emergency', 'neutral'}."""
    mapping = {
        "normal": "StatusNormal",
        "warning": "StatusWarning",
        "emergency": "StatusEmergency",
        "neutral": "StatusNeutral",
    }
    label.setObjectName(mapping.get(level, "StatusNeutral"))
    label.setText(text)
    label.style().unpolish(label)
    label.style().polish(label)
