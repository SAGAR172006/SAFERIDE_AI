"""Frame quality assessment and optional low-light inference preprocessing (preserves raw frame)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class FrameQualityReport:
    mean_luma: float
    blur_laplacian_var: float
    is_low_light: bool
    is_overexposed: bool
    is_blurry: bool
    quality_factor: float  # [0.1, 1.0]


class FramePreprocessor:
    """
    Assesses frame brightness/blur and optionally creates a CLAHE-enhanced inference copy
    without ever overwriting the original camera frame.
    """

    def __init__(
        self,
        enable_clahe_in_low_light: bool = True,
        low_light_threshold: float = 55.0,
        overexposed_threshold: float = 225.0,
        blur_threshold: float = 35.0,
    ) -> None:
        self.enable_clahe_in_low_light = enable_clahe_in_low_light
        self.low_light_threshold = low_light_threshold
        self.overexposed_threshold = overexposed_threshold
        self.blur_threshold = blur_threshold
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))

    def assess_and_prepare(self, raw_bgr: np.ndarray) -> tuple[np.ndarray, FrameQualityReport]:
        small = cv2.resize(raw_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mean_luma = float(gray.mean())
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        is_low = mean_luma < self.low_light_threshold
        is_over = mean_luma > self.overexposed_threshold
        is_blur = blur_var < self.blur_threshold

        q = 1.0
        if is_low:
            q *= max(0.35, mean_luma / max(1.0, self.low_light_threshold))
        if is_over:
            q *= 0.65
        if is_blur:
            q *= max(0.40, blur_var / max(1.0, self.blur_threshold))
        q = float(np.clip(q, 0.1, 1.0))

        report = FrameQualityReport(
            mean_luma=mean_luma,
            blur_laplacian_var=blur_var,
            is_low_light=is_low,
            is_overexposed=is_over,
            is_blurry=is_blur,
            quality_factor=q,
        )

        if is_low and self.enable_clahe_in_low_light:
            lab = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_enh = self._clahe.apply(l_chan)
            enh_bgr = cv2.cvtColor(cv2.merge((l_enh, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
            return enh_bgr, report

        return raw_bgr, report
