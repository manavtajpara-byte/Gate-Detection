"""OpenCV baseline gate detector returning structured detection dicts."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from perception.image_processing import enhance_contrast, segment_gate_hsv


class GateDetector:
    """Detects the underwater gate from camera images (no ground truth used)."""

    def __init__(self, min_area_px: int = 350) -> None:
        self.min_area_px = min_area_px

    def detect(self, bgr: np.ndarray, timestamp: Optional[float] = None) -> Dict[str, Any]:
        ts = float(timestamp if timestamp is not None else time.time())
        mask = segment_gate_hsv(enhance_contrast(bgr))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) >= self.min_area_px]

        if not valid:
            return self._empty(ts)

        x, y, w, h = cv2.boundingRect(np.vstack(valid))
        if w < 20 or h < 20:
            return self._empty(ts)

        area_sum = sum(cv2.contourArea(c) for c in valid)
        aspect = w / float(h)
        aspect_score = max(0.0, 1.0 - abs(aspect - 1.25) / 1.5)
        density_score = min(1.0, (area_sum / max(1.0, float(w * h))) * 4.0)
        conf = float(np.clip(0.5 * aspect_score + 0.5 * density_score, 0.0, 0.99))

        corners: List[List[int]] = [[x, y + h], [x, y], [x + w, y], [x + w, y + h]]
        return {
            "detected": True,
            "confidence": round(conf, 4),
            "bbox": [int(x), int(y), int(w), int(h)],
            "center_x": int(x + w // 2),
            "center_y": int(y + h // 2),
            "gate_width_pixels": int(w),
            "gate_height_pixels": int(h),
            "corners": corners,
            "timestamp": ts,
        }

    @staticmethod
    def _empty(ts: float) -> Dict[str, Any]:
        return {
            "detected": False,
            "confidence": 0.0,
            "bbox": [],
            "center_x": 0,
            "center_y": 0,
            "gate_width_pixels": 0,
            "gate_height_pixels": 0,
            "corners": [],
            "timestamp": ts,
        }
