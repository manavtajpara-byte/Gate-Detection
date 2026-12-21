"""Temporal detection tracker with exponential smoothing and hysteresis."""

from __future__ import annotations

from typing import Any, Dict


class DetectionTracker:
    def __init__(
        self,
        alpha: float = 0.5,
        enter_threshold: float = 0.45,
        exit_threshold: float = 0.25,
    ) -> None:
        self.alpha = alpha
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold
        self._conf = 0.0
        self._locked = False

    def update(self, det: Dict[str, Any]) -> Dict[str, Any]:
        raw = float(det.get("confidence", 0.0)) if det.get("detected") else 0.0
        self._conf = self.alpha * raw + (1.0 - self.alpha) * self._conf

        if not self._locked and self._conf >= self.enter_threshold:
            self._locked = True
        elif self._locked and self._conf < self.exit_threshold:
            self._locked = False

        out = dict(det)
        out["raw_confidence"] = raw
        out["confidence"] = round(self._conf, 4)
        out["detected"] = bool(self._locked and det.get("detected", False))
        return out

    def reset(self) -> None:
        self._conf = 0.0
        self._locked = False
