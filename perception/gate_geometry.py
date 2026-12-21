"""Gate 3D position, bearing, alignment offset, and uncertainty estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from sensors.virtual_camera import CameraConfig


@dataclass
class GatePoseEstimate:
    valid: bool
    distance_m: float
    bearing_rad: float
    horizontal_offset_norm: float  # -1 (left) to +1 (right)
    vertical_offset_norm: float    # -1 (up) to +1 (down)
    confidence: float
    uncertainty_m: float


class GateGeometryEstimator:
    """Monocular pinhole pose estimator with temporal smoothing."""

    def __init__(
        self,
        camera_config: CameraConfig,
        gate_width_m: float = 1.50,
        gate_height_m: float = 1.20,
        alpha: float = 0.45,
    ) -> None:
        self.cam = camera_config
        self.gate_width_m = gate_width_m
        self.gate_height_m = gate_height_m
        self.alpha = alpha
        self._dist: Optional[float] = None
        self._bearing: Optional[float] = None

    def estimate(self, det: Dict[str, Any]) -> GatePoseEstimate:
        if not det.get("detected", False):
            return GatePoseEstimate(False, 0.0, 0.0, 0.0, 0.0, 0.0, float("inf"))

        dx = float(det["center_x"]) - self.cam.cx
        dy = float(det["center_y"]) - self.cam.cy
        w_px = max(1.0, float(det["gate_width_pixels"]))
        h_px = max(1.0, float(det["gate_height_pixels"]))

        dist_w = (self.cam.fx * self.gate_width_m) / w_px
        dist_h = (self.cam.fy * self.gate_height_m) / h_px
        raw_dist = 0.5 * (dist_w + dist_h)
        uncertainty = abs(dist_w - dist_h) * 0.5 + 0.05 * raw_dist
        raw_bearing = float(np.arctan2(dx, self.cam.fx))

        if self._dist is None:
            self._dist, self._bearing = raw_dist, raw_bearing
        else:
            self._dist = self.alpha * raw_dist + (1.0 - self.alpha) * self._dist
            self._bearing = self.alpha * raw_bearing + (1.0 - self.alpha) * self._bearing

        return GatePoseEstimate(
            valid=True,
            distance_m=round(self._dist, 3),
            bearing_rad=round(self._bearing, 4),
            horizontal_offset_norm=round(float(np.clip(dx / (self.cam.width * 0.5), -1.0, 1.0)), 4),
            vertical_offset_norm=round(float(np.clip(dy / (self.cam.height * 0.5), -1.0, 1.0)), 4),
            confidence=float(det.get("confidence", 0.0)),
            uncertainty_m=round(uncertainty, 3),
        )

    def reset(self) -> None:
        self._dist = None
        self._bearing = None
