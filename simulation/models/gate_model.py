"""Configurable underwater qualification gate model (provisional dimensions)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import yaml


@dataclass
class GateModel:
    """3D underwater gate with configurable provisional geometry and pose.

    Local frame: gate plane lies in Y-Z; normal points along +X.
    """

    width_m: float = 1.50
    height_m: float = 1.20
    frame_thickness_m: float = 0.08
    color_rgb: Tuple[int, int, int] = (255, 102, 13)
    position: Tuple[float, float, float] = (3.0, 0.0, -1.2)
    yaw_rad: float = 0.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GateModel":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)["gate"]
        pose = data.get("default_pose", {})
        return cls(
            width_m=float(data.get("width_m", 1.50)),
            height_m=float(data.get("height_m", 1.20)),
            frame_thickness_m=float(data.get("frame_thickness_m", 0.08)),
            color_rgb=tuple(data.get("color_rgb", [255, 102, 13])),
            position=(
                float(pose.get("x", 3.0)),
                float(pose.get("y", 0.0)),
                float(pose.get("z", -1.2)),
            ),
            yaw_rad=float(pose.get("yaw_rad", 0.0)),
        )

    def local_keypoints(self) -> np.ndarray:
        """Return 4x3 corner keypoints: [LB, LT, RT, RB] in gate-local frame."""
        hw = self.width_m / 2.0
        hh = self.height_m / 2.0
        return np.array(
            [
                [0.0, hw, -hh],
                [0.0, hw, hh],
                [0.0, -hw, hh],
                [0.0, -hw, -hh],
            ],
            dtype=np.float64,
        )

    def world_keypoints(self) -> np.ndarray:
        """Transform gate corner keypoints to world frame."""
        c, s = np.cos(self.yaw_rad), np.sin(self.yaw_rad)
        r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return (r @ self.local_keypoints().T).T + np.array(self.position, dtype=np.float64)

    def is_point_inside_opening(self, point_world: np.ndarray, margin: float = 0.15) -> bool:
        """Return True if a 3D world point lies safely within the gate opening plane."""
        rel = np.asarray(point_world, dtype=np.float64) - np.array(self.position, dtype=np.float64)
        c, s = np.cos(-self.yaw_rad), np.sin(-self.yaw_rad)
        r_inv = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        local = r_inv @ rel
        half_w = max(0.0, self.width_m / 2.0 - margin)
        half_h = max(0.0, self.height_m / 2.0 - margin)
        return bool(abs(local[0]) < 0.25 and abs(local[1]) <= half_w and abs(local[2]) <= half_h)

    def randomize_pose(
        self,
        rng: np.random.Generator,
        x_range: Tuple[float, float] = (1.5, 5.0),
        y_range: Tuple[float, float] = (-2.0, 2.0),
        z_range: Tuple[float, float] = (-1.4, -0.9),
        yaw_range: Tuple[float, float] = (-0.45, 0.45),
    ) -> None:
        self.position = (
            float(rng.uniform(*x_range)),
            float(rng.uniform(*y_range)),
            float(rng.uniform(*z_range)),
        )
        self.yaw_rad = float(rng.uniform(*yaw_range))

    def to_dict(self) -> Dict:
        return {
            "width_m": self.width_m,
            "height_m": self.height_m,
            "frame_thickness_m": self.frame_thickness_m,
            "color_rgb": list(self.color_rgb),
            "position": list(self.position),
            "yaw_rad": self.yaw_rad,
        }
