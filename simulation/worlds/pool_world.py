"""Configurable swimming-pool world (visual environment separated from physics)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import yaml

from simulation.models.gate_model import GateModel


@dataclass
class EnvironmentParams:
    """Visual/environmental settings (do not alter rigid-body inertia)."""

    visibility_m: float = 12.0
    turbidity: float = 0.12
    lighting: float = 1.0
    water_color_rgb: Tuple[int, int, int] = (20, 65, 95)
    current_world_mps: Tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class PoolWorld:
    """Provisional swimming-pool arena for SAUVC 2027 gate qualification."""

    length_m: float = 25.0
    width_m: float = 15.0
    depth_m: float = 2.5
    start_position: Tuple[float, float, float] = (-5.0, 0.0, -1.2)
    return_position: Tuple[float, float, float] = (-5.0, 0.0, -1.2)
    return_tolerance_m: float = 0.8
    environment: EnvironmentParams = field(default_factory=EnvironmentParams)
    gate: GateModel = field(default_factory=GateModel)

    @classmethod
    def from_yaml(cls, sim_yaml: str | Path, gate_yaml: str | Path | None = None) -> "PoolWorld":
        with open(sim_yaml, "r", encoding="utf-8") as f:
            s = yaml.safe_load(f)["simulation"]
        pool = s.get("pool", {})
        env = s.get("environment", {})
        gate = GateModel.from_yaml(gate_yaml) if gate_yaml else GateModel()
        return cls(
            length_m=float(pool.get("length_m", 25.0)),
            width_m=float(pool.get("width_m", 15.0)),
            depth_m=float(pool.get("depth_m", 2.5)),
            start_position=tuple(s.get("start_position", [-5.0, 0.0, -1.2])),
            return_position=tuple(s.get("return_position", [-5.0, 0.0, -1.2])),
            return_tolerance_m=float(s.get("return_tolerance_m", 0.8)),
            environment=EnvironmentParams(
                visibility_m=float(env.get("visibility_m", 12.0)),
                turbidity=float(env.get("turbidity", 0.12)),
                lighting=float(env.get("lighting", 1.0)),
                water_color_rgb=tuple(env.get("water_color_rgb", [20, 65, 95])),
                current_world_mps=tuple(env.get("current_world_mps", [0.0, 0.0, 0.0])),
            ),
            gate=gate,
        )

    def is_within_pool(self, pos: np.ndarray, margin: float = 0.3) -> bool:
        """Return True if pos (x, y, z) is inside pool walls, floor, and surface."""
        hx = self.length_m / 2.0 - margin
        hy = self.width_m / 2.0 - margin
        return bool(
            -hx <= pos[0] <= hx
            and -hy <= pos[1] <= hy
            and (-self.depth_m + margin) <= pos[2] <= -0.05
        )

    def to_dict(self) -> Dict:
        return {
            "length_m": self.length_m,
            "width_m": self.width_m,
            "depth_m": self.depth_m,
            "start_position": list(self.start_position),
            "return_position": list(self.return_position),
            "gate": self.gate.to_dict(),
            "environment": {
                "visibility_m": self.environment.visibility_m,
                "turbidity": self.environment.turbidity,
                "lighting": self.environment.lighting,
                "water_color_rgb": list(self.environment.water_color_rgb),
                "current_world_mps": list(self.environment.current_world_mps),
            },
        }
