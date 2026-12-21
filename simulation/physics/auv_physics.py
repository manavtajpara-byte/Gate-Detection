"""6-DOF underwater AUV rigid-body physics (mass, buoyancy, gravity, added mass, drag)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import numpy as np
import yaml

from control.thruster_allocator import ThrusterAllocator


G_ACCEL = 9.80665


@dataclass
class AUVState:
    """6-DOF vehicle state in world/body frames."""

    pos: np.ndarray = field(default_factory=lambda: np.array([-5.0, 0.0, -1.2], dtype=np.float64))
    rpy: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    vel_body: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    omega_body: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def to_dict(self) -> Dict:
        return {
            "pos": [round(float(x), 4) for x in self.pos],
            "rpy": [round(float(x), 4) for x in self.rpy],
            "vel_body": [round(float(x), 4) for x in self.vel_body],
            "omega_body": [round(float(x), 4) for x in self.omega_body],
        }


class AUVPhysics6DOF:
    """Configurable 6-DOF underwater AUV dynamics engine."""

    def __init__(
        self,
        mass_kg: float = 15.0,
        buoyancy_volume_m3: float = 0.015,
        fluid_density_kg_m3: float = 1000.0,
        inertia_diag: tuple[float, float, float] = (0.35, 0.45, 0.50),
        added_mass_diag: tuple[float, float, float] = (5.0, 8.0, 10.0),
        max_thrust_n: float = 25.0,
        start_pos: tuple[float, float, float] = (-5.0, 0.0, -1.2),
        current_world_mps: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.mass = mass_kg
        self.buoyancy_volume = buoyancy_volume_m3
        self.fluid_density = fluid_density_kg_m3
        self.inertia = np.array(inertia_diag, dtype=np.float64)
        self.added_mass = np.array(added_mass_diag, dtype=np.float64)
        self.allocator = ThrusterAllocator(max_thrust_n=max_thrust_n)
        self.current_world = np.array(current_world_mps, dtype=np.float64)
        self.state = AUVState(pos=np.array(start_pos, dtype=np.float64))

        # Provisional linear and quadratic hydrodynamic drag
        self.lin_drag_f = np.array([4.0, 6.0, 8.0], dtype=np.float64)
        self.quad_drag_f = np.array([12.0, 18.0, 22.0], dtype=np.float64)
        self.lin_drag_m = np.array([0.8, 0.8, 0.8], dtype=np.float64)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AUVPhysics6DOF":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        v = data["vehicle"]
        t = data["thrusters"]
        return cls(
            mass_kg=float(v["mass_kg"]),
            buoyancy_volume_m3=float(v["buoyancy_volume_m3"]),
            fluid_density_kg_m3=float(v["fluid_density_kg_m3"]),
            inertia_diag=tuple(v["inertia_diag_kg_m2"]),
            added_mass_diag=tuple(v["added_mass_diag"]),
            max_thrust_n=float(t["max_thrust_n"]),
            start_pos=tuple(v["start_pose"]["position"]),
        )

    def reset(self, pos: tuple[float, float, float] = (-5.0, 0.0, -1.2), yaw: float = 0.0) -> None:
        self.state = AUVState(
            pos=np.array(pos, dtype=np.float64),
            rpy=np.array([0.0, 0.0, yaw], dtype=np.float64),
        )

    def step(self, thruster_cmds: np.ndarray, dt: float) -> AUVState:
        """Advance 6-DOF state by dt seconds given 8 thruster commands in [-1, 1]."""
        wrench = self.allocator.net_wrench(thruster_cmds)
        forces = wrench[:3] * (4.0 * self.allocator.max_thrust_n)
        moments = wrench[3:] * (2.0 * self.allocator.max_thrust_n * 0.25)

        # Net buoyancy + gravity along world Z (+Z up)
        net_buoy_z = (self.fluid_density * self.buoyancy_volume - self.mass) * G_ACCEL
        forces[2] += net_buoy_z

        v = self.state.vel_body
        w = self.state.omega_body

        drag_f = self.lin_drag_f * v + self.quad_drag_f * v * np.abs(v)
        drag_m = self.lin_drag_m * w

        eff_mass = self.mass + self.added_mass
        acc_body = (forces - drag_f) / eff_mass
        alpha_body = (moments - drag_m) / self.inertia

        self.state.vel_body = v + acc_body * dt
        self.state.omega_body = w + alpha_body * dt

        yaw = float(self.state.rpy[2])
        cy, sy = np.cos(yaw), np.sin(yaw)
        r_z = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        vel_world = r_z @ self.state.vel_body + self.current_world

        self.state.pos = self.state.pos + vel_world * dt
        # Clamp within water surface Z <= 0.0
        if self.state.pos[2] > -0.05:
            self.state.pos[2] = -0.05
            self.state.vel_body[2] = min(0.0, self.state.vel_body[2])

        self.state.rpy = self.state.rpy + self.state.omega_body * dt
        self.state.rpy[2] = float(np.arctan2(np.sin(self.state.rpy[2]), np.cos(self.state.rpy[2])))
        return self.state
