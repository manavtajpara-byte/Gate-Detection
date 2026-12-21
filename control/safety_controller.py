"""Safety supervisor enforcing emergency stop, depth, attitude, and thruster limits."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SafetyLimits:
    max_depth_m: float = 2.4
    max_roll_rad: float = 0.5
    max_pitch_rad: float = 0.5
    max_thruster_cmd: float = 1.0


class SafetyController:
    def __init__(self, limits: SafetyLimits | None = None) -> None:
        self.limits = limits or SafetyLimits()
        self.emergency_stop = False

    def trigger_emergency_stop(self) -> None:
        self.emergency_stop = True

    def clear_emergency_stop(self) -> None:
        self.emergency_stop = False

    def check_and_clamp(
        self,
        thrusters: np.ndarray,
        depth_m: float,
        roll_rad: float,
        pitch_rad: float,
    ) -> tuple[np.ndarray, bool, str]:
        if self.emergency_stop:
            return np.zeros(8, dtype=np.float64), False, "EMERGENCY_STOP"
        if depth_m > self.limits.max_depth_m:
            return np.zeros(8, dtype=np.float64), False, "MAX_DEPTH_EXCEEDED"
        if abs(roll_rad) > self.limits.max_roll_rad or abs(pitch_rad) > self.limits.max_pitch_rad:
            return np.zeros(8, dtype=np.float64), False, "MAX_ATTITUDE_EXCEEDED"
        return np.clip(thrusters, -self.limits.max_thruster_cmd, self.limits.max_thruster_cmd), True, "OK"
