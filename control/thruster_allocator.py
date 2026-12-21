"""8-Thruster allocation using the requested preliminary command sign matrix."""

from __future__ import annotations

import numpy as np


# Preliminary 6-DOF x 8-Thruster command sign matrix (T1..T8)
SIGN_MATRIX = np.array(
    [
        [ 1,  1,  1,  1, -1, -1, -1, -1],  # Surge (+X)
        [-1,  1,  1, -1, -1,  1,  1, -1],  # Sway  (+Y)
        [-1, -1,  1,  1, -1, -1,  1,  1],  # Heave (+Z)
        [-1,  1, -1,  1, -1,  1, -1,  1],  # Roll
        [-1, -1,  1,  1,  1,  1, -1, -1],  # Pitch
        [-1,  1,  1, -1,  1, -1, -1,  1],  # Yaw
    ],
    dtype=np.float64,
)


class ThrusterAllocator:
    """Maps normalized 6-DOF body wrench commands to 8 thruster commands in [-1, 1]."""

    def __init__(self, max_thrust_n: float = 25.0) -> None:
        self.max_thrust_n = max_thrust_n
        self.sign_matrix = SIGN_MATRIX

    def allocate(self, wrench_6dof: np.ndarray) -> np.ndarray:
        """Convert [surge, sway, heave, roll, pitch, yaw] to T1..T8 commands."""
        w = np.asarray(wrench_6dof, dtype=np.float64).reshape(6)
        raw = self.sign_matrix.T @ w
        peak = float(np.max(np.abs(raw)))
        if peak > 1.0:
            raw = raw / peak
        return np.clip(raw, -1.0, 1.0)

    def net_wrench(self, thruster_cmds: np.ndarray) -> np.ndarray:
        """Compute resulting normalized 6-DOF wrench from T1..T8 commands."""
        t = np.asarray(thruster_cmds, dtype=np.float64).reshape(8)
        return (self.sign_matrix @ t) / 8.0
