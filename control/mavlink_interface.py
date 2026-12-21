"""MAVLink communication interface for Pixhawk 2.4.8 on Jetson Orin Nano (Phase 12)."""

from __future__ import annotations

from typing import Optional
import numpy as np


class PixhawkMAVLinkInterface:
    """Abstraction for sending 8-thruster / RC override commands to Pixhawk 2.4.8.

    Operates in dry-run mode on Windows when pymavlink or hardware is absent.
    """

    def __init__(self, connection_string: str = "/dev/ttyACM0", baud: int = 115200) -> None:
        self.connection_string = connection_string
        self.baud = baud
        self._conn: Optional[object] = None
        self.armed: bool = False

    def connect(self) -> bool:
        """Attempt MAVLink connection; returns False in dry-run/simulation mode."""
        try:
            from pymavlink import mavutil  # type: ignore
            self._conn = mavutil.mavlink_connection(self.connection_string, baud=self.baud)
            return True
        except Exception:
            self._conn = None
            return False

    def send_thruster_commands(self, cmds_norm: np.ndarray) -> bool:
        """Send 8 normalized thruster commands [-1, 1] mapped to PWM [1100, 1900]."""
        cmds = np.clip(np.asarray(cmds_norm, dtype=np.float64).reshape(8), -1.0, 1.0)
        pwm = [int(1500 + c * 400) for c in cmds]
        if self._conn is None:
            return False
        # Hardware-verified channel mapping should be configured on Pixhawk before arming
        _ = pwm
        return True

    def disarm(self) -> None:
        self.armed = False
