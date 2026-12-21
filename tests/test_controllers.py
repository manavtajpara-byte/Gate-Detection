"""Unit tests for Phase 7: PID controller and SafetyController."""

import numpy as np

from control.pid_controller import PIDController, PIDGains
from control.safety_controller import SafetyController


def test_pid_and_safety() -> None:
    pid = PIDController(PIDGains(kp=2.0, ki=0.2, kd=0.1, max_output=1.0, deadband=0.05))
    assert pid.update(0.01, 0.1) == 0.0
    assert pid.update(10.0, 0.1) == 1.0

    sc = SafetyController()
    sc.trigger_emergency_stop()
    cmds, ok, reason = sc.check_and_clamp(np.ones(8), depth_m=1.0, roll_rad=0.0, pitch_rad=0.0)
    assert ok is False and reason == "EMERGENCY_STOP" and np.all(cmds == 0.0)
