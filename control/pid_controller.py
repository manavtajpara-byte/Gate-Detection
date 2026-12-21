"""PID controller with anti-windup, output saturation, and deadband."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PIDGains:
    kp: float = 1.0
    ki: float = 0.0
    kd: float = 0.0
    max_output: float = 1.0
    deadband: float = 0.0
    integral_limit: float = 1.0


class PIDController:
    def __init__(self, gains: PIDGains) -> None:
        self.gains = gains
        self._integral = 0.0
        self._prev_error = 0.0
        self._init = False

    def update(self, error: float, dt: float) -> float:
        if dt <= 0.0:
            return 0.0
        if abs(error) < self.gains.deadband:
            error = 0.0

        self._integral = max(
            -self.gains.integral_limit,
            min(self.gains.integral_limit, self._integral + error * dt),
        )
        d_err = 0.0 if not self._init else (error - self._prev_error) / dt
        self._init = True
        self._prev_error = error

        out = self.gains.kp * error + self.gains.ki * self._integral + self.gains.kd * d_err
        return max(-self.gains.max_output, min(self.gains.max_output, out))

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = 0.0
        self._init = False
