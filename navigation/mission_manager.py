"""Explicit autonomous mission state machine for SAUVC 2027 qualification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from control.pid_controller import PIDController, PIDGains
from perception.gate_geometry import GatePoseEstimate


class MissionState(str, Enum):
    INITIALISE = "INITIALISE"
    SEARCH_GATE = "SEARCH_GATE"
    GATE_DETECTED = "GATE_DETECTED"
    ESTIMATE_GATE_POSE = "ESTIMATE_GATE_POSE"
    ALIGN_GATE = "ALIGN_GATE"
    APPROACH_GATE = "APPROACH_GATE"
    FINAL_ALIGNMENT = "FINAL_ALIGNMENT"
    PASS_GATE = "PASS_GATE"
    VERIFY_CROSSING = "VERIFY_CROSSING"
    TURN_180 = "TURN_180"
    REACQUIRE_GATE = "REACQUIRE_GATE"
    ALIGN_RETURN = "ALIGN_RETURN"
    PASS_GATE_RETURN = "PASS_GATE_RETURN"
    VERIFY_RETURN = "VERIFY_RETURN"
    RETURN_TO_START = "RETURN_TO_START"
    MISSION_COMPLETE = "MISSION_COMPLETE"
    FAILED = "FAILED"


@dataclass
class MissionOutput:
    state: MissionState
    wrench_6dof: np.ndarray
    crossing_count: int
    total_time_s: float


def _wrap(rad: float) -> float:
    return float(np.arctan2(np.sin(rad), np.cos(rad)))


class MissionManager:
    """Simulation-agnostic autonomous mission state machine."""

    def __init__(
        self,
        start_pos: tuple[float, float, float] = (-5.0, 0.0, -1.2),
        state_timeout_s: float = 60.0,
    ) -> None:
        self.start_pos = np.array(start_pos, dtype=np.float64)
        self.state_timeout_s = state_timeout_s
        self.state = MissionState.INITIALISE
        self._state_t = 0.0
        self._total_t = 0.0
        self._crossings = 0
        self._target_yaw: Optional[float] = None
        self._trav_dist = 0.0
        self.yaw_pid = PIDController(PIDGains(kp=1.2, ki=0.02, kd=0.25, max_output=0.6))
        self.sway_pid = PIDController(PIDGains(kp=0.8, ki=0.0, kd=0.15, max_output=0.4))
        self.heave_pid = PIDController(PIDGains(kp=1.2, ki=0.04, kd=0.2, max_output=0.5))

    def step(
        self,
        dt: float,
        pose: GatePoseEstimate,
        est_pos: np.ndarray,
        est_yaw: float,
        est_vel_x: float,
    ) -> MissionOutput:
        self._state_t += dt
        self._total_t += dt
        w = np.zeros(6, dtype=np.float64)

        if self._state_t > self.state_timeout_s and self.state not in (
            MissionState.MISSION_COMPLETE,
            MissionState.FAILED,
        ):
            self._go(MissionState.FAILED)

        if self.state == MissionState.INITIALISE:
            if self._state_t >= 0.2:
                self._go(MissionState.SEARCH_GATE)

        elif self.state == MissionState.SEARCH_GATE:
            w[5] = 0.25
            if pose.valid and pose.confidence >= 0.40:
                self._go(MissionState.GATE_DETECTED)

        elif self.state == MissionState.GATE_DETECTED:
            self._go(MissionState.ESTIMATE_GATE_POSE if pose.valid else MissionState.SEARCH_GATE)

        elif self.state == MissionState.ESTIMATE_GATE_POSE:
            self._go(MissionState.ALIGN_GATE if (pose.valid and pose.distance_m > 0.0) else MissionState.SEARCH_GATE)

        elif self.state in (MissionState.ALIGN_GATE, MissionState.ALIGN_RETURN):
            if not pose.valid:
                w[5] = 0.15
            else:
                w[5] = self.yaw_pid.update(-pose.bearing_rad, dt)
                w[1] = self.sway_pid.update(-pose.horizontal_offset_norm, dt)
                w[2] = self.heave_pid.update(-pose.vertical_offset_norm, dt)
                if abs(pose.horizontal_offset_norm) < 0.14 and abs(pose.bearing_rad) < 0.14:
                    self._trav_dist = 0.0
                    self._go(
                        MissionState.APPROACH_GATE
                        if self.state == MissionState.ALIGN_GATE
                        else MissionState.PASS_GATE_RETURN
                    )

        elif self.state == MissionState.APPROACH_GATE:
            if not pose.valid:
                self._go(MissionState.SEARCH_GATE)
            else:
                w[0] = 0.40
                w[5] = self.yaw_pid.update(-pose.bearing_rad, dt)
                w[2] = self.heave_pid.update(-pose.vertical_offset_norm, dt)
                if pose.distance_m <= 2.2:
                    self._go(MissionState.FINAL_ALIGNMENT)

        elif self.state == MissionState.FINAL_ALIGNMENT:
            if not pose.valid or abs(pose.horizontal_offset_norm) < 0.16:
                self._trav_dist = 0.0
                self._go(MissionState.PASS_GATE)
            else:
                w[5] = self.yaw_pid.update(-pose.bearing_rad, dt)

        elif self.state in (MissionState.PASS_GATE, MissionState.PASS_GATE_RETURN):
            w[0] = 0.55
            if pose.valid:
                w[5] = self.yaw_pid.update(-pose.bearing_rad, dt)
            self._trav_dist += max(0.0, est_vel_x) * dt
            if self._trav_dist >= 3.2:
                self._go(
                    MissionState.VERIFY_CROSSING
                    if self.state == MissionState.PASS_GATE
                    else MissionState.VERIFY_RETURN
                )

        elif self.state == MissionState.VERIFY_CROSSING:
            self._crossings += 1
            self._target_yaw = _wrap(est_yaw + np.pi)
            self._go(MissionState.TURN_180)

        elif self.state == MissionState.TURN_180:
            err = _wrap((self._target_yaw or 0.0) - est_yaw)
            w[5] = self.yaw_pid.update(err, dt)
            if abs(err) < 0.14:
                self._go(MissionState.REACQUIRE_GATE)

        elif self.state == MissionState.REACQUIRE_GATE:
            w[5] = 0.20
            if pose.valid and pose.confidence >= 0.35:
                self._go(MissionState.ALIGN_RETURN)

        elif self.state == MissionState.VERIFY_RETURN:
            self._crossings += 1
            self._go(MissionState.RETURN_TO_START)

        elif self.state == MissionState.RETURN_TO_START:
            delta = self.start_pos - est_pos
            if float(np.linalg.norm(delta[:2])) < 0.8:
                self._go(MissionState.MISSION_COMPLETE)
            else:
                yaw_err = _wrap(float(np.arctan2(delta[1], delta[0])) - est_yaw)
                w[5] = self.yaw_pid.update(yaw_err, dt)
                w[0] = 0.45 if abs(yaw_err) < 0.5 else 0.0

        return MissionOutput(self.state, w, self._crossings, round(self._total_t, 2))

    def _go(self, next_state: MissionState) -> None:
        self.state = next_state
        self._state_t = 0.0
        self.yaw_pid.reset()
        self.sway_pid.reset()
        self.heave_pid.reset()
