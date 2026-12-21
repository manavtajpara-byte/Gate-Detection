"""Automated randomized qualification trial runner (Phase 11)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from control.safety_controller import SafetyController
from control.thruster_allocator import ThrusterAllocator
from diagnostics.navigation_metrics import TrialReport, save_report
from navigation.mission_manager import MissionManager, MissionState
from perception.detection_tracker import DetectionTracker
from perception.gate_detector import GateDetector
from perception.gate_geometry import GateGeometryEstimator
from sensors.virtual_camera import CameraConfig, VirtualCamera
from simulation.physics.auv_physics import AUVPhysics6DOF
from simulation.worlds.pool_world import PoolWorld


def run_single_trial(trial_id: int, seed: int) -> TrialReport:
    """Run one randomized qualification trial."""
    rng = np.random.default_rng(seed + trial_id)
    world = PoolWorld()
    world.gate.position = (
        float(rng.uniform(1.0, 2.5)),
        float(rng.uniform(-0.6, 0.6)),
        float(rng.uniform(-1.3, -1.05)),
    )
    world.gate.yaw_rad = float(rng.uniform(-0.2, 0.2))
    world.environment.lighting = float(rng.uniform(0.75, 1.2))

    cam_cfg = CameraConfig(
        noise_std=float(rng.uniform(0.5, 2.5)),
        turbidity=float(rng.uniform(0.03, 0.15)),
    )
    cam = VirtualCamera(cam_cfg)
    detector = GateDetector()
    tracker = DetectionTracker(alpha=0.6, enter_threshold=0.35, exit_threshold=0.20)
    geom = GateGeometryEstimator(cam_cfg)
    alloc = ThrusterAllocator()
    safety = SafetyController()

    start_pos = (-5.0, float(rng.uniform(-0.4, 0.4)), -1.2)
    sim = AUVPhysics6DOF(start_pos=start_pos)
    sim.state.rpy[2] = float(rng.uniform(-0.15, 0.15))
    mission = MissionManager(start_pos=start_pos, state_timeout_s=60.0)

    dt = 0.1
    crossings = 0
    for _ in range(1200):
        frame, ts = cam.render_from_world(world, sim.state.pos, float(sim.state.rpy[2]))
        pose = geom.estimate(tracker.update(detector.detect(frame, ts)))
        out = mission.step(dt, pose, sim.state.pos, float(sim.state.rpy[2]), float(sim.state.vel_body[0]))
        crossings = out.crossing_count
        cmds, ok, _ = safety.check_and_clamp(
            alloc.allocate(out.wrench_6dof),
            depth_m=-float(sim.state.pos[2]),
            roll_rad=float(sim.state.rpy[0]),
            pitch_rad=float(sim.state.rpy[1]),
        )
        if not ok:
            break
        sim.step(cmds, dt)
        if mission.state in (MissionState.MISSION_COMPLETE, MissionState.FAILED):
            break

    return TrialReport(
        trial_id=trial_id,
        success=(mission.state == MissionState.MISSION_COMPLETE and crossings == 2),
        time_taken_s=out.total_time_s,
        crossings_completed=crossings,
        final_state=mission.state.value,
    )


def run_batch_trials(num_trials: int = 100, seed: int = 42, report_path: str | Path = "diagnostics/trial_report.json") -> dict:
    """Run N randomized trials and save JSON summary."""
    reports: List[TrialReport] = [run_single_trial(i, seed) for i in range(num_trials)]
    return save_report(reports, report_path)


if __name__ == "__main__":
    summary = run_batch_trials(num_trials=100)
    print(f"Completed {summary['total_trials']} trials | Success rate: {summary['success_rate']*100:.1f}%")
