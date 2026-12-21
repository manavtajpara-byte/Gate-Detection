"""Unit tests for Phase 6: Gate position and bearing estimation."""

import numpy as np

from perception.gate_detector import GateDetector
from perception.gate_geometry import GateGeometryEstimator
from sensors.virtual_camera import CameraConfig, VirtualCamera
from simulation.worlds.pool_world import PoolWorld


def test_pose_estimate_matches_world_geometry() -> None:
    world = PoolWorld()
    cam_cfg = CameraConfig(noise_std=0.0, turbidity=0.05)
    cam = VirtualCamera(cam_cfg)
    # AUV at x=-3.0, camera offset +0.26 -> x=-2.74; gate at x=3.0 -> true dist = 5.74 m
    frame, ts = cam.render_from_world(world, np.array([-3.0, 0.0, -1.2]), 0.0)
    det = GateDetector().detect(frame, ts)
    pose = GateGeometryEstimator(cam_cfg).estimate(det)

    assert pose.valid is True
    assert abs(pose.distance_m - 5.74) < 0.7
    assert abs(pose.bearing_rad) < 0.05
