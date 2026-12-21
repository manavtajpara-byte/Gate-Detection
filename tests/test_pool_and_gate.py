"""Unit tests for Phase 2: PoolWorld and GateModel."""

from pathlib import Path
import numpy as np

from simulation.models.gate_model import GateModel
from simulation.worlds.pool_world import PoolWorld


def test_pool_world_and_gate_from_yaml() -> None:
    root = Path(__file__).resolve().parents[1]
    world = PoolWorld.from_yaml(
        root / "configuration" / "simulation.yaml",
        root / "configuration" / "gate.yaml",
    )
    assert world.length_m == 25.0
    assert world.width_m == 15.0
    assert world.depth_m == 2.5
    assert world.is_within_pool(np.array([-5.0, 0.0, -1.2])) is True
    assert world.is_within_pool(np.array([20.0, 0.0, -1.2])) is False


def test_gate_keypoints_and_opening_check() -> None:
    gate = GateModel(width_m=1.5, height_m=1.2, position=(3.0, 0.0, -1.2), yaw_rad=0.0)
    kpts = gate.world_keypoints()
    assert kpts.shape == (4, 3)
    assert gate.is_point_inside_opening(np.array([3.0, 0.0, -1.2])) is True
    assert gate.is_point_inside_opening(np.array([3.0, 2.0, -1.2])) is False
