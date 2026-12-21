"""Unit tests for Phase 4: VirtualCamera."""

from pathlib import Path
import numpy as np

from sensors.virtual_camera import CameraConfig, VirtualCamera
from simulation.worlds.pool_world import PoolWorld


def test_virtual_camera_render_from_world() -> None:
    root = Path(__file__).resolve().parents[1]
    world = PoolWorld.from_yaml(
        root / "configuration" / "simulation.yaml",
        root / "configuration" / "gate.yaml",
    )
    cfg = CameraConfig.from_yaml(root / "configuration" / "camera.yaml")
    cam = VirtualCamera(cfg)

    frame, ts = cam.render_from_world(world, np.array([-5.0, 0.0, -1.2]), 0.0)
    assert frame.shape == (480, 640, 3)
    assert frame.dtype == np.uint8
    assert ts > 0.0

    ok, cached, cached_ts = cam.get_frame()
    assert ok is True and cached is not None and cached_ts == ts
