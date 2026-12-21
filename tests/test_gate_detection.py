"""Unit tests for Phase 5: Gate detection, tracking, and synthetic dataset generation."""

from pathlib import Path
import numpy as np

from dataset.generator.generate_dataset import generate_dataset
from perception.detection_tracker import DetectionTracker
from perception.gate_detector import GateDetector
from sensors.virtual_camera import CameraConfig, VirtualCamera
from simulation.worlds.pool_world import PoolWorld


def test_detector_and_tracker() -> None:
    world = PoolWorld()
    cam = VirtualCamera(CameraConfig(noise_std=1.0, turbidity=0.05))
    frame, ts = cam.render_from_world(world, np.array([-3.0, 0.0, -1.2]), 0.0)
    det = GateDetector().detect(frame, ts)
    assert det["detected"] is True
    assert 270 <= det["center_x"] <= 370
    assert 190 <= det["center_y"] <= 290

    tracker = DetectionTracker(alpha=0.6, enter_threshold=0.4)
    out1 = tracker.update(det)
    out2 = tracker.update(det)
    assert out2["confidence"] >= out1["confidence"]


def test_dataset_generator(tmp_path: Path) -> None:
    counts = generate_dataset(tmp_path, num_samples=8, seed=7)
    assert sum(counts.values()) == 8
