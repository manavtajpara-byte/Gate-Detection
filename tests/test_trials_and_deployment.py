"""Tests for Phase 11 (randomized trials) & Phase 12 (Jetson/Pixhawk interfaces)."""

from pathlib import Path
import numpy as np

from control.mavlink_interface import PixhawkMAVLinkInterface
from diagnostics.trial_runner import run_batch_trials
from sensors.real_camera import RealCamera


def test_randomized_batch_trials(tmp_path: Path) -> None:
    report_file = tmp_path / "report.json"
    summary = run_batch_trials(num_trials=2, seed=42, report_path=report_file)
    assert summary["total_trials"] == 2
    assert report_file.exists()


def test_jetson_and_pixhawk_interfaces() -> None:
    mav = PixhawkMAVLinkInterface()
    assert mav.connect() is False  # Dry-run on Windows without Pixhawk attached
    assert mav.send_thruster_commands(np.zeros(8)) is False

    cam = RealCamera(device_index=99)
    ok, frame, _ = cam.get_frame()
    assert ok is False and frame is None
