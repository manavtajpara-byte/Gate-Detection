"""Unit tests for Phase 3: 8-thruster allocation and 6-DOF AUV physics."""

from pathlib import Path
import numpy as np

from control.thruster_allocator import ThrusterAllocator
from simulation.physics.auv_physics import AUVPhysics6DOF


def test_all_6_axes_direction() -> None:
    root = Path(__file__).resolve().parents[1]
    alloc = ThrusterAllocator()

    for axis in range(6):
        sim = AUVPhysics6DOF.from_yaml(root / "configuration" / "auv.yaml")
        wrench = np.zeros(6)
        wrench[axis] = 1.0
        cmds = alloc.allocate(wrench)
        for _ in range(10):
            sim.step(cmds, dt=0.05)

        if axis < 3:
            assert sim.state.vel_body[axis] > 0.0, f"Linear axis {axis} did not move +"
        else:
            assert sim.state.omega_body[axis - 3] > 0.0, f"Angular axis {axis} did not rotate +"
