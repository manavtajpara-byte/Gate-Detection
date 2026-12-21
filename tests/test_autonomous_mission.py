"""Closed-loop end-to-end test for Phase 8 & 9: Gate traversal, 180° turn, and return."""

from control.safety_controller import SafetyController
from control.thruster_allocator import ThrusterAllocator
from navigation.mission_manager import MissionManager, MissionState
from perception.detection_tracker import DetectionTracker
from perception.gate_detector import GateDetector
from perception.gate_geometry import GateGeometryEstimator
from sensors.virtual_camera import CameraConfig, VirtualCamera
from simulation.physics.auv_physics import AUVPhysics6DOF
from simulation.worlds.pool_world import PoolWorld


def test_full_gate_traversal_and_return() -> None:
    world = PoolWorld()
    world.gate.position = (1.5, 0.0, -1.2)
    cam_cfg = CameraConfig(noise_std=1.0, turbidity=0.05)
    cam = VirtualCamera(cam_cfg)
    detector = GateDetector()
    tracker = DetectionTracker(alpha=0.6, enter_threshold=0.35, exit_threshold=0.20)
    geom = GateGeometryEstimator(cam_cfg)
    alloc = ThrusterAllocator()
    safety = SafetyController()
    sim = AUVPhysics6DOF(start_pos=(-5.0, 0.0, -1.2))
    mission = MissionManager(start_pos=(-5.0, 0.0, -1.2), state_timeout_s=60.0)

    dt = 0.1
    for _ in range(1200):
        frame, ts = cam.render_from_world(world, sim.state.pos, float(sim.state.rpy[2]))
        pose = geom.estimate(tracker.update(detector.detect(frame, ts)))
        out = mission.step(dt, pose, sim.state.pos, float(sim.state.rpy[2]), float(sim.state.vel_body[0]))
        cmds, ok, _ = safety.check_and_clamp(
            alloc.allocate(out.wrench_6dof),
            depth_m=-float(sim.state.pos[2]),
            roll_rad=float(sim.state.rpy[0]),
            pitch_rad=float(sim.state.rpy[1]),
        )
        assert ok is True
        sim.step(cmds, dt)
        if mission.state == MissionState.MISSION_COMPLETE:
            break

    assert mission.state == MissionState.MISSION_COMPLETE
    assert out.crossing_count == 2
