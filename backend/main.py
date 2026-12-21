"""FastAPI + WebSocket backend running the live 6-DOF closed-loop AUV simulation."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from control.safety_controller import SafetyController
from control.thruster_allocator import ThrusterAllocator
from navigation.mission_manager import MissionManager, MissionState
from perception.detection_tracker import DetectionTracker
from perception.gate_detector import GateDetector
from perception.gate_geometry import GateGeometryEstimator
from sensors.virtual_camera import CameraConfig, VirtualCamera
from simulation.physics.auv_physics import AUVPhysics6DOF
from simulation.worlds.pool_world import PoolWorld

app = FastAPI(title="SAUVC 2027 Windows Virtual AUV Lab")


class LiveLabSimulation:
    def __init__(self) -> None:
        self.running = False
        self.mode = "AUTONOMOUS"
        self.dt = 0.1
        self.reset()

    def reset(self) -> None:
        self.world = PoolWorld()
        self.world.gate.position = (1.5, 0.0, -1.2)
        self.cam_cfg = CameraConfig(noise_std=1.5, turbidity=0.08)
        self.cam = VirtualCamera(self.cam_cfg)
        self.detector = GateDetector()
        self.tracker = DetectionTracker(alpha=0.6, enter_threshold=0.35, exit_threshold=0.20)
        self.geom = GateGeometryEstimator(self.cam_cfg)
        self.alloc = ThrusterAllocator()
        self.safety = SafetyController()
        self.sim = AUVPhysics6DOF(start_pos=(-5.0, 0.0, -1.2))
        self.mission = MissionManager(start_pos=(-5.0, 0.0, -1.2), state_timeout_s=60.0)
        self.thrusters = np.zeros(8, dtype=np.float64)
        self.last_pose_dist = 0.0
        self.last_conf = 0.0
        self.last_frame_b64 = ""
        self.path: List[List[float]] = [[-5.0, 0.0, -1.2]]
        self.crossings = 0

    def step_once(self) -> None:
        frame, ts = self.cam.render_from_world(self.world, self.sim.state.pos, float(self.sim.state.rpy[2]))
        raw_det = self.detector.detect(frame, ts)
        filt_det = self.tracker.update(raw_det)
        pose = self.geom.estimate(filt_det)

        if self.mode == "AUTONOMOUS" and self.running:
            out = self.mission.step(
                self.dt, pose, self.sim.state.pos, float(self.sim.state.rpy[2]), float(self.sim.state.vel_body[0])
            )
            self.crossings = out.crossing_count
            cmds, ok, _ = self.safety.check_and_clamp(
                self.alloc.allocate(out.wrench_6dof),
                depth_m=-float(self.sim.state.pos[2]),
                roll_rad=float(self.sim.state.rpy[0]),
                pitch_rad=float(self.sim.state.rpy[1]),
            )
            self.thrusters = cmds if ok else np.zeros(8)
            self.sim.step(self.thrusters, self.dt)
            p = [round(float(x), 3) for x in self.sim.state.pos]
            if len(self.path) == 0 or np.linalg.norm(np.array(p) - np.array(self.path[-1])) > 0.12:
                self.path.append(p)
                if len(self.path) > 300:
                    self.path.pop(0)
            if self.mission.state in (MissionState.MISSION_COMPLETE, MissionState.FAILED):
                self.running = False

        # Overlay detection box on camera feed
        vis = frame.copy()
        if filt_det.get("detected") and filt_det.get("bbox"):
            x, y, w, h = filt_det["bbox"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 100), 2)
            cv2.putText(
                vis,
                f"Gate {filt_det['confidence']:.2f} | {pose.distance_m:.2f}m",
                (x, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 100),
                1,
            )
        ok_jpg, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok_jpg:
            self.last_frame_b64 = base64.b64encode(buf).decode("ascii")
        self.last_pose_dist = float(pose.distance_m) if pose.valid else 0.0
        self.last_conf = float(filt_det.get("confidence", 0.0))

    def snapshot(self) -> dict:
        return {
            "running": self.running,
            "mode": self.mode,
            "mission_state": self.mission.state.value,
            "crossings": self.crossings,
            "auv": self.sim.state.to_dict(),
            "gate": self.world.gate.to_dict(),
            "depth_m": round(-float(self.sim.state.pos[2]), 3),
            "distance_m": round(self.last_pose_dist, 3),
            "confidence": round(self.last_conf, 3),
            "thrusters": [round(float(x), 3) for x in self.thrusters],
            "path": self.path[-120:],
            "camera_jpg_b64": self.last_frame_b64,
        }


lab = LiveLabSimulation()


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/control/{action}")
async def control(action: str) -> dict:
    if action == "start":
        lab.safety.clear_emergency_stop()
        lab.running = True
    elif action == "pause":
        lab.running = False
    elif action == "reset":
        lab.running = False
        lab.reset()
    elif action == "estop":
        lab.running = False
        lab.safety.trigger_emergency_stop()
        lab.thrusters = np.zeros(8)
    elif action in ("manual", "autonomous"):
        lab.mode = action.upper()
    return {"status": "ok", "running": lab.running, "mode": lab.mode}


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            lab.step_once()
            await websocket.send_json(lab.snapshot())
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
