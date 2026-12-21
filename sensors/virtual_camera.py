"""Virtual and hardware-abstracted underwater camera module."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml

from simulation.worlds.pool_world import PoolWorld


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 480
    fps: int = 15
    horizontal_fov_rad: float = 1.3962634
    fx: float = 381.36
    fy: float = 381.36
    cx: float = 320.0
    cy: float = 240.0
    mount_offset_body_m: Tuple[float, float, float] = (0.26, 0.0, 0.03)
    noise_std: float = 3.0
    blur_kernel: int = 0
    turbidity: float = 0.12
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.float64))

    @property
    def camera_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CameraConfig":
        with open(path, "r", encoding="utf-8") as f:
            c = yaml.safe_load(f)["camera"]
        intr = c.get("intrinsics", {})
        eff = c.get("effects", {})
        return cls(
            width=int(c.get("width", 640)),
            height=int(c.get("height", 480)),
            fps=int(c.get("fps", 15)),
            horizontal_fov_rad=float(c.get("horizontal_fov_rad", 1.3962634)),
            fx=float(intr.get("fx", 381.36)),
            fy=float(intr.get("fy", 381.36)),
            cx=float(intr.get("cx", 320.0)),
            cy=float(intr.get("cy", 240.0)),
            mount_offset_body_m=tuple(c.get("mount_offset_body_m", [0.26, 0.0, 0.03])),
            noise_std=float(eff.get("noise_std", 3.0)),
            blur_kernel=int(eff.get("blur_kernel", 0)),
            turbidity=float(eff.get("turbidity", 0.12)),
        )


class CameraInterface(ABC):
    """Unified interface for both simulated and real Jetson cameras."""

    @abstractmethod
    def get_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        pass

    @abstractmethod
    def get_config(self) -> CameraConfig:
        pass


class VirtualCamera(CameraInterface):
    """Perspective-projected virtual RGB camera attached to the AUV front."""

    def __init__(self, config: Optional[CameraConfig] = None) -> None:
        self.config = config or CameraConfig()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0

    def get_config(self) -> CameraConfig:
        return self.config

    def get_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        if self._latest_frame is None:
            return False, None, 0.0
        return True, self._latest_frame.copy(), self._latest_ts

    def render_from_world(
        self,
        world: PoolWorld,
        auv_pos: np.ndarray,
        auv_yaw: float,
    ) -> Tuple[np.ndarray, float]:
        """Render the actual GateModel inside PoolWorld from the AUV camera viewpoint."""
        w, h = self.config.width, self.config.height
        rgb = world.environment.water_color_rgb
        water_bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        img = np.full((h, w, 3), water_bgr, dtype=np.uint8)

        # Camera world position
        c, s = np.cos(auv_yaw), np.sin(auv_yaw)
        r_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam_world = np.asarray(auv_pos, dtype=np.float64) + r_yaw @ np.array(
            self.config.mount_offset_body_m, dtype=np.float64
        )

        # Project gate keypoints from world -> AUV body -> camera (+Z fwd, +X right, +Y down)
        world_pts = world.gate.world_keypoints()
        ca, sa = np.cos(-auv_yaw), np.sin(-auv_yaw)
        r_inv = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        body_pts = (r_inv @ (world_pts - cam_world).T).T
        cam_pts = np.column_stack([-body_pts[:, 1], -body_pts[:, 2], body_pts[:, 0]])

        if np.all(cam_pts[:, 2] > 0.15):
            uv, _ = cv2.projectPoints(
                cam_pts,
                np.zeros(3),
                np.zeros(3),
                self.config.camera_matrix,
                self.config.dist_coeffs,
            )
            pts = np.round(uv.reshape(-1, 2)).astype(int)
            gr, gg, gb = world.gate.color_rgb
            gate_bgr = (int(gb), int(gg), int(gr))
            mean_z = max(0.8, float(np.mean(cam_pts[:, 2])))
            thickness = max(3, int(round(20.0 / mean_z)))
            cv2.line(img, tuple(pts[0]), tuple(pts[1]), gate_bgr, thickness)
            cv2.line(img, tuple(pts[1]), tuple(pts[2]), gate_bgr, thickness)
            cv2.line(img, tuple(pts[2]), tuple(pts[3]), gate_bgr, thickness)

        # Lighting, turbidity, blur, and noise
        if world.environment.lighting != 1.0:
            img = np.clip(img.astype(np.float32) * world.environment.lighting, 0, 255).astype(
                np.uint8
            )
        turb = float(np.clip(self.config.turbidity, 0.0, 0.85))
        if turb > 0.0:
            haze = np.full_like(img, water_bgr)
            img = cv2.addWeighted(img, 1.0 - turb, haze, turb, 0.0)
        if self.config.blur_kernel >= 3:
            k = self.config.blur_kernel | 1
            img = cv2.GaussianBlur(img, (k, k), 0)
        if self.config.noise_std > 0.0:
            noise = np.random.normal(0.0, self.config.noise_std, img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        ts = time.time()
        self._latest_frame = img
        self._latest_ts = ts
        return img, ts
