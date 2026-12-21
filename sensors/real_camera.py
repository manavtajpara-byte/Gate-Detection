"""Real underwater camera interface for Jetson Orin Nano deployment (Phase 12)."""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from sensors.virtual_camera import CameraConfig, CameraInterface


class RealCamera(CameraInterface):
    """OpenCV VideoCapture implementation of CameraInterface for physical hardware."""

    def __init__(self, device_index: int = 0, config: Optional[CameraConfig] = None) -> None:
        self.device_index = device_index
        self.config = config or CameraConfig()
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.device_index)
        if not self._cap.isOpened():
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        return True

    def get_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        if self._cap is None or not self._cap.isOpened():
            return False, None, 0.0
        ok, frame = self._cap.read()
        return bool(ok), frame if ok else None, time.time()

    def get_config(self) -> CameraConfig:
        return self.config

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
