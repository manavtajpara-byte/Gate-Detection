"""Underwater contrast enhancement and colour segmentation."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def enhance_contrast(bgr: np.ndarray) -> np.ndarray:
    """Apply CLAHE on L-channel in LAB space to reduce underwater haze."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def segment_gate_hsv(
    bgr: np.ndarray,
    low1: Tuple[int, int, int] = (0, 90, 60),
    high1: Tuple[int, int, int] = (24, 255, 255),
    low2: Tuple[int, int, int] = (162, 90, 60),
    high2: Tuple[int, int, int] = (180, 255, 255),
) -> np.ndarray:
    """Segment orange-red gate pixels in HSV space."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(
        cv2.inRange(hsv, np.array(low1), np.array(high1)),
        cv2.inRange(hsv, np.array(low2), np.array(high2)),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
