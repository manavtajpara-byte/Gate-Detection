"""Synthetic underwater gate dataset generator from PoolWorld + VirtualCamera."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

from perception.gate_detector import GateDetector
from sensors.virtual_camera import CameraConfig, VirtualCamera
from simulation.worlds.pool_world import PoolWorld


def generate_dataset(
    output_dir: str | Path,
    num_samples: int = 50,
    seed: int = 42,
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> Dict[str, int]:
    rng = np.random.default_rng(seed)
    out = Path(output_dir)
    detector = GateDetector()
    world = PoolWorld()
    counts = {"training": 0, "validation": 0, "testing": 0}
    n_train = int(num_samples * split_ratios[0])
    n_val = int(num_samples * split_ratios[1])

    for i in range(num_samples):
        split = "training" if i < n_train else ("validation" if i < n_train + n_val else "testing")
        img_dir = out / split / "images"
        lbl_dir = out / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        world.gate.randomize_pose(rng)
        world.environment.lighting = float(rng.uniform(0.6, 1.3))
        cam_cfg = CameraConfig(
            noise_std=float(rng.uniform(1.0, 6.0)),
            blur_kernel=int(rng.choice([0, 3, 5])),
            turbidity=float(rng.uniform(0.05, 0.30)),
        )
        cam = VirtualCamera(cam_cfg)
        auv_pos = np.array([rng.uniform(-6.5, -1.5), rng.uniform(-1.5, 1.5), rng.uniform(-1.5, -0.9)])
        auv_yaw = float(rng.uniform(-0.2, 0.2))

        frame, _ = cam.render_from_world(world, auv_pos, auv_yaw)
        det = detector.detect(frame)

        stem = f"gate_{i:05d}"
        cv2.imwrite(str(img_dir / f"{stem}.png"), frame)
        lines = []
        if det["detected"]:
            xc = det["center_x"] / cam_cfg.width
            yc = det["center_y"] / cam_cfg.height
            bw = det["gate_width_pixels"] / cam_cfg.width
            bh = det["gate_height_pixels"] / cam_cfg.height
            lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        (lbl_dir / f"{stem}.json").write_text(
            json.dumps({"auv_pos": auv_pos.tolist(), "gate": world.gate.to_dict(), "detected": det["detected"]}),
            encoding="utf-8",
        )
        counts[split] += 1
    return counts


if __name__ == "__main__":
    print(generate_dataset(Path(__file__).resolve().parents[1], num_samples=20))
