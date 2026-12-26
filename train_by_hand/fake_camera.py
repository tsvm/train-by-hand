"""Virtual RGB camera for end-to-end capture-geometry tests.

A known ground-truth pinch trajectory is projected through a pinhole camera
into fake MediaPipe landmark logs. The normal hand_input stage must then
recover the trajectory from pixels + calibration. This tests camera
geometry, calibration transform, pinch/gripper extraction and the explicit
height/depth assumption. It does not test MediaPipe itself.
"""
from __future__ import annotations

import numpy as np

# Camera at (0.30, 0, 0.75) looking straight down.
# Camera axes in robot frame: x_cam = -y_robot, y_cam = -x_robot,
# z_cam (optical) = -z_robot. Columns of R are camera axes in robot coords.
T_ROBOT_CAMERA = np.array([
    [0.0, -1.0, 0.0, 0.30],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.75],
    [0.0, 0.0, 0.0, 1.0],
])
INTRINSICS = {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0}
IMAGE_W, IMAGE_H = 640, 480
PINCH_CLOSE_PX, PINCH_OPEN_PX = 25.0, 90.0


def project_points(points_robot: np.ndarray) -> np.ndarray:
    """Project robot-frame points to pixel coordinates (u, v)."""
    T_cam_robot = np.linalg.inv(T_ROBOT_CAMERA)
    pts_h = np.column_stack([points_robot, np.ones(len(points_robot))])
    cam = (T_cam_robot @ pts_h.T).T[:, :3]
    if np.any(cam[:, 2] <= 0):
        raise ValueError("point behind fake camera")
    u = INTRINSICS["fx"] * cam[:, 0] / cam[:, 2] + INTRINSICS["cx"]
    v = INTRINSICS["fy"] * cam[:, 1] / cam[:, 2] + INTRINSICS["cy"]
    return np.column_stack([u, v])


def make_fake_hand_log(timestamps, ground_truth_tcp, gripper_norm,
                       pixel_noise_sigma: float = 1.0, seed: int = 0):
    """Return (frames, calibration_with_oracle_height)."""
    rng = np.random.default_rng(seed)
    pixels = project_points(np.asarray(ground_truth_tcp, float))
    pixels = np.round(pixels + rng.normal(0, pixel_noise_sigma, pixels.shape))
    frames = []
    for i, t in enumerate(timestamps):
        pinch_px = PINCH_CLOSE_PX + gripper_norm[i] * (PINCH_OPEN_PX - PINCH_CLOSE_PX)
        u, v = pixels[i]
        landmarks = [[0.5, 0.5, 0.0] for _ in range(21)]
        landmarks[4] = [(u - pinch_px / 2) / IMAGE_W, v / IMAGE_H, 0.0]
        landmarks[8] = [(u + pinch_px / 2) / IMAGE_W, v / IMAGE_H, 0.0]
        frames.append({
            "timestamp": float(t), "image_width": IMAGE_W,
            "image_height": IMAGE_H, "landmarks": landmarks,
        })
    calibration = {
        "camera_intrinsics": dict(INTRINSICS),
        "T_robot_camera": T_ROBOT_CAMERA.tolist(),
        "table_z_m": 0.0,
        # Oracle height: isolates camera geometry from depth estimation.
        "height_m": np.asarray(ground_truth_tcp, float)[:, 2].tolist(),
        "pinch_close_px": PINCH_CLOSE_PX,
        "pinch_open_px": PINCH_OPEN_PX,
    }
    return frames, calibration
