"""Convert raw hand-landmark logs to desired TCP trajectories.

Raw log format (JSONL), one frame per line:
  {"timestamp": 0.0, "landmarks": [[x,y,z], ... 21 total],
   "image_width": 640, "image_height": 480}

Landmark x/y are MediaPipe-normalised image coordinates. Single-RGB depth
is explicit: calibration must supply either
  - "height_m": scalar or per-frame pinch height above the table plane, or
  - "robot_xyz": per-frame pinch position already in robot coordinates
    (for fake/synthetic logs and external depth estimators).

Calibration JSON:
  {
    "camera_intrinsics": {"fx":..., "fy":..., "cx":..., "cy":...},
    "T_robot_camera": [[...4x4...]],
    "table_z_m": 0.0,
    "height_m": 0.15,
    "pinch_close_m": 0.02, "pinch_open_m": 0.08
  }

Pinch distance for gripper uses image-plane distance scaled by the
landmark geometry only as a relative signal; calibrate thresholds per setup.

Gripper modes (calibration "gripper_mode"):
  - "pinch" (default): thumb-tip to index-tip distance. Correct only when
    the demonstration itself is a thumb-index pinch.
  - "thumb_opposition": distance from thumb tip to middle-finger MCP
    (landmark 9), normalised by hand scale |wrist -> landmark 9|. When a
    whole hand wraps an object the thumb crosses toward the palm, so this
    ratio falls; an empty hand keeps the thumb away from the palm. This
    was added after a whole-hand banana grasp read gripper ~100 (fully
    open) under pinch mode while the banana was being held, and ~0 after
    release. Thresholds "opposition_close_ratio" / "opposition_open_ratio"
    are per-setup calibration, not universal constants.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

THUMB_TIP = 4
INDEX_TIP = 8
WRIST = 0
MIDDLE_MCP = 9


def load_hand_log(path: str | Path):
    frames = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    if not frames:
        raise ValueError("empty hand log")
    return frames


def pinch_midpoint_px(frame) -> np.ndarray:
    lm = np.asarray(frame["landmarks"], float)
    if lm.shape != (21, 3):
        raise ValueError(f"landmarks shape {lm.shape}, expected (21,3)")
    w = float(frame.get("image_width", 640))
    h = float(frame.get("image_height", 480))
    pts = lm[[THUMB_TIP, INDEX_TIP], :2] * np.array([w, h])
    return pts.mean(axis=0), np.linalg.norm(pts[0] - pts[1])


def thumb_opposition_ratio(frame) -> float:
    """|thumb tip - middle MCP| / |wrist - middle MCP|, image plane.

    Low when the thumb crosses the palm around an object, high for an
    empty/open hand. Scale-free, so camera distance cancels to first order.
    """
    lm = np.asarray(frame["landmarks"], float)
    if lm.shape != (21, 3):
        raise ValueError(f"landmarks shape {lm.shape}, expected (21,3)")
    w = float(frame.get("image_width", 640))
    h = float(frame.get("image_height", 480))
    pts = lm[:, :2] * np.array([w, h])
    scale = np.linalg.norm(pts[WRIST] - pts[MIDDLE_MCP])
    if scale < 1e-9:
        raise ValueError("degenerate hand scale (wrist == middle MCP)")
    return float(np.linalg.norm(pts[THUMB_TIP] - pts[MIDDLE_MCP]) / scale)


def _median_smooth(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(x) < 3:
        return x
    half = window // 2
    return np.array([np.median(x[max(0, i - half):i + half + 1])
                     for i in range(len(x))])


def gripper_signal(frames, calibration: dict) -> np.ndarray:
    """Normalised gripper, 0 closed .. 1 open, per calibration mode."""
    mode = calibration.get("gripper_mode", "pinch")
    n = len(frames)
    if mode == "pinch":
        grip_close = float(calibration.get("pinch_close_px", 25.0))
        grip_open = float(calibration.get("pinch_open_px", 90.0))
        return np.array([
            np.clip((pinch_midpoint_px(f)[1] - grip_close)
                    / max(grip_open - grip_close, 1e-9), 0, 1)
            for f in frames])
    if mode == "thumb_opposition":
        close = float(calibration.get("opposition_close_ratio", 0.20))
        open_ = float(calibration.get("opposition_open_ratio", 0.95))
        ratios = np.array([thumb_opposition_ratio(f) for f in frames])
        gripper = np.clip((ratios - close) / max(open_ - close, 1e-9), 0, 1)
        return _median_smooth(
            gripper, int(calibration.get("gripper_smooth_frames", 5)))
    raise ValueError(f"unknown gripper_mode {mode!r} "
                     "(expected 'pinch' or 'thumb_opposition')")


def hand_log_to_targets(frames, calibration: dict):
    timestamps = np.array([float(f["timestamp"]) for f in frames])
    n = len(frames)
    gripper = gripper_signal(frames, calibration)

    if "robot_xyz" in calibration:
        targets = np.asarray(calibration["robot_xyz"], float)
        if targets.shape != (n, 3):
            raise ValueError(f"robot_xyz shape {targets.shape}, expected {(n, 3)}")
        return timestamps, targets, gripper

    intr = calibration["camera_intrinsics"]
    fx, fy, cx, cy = (float(intr[k]) for k in ("fx", "fy", "cx", "cy"))
    T = np.asarray(calibration["T_robot_camera"], float)
    if T.shape != (4, 4):
        raise ValueError("T_robot_camera must be 4x4")
    table_z = float(calibration.get("table_z_m", 0.0))
    height = calibration.get("height_m", 0.15)
    heights = np.full(n, float(height)) if np.isscalar(height) else np.asarray(height, float)
    if heights.shape != (n,):
        raise ValueError("height_m must be scalar or per-frame list")

    R = T[:3, :3]; origin = T[:3, 3]
    targets = np.zeros((n, 3))
    for i, frame in enumerate(frames):
        (u, v), _ = pinch_midpoint_px(frame)
        ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        ray_robot = R @ ray_cam
        if abs(ray_robot[2]) < 1e-9:
            raise ValueError(f"frame {i}: camera ray parallel to table plane")
        s = (table_z + heights[i] - origin[2]) / ray_robot[2]
        if s <= 0:
            raise ValueError(f"frame {i}: pinch plane behind camera")
        targets[i] = origin + s * ray_robot
    return timestamps, targets, gripper
