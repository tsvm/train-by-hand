"""Synthetic TCP target trajectories in the SO-101 reachable workspace.

Coordinates are metres in the MuJoCo robot frame. The home TCP of the
Menagerie SO-101 at q=0 is approximately (0.391, -0.001, 0.246); targets
below stay inside a conservative box in front of the arm.
"""
from __future__ import annotations

import numpy as np

HOME_TCP = np.array([0.30, 0.0, 0.20])


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _segment(a, b, n):
    u = _smoothstep(np.linspace(0, 1, n, endpoint=False))[:, None]
    return a[None, :] + u * (b - a)[None, :]


def make_case(name: str, fps: float = 30.0):
    """Return (timestamps, desired_tcp, gripper_norm)."""
    if name.startswith("axis_"):
        axis = {"axis_x": 0, "axis_y": 1, "axis_z": 2}[name]
        delta = np.zeros(3); delta[axis] = 0.06
        pts = np.vstack([
            _segment(HOME_TCP - delta / 2, HOME_TCP + delta / 2, 45),
            _segment(HOME_TCP + delta / 2, HOME_TCP - delta / 2, 45),
        ])
        grip = np.full(len(pts), 0.8)
    elif name == "line":
        a = np.array([0.24, -0.08, 0.16]); b = np.array([0.34, 0.08, 0.24])
        pts = np.vstack([_segment(a, b, 60), _segment(b, a, 60)])
        grip = np.full(len(pts), 0.8)
    elif name == "circle":
        t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        pts = HOME_TCP[None, :] + np.column_stack([
            0.045 * np.cos(t), 0.06 * np.sin(t), 0.025 * np.sin(2 * t)])
        grip = np.full(len(pts), 0.8)
    elif name == "pick_place":
        above_pick = np.array([0.30, -0.07, 0.20])
        pick = np.array([0.30, -0.07, 0.13])
        above_place = np.array([0.30, 0.07, 0.20])
        place = np.array([0.30, 0.07, 0.13])
        parts = [
            _segment(HOME_TCP, above_pick, 30),
            _segment(above_pick, pick, 30),
            np.repeat(pick[None, :], 15, axis=0),          # close gripper
            _segment(pick, above_pick, 30),
            _segment(above_pick, above_place, 45),
            _segment(above_place, place, 30),
            np.repeat(place[None, :], 15, axis=0),         # open gripper
            _segment(place, HOME_TCP, 30),
        ]
        pts = np.vstack(parts)
        grip = np.full(len(pts), 0.85)
        # Close during first dwell, hold, open during second dwell.
        grip[60:75] = np.linspace(0.85, 0.10, 15)
        grip[75:180] = 0.10
        grip[180:195] = np.linspace(0.10, 0.85, 15)
    else:
        raise ValueError(f"unknown synthetic case: {name}")
    timestamps = np.arange(len(pts)) / fps
    return timestamps, pts, grip


CASES = ["axis_x", "axis_y", "axis_z", "line", "circle", "pick_place"]
