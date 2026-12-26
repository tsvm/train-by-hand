"""Numerical scoring and pass/fail report for a replay."""
from __future__ import annotations

import numpy as np

from .schema import Trajectory

THRESHOLDS = {
    "ik_success_rate_min": 0.98,
    "tcp_median_mm_max": 10.0,
    "tcp_p95_mm_max": 20.0,
    "clamp_frame_rate_max": 0.01,
}


def score(traj: Trajectory, replay_result: dict) -> dict:
    sim_tcp = replay_result["sim_tcp"]
    sim_q = replay_result["sim_q"]
    tcp_err_mm = np.linalg.norm(sim_tcp - traj.desired_tcp, axis=1) * 1000.0
    ik_err_mm = traj.ik_error_m * 1000.0
    joint_err_deg = np.rad2deg(sim_q - traj.joint_targets_rad)
    dt = np.diff(traj.timestamps)
    joint_vel_deg_s = np.abs(np.diff(traj.joint_targets_rad, axis=0)) / dt[:, None]
    joint_vel_deg_s = np.rad2deg(joint_vel_deg_s)

    metrics = {
        "frames": int(len(traj.timestamps)),
        "duration_s": float(traj.timestamps[-1] - traj.timestamps[0]) if len(traj.timestamps) > 1 else 0.0,
        "ik_success_rate": float(np.mean(traj.ik_success)),
        "ik_error_median_mm": float(np.median(ik_err_mm)),
        "ik_error_p95_mm": float(np.percentile(ik_err_mm, 95)),
        "tcp_error_median_mm": float(np.median(tcp_err_mm)),
        "tcp_error_p95_mm": float(np.percentile(tcp_err_mm, 95)),
        "tcp_error_max_mm": float(np.max(tcp_err_mm)),
        "joint_tracking_rms_deg": float(np.sqrt(np.mean(joint_err_deg ** 2))),
        "joint_tracking_max_deg": float(np.max(np.abs(joint_err_deg))),
        "max_joint_velocity_deg_s": float(np.max(joint_vel_deg_s)) if len(dt) else 0.0,
        "clamp_events_total": int(np.sum(traj.clamp_events)),
        "clamp_frame_rate": float(np.mean(traj.clamp_events > 0)),
        "gripper_norm_min": float(np.min(traj.gripper_norm)),
        "gripper_norm_max": float(np.max(traj.gripper_norm)),
    }
    checks = {
        "ik_success_rate": metrics["ik_success_rate"] >= THRESHOLDS["ik_success_rate_min"],
        "tcp_median": metrics["tcp_error_median_mm"] <= THRESHOLDS["tcp_median_mm_max"],
        "tcp_p95": metrics["tcp_error_p95_mm"] <= THRESHOLDS["tcp_p95_mm_max"],
        "clamp_frame_rate": metrics["clamp_frame_rate"] <= THRESHOLDS["clamp_frame_rate_max"],
    }
    return {"metrics": metrics, "thresholds": THRESHOLDS,
            "checks": checks, "passed": bool(all(checks.values()))}
