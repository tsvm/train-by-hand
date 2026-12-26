"""Canonical trajectory storage.

Canonical units: metres, seconds, radians for joints, normalised gripper
0=closed..1=open. Hardware/LeRobot export converts at the boundary.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import JOINT_NAMES


@dataclass
class Trajectory:
    timestamps: np.ndarray          # (N,) seconds, strictly increasing
    desired_tcp: np.ndarray         # (N,3) metres, robot frame
    ik_tcp: np.ndarray              # (N,3) metres, robot frame
    joint_targets_rad: np.ndarray   # (N,6) radians, JOINT_NAMES order
    gripper_norm: np.ndarray        # (N,) 0 closed .. 1 open
    ik_error_m: np.ndarray          # (N,)
    ik_success: np.ndarray          # (N,) bool
    clamp_events: np.ndarray        # (N,) int, interventions per frame
    metadata: dict = field(default_factory=dict)

    def validate(self) -> None:
        n = len(self.timestamps)
        if n == 0:
            raise ValueError("empty trajectory")
        shapes = {
            "desired_tcp": (n, 3), "ik_tcp": (n, 3),
            "joint_targets_rad": (n, 6), "gripper_norm": (n,),
            "ik_error_m": (n,), "ik_success": (n,), "clamp_events": (n,),
        }
        for name, shape in shapes.items():
            arr = getattr(self, name)
            if arr.shape != shape:
                raise ValueError(f"{name} shape {arr.shape}, expected {shape}")
            if not np.all(np.isfinite(arr.astype(float))):
                raise ValueError(f"{name} contains non-finite values")
        if n > 1 and np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("timestamps must be strictly increasing")
        if np.any((self.gripper_norm < 0) | (self.gripper_norm > 1)):
            raise ValueError("gripper_norm outside [0,1]")

    def save(self, path: str | Path) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            timestamps=self.timestamps,
            desired_tcp=self.desired_tcp,
            ik_tcp=self.ik_tcp,
            joint_targets_rad=self.joint_targets_rad,
            gripper_norm=self.gripper_norm,
            ik_error_m=self.ik_error_m,
            ik_success=self.ik_success,
            clamp_events=self.clamp_events,
            metadata_json=np.array(json.dumps(self.metadata)),
            joint_names=np.array(JOINT_NAMES),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Trajectory":
        with np.load(path, allow_pickle=False) as z:
            names = [str(x) for x in z["joint_names"]]
            if names != JOINT_NAMES:
                raise ValueError(f"joint order mismatch: {names} != {JOINT_NAMES}")
            traj = cls(
                timestamps=z["timestamps"].astype(float),
                desired_tcp=z["desired_tcp"].astype(float),
                ik_tcp=z["ik_tcp"].astype(float),
                joint_targets_rad=z["joint_targets_rad"].astype(float),
                gripper_norm=z["gripper_norm"].astype(float),
                ik_error_m=z["ik_error_m"].astype(float),
                ik_success=z["ik_success"].astype(bool),
                clamp_events=z["clamp_events"].astype(int),
                metadata=json.loads(str(z["metadata_json"])),
            )
        traj.validate()
        return traj


def export_actions_csv(traj: Trajectory, path: str | Path) -> Path:
    """Export the hardware/LeRobot boundary format.

    Arm joints: degrees. Gripper: 0=closed..100=open.
    This is the single radians->degrees conversion point.
    """
    traj.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arm_deg = np.rad2deg(traj.joint_targets_rad[:, :5])
    gripper_100 = traj.gripper_norm * 100.0
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_s"] + [f"{n}_deg" for n in JOINT_NAMES[:5]] + ["gripper_0_100"])
        for i, t in enumerate(traj.timestamps):
            w.writerow([f"{t:.6f}"] + [f"{v:.6f}" for v in arm_deg[i]] + [f"{gripper_100[i]:.3f}"])
    return path
