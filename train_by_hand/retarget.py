"""Retarget desired TCP positions to SO-101 joint trajectories with mink IK."""
from __future__ import annotations

import numpy as np
import mujoco
import mink

from . import JOINT_NAMES, TCP_SITE
from .schema import Trajectory

# MuJoCo gripper hinge range in robotstudio_so101/so101.xml.
GRIPPER_Q_CLOSED = -0.174533
GRIPPER_Q_OPEN = 1.7453292


def gripper_norm_to_q(gripper_norm: np.ndarray) -> np.ndarray:
    """Map normalised gripper (0 closed, 1 open) to MuJoCo hinge radians.

    Direction must be verified against the physical arm before hardware use;
    the vendor README notes LeRobot's 0..100 gripper mapping is not reflected
    in the MJCF.
    """
    return GRIPPER_Q_CLOSED + np.clip(gripper_norm, 0, 1) * (GRIPPER_Q_OPEN - GRIPPER_Q_CLOSED)


def load_model(scene_xml: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(scene_xml)


def tcp_position(model, qpos: np.ndarray) -> np.ndarray:
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
    return data.site_xpos[sid].copy()


def retarget(model, timestamps, desired_tcp, gripper_norm,
             home_q=None, ik_iterations: int = 25,
             success_tol_m: float = 0.01, metadata=None) -> Trajectory:
    timestamps = np.asarray(timestamps, float)
    desired_tcp = np.asarray(desired_tcp, float)
    gripper_norm = np.asarray(gripper_norm, float)
    n = len(timestamps)
    if home_q is None:
        home_q = np.zeros(model.nq)
        home_q[5] = gripper_norm_to_q(np.array([gripper_norm[0]]))[0]

    configuration = mink.Configuration(model)
    configuration.update(home_q.copy())
    home_transform = configuration.get_transform_frame_to_world(TCP_SITE, "site")

    task = mink.FrameTask(
        frame_name=TCP_SITE, frame_type="site",
        position_cost=1.0, orientation_cost=0.05, gain=1.0,
    )
    posture = mink.PostureTask(model, cost=1e-3)
    posture.set_target_from_configuration(configuration)
    limits = [
        mink.ConfigurationLimit(model),
        mink.VelocityLimit(model, {name: 2.5 for name in JOINT_NAMES}),
    ]

    joint_targets = np.zeros((n, 6))
    ik_tcp = np.zeros((n, 3))
    ik_error = np.zeros(n)
    ik_success = np.zeros(n, bool)
    clamp_events = np.zeros(n, int)
    q_ranges = model.jnt_range.copy()

    for i in range(n):
        dt = float(timestamps[i] - timestamps[i - 1]) if i else 1.0 / 30.0
        dt = min(max(dt, 1e-3), 0.1)
        target = mink.SE3.from_rotation_and_translation(
            home_transform.rotation(), desired_tcp[i])
        task.set_target(target)
        for _ in range(ik_iterations):
            vel = mink.solve_ik(configuration, [task, posture], dt,
                                solver="daqp", limits=limits)
            configuration.integrate_inplace(vel, dt)
            err = np.linalg.norm(
                configuration.get_transform_frame_to_world(TCP_SITE, "site").translation()
                - desired_tcp[i])
            if err < 1e-4:
                break
        q = configuration.q.copy()
        # Gripper is commanded directly, not solved by IK.
        q[5] = gripper_norm_to_q(np.array([gripper_norm[i]]))[0]
        configuration.update(q)
        # Count, do not hide, any limit intervention needed.
        below = q < q_ranges[:, 0] - 1e-9
        above = q > q_ranges[:, 1] + 1e-9
        clamp_events[i] = int(np.sum(below | above))
        q = np.clip(q, q_ranges[:, 0], q_ranges[:, 1])
        configuration.update(q)
        joint_targets[i] = q
        ik_tcp[i] = tcp_position(model, q)
        ik_error[i] = np.linalg.norm(ik_tcp[i] - desired_tcp[i])
        ik_success[i] = ik_error[i] <= success_tol_m

    return Trajectory(
        timestamps=timestamps, desired_tcp=desired_tcp, ik_tcp=ik_tcp,
        joint_targets_rad=joint_targets, gripper_norm=gripper_norm,
        ik_error_m=ik_error, ik_success=ik_success,
        clamp_events=clamp_events, metadata=metadata or {},
    )
