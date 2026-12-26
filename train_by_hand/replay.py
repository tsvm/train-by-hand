"""Replay a canonical trajectory through MuJoCo position actuators."""
from __future__ import annotations

import numpy as np
import mujoco

from . import TCP_SITE
from .schema import Trajectory


def replay(model, traj: Trajectory, settle_s: float = 0.5) -> dict:
    """Drive actuators with stored joint targets only.

    qpos is set once for initialisation; during replay only data.ctrl is
    written and mujoco.mj_step advances dynamics.
    """
    traj.validate()
    data = mujoco.MjData(model)
    data.qpos[:] = traj.joint_targets_rad[0]
    data.ctrl[:] = traj.joint_targets_rad[0]
    mujoco.mj_forward(model, data)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)

    def step_for(duration: float):
        steps = max(1, int(round(duration / model.opt.timestep)))
        for _ in range(steps):
            mujoco.mj_step(model, data)

    step_for(settle_s)
    n = len(traj.timestamps)
    sim_q = np.zeros((n, 6))
    sim_tcp = np.zeros((n, 3))
    for i in range(n):
        data.ctrl[:] = traj.joint_targets_rad[i]
        if i + 1 < n:
            step_for(float(traj.timestamps[i + 1] - traj.timestamps[i]))
        else:
            step_for(1.0 / 30.0)
        sim_q[i] = data.qpos.copy()
        sim_tcp[i] = data.site_xpos[sid].copy()
    return {"sim_q": sim_q, "sim_tcp": sim_tcp}
