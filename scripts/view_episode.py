#!/usr/bin/env python3
"""Show an episode moving on the SO-101 in the MuJoCo viewer.

Opens the real model (meshes) and plays the joint commands in a loop.
Close the viewer window to stop. Needs a display (your Mac/PC).
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rerun_dataset_in_mujoco import commands_to_q
from train_by_hand.retarget import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commands-npz", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--loops", type=int, default=0,
                    help="0 = loop until viewer closed")
    args = ap.parse_args()
    cmds = np.load(args.commands_npz)["commands_deg"]
    model = load_model(str(ROOT / "model" / "scene.xml"))
    data = mujoco.MjData(model)
    q = commands_to_q(cmds)
    steps = max(1, int((1 / args.fps) / model.opt.timestep))
    print(f"Playing {len(cmds)} frames on SO-101. Close viewer to stop.")
    loop = 0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for i in range(len(cmds)):
                if not viewer.is_running():
                    break
                start = time.time()
                data.ctrl[:] = q[i]
                for _ in range(steps):
                    mujoco.mj_step(model, data)
                viewer.sync()
                elapsed = time.time() - start
                time.sleep(max(0.0, 1 / args.fps - elapsed))
            loop += 1
            if args.loops and loop >= args.loops:
                break
            data.qpos[:] = q[0]
            data.ctrl[:] = q[0]
            mujoco.mj_forward(model, data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
