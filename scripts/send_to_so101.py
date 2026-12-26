#!/usr/bin/env python3
"""Send a validated trajectory to the real SO-101 via LeRobot.

Dry-run by default: prints the exact actions, moves nothing.
Execution requires --execute plus port/id, runs at reduced speed with a
small max_relative_target, and interpolates from the arm's current pose.

  # Dry run
  .venv/bin/python scripts/send_to_so101.py outputs/hand_demo_trajectory.npz

  # Real arm (only after MuJoCo pass + calibration checks in GUIDE.md)
  .venv/bin/python scripts/send_to_so101.py outputs/hand_demo_trajectory.npz \
    --execute --port /dev/tty.usbmodemXXXX --robot-id black_arm --speed 0.5
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand import JOINT_NAMES
from train_by_hand.schema import Trajectory


def actions_from_trajectory(traj: Trajectory):
    arm_deg = np.rad2deg(traj.joint_targets_rad[:, :5])
    gripper = traj.gripper_norm * 100.0
    actions = []
    for i in range(len(traj.timestamps)):
        action = {f"{name}.pos": float(arm_deg[i, j])
                  for j, name in enumerate(JOINT_NAMES[:5])}
        action["gripper.pos"] = float(gripper[i])
        actions.append(action)
    return actions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trajectory")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--port")
    ap.add_argument("--robot-id", default="black_arm")
    ap.add_argument("--speed", type=float, default=0.5, help="0..1 playback speed")
    ap.add_argument("--max-relative-target", type=float, default=5.0,
                    help="degrees per command safety cap")
    args = ap.parse_args()

    traj = Trajectory.load(args.trajectory)
    actions = actions_from_trajectory(traj)
    print(f"{len(actions)} actions, duration {traj.timestamps[-1]-traj.timestamps[0]:.2f}s")
    print("First action:", {k: round(v, 2) for k, v in actions[0].items()})
    print("Last action: ", {k: round(v, 2) for k, v in actions[-1].items()})
    if not args.execute:
        print("DRY RUN: nothing sent. Add --execute --port ... to move the real arm.")
        return 0
    if not args.port:
        print("--execute requires --port")
        return 2

    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        try:  # older LeRobot layout
            from lerobot.common.robots.so101_follower import SO101Follower, SO101FollowerConfig
        except ImportError:
            print("LeRobot not installed in this environment. "
                  "Run this script with the Python env where LeRobot works.")
            return 2

    config = SO101FollowerConfig(port=args.port, id=args.robot_id,
                                 max_relative_target=args.max_relative_target)
    robot = SO101Follower(config)
    robot.connect()
    try:
        obs = robot.get_observation()
        current = {k: float(obs[k]) for k in actions[0] if k in obs}
        print("Current pose:", {k: round(v, 2) for k, v in current.items()})
        input("Arm will move to trajectory start, then replay. "
              "Check workspace is clear, hand on power/stop. Press Enter...")
        # Glide to first action over 3 seconds.
        steps = 90
        for s in range(1, steps + 1):
            alpha = s / steps
            robot.send_action({k: current.get(k, actions[0][k]) * (1 - alpha)
                               + actions[0][k] * alpha for k in actions[0]})
            time.sleep(3.0 / steps)
        start = time.monotonic()
        for i, action in enumerate(actions):
            robot.send_action(action)
            target_t = (traj.timestamps[i] - traj.timestamps[0]) / max(args.speed, 0.05)
            wait = start + target_t - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        print("Replay finished.")
    finally:
        robot.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
