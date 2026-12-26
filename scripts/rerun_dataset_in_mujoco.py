#!/usr/bin/env python3
"""Rerun a LeRobot dataset episode on the SO-101 in MuJoCo.

Order of the test: hand video -> LeRobot dataset -> this script reads the
dataset actions back and replays them through MuJoCo actuators, so what
is tested is exactly what training would consume.

Inputs (one of):
  --dataset-root + --repo-id   real LeRobotDataset on disk
  --commands-npz               intermediate commands file from
                               videos_to_dataset.py (fallback/testing)

Outputs: JSON report (joint tracking error, TCP path, limits) and,
with --render-video, an mp4 of the simulated SO-101 rerun if a MuJoCo
rendering context is available; --viewer for interactive playback.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.retarget import load_model

SCENE = ROOT / "model" / "scene.xml"
GRIPPER_Q = (-0.174533, 1.7453292)


def commands_to_q(commands_deg):
    q = np.zeros((len(commands_deg), 6))
    q[:, :5] = np.deg2rad(commands_deg[:, :5])
    q[:, 5] = np.interp(commands_deg[:, 5], [0, 100], GRIPPER_Q)
    return q


def load_commands_from_dataset(root, repo_id, episode):
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset(repo_id, root=Path(root))
    actions, states = [], []
    for i in range(len(dataset)):
        frame = dataset[i]
        ep = frame.get("episode_index", 0)
        ep = int(ep.item()) if hasattr(ep, "item") else int(ep)
        if ep != episode:
            continue
        action = frame["action"]
        state = frame["observation.state"]
        actions.append(np.asarray(action.numpy() if hasattr(action, "numpy")
                                  else action, float))
        states.append(np.asarray(state.numpy() if hasattr(state, "numpy")
                                 else state, float))
    if not actions:
        raise SystemExit(f"No frames for episode {episode} in dataset")
    return np.array(states), np.array(actions)


def rerun(model, commands_deg, fps, render_video=None, viewer=False, plot=None):
    import mujoco
    q_targets = commands_to_q(commands_deg)
    data = mujoco.MjData(model)
    data.qpos[:] = q_targets[0]
    data.ctrl[:] = q_targets[0]
    mujoco.mj_forward(model, data)
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    renderer = None
    writer = None
    if render_video:
        try:
            import cv2
            renderer = mujoco.Renderer(model, height=480, width=640)
            writer = cv2.VideoWriter(render_video,
                                     cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (640, 480))
        except Exception as exc:  # no GL context etc.
            print(f"Render unavailable ({exc}); continuing without video.")
            renderer = writer = None
    viewer_ctx = None
    if viewer:
        import mujoco.viewer
        viewer_ctx = mujoco.viewer.launch_passive(model, data)
    steps = max(1, int((1.0 / fps) / model.opt.timestep))
    q_actual, tcp_actual = [], []
    try:
        for q in q_targets:
            data.ctrl[:] = q
            for _ in range(steps):
                mujoco.mj_step(model, data)
            q_actual.append(data.qpos.copy())
            tcp_actual.append(data.site_xpos[tcp_id].copy())
            if renderer is not None:
                renderer.update_scene(data)
                frame = renderer.render()
                import cv2
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if viewer_ctx is not None:
                viewer_ctx.sync()
                if not viewer_ctx.is_running():
                    break
    finally:
        if writer is not None:
            writer.release()
        if viewer_ctx is not None:
            viewer_ctx.close()
    q_actual = np.array(q_actual)
    tcp_actual = np.array(tcp_actual)
    joint_err_deg = np.rad2deg(np.abs(q_actual[:, :5] - q_targets[:len(q_actual), :5]))
    limits = model.jnt_range
    report = {
        "frames": int(len(q_actual)),
        "duration_s": float(len(q_actual) / fps),
        "joint_tracking_median_deg": float(np.median(joint_err_deg)),
        "joint_tracking_max_deg": float(np.max(joint_err_deg)),
        "tcp_start_m": tcp_actual[0].round(4).tolist(),
        "tcp_end_m": tcp_actual[-1].round(4).tolist(),
        "tcp_path_length_m": float(np.sum(np.linalg.norm(
            np.diff(tcp_actual, axis=0), axis=1))),
        "joint_limit_violations": int(np.sum(
            (q_targets < limits[:, 0] - 1e-6) |
            (q_targets > limits[:, 1] + 1e-6))),
        "gripper_range": [float(np.min(commands_deg[:, 5])),
                          float(np.max(commands_deg[:, 5]))],
        "rendered_video": render_video if renderer is not None else None,
    }
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(10, 4))
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        ax.plot(tcp_actual[:,0], tcp_actual[:,1], tcp_actual[:,2])
        ax.scatter(*tcp_actual[0], c="g", label="start")
        ax.scatter(*tcp_actual[-1], c="r", label="end")
        ax.set_xlabel("x m"); ax.set_ylabel("y m"); ax.set_zlabel("z m")
        ax.set_title("SO-101 gripper path in MuJoCo"); ax.legend()
        ax2 = fig.add_subplot(1, 2, 2)
        t = np.arange(len(commands_deg)) / fps
        for j in range(6):
            ax2.plot(t, commands_deg[:,j], label=["pan","lift","elbow","wrist_flex","wrist_roll","gripper"][j])
        ax2.set_xlabel("s"); ax2.set_ylabel("deg / gripper 0..100")
        ax2.set_title("Dataset commands"); ax2.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(plot, dpi=150)
        report["plot"] = plot
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root")
    ap.add_argument("--repo-id")
    ap.add_argument("--commands-npz")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--render-video")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--plot", default="outputs/mujoco_rerun_plot.png")
    ap.add_argument("--report", default="outputs/mujoco_rerun_report.json")
    args = ap.parse_args()

    if args.commands_npz:
        commands = np.load(args.commands_npz)["commands_deg"]
    elif args.dataset_root and args.repo_id:
        states, actions = load_commands_from_dataset(
            args.dataset_root, args.repo_id, args.episode)
        # Rerun what training consumes: action sequence. State is reported
        # for the units check (tens of degrees, not radians).
        print(f"Dataset state[0] (should be degrees): {np.round(states[0],2)}")
        commands = actions
    else:
        print("Give --commands-npz or --dataset-root + --repo-id")
        return 2
    model = load_model(str(SCENE))
    report = rerun(model, commands, args.fps, args.render_video, args.viewer, args.plot)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
