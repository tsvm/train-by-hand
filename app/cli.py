#!/usr/bin/env python3
"""Train by Hand CLI: upload -> test -> visualize -> dataset -> replay
-> train -> policy rollout. Each step is a module in app/."""
import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def add_video(args):
    dest_dir = ROOT / "videos"
    dest_dir.mkdir(exist_ok=True)
    dest = dest_dir / Path(args.video).name
    if Path(args.video).resolve() != dest.resolve():
        shutil.copy(args.video, dest)
    meta = {"video": str(dest), "task": args.task}
    (dest_dir / f"{dest.stem}.json").write_text(json.dumps(meta, indent=2))
    print(f"Added {dest} task={args.task!r}")
    return 0


def run_script(script, extra, executable=None):
    cmd = [executable or sys.executable,
           str(ROOT / "scripts" / script)] + extra
    print(" ".join(cmd))
    return subprocess.call(cmd)


def viewer_python():
    """Interpreter for launch_passive: mjpython on macOS (MuJoCo
    requirement), plain python elsewhere."""
    if platform.system() == "Darwin":
        candidate = Path(sys.executable).with_name("mjpython")
        if candidate.exists():
            return str(candidate)
        found = shutil.which("mjpython")
        if found:
            return found
    return sys.executable


def newest_commands():
    candidates = sorted(
        list((ROOT / "outputs/test").glob("*_commands.npz")) +
        list((ROOT / "outputs/video_episodes").glob("*_commands.npz")),
        key=lambda p: p.stat().st_mtime)
    return str(candidates[-1].relative_to(ROOT)) if candidates else None


def _require_mediapipe():
    try:
        import mediapipe  # noqa: F401
    except ImportError:
        print("MediaPipe is not installed in this environment.\n"
              "Run test/visualize in the train-by-hand environment:\n"
              "  conda activate train-by-hand\n"
              "The lerobot-tbh environment is for write-dataset/"
              "replay/train/rollout.")
        return False
    return True


def test(args):
    if not _require_mediapipe():
        return 2
    extra = ["--videos", args.video, "--calibration", args.calibration,
             "--task", args.task, "--repo-id", "local/test",
             "--root", "outputs/test_dataset",
             "--episode-dir", "outputs/test",
             "--intermediate-only"]
    if args.depth_model:
        extra += ["--depth-model", args.depth_model]
    rc = run_script("videos_to_dataset.py", extra)
    if rc == 0:
        stem = Path(args.video).stem
        print(f"Episode: outputs/test/{stem}_commands.npz")
        print(f"Trajectory: outputs/test/{stem}_trajectory.npz")
        print("Next: python -m app.cli visualize"
              "   # report + plot + README-style GIF")
        print("      python -m app.cli visualize --show"
              "   # watch it move in the MuJoCo viewer")
    return rc


def episode_stem(commands):
    name = Path(commands).stem
    return name[:-len("_commands")] if name.endswith("_commands") else name


def find_episode_video(commands):
    """The hand video a *_commands.npz came from, if it is still here.

    test writes outputs/test/<video-stem>_commands.npz and the video
    normally lives in videos/<video-stem>.<ext> (add-video also leaves
    videos/<video-stem>.json pointing at it).
    """
    stem = episode_stem(commands)
    meta = ROOT / "videos" / f"{stem}.json"
    if meta.exists():
        try:
            video = json.loads(meta.read_text()).get("video")
        except (ValueError, OSError):
            video = None
        if video and Path(video).exists():
            try:
                return str(Path(video).relative_to(ROOT))
            except ValueError:
                return str(video)
    for folder in (ROOT / "videos", ROOT):
        for ext in (".mp4", ".mov", ".m4v", ".avi", ".webm", ".mkv"):
            candidate = folder / f"{stem}{ext}"
            if candidate.exists():
                return str(candidate.relative_to(ROOT))
    return None


def make_visualization_gif(args, commands):
    """README-style GIF: hand + depth on top, SO-101 MuJoCo top/side
    below. Returns (returncode, gif_path or None)."""
    video = getattr(args, "video", None) or find_episode_video(commands)
    depth_model = getattr(args, "depth_model", None)
    if not depth_model and (ROOT / "depth.onnx").exists():
        depth_model = "depth.onnx"
    gif = getattr(args, "gif_output", None) or \
        f"outputs/{episode_stem(commands)}_visualization.gif"
    missing = []
    if not video or not (ROOT / video).exists():
        missing.append(
            f"hand video (looked for videos/{episode_stem(commands)}.mp4; "
            "pass --video <path>)")
    if not depth_model or not (ROOT / depth_model).exists():
        missing.append(
            "depth model depth.onnx (run "
            "python scripts/download_depth_model.py, or pass "
            "--depth-model <path>)")
    if missing:
        print("Visualization GIF skipped, missing: " + "; ".join(missing))
        return (2 if getattr(args, "gif", False) else 0), None
    print(f"Making visualization GIF from {video} "
          "(hand + depth, SO-101 in MuJoCo top + side)")
    rc = run_script("make_demo_gif.py",
                    ["--video", video, "--commands-npz", commands,
                     "--depth-model", depth_model,
                     "--output", gif, "--render-robot"])
    if rc == 0:
        print(f"Visualization GIF: {gif}")
        return 0, gif
    return rc, None


def visualize(args):
    commands = args.commands_npz or newest_commands()
    if not commands:
        print("No processed episode found. Run first:")
        print("  python -m app.cli test videos/demo1.mp4 "
              "--depth-model depth.onnx")
        return 2
    want_gif = not getattr(args, "no_gif", False)
    if getattr(args, "show", False):
        if getattr(args, "gif", False):
            rc, _ = make_visualization_gif(args, commands)
            if rc != 0:
                return rc
        print(f"Playing {commands} on SO-101 in MuJoCo viewer")
        return run_script("view_episode.py",
                          ["--commands-npz", commands],
                          executable=viewer_python())
    print(f"Rerunning {commands} on SO-101 in MuJoCo")
    extra = ["--commands-npz", commands,
             "--plot", "outputs/rerun_plot.png",
             "--report", "outputs/rerun_report.json"]
    if args.render_video:
        extra += ["--render-video", args.render_video]
    if args.viewer:
        extra += ["--viewer"]
    rc = run_script("rerun_dataset_in_mujoco.py", extra)
    if rc != 0 or not want_gif:
        return rc
    rc, _ = make_visualization_gif(args, commands)
    if rc == 0:
        print("Watch it move live: python -m app.cli visualize --show")
        print("Then test on the robot, dry-run first: "
              "python -m app.cli replay "
              f"outputs/test/{episode_stem(commands)}_trajectory.npz")
    return rc


def export_episodes(args):
    """Step 1 of dataset creation, train-by-hand env (MediaPipe):
    videos -> validated episode exports (images + commands)."""
    if not _require_mediapipe():
        return 2
    extra = ["--videos", args.videos, "--calibration", args.calibration,
             "--task", args.task, "--repo-id", args.repo_id,
             "--root", args.root, "--export-dir", args.export_dir]
    if args.depth_model:
        extra += ["--depth-model", args.depth_model]
    return run_script("videos_to_dataset.py", extra)


def write_dataset_cmd(args):
    """Step 2, lerobot-tbh env (LeRobot): episode exports -> dataset."""
    extra = ["--episodes", args.episodes, "--task", args.task,
             "--repo-id", args.repo_id, "--root", args.root]
    return run_script("episodes_to_dataset.py", extra)


def dataset(args):
    # MediaPipe (numpy<2) and LeRobot 0.7.1 (numpy>=2) cannot share an
    # environment, so this cannot be one process. Print the two steps
    # with this command's own arguments filled in.
    depth = f" --depth-model {args.depth_model}" if args.depth_model else ""
    print("Dataset creation is two steps, one per environment:")
    print("  conda activate train-by-hand")
    print(f"  python -m app.cli export-episodes --videos {args.videos!r} "
          f"--task {args.task!r}{depth}")
    print("  conda activate lerobot-tbh")
    print(f"  python -m app.cli write-dataset --episodes outputs/episodes "
          f"--task {args.task!r} --repo-id {args.repo_id} "
          f"--root {args.root}")
    return 2


def replay(args):
    extra = [args.trajectory]
    if args.execute:
        extra += ["--execute", "--port", args.port,
                  "--robot-id", args.robot_id]
    return run_script("send_to_so101.py", extra)


def train_command(args):
    # LeRobot 0.7.1: policy.push_to_hub defaults to True and training
    # validation then requires policy.repo_id. Train locally by default.
    return ["lerobot-train",
            f"--dataset.repo_id={args.repo_id}",
            f"--dataset.root={args.root}",
            "--policy.type=act",
            "--policy.push_to_hub=false",
            f"--output_dir={args.output_dir}",
            "--policy.device=mps"]


def train(args):
    cmd = train_command(args)
    print(" ".join(cmd))
    return subprocess.call(cmd) if args.execute else 0


def rollout_command(args):
    # LeRobot 0.7.1: the episodic strategy records a dataset and requires
    # --dataset.repo_id; "base" is the no-recording autonomous rollout.
    # The head camera must be named "head" so its observation key matches
    # the dataset/policy feature observation.images.head.
    return ["lerobot-rollout",
            "--strategy.type=base",
            "--robot.type=so101_follower",
            f"--robot.port={args.port}",
            f"--robot.id={args.robot_id}",
            "--robot.max_relative_target=5",
            "--robot.cameras={head: {type: opencv, "
            f"index_or_path: {args.camera_index}, width: 640, "
            "height: 480, fps: 30}}",
            f"--policy.path={args.checkpoint}",
            f"--task={args.task}",
            "--display_data=false"]


def rollout(args):
    cmd = rollout_command(args)
    print(" ".join(cmd))
    return subprocess.call(cmd) if args.execute else 0


def main():
    ap = argparse.ArgumentParser(prog="train-by-hand")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add-video"); p.add_argument("video")
    p.add_argument("--task", required=True); p.set_defaults(fn=add_video)
    p = sub.add_parser("test"); p.add_argument("video")
    p.add_argument("--task", default="Move the banana to the plate")
    p.add_argument("--calibration",
                   default="examples/home_top_down_calibration.json")
    p.add_argument("--depth-model"); p.set_defaults(fn=test)
    p = sub.add_parser("visualize")
    p.add_argument("--show", action="store_true",
                   help="open MuJoCo viewer and play the movement")
    p.add_argument("--gif", action="store_true",
                   help="require the README-style GIF (hand + depth + "
                        "SO-101 MuJoCo top/side); by default visualize "
                        "makes it when video + depth.onnx are present")
    p.add_argument("--no-gif", action="store_true",
                   help="report + plot only, no visualization GIF")
    p.add_argument("--video",
                   help="hand video for the GIF "
                        "(default: videos/<episode>.mp4)")
    p.add_argument("--depth-model",
                   help="Depth Anything ONNX for the GIF "
                        "(default: depth.onnx if present)")
    p.add_argument("--gif-output",
                   help="GIF path (default: "
                        "outputs/<episode>_visualization.gif)")
    p.add_argument("--commands-npz",
                   help="default: newest episode from test/dataset")
    p.add_argument("--render-video",
                   help="also try to render MuJoCo mp4 to this path")
    p.add_argument("--viewer", action="store_true",
                   help="open interactive MuJoCo viewer during rerun")
    p.set_defaults(fn=visualize)
    p = sub.add_parser("export-episodes")
    p.add_argument("--videos", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--repo-id", default="you/train-by-hand",
                   help="only used in the printed next-step command")
    p.add_argument("--root", default="outputs/dataset",
                   help="only used in the printed next-step command")
    p.add_argument("--export-dir", default="outputs/episodes")
    p.add_argument("--calibration",
                   default="examples/home_top_down_calibration.json")
    p.add_argument("--depth-model"); p.set_defaults(fn=export_episodes)
    p = sub.add_parser("write-dataset")
    p.add_argument("--episodes", default="outputs/episodes")
    p.add_argument("--task", required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--root", default="outputs/dataset")
    p.set_defaults(fn=write_dataset_cmd)
    p = sub.add_parser("dataset"); p.add_argument("--videos", required=True)
    p.add_argument("--task", required=True); p.add_argument("--repo-id", required=True)
    p.add_argument("--root", default="outputs/dataset")
    p.add_argument("--calibration",
                   default="examples/home_top_down_calibration.json")
    p.add_argument("--depth-model"); p.set_defaults(fn=dataset)
    p = sub.add_parser("replay"); p.add_argument("trajectory")
    p.add_argument("--execute", action="store_true"); p.add_argument("--port")
    p.add_argument("--robot-id", default="black_arm"); p.set_defaults(fn=replay)
    p = sub.add_parser("train"); p.add_argument("--repo-id", required=True)
    p.add_argument("--root", default="outputs/dataset")
    p.add_argument("--output-dir", default="outputs/train")
    p.add_argument("--execute", action="store_true"); p.set_defaults(fn=train)
    p = sub.add_parser("rollout"); p.add_argument("--checkpoint", required=True)
    p.add_argument("--port", required=True); p.add_argument("--robot-id", default="black_arm")
    p.add_argument("--camera-index", type=int, default=0,
                   help="OpenCV index of the head/scene camera")
    p.add_argument("--task", required=True)
    p.add_argument("--execute", action="store_true"); p.set_defaults(fn=rollout)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
