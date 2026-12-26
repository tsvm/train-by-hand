#!/usr/bin/env python3
"""Hand videos -> validated SO-101 LeRobot dataset.

Each video is one episode:
  video frames -> MediaPipe landmarks -> pinch targets -> mink IK
  -> MuJoCo replay score (episode rejected if it fails)
  -> LeRobotDataset frame: observation.images.head (original frame),
     observation.state (joint command at t, degrees, gripper 0..100),
     action (joint command at t+1), task string.

Example:
  .venv/bin/python scripts/videos_to_dataset.py \
    --videos 'videos/*.mp4' --calibration outputs/calibration.json \
    --task 'Move the banana to the plate' \
    --repo-id tsvetomila/train-by-hand-banana \
    --root outputs/lerobot_dataset

Notes:
- Run in the Python environment where LeRobot is installed. Without
  LeRobot, intermediate episode files are still written and the script
  stops before dataset creation with a clear message.
- Height: calibration "height_mode": "constant" (default, height_m plane)
  or "depth" (Depth Anything V2 relative depth -> two-point calibrated
  height, phase-gated so placing descends; needs --depth-model pointing
  at a local ONNX file, nothing is downloaded). See GUIDE.md.
- Training images show a human hand; rollout camera sees the robot.
  That visual gap is the known Train by Hand risk, measured by trials.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand import JOINT_NAMES
from train_by_hand.depth_height import depth_height_m, ema
from train_by_hand.hand_input import gripper_signal, hand_log_to_targets
from train_by_hand.retarget import load_model, retarget
from train_by_hand.replay import replay
from train_by_hand.scoring import score

SCENE = ROOT / "model" / "scene.xml"
IMAGE_W, IMAGE_H = 640, 480


def read_video(path, target_fps):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    step = max(1, round(src_fps / target_fps))
    frames, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frame = cv2.resize(frame, (IMAGE_W, IMAGE_H))
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return frames


def landmarks_from_images(images, fps):
    import mediapipe as mp
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                     min_detection_confidence=0.5,
                                     min_tracking_confidence=0.5)
    frames = []
    for i, img in enumerate(images):
        result = hands.process(img)
        if not result.multi_hand_landmarks:
            frames.append(None)
            continue
        lm = result.multi_hand_landmarks[0].landmark
        frames.append({"timestamp": i / fps, "image_width": IMAGE_W,
                       "image_height": IMAGE_H,
                       "landmarks": [[p.x, p.y, p.z] for p in lm]})
    return frames


def build_episode(images, landmark_frames, calibration, model, fps,
                  depth_model=None):
    """Returns (episode_dict, report). Drops no-hand frames, reports coverage."""
    kept = [(img, lm) for img, lm in zip(images, landmark_frames) if lm is not None]
    coverage = len(kept) / max(1, len(images))
    if len(kept) < 10:
        return None, {"passed": False, "reason": f"only {len(kept)} hand frames",
                      "coverage": coverage}
    kept_images = [k[0] for k in kept]
    kept_landmarks = [k[1] for k in kept]
    # Re-time kept frames uniformly at dataset fps.
    for i, lm in enumerate(kept_landmarks):
        lm = dict(lm)
        lm["timestamp"] = i / fps
        kept_landmarks[i] = lm
    height_mode = calibration.get("height_mode", "constant")
    height_info = {"height_mode": height_mode}
    if height_mode == "depth":
        if not depth_model:
            raise SystemExit(
                'calibration height_mode is "depth" but no --depth-model '
                "given; pass a local Depth Anything V2 ONNX file")
        gripper = gripper_signal(kept_landmarks, calibration)
        heights, signal = depth_height_m(kept_images, kept_landmarks,
                                         gripper, calibration, depth_model)
        calibration = {**calibration, "height_m": heights.tolist()}
        height_info.update({
            "depth_signal_median": float(np.median(signal)),
            "depth_calibration": calibration.get("depth_calibration"),
            "depth_signal_low_auto": calibration.get(
                "depth_signal_low_auto"),
            "depth_signal_high_auto": calibration.get(
                "depth_signal_high_auto"),
            "height_m_min": float(heights.min()),
            "height_m_median": float(np.median(heights)),
            "height_m_max": float(heights.max()),
            "height_note": "relative-depth estimate, two-point "
                           "calibration, phase-gated placing descent",
        })
    elif height_mode != "constant":
        raise SystemExit(f'unknown height_mode {height_mode!r} '
                         '(expected "constant" or "depth")')
    timestamps, targets, gripper = hand_log_to_targets(kept_landmarks, calibration)
    # Landmark/depth jitter otherwise becomes joint-velocity spikes in the
    # dataset (740 deg/s max on the banana video unsmoothed). Smooth x/y
    # and gripper; z is left alone because depth height is already
    # smoothed and phase-gated. Set alphas to 1.0 in calibration to disable.
    xy_alpha = float(calibration.get("target_smooth_alpha", 0.35))
    grip_alpha = float(calibration.get("gripper_smooth_alpha", 0.5))
    if xy_alpha < 1.0:
        targets[:, :2] = ema(targets[:, :2], xy_alpha)
    if grip_alpha < 1.0:
        gripper = ema(gripper, grip_alpha)
    height_info.update({"target_smooth_alpha": xy_alpha,
                        "gripper_smooth_alpha": grip_alpha})
    traj = retarget(model, timestamps, targets, gripper,
                    metadata={"source": "video", **height_info})
    report = score(traj, replay(model, traj))
    report["coverage"] = coverage
    report.update(height_info)
    commands_deg = np.hstack([np.rad2deg(traj.joint_targets_rad[:, :5]),
                              (traj.gripper_norm * 100.0)[:, None]]).astype(np.float32)
    episode = {"images": kept_images, "commands_deg": commands_deg,
               "trajectory": traj}
    return episode, report


def write_dataset(episodes, task, repo_id, root, fps, dataset_cls=None):
    if dataset_cls is None:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset as dataset_cls
        except ImportError:
            try:
                from lerobot.common.datasets.lerobot_dataset import LeRobotDataset as dataset_cls
            except ImportError:
                raise SystemExit(
                    "LeRobot not installed in this environment. Intermediate "
                    "episode files were written; rerun with the Python env "
                    "where LeRobot works to create the dataset.")
    features = {
        "observation.images.head": {"dtype": "video",
                                    "shape": (IMAGE_H, IMAGE_W, 3),
                                    "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (6,),
                              "names": list(JOINT_NAMES)},
        "action": {"dtype": "float32", "shape": (6,),
                   "names": list(JOINT_NAMES)},
    }
    dataset = dataset_cls.create(repo_id=repo_id, fps=fps, features=features,
                                 root=Path(root), robot_type="so101_follower",
                                 use_videos=True)
    for ep in episodes:
        cmds = ep["commands_deg"]
        for i, img in enumerate(ep["images"]):
            nxt = cmds[min(i + 1, len(cmds) - 1)]
            dataset.add_frame({
                "observation.images.head": img,
                "observation.state": cmds[i],
                "action": nxt,
                "task": task,
            })
        dataset.save_episode()
    if hasattr(dataset, "finalize"):
        dataset.finalize()
    return dataset


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="glob, e.g. 'videos/*.mp4'")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", default="outputs/lerobot_dataset")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--height-m", type=float)
    ap.add_argument("--depth-model",
                    help="local Depth Anything V2 ONNX file; required when "
                         'calibration height_mode is "depth"')
    ap.add_argument("--include-failed", action="store_true",
                    help="include episodes that fail MuJoCo gate (not recommended)")
    ap.add_argument("--intermediate-only", action="store_true",
                    help="process + MuJoCo gate + episode files only; "
                         "do not create a LeRobot dataset")
    ap.add_argument("--episode-dir",
                    help="where episode trajectory/commands/reports go "
                         "(default: <root parent>/video_episodes)")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.videos))
    if not paths:
        print(f"No videos match {args.videos}")
        return 2
    calibration = json.loads(Path(args.calibration).read_text())
    if args.height_m is not None:
        calibration["height_m"] = args.height_m
    model = load_model(str(SCENE))
    out_dir = (Path(args.episode_dir) if args.episode_dir
               else Path(args.root).parent / "video_episodes")
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes, reports = [], []
    for path in paths:
        print(f"Processing {path}")
        images = read_video(path, args.fps)
        landmarks = landmarks_from_images(images, args.fps)
        episode, report = build_episode(images, landmarks, calibration,
                                        model, args.fps,
                                        depth_model=args.depth_model)
        report["video"] = path
        reports.append(report)
        print(json.dumps(report, indent=2))
        if episode is None:
            continue
        stem = Path(path).stem
        episode["trajectory"].save(out_dir / f"{stem}_trajectory.npz")
        np.savez(out_dir / f"{stem}_commands.npz",
                 commands_deg=episode["commands_deg"])
        if report["passed"] or args.include_failed:
            episodes.append(episode)
        else:
            print(f"Episode {stem} REJECTED by MuJoCo gate; not in dataset.")
    (out_dir / "reports.json").write_text(json.dumps(reports, indent=2))
    if not episodes:
        print("No episodes passed; dataset not created. See reports.json")
        return 1
    if args.intermediate_only:
        print(f"Intermediate episodes written: {out_dir} "
              f"({len(episodes)} passed MuJoCo gate)")
        return 0
    write_dataset(episodes, args.task, args.repo_id, args.root, args.fps)
    print(f"Dataset written: {args.root} ({len(episodes)} episodes)")
    print("Train with lerobot-train --dataset.repo_id=... "
          f"--dataset.root={args.root} --policy.type=act")
    return 0


if __name__ == "__main__":
    sys.exit(main())
