#!/usr/bin/env python3
"""Whole hand-to-SO101-command pipeline, simulation first.

Input: webcam (MediaPipe) OR a raw landmark JSONL log.
Output: canonical trajectory .npz, hardware-boundary actions .csv,
MuJoCo replay score printed as JSON. Optional MuJoCo viewer playback.

Examples:
  # From a recorded/fake landmark log (no camera needed)
  .venv/bin/python scripts/hand_to_commands.py \
    --landmark-log outputs/fake_camera_hand_log.jsonl \
    --calibration outputs/fake_camera_calibration.json \
    --out-prefix outputs/hand_demo

  # Live webcam for 10 seconds, then MuJoCo replay + score
  .venv/bin/python scripts/hand_to_commands.py --camera 0 --seconds 10 \
    --calibration outputs/calibration.json --out-prefix outputs/hand_demo \
    --viewer
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.hand_input import hand_log_to_targets, load_hand_log
from train_by_hand.retarget import load_model, retarget
from train_by_hand.replay import replay
from train_by_hand.schema import export_actions_csv
from train_by_hand.scoring import score

SCENE = ROOT / "model" / "scene.xml"
# Conservative workspace box in robot metres; targets outside are reported
# and clipped only with --clip-workspace, never silently.
WORKSPACE = {"x": (0.15, 0.42), "y": (-0.20, 0.20), "z": (0.05, 0.35)}


def capture_camera(camera: int, seconds: float):
    try:
        import cv2
        import mediapipe as mp
    except ImportError:
        raise SystemExit("Install camera deps: .venv/bin/pip install -r requirements-camera.txt")
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {camera}")
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                     min_detection_confidence=0.5,
                                     min_tracking_confidence=0.5)
    frames, start = [], time.monotonic()
    print(f"Recording hand for {seconds:.0f}s. Move thumb+index pinch; Ctrl-C to stop early.")
    try:
        while time.monotonic() - start < seconds:
            ok, frame = cap.read()
            if not ok:
                continue
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not result.multi_hand_landmarks:
                continue
            lm = result.multi_hand_landmarks[0].landmark
            h, w = frame.shape[:2]
            frames.append({"timestamp": time.monotonic() - start,
                           "image_width": w, "image_height": h,
                           "landmarks": [[p.x, p.y, p.z] for p in lm]})
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
    if len(frames) < 5:
        raise SystemExit(f"Only {len(frames)} hand frames captured; check camera/lighting")
    return frames


def smooth(targets: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return targets
    out = targets.copy()
    for i in range(1, len(out)):
        out[i] = alpha * targets[i] + (1 - alpha) * out[i - 1]
    return out


def play_viewer(model, traj):
    import mujoco
    import mujoco.viewer
    data = mujoco.MjData(model)
    data.qpos[:] = traj.joint_targets_rad[0]
    data.ctrl[:] = traj.joint_targets_rad[0]
    with mujoco.viewer.launch_passive(model, data) as viewer:
        for i in range(len(traj.timestamps)):
            if not viewer.is_running():
                break
            data.ctrl[:] = traj.joint_targets_rad[i]
            duration = (traj.timestamps[i + 1] - traj.timestamps[i]
                        if i + 1 < len(traj.timestamps) else 1 / 30)
            for _ in range(max(1, int(duration / model.opt.timestep))):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, float(duration)))


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--landmark-log")
    src.add_argument("--camera", type=int)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out-prefix", default="outputs/hand_demo")
    ap.add_argument("--height-m", type=float,
                    help="override pinch height above table (metres)")
    ap.add_argument("--smooth-alpha", type=float, default=0.0,
                    help="EMA alpha 0..1 for target smoothing; 0=off")
    ap.add_argument("--clip-workspace", action="store_true")
    ap.add_argument("--viewer", action="store_true", help="play replay in MuJoCo viewer")
    args = ap.parse_args()

    frames = (load_hand_log(args.landmark_log) if args.landmark_log
              else capture_camera(args.camera, args.seconds))
    calibration = json.loads(Path(args.calibration).read_text())
    if args.height_m is not None:
        calibration["height_m"] = args.height_m
    timestamps, targets, gripper = hand_log_to_targets(frames, calibration)
    targets = smooth(targets, args.smooth_alpha)

    outside = np.zeros(len(targets), bool)
    for axis, (lo, hi) in zip(range(3), WORKSPACE.values()):
        outside |= (targets[:, axis] < lo) | (targets[:, axis] > hi)
    if np.any(outside):
        print(f"WARNING: {int(np.sum(outside))}/{len(targets)} targets outside workspace box {WORKSPACE}")
        if args.clip_workspace:
            for axis, (lo, hi) in zip(range(3), WORKSPACE.values()):
                targets[:, axis] = np.clip(targets[:, axis], lo, hi)
            print("Targets clipped because --clip-workspace was given.")

    model = load_model(str(SCENE))
    traj = retarget(model, timestamps, targets, gripper,
                    metadata={"source": "hand", "frames": len(frames),
                              "calibration": args.calibration})
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    # Save raw log alongside outputs for reprocessing.
    with open(f"{prefix}_hand_log.jsonl", "w") as f:
        for frame in frames:
            f.write(json.dumps(frame) + "\n")
    traj_path = traj.save(f"{prefix}_trajectory.npz")
    csv_path = export_actions_csv(traj, f"{prefix}_actions.csv")
    result = score(traj, replay(model, traj))
    Path(f"{prefix}_report.json").write_text(json.dumps(result, indent=2))
    print(f"Trajectory: {traj_path}")
    print(f"SO101 commands (degrees, gripper 0..100): {csv_path}")
    print(json.dumps(result, indent=2))
    if args.viewer:
        play_viewer(model, traj)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
