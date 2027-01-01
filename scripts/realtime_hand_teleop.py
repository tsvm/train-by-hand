#!/usr/bin/env python3
"""Real-time hand teleoperation of SO-101, simulation first.

Two cameras:
  --hand-camera   sees your hand (MediaPipe pinch tracking)
  --scene-camera  sees robot + object (dataset observation, optional)

Modes:
  sim (default)   hand drives MuJoCo viewer
  --robot         hand drives real SO-101 via LeRobot (explicit opt-in)
  --robot --sim   both at once: real arm + MuJoCo mirror

Debug window (always): hand image with used landmarks highlighted
(0 wrist, 4 thumb tip, 8 index tip, 9 middle MCP, grasp midpoint,
opposition ratio), estimated depth panel with --depth-model,
target/gripper/FPS readout.

Recording: with --scene-camera + --record-root + --repo-id + --task,
each run records one LeRobot episode: scene image, state=command at t,
action=command at t+1 (degrees, gripper 0..100). Press q to finish/save.

Safety: workspace box, target smoothing, per-step joint delta cap,
hand-lost watchdog (hold pose, stop after --hand-lost-timeout),
max_relative_target on the robot, q/Esc stop.

Examples:
  .venv/bin/python scripts/realtime_hand_teleop.py \
    --hand-camera 0 --calibration outputs/calibration.json
  .venv/bin/python scripts/realtime_hand_teleop.py \
    --hand-camera 0 --scene-camera 1 --calibration outputs/calibration.json \
    --robot --port /dev/tty.usbmodemXXXX --robot-id black_arm \
    --record-root outputs/teleop_dataset \
    --repo-id tsvetomila/train-by-hand-teleop \
    --task 'Move the banana to the plate'
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from train_by_hand import JOINT_NAMES
from train_by_hand.hand_input import hand_log_to_targets
from train_by_hand.retarget import load_model, retarget

SCENE = ROOT / "model" / "scene.xml"
WORKSPACE = {"x": (0.15, 0.42), "y": (-0.20, 0.20), "z": (0.05, 0.35)}


class TeleopController:
    """One landmark frame -> one capped SO-101 command (degrees)."""

    def __init__(self, model, calibration, smooth_alpha=0.35,
                 max_joint_step_deg=4.0):
        self.model = model
        self.calibration = dict(calibration)
        if isinstance(self.calibration.get("height_m"), (list, tuple)):
            # Per-frame heights only exist in offline fake-camera tests.
            self.calibration["height_m"] = float(
                np.median(self.calibration["height_m"]))
        self.alpha = smooth_alpha
        self.max_step = max_joint_step_deg
        self.prev_target = None
        self.prev_command = None
        self.q_init = None

    def step(self, landmark_frame):
        _, targets, gripper = hand_log_to_targets([landmark_frame],
                                                  self.calibration)
        target = targets[0].copy()
        for axis, (lo, hi) in enumerate(WORKSPACE.values()):
            target[axis] = np.clip(target[axis], lo, hi)
        if self.prev_target is not None:
            target = self.alpha * target + (1 - self.alpha) * self.prev_target
        self.prev_target = target
        traj = retarget(self.model, np.array([0.0]), target[None],
                        gripper, home_q=self.q_init)
        self.q_init = traj.joint_targets_rad[0]
        command = np.hstack([np.rad2deg(traj.joint_targets_rad[0, :5]),
                             [traj.gripper_norm[0] * 100.0]])
        if self.prev_command is not None:
            delta = np.clip(command - self.prev_command,
                            -self.max_step, self.max_step)
            command = self.prev_command + delta
        self.prev_command = command
        return command, target


def command_to_action(command):
    return {f"{name}.pos": float(command[i])
            for i, name in enumerate(JOINT_NAMES)}


USED = {0: ("wrist", (255, 200, 0)), 4: ("thumb", (0, 0, 255)),
        8: ("index", (0, 180, 0)), 9: ("midMCP", (255, 0, 255))}


def draw_used_landmarks(cv2, frame, lm):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for i, pt in enumerate(pts):
        if i not in USED:
            cv2.circle(frame, pt, 3, (160, 160, 160), -1)
    grasp = ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)
    cv2.line(frame, pts[4], pts[8], (0, 255, 255), 2)
    cv2.line(frame, pts[4], pts[9], (255, 0, 255), 2)
    cv2.line(frame, pts[0], pts[9], (255, 200, 0), 2)
    for i, (label, colour) in USED.items():
        cv2.circle(frame, pts[i], 8, colour, -1)
        cv2.putText(frame, f"{i} {label}", (pts[i][0] + 10, pts[i][1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    cv2.drawMarker(frame, grasp, (0, 255, 255), cv2.MARKER_CROSS, 24, 3)
    scale = np.linalg.norm(np.array(pts[0]) - np.array(pts[9]))
    ratio = np.linalg.norm(np.array(pts[4]) - np.array(pts[9])) / max(scale, 1e-9)
    cv2.putText(frame, f"opposition {ratio:.2f} low=close",
                (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2)


def make_depth_panel(cv2, sess, frame):
    img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (518, 294))
    x = (img.astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / \
        [0.229, 0.224, 0.225]
    d = np.squeeze(sess.run(
        None, {"pixel_values": x.transpose(2, 0, 1)[None].astype(np.float32)}
    )[0])
    dn = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    panel = cv2.applyColorMap(dn, cv2.COLORMAP_INFERNO)
    cv2.putText(panel, "estimated depth", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return panel


class DebugWindow:
    """OpenCV window in a child process.

    On macOS the MuJoCo viewer needs mjpython (main thread), and
    cv2.imshow in that process crashes with an unknown C++ exception.
    So frames go to a plain-python child that owns the window.
    """

    VIEWER = (
        "import sys,struct,cv2,numpy as np\n"
        "while True:\n"
        " h=sys.stdin.buffer.read(4)\n"
        " if len(h)<4: break\n"
        " n=struct.unpack('<I',h)[0]\n"
        " buf=sys.stdin.buffer.read(n)\n"
        " if len(buf)<n: break\n"
        " img=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)\n"
        " cv2.imshow('teleop debug: hand + landmarks | depth (q in terminal)',img)\n"
        " cv2.waitKey(1)\n"
    )

    def __init__(self, cv2):
        self.cv2 = cv2
        exe = sys.executable
        if os.path.basename(exe).startswith("mjpython"):
            exe = os.path.join(os.path.dirname(exe), "python")
        self.proc = subprocess.Popen(
            [exe, "-c", self.VIEWER], stdin=subprocess.PIPE)

    def show(self, frame):
        if self.proc.poll() is not None:
            return
        ok, buf = self.cv2.imencode(
            ".jpg", frame, [self.cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            return
        try:
            self.proc.stdin.write(struct.pack("<I", len(buf)))
            self.proc.stdin.write(buf.tobytes())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand-camera", type=int, required=True)
    ap.add_argument("--scene-camera", type=int)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--robot", action="store_true",
                    help="drive real arm; default is MuJoCo sim")
    ap.add_argument("--sim", action="store_true",
                    help="also show MuJoCo sim (with --robot: both)")
    ap.add_argument("--depth-model",
                    help="Depth Anything ONNX for live depth panel")
    ap.add_argument("--gripper-mode", choices=["pinch", "thumb_opposition"],
                    help="override calibration gripper mode")
    ap.add_argument("--opposition-close", type=float)
    ap.add_argument("--opposition-open", type=float)
    ap.add_argument("--pinch-close-px", type=float)
    ap.add_argument("--pinch-open-px", type=float)
    ap.add_argument("--depth-every", type=int, default=3,
                    help="run depth every N frames (default 3)")
    ap.add_argument("--port")
    ap.add_argument("--robot-id", default="black_arm")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--smooth-alpha", type=float, default=0.35)
    ap.add_argument("--max-joint-step-deg", type=float, default=4.0)
    ap.add_argument("--max-relative-target", type=float, default=5.0)
    ap.add_argument("--hand-lost-timeout", type=float, default=30.0,
                    help="stop after hand unseen this long (default 30s)")
    ap.add_argument("--record-root")
    ap.add_argument("--repo-id")
    ap.add_argument("--task")
    args = ap.parse_args()

    record = bool(args.record_root)
    if record and not (args.scene_camera is not None and args.repo_id and args.task):
        print("Recording needs --scene-camera, --repo-id and --task")
        return 2
    if args.robot and not args.port:
        print("--robot needs --port")
        return 2

    try:
        import cv2
        import mediapipe as mp
    except ImportError:
        print("Install: .venv/bin/pip install -r requirements-camera.txt")
        return 2

    calibration = json.loads(Path(args.calibration).read_text())
    if args.gripper_mode:
        calibration["gripper_mode"] = args.gripper_mode
    for key, val in [("opposition_close_ratio", args.opposition_close),
                     ("opposition_open_ratio", args.opposition_open),
                     ("pinch_close_px", args.pinch_close_px),
                     ("pinch_open_px", args.pinch_open_px)]:
        if val is not None:
            calibration[key] = val
    model = load_model(str(SCENE))
    controller = TeleopController(model, calibration, args.smooth_alpha,
                                  args.max_joint_step_deg)

    hand_cap = cv2.VideoCapture(args.hand_camera)
    scene_cap = (cv2.VideoCapture(args.scene_camera)
                 if args.scene_camera is not None else None)
    if not hand_cap.isOpened():
        print(f"Cannot open hand camera {args.hand_camera}")
        return 2
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                     min_detection_confidence=0.5,
                                     min_tracking_confidence=0.5)

    depth_sess = None
    if args.depth_model:
        import onnxruntime as ort
        depth_sess = ort.InferenceSession(
            args.depth_model, providers=["CPUExecutionProvider"])
    depth_panel = None
    frame_i = 0

    robot = None
    viewer = None
    data = None
    if args.robot:
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError:
            from lerobot.common.robots.so101_follower import SO101Follower, SO101FollowerConfig
        robot = SO101Follower(SO101FollowerConfig(
            port=args.port, id=args.robot_id,
            max_relative_target=args.max_relative_target))
        robot.connect()
        print("Real arm connected. Workspace clear? Hand on power. q stops.")
    if args.sim or not args.robot:
        import mujoco
        import mujoco.viewer
        data = mujoco.MjData(model)
        viewer = mujoco.viewer.launch_passive(model, data)
        print("MuJoCo teleop. Move pinch in hand camera. Ctrl+C stops.")

    debug_window = DebugWindow(cv2)
    recorded = []  # (scene_image_rgb, command_deg)
    last_hand = time.monotonic()
    period = 1.0 / args.fps
    try:
        while True:
            t0 = time.monotonic()
            ok, frame = hand_cap.read()
            if not ok:
                continue
            scene_img = None
            if scene_cap is not None:
                ok_s, sframe = scene_cap.read()
                if ok_s:
                    sframe = cv2.resize(sframe, (640, 480))
                    scene_img = cv2.cvtColor(sframe, cv2.COLOR_BGR2RGB)
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if result.multi_hand_landmarks:
                last_hand = time.monotonic()
                lm = result.multi_hand_landmarks[0].landmark
                h, w = frame.shape[:2]
                landmark_frame = {"timestamp": 0.0, "image_width": w,
                                  "image_height": h,
                                  "landmarks": [[p.x, p.y, p.z] for p in lm]}
                command, target = controller.step(landmark_frame)
                if robot is not None:
                    robot.send_action(command_to_action(command))
                if viewer is not None:
                    import mujoco
                    q = np.deg2rad(command[:5])
                    gripper_rad = np.interp(command[5], [0, 100],
                                            [-0.174533, 1.7453292])
                    data.ctrl[:] = np.hstack([q, [gripper_rad]])
                    for _ in range(max(1, int(period / model.opt.timestep))):
                        mujoco.mj_step(model, data)
                    viewer.sync()
                if record and scene_img is not None:
                    recorded.append((scene_img, command.copy()))
                draw_used_landmarks(cv2, frame, lm)
                cv2.putText(frame, f"target {np.round(target,2)} "
                            f"gripper {command[5]:.0f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "NO HAND - holding", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if time.monotonic() - last_hand > args.hand_lost_timeout:
                    print("Hand lost too long; stopping.")
                    break
            frame_i += 1
            if depth_sess is not None and frame_i % args.depth_every == 0:
                depth_panel = make_depth_panel(cv2, depth_sess, frame)
            debug = cv2.resize(frame, (640, 480))
            if depth_panel is not None:
                debug = np.hstack([debug, cv2.resize(depth_panel, (640, 480))])
            debug_window.show(debug)
            if viewer is not None and not viewer.is_running():
                break
            elapsed = time.monotonic() - t0
            if elapsed < period:
                time.sleep(period - elapsed)
    finally:
        debug_window.close()
        hand_cap.release()
        if scene_cap is not None:
            scene_cap.release()
        cv2.destroyAllWindows()
        if robot is not None:
            robot.disconnect()
        if viewer is not None:
            viewer.close()

    if record and len(recorded) >= 10:
        from videos_to_dataset import write_dataset
        episode = {"images": [r[0] for r in recorded],
                   "commands_deg": np.array([r[1] for r in recorded],
                                            dtype=np.float32)}
        write_dataset([episode], args.task, args.repo_id, args.record_root,
                      int(args.fps))
        print(f"Recorded episode: {len(recorded)} frames -> {args.record_root}")
    elif record:
        print(f"Only {len(recorded)} frames recorded; episode discarded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
