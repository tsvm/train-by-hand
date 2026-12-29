#!/usr/bin/env python3
"""Make the README demo GIF/video.

Layout: top-left your hand video, top-right estimated depth,
bottom-left MediaPipe landmarks actually used (debug view),
bottom-right simulation side view.

Example:
  python scripts/make_demo_gif.py \
    --video videos/demo1.mp4 \
    --commands-npz outputs/test/episode_commands.npz \
    --depth-model depth.onnx \
    --output outputs/visualization.gif
"""
import argparse
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rerun_dataset_in_mujoco import commands_to_q
from train_by_hand.retarget import load_model


def depth_frame(sess, frame):
    img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (518, 294))
    x = (img.astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / \
        [0.229, 0.224, 0.225]
    d = np.squeeze(sess.run(
        None, {"pixel_values": x.transpose(2, 0, 1)[None].astype(np.float32)}
    )[0])
    dn = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(dn, cv2.COLORMAP_INFERNO)


USED = {0: ("wrist", (255, 200, 0)), 4: ("thumb tip", (0, 0, 255)),
        8: ("index tip", (0, 180, 0)), 9: ("middle MCP", (255, 0, 255))}


def landmark_panel(hands, frame):
    """Debug panel: all 21 landmarks faint, the used ones highlighted.

    Used: 4 thumb tip + 8 index tip -> midpoint = grasp point;
    4 -> 9 distance / 0 -> 9 distance = thumb-opposition gripper signal.
    """
    panel = cv2.resize(frame, (640, 360))
    panel = (panel * 0.65).astype(np.uint8)
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cv2.putText(panel, "MediaPipe landmarks used", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if not res.multi_hand_landmarks:
        cv2.putText(panel, "no hand found", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return panel
    lm = res.multi_hand_landmarks[0].landmark
    pts = [(int(l.x * 640), int(l.y * 360)) for l in lm]
    for i, pt in enumerate(pts):
        if i not in USED:
            cv2.circle(panel, pt, 3, (160, 160, 160), -1)
    grasp = ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)
    cv2.line(panel, pts[4], pts[8], (0, 255, 255), 2)
    cv2.line(panel, pts[4], pts[9], (255, 0, 255), 2)
    cv2.line(panel, pts[0], pts[9], (255, 200, 0), 2)
    offsets = {0: (12, 4), 4: (-92, 26), 8: (-40, -16), 9: (12, -10)}
    for i, (label, colour) in USED.items():
        cv2.circle(panel, pts[i], 9, colour, -1)
        cv2.circle(panel, pts[i], 9, (255, 255, 255), 2)
        dx, dy = offsets[i]
        cv2.putText(panel, f"{i} {label}", (pts[i][0] + dx, pts[i][1] + dy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    cv2.drawMarker(panel, grasp, (0, 255, 255), cv2.MARKER_CROSS, 24, 3)
    cv2.putText(panel, "grasp point", (grasp[0] + 14, grasp[1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    scale = np.linalg.norm(np.array(pts[0]) - np.array(pts[9]))
    ratio = np.linalg.norm(np.array(pts[4]) - np.array(pts[9])) / max(scale, 1e-9)
    cv2.putText(panel, f"opposition ratio {ratio:.2f} (low=close)",
                (10, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--commands-npz", required=True,
                    help="npz with commands_deg (n x 6, gripper 0..100)")
    ap.add_argument("--depth-model", required=True,
                    help="local Depth Anything V2 ONNX file")
    ap.add_argument("--output", default="outputs/visualization.gif")
    ap.add_argument("--render-robot", action="store_true", default=True,
                    help="render the real SO-101 mesh in the side view "
                         "(default; needs OpenGL, works on a normal "
                         "Mac/PC, not headless CI)")
    ap.add_argument("--skeleton", action="store_true",
                    help="force the skeleton side view instead of the "
                         "rendered SO-101")
    ap.add_argument("--every", type=int, default=3,
                    help="keep every Nth frame in the GIF")
    args = ap.parse_args()

    import onnxruntime as ort
    from PIL import Image

    sess = ort.InferenceSession(args.depth_model,
                                providers=["CPUExecutionProvider"])
    import mediapipe as mp
    hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=1,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cmds = np.load(args.commands_npz)["commands_deg"]
    model = load_model(str(ROOT / "model" / "scene.xml"))
    data = mujoco.MjData(model)
    q = commands_to_q(cmds)
    data.qpos[:] = q[0]
    data.ctrl[:] = q[0]
    mujoco.mj_forward(model, data)
    tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    steps = max(1, int((1 / 30) / model.opt.timestep))

    def top(p):  # robot y-positive is left = screen left
        return (int(320 - p[1] * 700), int(620 - p[0] * 700))

    def side(p):
        return (int(700 + p[0] * 700), int(620 - p[2] * 700))

    renderer = None
    if args.render_robot and not args.skeleton:
        try:
            renderer = mujoco.Renderer(model, 360, 640)
        except Exception as e:
            print(f"Robot rendering unavailable here ({e}); "
                  "falling back to skeleton views. On your Mac, "
                  "python -m mujoco.viewer --mjcf=model/scene.xml "
                  "shows the full arm.")
    cap = cv2.VideoCapture(args.video)
    frames = []
    for i in range(len(cmds)):
        ok, frame = cap.read()
        if not ok:
            break
        data.ctrl[:] = q[i]
        for _ in range(steps):
            mujoco.mj_step(model, data)
        if i % args.every:
            continue
        canvas = np.full((720, 1280, 3), 245, np.uint8)
        canvas[:360, :640] = cv2.resize(frame, (640, 360))
        cv2.putText(canvas, "your hand (top camera)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        canvas[:360, 640:] = cv2.resize(depth_frame(sess, frame), (640, 360))
        cv2.putText(canvas, "estimated depth", (650, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if renderer is not None:
            canvas[360:, :640] = landmark_panel(hands, frame)
            for cam, x0, label in [
                    ({"lookat": [0.25, 0, 0.1], "distance": 0.9,
                      "azimuth": 0, "elevation": -10}, 640,
                     "simulation side view (SO-101)")]:
                c = mujoco.MjvCamera()
                c.lookat[:] = cam["lookat"]; c.distance = cam["distance"]
                c.azimuth = cam["azimuth"]; c.elevation = cam["elevation"]
                renderer.update_scene(data, camera=c)
                canvas[360:, x0:x0 + 640] = cv2.cvtColor(
                    renderer.render(), cv2.COLOR_RGB2BGR)
                cv2.putText(canvas, label, (x0 + 10, 390),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            small = cv2.resize(canvas, (800, 450))
            frames.append(Image.fromarray(
                cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            ).convert("P", palette=Image.ADAPTIVE, colors=128))
            continue
        pts = [np.zeros(3)] + [data.xanchor[j].copy() for j in range(5)] + \
            [data.site_xpos[tcp].copy()]
        canvas[360:, :640] = landmark_panel(hands, frame)
        for proj, label, x0 in [(side, "simulation side view", 680)]:
            cv2.putText(canvas, label, (x0, 400),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            if proj is side:
                cv2.line(canvas, (680, 620), (1240, 620), (150, 150, 150), 2)
            for a, b in zip(pts, pts[1:]):
                cv2.line(canvas, proj(a), proj(b), (30, 30, 200), 6)
            for p in pts:
                cv2.circle(canvas, proj(p), 6, (0, 0, 0), -1)
            cv2.circle(canvas, proj(pts[-1]), 10, (0, 160, 0), -1)
        cv2.putText(canvas, f"gripper {cmds[i, 5]:.0f}", (680, 690),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        small = cv2.resize(canvas, (800, 450))
        frames.append(Image.fromarray(
            cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ).convert("P", palette=Image.ADAPTIVE, colors=128))
    cap.release()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.output, save_all=True, append_images=frames[1:],
                   duration=100, loop=0, optimize=True)
    print(f"Saved {args.output} ({len(frames)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
