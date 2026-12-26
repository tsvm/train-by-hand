#!/usr/bin/env python3
"""Make the README demo GIF/video.

Layout: top-left your hand video, top-right estimated depth,
bottom-left simulation top view, bottom-right simulation side view.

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--commands-npz", required=True,
                    help="npz with commands_deg (n x 6, gripper 0..100)")
    ap.add_argument("--depth-model", required=True,
                    help="local Depth Anything V2 ONNX file")
    ap.add_argument("--output", default="outputs/visualization.gif")
    ap.add_argument("--render-robot", action="store_true",
                    help="render the real SO-101 mesh (needs OpenGL; "
                         "works on a normal Mac/PC, not headless CI)")
    ap.add_argument("--every", type=int, default=3,
                    help="keep every Nth frame in the GIF")
    args = ap.parse_args()

    import onnxruntime as ort
    from PIL import Image

    sess = ort.InferenceSession(args.depth_model,
                                providers=["CPUExecutionProvider"])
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
    if args.render_robot:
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
            for cam, x0, label in [
                    ({"lookat": [0.25, 0, 0], "distance": 0.9,
                      "azimuth": 90, "elevation": -90}, 0,
                     "simulation top view (SO-101)"),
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
        for proj, label, x0 in [(top, "simulation top view", 20),
                                (side, "simulation side view", 680)]:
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
