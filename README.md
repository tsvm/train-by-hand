# Train by Hand

Teach an SO-101 robot arm a tabletop task from videos of your hand.
No teleoperation hardware, no robot knowledge needed to record a demo.

Record your hand doing the task from above. The pipeline tracks the
hand, estimates gripper opening and height, retargets the motion to
SO-101 joint commands, checks it in MuJoCo simulation, and only then
lets you save a LeRobot dataset, replay on the real arm, or train a
policy.

![Train by Hand demo: hand video on top, SO-101 simulation top and side views below](docs/assets/train-by-hand-demo.gif)

*Top left: a hand moves a banana to a plate, filmed from above. Top
right: depth estimated from that single video. Bottom:
the same motion retargeted to the SO-101 in MuJoCo, top and side
views. No teleoperation, no depth camera, no markers in this demo.
Regenerate it with `scripts/make_demo_gif.py` (video + episode
commands + depth model in, GIF out).*

## Why

Teleoperation is the bottleneck for teaching small robot arms at home:
leader arms cost money, take space, and intimidate nontechnical users.
Everyone already knows how to show a task with their hand. Train by
Hand turns that showing into robot data — with simulation checking
every episode before it can become training data or real motion.

## Repository layout

```
app/            user-facing modules + CLI (upload, process, visualize,
                dataset, replay_robot, policy)
train_by_hand/  core library (schema, retargeting, replay, scoring,
                depth height, hand input)
scripts/        pipeline scripts, each runnable alone
model/          SO-101 MuJoCo model (TheRobotStudio SO-ARM100)
examples/       default home top-down calibration
tests/          unit tests
docs/assets/    README media
GUIDE.md        detailed steps and explanations
DESIGN.md       design decisions and contracts
```

## Quickstart

```bash
# Setup
# Two environments: MediaPipe 0.10.21 needs numpy<2, LeRobot 0.7.1
# needs numpy>=2. They cannot share one environment.
conda create -y -n train-by-hand python=3.12
conda activate train-by-hand
conda install ffmpeg=7.1.1 -c conda-forge
pip install mujoco==3.6.0
pip install -r requirements.txt -r requirements-camera.txt
# test / visualize / make_demo_gif run in this environment

conda create -y -n lerobot-tbh python=3.12
conda activate lerobot-tbh
conda install ffmpeg=7.1.1 -c conda-forge
pip install 'lerobot[training,hardware]==0.7.1'
pip install mujoco==3.6.0 -r requirements.txt
# dataset / replay / train / rollout run in this environment

# 1. Add a hand video
python -m app.cli add-video videos/demo1.mp4 --task "Move the banana to the plate"

# 2. Test it in simulation (no LeRobot needed for this step)
python -m app.cli test videos/demo1.mp4 --depth-model depth.onnx

# 3. Visualize the result in MuJoCo (top + side, report, plot)
python -m app.cli visualize          # report + plot
python -m app.cli visualize --show   # watch SO-101 move in MuJoCo viewer
python -m mujoco.viewer --mjcf=model/scene.xml
```

`--depth-model` is a local Depth Anything V2 ONNX file (about 26 MB).
Get it either way:

```bash
# Script (shows source and size, asks before downloading)
python scripts/download_depth_model.py
```

Or manually: download `onnx/model_quantized.onnx` from
[onnx-community/depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small)
on Hugging Face and save it as `depth.onnx` in the repository root.
Your videos are never uploaded; only model weights download.

## Full flow

```bash
# Many videos -> LeRobot dataset, two steps (MediaPipe needs numpy<2,
# LeRobot 0.7.1 needs numpy>=2, so they cannot share an environment)
conda activate train-by-hand
python -m app.cli export-episodes --videos 'videos/*.mp4' \
  --task "Move the banana to the plate" --depth-model depth.onnx
conda activate lerobot-tbh
python -m app.cli write-dataset --episodes outputs/episodes \
  --task "Move the banana to the plate" \
  --repo-id you/train-by-hand --root outputs/dataset

# Replay one validated episode on the real arm (dry-run first)
python -m app.cli replay outputs/test/episode_trajectory.npz
python -m app.cli replay outputs/test/episode_trajectory.npz \
  --execute --port /dev/tty.usbmodemXXXX --robot-id black_arm

# Train a policy from the dataset, then run it on the robot
python -m app.cli train --repo-id you/train-by-hand --root outputs/dataset
python -m app.cli rollout \
  --checkpoint outputs/train/checkpoints/last/pretrained_model \
  --port /dev/tty.usbmodemXXXX --robot-id black_arm \
  --task "Move the banana to the plate"
```

Train/rollout print the exact LeRobot commands first; add `--execute`
to run them.

## How to record a good demo

- Fixed camera looking straight down at the table. Phone on a stand is fine.
- One hand, one object, tabletop pick-and-place.
- Move slower than natural. Fast segments become joint-velocity spikes.
- Keep the hand in frame the whole time.
- Optional: touch the table for 1 second at start and end. This anchors
  height and removes depth drift. We are evaluating with vs without;
  it is not required.
- Optional: a printed marker/mat of known size in frame fixes position
  scale. Without it, scale is assumed.

Bad videos are rejected with plain-language reasons — hand left frame,
too fast, no grasp detected, outside workspace — instead of silently
becoming bad training data.

## Modules

- `app/upload.py` — add a hand video with task metadata.
- `app/process.py` — video → landmarks → gripper → depth height → IK →
  SO-101 commands, with MuJoCo gate and quality checks.
- `app/visualize.py` — MuJoCo rerun, top + side views, viewer.
- `app/dataset.py` — one or many videos → LeRobot dataset.
- `app/replay_robot.py` — replay a validated episode on the real arm.
- `app/policy.py` — train ACT; roll the policy out on the robot.
- `app/cli.py` — one entry point for all steps.
- `scripts/` — the underlying pipeline scripts, each runnable alone.
- `train_by_hand/` — core library: schema, retargeting, replay, scoring.
- `model/` — SO-101 MuJoCo model (TheRobotStudio SO-ARM100,
  `scene.xml` + `so101_new_calib.xml` + `assets/`).
- `examples/home_top_down_calibration.json` — default calibration:
  thumb-opposition gripper, depth height auto-calibrated per video.
- `GUIDE.md` — detailed steps and explanations. `DESIGN.md` — design.

## Safety

- Simulation first, always. An episode must pass the MuJoCo gate
  (IK success, TCP error, joint limits) before dataset or robot use.
- Robot replay is dry-run by default. `--execute` is explicit.
- Before first real-arm run, verify calibration zero, joint signs and
  gripper direction against your physical arm, raised and slow.

## Current assumptions and limitations

- Top-down fixed camera; tabletop pick-and-place; gripper points down.
  Not pouring, inserting, or bimanual tasks.
- Gripper from thumb opposition, so whole-hand grasps work; pinch
  demos also work.
- Height from monocular relative depth, auto-calibrated per video
  between assumed grasp/lift endpoints. Shape is measured;
  centimetres are approximate until touch/marker calibration.
- Position scale assumed unless marker/mat calibration is supplied.
- One hand, one object.

## Tests

```bash
python scripts/run_synthetic_test.py
python -m unittest discover -s tests
```

## Status

Working pipeline, tested in simulation on real hand videos:
hand found 125/125 frames, MuJoCo gate passed, TCP median error
under 4 mm on the demo above. Real-arm replay and policy training
run through LeRobot; verify signs/zero on your arm first (Safety).

## Credits and licence

Made by [Tsvetomila Mihaylova](https://www.tsvm.net) using Muse by Meta.

Code: MIT, see `LICENSE`. SO-101 model in `model/` from
[TheRobotStudio SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100),
Apache-2.0, see `model/LICENSE`.
Depth estimation: Depth Anything V2 (local ONNX, user-supplied).
Hand tracking: MediaPipe. Simulation: MuJoCo. IK: mink.
Dataset/policy: LeRobot.
