# Train by Hand — packaged pipeline

Teach an SO-101 from hand videos at home. No teleoperation hardware.

## Modules

- `upload.py` — add a hand video to the workspace, with task metadata.
- `process.py` — video → landmarks → gripper → depth height → IK →
  SO-101 commands, with MuJoCo gate and plain-language quality checks.
- `visualize.py` — top + side simulation video; MuJoCo viewer command
  for the real SO-101 model (`model/scene.xml`, course setup).
- `dataset.py` — one or many processed videos → LeRobot dataset.
- `replay_robot.py` — replay a validated episode on the real SO-101.
  Dry-run by default; `--execute` moves the arm.
- `policy.py` — train ACT from the dataset, then roll the policy out
  on the robot. Prints exact commands; `--execute` runs them.
- `cli.py` — one entry point for all steps.

## Flow

```bash
# 1. Upload / add videos
python -m app.cli add-video videos/demo1.mp4 --task "Move the banana to the plate"

# 2. Test one video in simulation (no LeRobot needed for this step)
#    Default calibration: examples/home_top_down_calibration.json
#    (thumb-opposition gripper, depth height auto-calibrated per video).
#    --depth-model is a local Depth Anything V2 ONNX file you supply;
#    nothing is downloaded by this package.
python -m app.cli test videos/demo1.mp4 --depth-model depth.onnx

# 3. Visualize the newest tested episode in MuJoCo
python -m app.cli visualize          # report + plot
python -m app.cli visualize --show   # watch SO-101 move in MuJoCo viewer
python -m app.cli visualize --render-video outputs/rerun.mp4
python -m mujoco.viewer --mjcf=model/scene.xml   # real model viewer

# 4. Many videos -> LeRobot dataset, two steps (one per environment)
conda activate train-by-hand
python -m app.cli export-episodes --videos 'videos/*.mp4' \
  --task "Move the banana to the plate" --depth-model depth.onnx
conda activate lerobot-tbh
python -m app.cli write-dataset --episodes outputs/episodes \
  --task "Move the banana to the plate" \
  --repo-id you/train-by-hand --root outputs/dataset

# 5. Replay one episode on the real arm (dry-run first)
python -m app.cli replay outputs/episode_trajectory.npz
python -m app.cli replay outputs/episode_trajectory.npz \
  --execute --port /dev/tty.usbmodemXXXX --robot-id black_arm

# 6. Train policy, then replay using the policy
python -m app.cli train --repo-id you/train-by-hand --root outputs/dataset
python -m app.cli rollout --checkpoint outputs/train/checkpoints/last/pretrained_model \
  --port /dev/tty.usbmodemXXXX --robot-id black_arm \
  --task "Move the banana to the plate"
```

## Setup (course setup)

```bash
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
# write-dataset / replay / train / rollout run in this environment
```

## Current assumptions and limitations

- Top-down fixed camera; tabletop pick-and-place; gripper points down.
- Height from monocular relative depth, auto-calibrated per video;
  optional touch-table anchors improve it (A/B evaluated).
- Position scale assumed unless marker/mat calibration is supplied.
- Bad videos are rejected with plain-language reasons, not silently used.
