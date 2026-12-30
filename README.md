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
right: depth estimated from that single video. Bottom: the same motion
retargeted to the SO-101 in MuJoCo, top and side views. No
teleoperation, no depth camera, no markers in this demo.*

## Two flows

**Flow 1 — Test from one video.** One hand video → simulation gate →
visualize/GIF → replay that episode on the real SO-101. Steps 1–5,
then step 7. Proves the pipeline and your calibration. No dataset,
no training.

**Flow 2 — Create a LeRobot dataset for SO-101.** Many hand videos →
export episodes → write a LeRobot-format dataset → train ACT → roll
the policy out on the robot. Steps 6, 8 and 9, after Flow 1 works.
This is the product flow: teach by showing, no leader arm.

## Why

Teleoperation is the bottleneck for teaching small robot arms at home:
leader arms cost money, take space, and intimidate nontechnical users.
Everyone already knows how to show a task with their hand. Train by
Hand turns that showing into robot data — with simulation checking
every episode before it can become training data or real motion.

## What you need

- A computer with conda (macOS or Linux)
- A phone or camera that can film your hand from directly above
- For the robot steps: an SO-101 follower arm, calibrated with
  LeRobot, and a camera for policy rollout
- About 26 MB download for the depth model (step 2)

## Step by step

Follow the steps in order. Steps 1–5 need no robot and no LeRobot.
Do not skip the simulation check in step 4: an episode that fails in
simulation must not go to the dataset or the real arm.

### Step 1 — Clone and set up the simulation environment

```bash
git clone https://github.com/tsvm/train-by-hand.git
cd train-by-hand
conda create -y -n train-by-hand python=3.12
conda activate train-by-hand
conda install ffmpeg=7.1.1 -c conda-forge
pip install mujoco==3.6.0
pip install -r requirements.txt -r requirements-camera.txt
```

Why conda and why two environments later: MediaPipe 0.10.21 needs
numpy<2, LeRobot 0.7.1 needs numpy>=2. They cannot share one
environment. Steps 1–5 run in `train-by-hand`; robot/dataset steps
run in `lerobot-tbh` (step 6).

### Step 2 — Download the depth model

```bash
python scripts/download_depth_model.py
ls -lh depth.onnx
```

The script shows the source and size and asks before downloading.
Your videos are never uploaded; only model weights download.
Manual alternative: download `onnx/model_quantized.onnx` from
[onnx-community/depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small)
and save it as `depth.onnx` in the repository root.

You should see a file of about 26 MB. If `test` later fails with
`Load model from depth.onnx failed`, this step was skipped or you are
not in the repository root.

### Step 3 — Record and add a hand video

Record with a fixed camera looking straight down at the table. Phone
on a stand is fine. One hand, one object, tabletop pick-and-place.
Move slower than natural, keep the hand in frame the whole time.
Optional: touch the table for 1 second at start and end — this
anchors height and removes depth drift. It is not required.

```bash
mkdir -p videos
# copy your video to videos/episode_000.mp4, then:
python -m app.cli add-video videos/episode_000.mp4 --task "Move the banana to the plate"
```

### Step 4 — Test the video in simulation

```bash
python -m app.cli test videos/episode_000.mp4 --depth-model depth.onnx
```

This tracks the hand, estimates gripper and height, retargets to
SO-101 joint commands, and checks the episode in MuJoCo: IK success,
TCP error, joint limits, velocity. Bad videos are rejected with
plain-language reasons — hand left frame, too fast, no grasp
detected, outside workspace — instead of silently becoming bad
training data. Fix the recording and repeat; do not force a rejected
episode through.

Outputs land in `outputs/test/`.

### Step 5 — Visualize: report, plot, GIF, live viewer

```bash
python -m app.cli visualize
ls -lh outputs/*visualization.gif
open outputs/episode_000_visualization.gif   # macOS; xdg-open on Linux
python -m app.cli visualize --show
```

`visualize` reruns the newest tested episode in MuJoCo and saves a
GIF like the one at the top of this README — hand and depth on top,
SO-101 simulation top and side below — to
`outputs/<episode>_visualization.gif`. Experiment GIFs go to
`outputs/`, never over the README asset. `--show` opens the live
MuJoCo viewer and plays the arm movement; on macOS it uses
`mjpython` automatically, as MuJoCo requires. Watch it: does the arm
descend, close, lift, place and open where your hand did? If not,
the episode is not ready for the robot, whatever the numbers say.

### Step 6 — Set up the LeRobot environment (once)

```bash
conda create -y -n lerobot-tbh python=3.12
conda activate lerobot-tbh
conda install ffmpeg=7.1.1 -c conda-forge
pip install 'lerobot[training,hardware,serial-motors]==0.7.1'
pip install mujoco==3.6.0 -r requirements.txt
```

### Step 7 — Test on the real robot: dry-run, then slow replay

First find your arm's port. On macOS it looks like
`/dev/tty.usbmodemXXXX`; on Linux `/dev/ttyACM0` or similar. The arm
must already be calibrated with LeRobot under the robot id you pass
(`black_arm` below is an example — use yours).

Dry-run first. Nothing moves; it prints the actions it would send:

```bash
conda activate lerobot-tbh
python -m app.cli replay outputs/test/episode_trajectory.npz
```

Read the printed actions. Joint values should be in degrees, gripper
0–100, no wild jumps. If anything looks wrong, stop here.

Then the first real run. Safety setup, every time until you trust it:

- Arm raised above the table, nothing fragile in reach, object not
  yet in the gripper path
- Hand near the power switch / USB cable so you can stop it
- One person watching the arm, not the screen

```bash
python -m app.cli replay outputs/test/episode_trajectory.npz \
  --execute --port /dev/tty.usbmodemXXXX --robot-id black_arm
```

Verify on this first run: joint signs match the simulation (arm
moves the same direction as the GIF), zero position matches,
gripper opens and closes the right way round. If a joint moves the
wrong way, stop, do not re-run — calibration/signs must be fixed
first. Only after a clean raised run, replay with the object in
place and check the grasp.

### Step 8 — Many videos to a LeRobot dataset

Record 10–50 good demos of the same task (step 3), then two steps,
one per environment:

```bash
conda activate train-by-hand
python -m app.cli export-episodes --videos 'videos/*.mp4' \
  --task "Move the banana to the plate" --depth-model depth.onnx

conda activate lerobot-tbh
python -m app.cli write-dataset --episodes outputs/episodes \
  --task "Move the banana to the plate" \
  --repo-id you/train-by-hand --root outputs/dataset
```

Rejected videos are reported with reasons and left out. The dataset
is written locally under `outputs/dataset`; nothing is uploaded
unless you push it yourself.

### Step 9 — Train a policy and roll it out on the robot

```bash
conda activate lerobot-tbh
python -m app.cli train --repo-id you/train-by-hand --root outputs/dataset
python -m app.cli rollout \
  --checkpoint outputs/train/checkpoints/last/pretrained_model \
  --port /dev/tty.usbmodemXXXX --robot-id black_arm \
  --task "Move the banana to the plate"
```

Train/rollout print the exact LeRobot commands first; add
`--execute` to run them. Rollout needs the scene camera connected
and positioned like your demo videos. Same safety setup as step 7:
raised, clear table, hand near power, watch the arm.

## Troubleshooting

- `No module named app.cli` — you are not in the repository root,
  or `app/cli.py` is missing. `cd` to the clone root and check
  `ls app/cli.py`.
- `'rustypot' is required but not installed` — the LeRobot environment
  is missing the serial-motors extra. In `lerobot-tbh`:
  `pip install 'lerobot[serial-motors]==0.7.1'`
- `Load model from depth.onnx failed` — step 2 was skipped, or the
  file is not in the repository root.
- MediaPipe import errors in `lerobot-tbh`, LeRobot errors in
  `train-by-hand` — wrong environment for the step. Steps 1–5 and
  export-episodes: `train-by-hand`. Dataset writing, replay, train,
  rollout: `lerobot-tbh`.
- Episode rejected — read the plain-language reason, re-record
  slower, hand in frame, one object. Rejection is the system
  working, not a bug to bypass.
- Arm moves wrong direction on replay — stop. Check LeRobot
  calibration, joint signs and robot id before any second run.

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

## Modules

- `app/cli.py` — one entry point for all steps above.
- `app/upload.py` — add a hand video with task metadata.
- `app/process.py` — video → landmarks → gripper → depth height → IK →
  SO-101 commands, with MuJoCo gate and quality checks.
- `app/visualize.py` — MuJoCo rerun, top + side views, GIF, viewer.
- `app/dataset.py` — one or many videos → LeRobot dataset.
- `app/replay_robot.py` — replay a validated episode on the real arm.
- `app/policy.py` — train ACT; roll the policy out on the robot.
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
- Keep a hand near power on every early run. A learned policy is
  never a safety system.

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
- SO-101 only for now, defined in one place so other arms can follow.

## Tests

```bash
conda activate train-by-hand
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
