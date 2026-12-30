# Train by Hand — whole pipeline, simulation first, then robot

## What the project is

You move your hand in front of one RGB camera. The system tracks the
thumb–index pinch, converts it into SO-101 joint commands, replays the
motion in MuJoCo, and only after simulation passes sends the same commands
to the real SO-101. Training a policy comes after this transfer works.

```
hand -> webcam -> MediaPipe landmarks (21 points)
     -> pinch midpoint (position) + thumb-index distance (gripper)
     -> camera calibration + height assumption -> target XYZ in robot frame
     -> mink IK -> joint trajectory (radians, canonical)
     -> MuJoCo actuator replay + numerical score   [gate]
     -> degrees + gripper 0..100 -> LeRobot send_action -> real SO-101
```

## How I tested it in simulation (2026-12-22)

I cannot see your hand or your arm from here, so simulation testing used
known ground truth injected at different stages. Each stage isolates one
failure class:

1. **Synthetic TCP targets** (`scripts/run_synthetic_test.py`): axis moves,
   line, circle, pick-and-place target paths generated directly in robot
   coordinates. Retargeted with mink IK, stored, reloaded, replayed through
   MuJoCo position actuators (not by setting joint positions), scored.
   Result: all passed; TCP median error 0.32–2.33 mm, p95 1.09–4.03 mm,
   IK success 100%, zero clamp events.
2. **Fake camera** (`scripts/run_fake_camera_test.py`): a ground-truth
   pick-and-place pinch path projected through a virtual 640x480 pinhole
   camera into fake MediaPipe landmarks, with 1-pixel noise and rounding.
   The pipeline recovered the path from pixels + calibration, retargeted,
   replayed in MuJoCo. Result: recovery median 1.13 mm / p95 2.42 mm;
   simulated TCP vs ground truth median 2.66 mm / p95 5.70 mm; passed.
   This used oracle per-frame height. With a wrong constant height
   (0.17 m), recovery error rose to median 30.1 mm / p95 40.3 mm.
   Conclusion: height/depth estimation is the dominant error source,
   not IK and not MuJoCo replay.
3. **ArUco calibration math**: synthetic marker corners projected through
   the fake camera were fed to `calibrate_aruco.py`'s solvePnP estimator;
   recovered camera transform matched ground truth to 3.6e-08.
4. **Whole-pipeline script** (`scripts/hand_to_commands.py`) run on the
   fake-camera landmark log: produced trajectory, SO-101 command CSV and
   MuJoCo report; passed (TCP median 2.43 mm, p95 5.16 mm vs recovered
   targets).
5. **Robot sender dry-run** (`scripts/send_to_so101.py` without
   `--execute`): printed exact LeRobot actions in degrees, sent nothing.
6. **Unit tests**: storage round-trip, radians→degrees conversion
   (90° check), gripper endpoints, synthetic cases, hand input.

Not tested here: your webcam, MediaPipe on your real hand, your ArUco
setup, your arm's calibration zero/signs/gripper direction, grasping.
Those are exactly the steps below, in order, each with a gate.

## Step 0 — Setup on your Mac

```bash
cd train-by-hand-mujoco
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -r requirements-camera.txt
.venv/bin/python scripts/fetch_model.py
.venv/bin/python scripts/run_synthetic_test.py
.venv/bin/python scripts/run_fake_camera_test.py
```

Gate: both test scripts print passed. If not, stop; the problem is
environment/model, not your hand or arm.

## Step 1 — Camera and workspace

- Fix the RGB camera so it sees the whole workspace: object start,
  container, and where your hand will move. Tape the mount; it must not
  move after calibration.
- Mark the workspace on the table. Robot frame convention used here:
  x forward from arm base, y left, z up, metres. Pick-and-place targets
  tested around x=0.30, y=-0.07..0.07, z=0.13..0.20.
- Print an ArUco marker (DICT_6X6_250, id 0), measure its printed side
  length in metres, place it flat on the table, measure its centre in
  robot coordinates.

## Step 2 — Calibrate camera to robot

```bash
.venv/bin/python scripts/calibrate_aruco.py \
  --camera 0 --marker-size-m 0.05 --marker-id 0 \
  --marker-robot-xyz 0.30 0.0 0.0 --height-m 0.15 \
  --output outputs/calibration.json
```

Explanation: solvePnP estimates marker pose in camera coordinates from its
four corners; combining it with the marker's known robot pose gives
`T_robot_camera`, the transform every later hand position uses.
`--fx/--fy` default to 600 px; replace with your camera's calibrated
focal lengths if you have them. Wrong intrinsics or marker size scale all
positions wrongly.

Gate: script detects the marker and writes calibration. Sanity check:
move your hand to a known table position (e.g. marker centre, height
0.15 m) in Step 3 and confirm recovered XYZ is close.

## Step 3 — Record hand, convert to commands, replay in MuJoCo

```bash
.venv/bin/python scripts/hand_to_commands.py \
  --camera 0 --seconds 10 \
  --calibration outputs/calibration.json \
  --out-prefix outputs/hand_demo --viewer
```

What happens, in order:

1. MediaPipe tracks 21 hand landmarks per frame for 10 seconds.
2. Thumb tip (4) and index tip (8): midpoint = gripper target position,
   distance = gripper opening. Other fingers are ignored.
3. Midpoint pixel ray is intersected with the plane
   `z = table_z + height_m`. This is the single-RGB depth assumption:
   the system does not measure height; you state it. Keep your pinch
   roughly at that height for the first test, or pass `--height-m`.
4. Targets outside the workspace box are reported, not silently clipped
   (add `--clip-workspace` only if you decide to).
5. mink IK converts target XYZ to joint trajectory; clamp/limit events
   are counted.
6. MuJoCo replays the trajectory through actuators; `--viewer` shows it.
7. Outputs: `hand_demo_hand_log.jsonl` (raw landmarks),
   `hand_demo_trajectory.npz` (canonical radians),
   `hand_demo_actions.csv` (SO-101 degrees + gripper 0..100),
   `hand_demo_report.json` (score).

Gate before robot: report `passed: true`, IK success ≥98%, TCP median
≤10 mm, p95 ≤20 mm, and the viewer motion looks like your hand motion
(same direction, same pinch timing). If directions are mirrored, the
calibration transform/frame convention is wrong; fix that, not IK.

First hand motion to try: slow left-right and up-down pinch moves at
constant height, gripper open. Then pinch close/open in place. Then a
slow pick-and-place shape. One variable at a time.

## Step 4 — Dry-run the robot commands

```bash
.venv/bin/python scripts/send_to_so101.py outputs/hand_demo_trajectory.npz
```

Gate: first/last actions look sane in degrees (tens of degrees, not
0.x — that would mean radians leaked through), gripper within 0..100.

## Step 5 — Real SO-101, raised and slow

Before executing, verify on the physical arm:

- LeRobot calibration id matches this arm (`black_arm` in your rollout).
- Joint zero/signs: command a small known pose and compare with MuJoCo.
  The MJCF uses new calibration (zero at mid-range); if your arm uses a
  different calibration, poses will be offset.
- Gripper direction: gripper 0 should close, 100 open.
- Workspace clear, arm can drop safely on disconnect, hand on power.

```bash
.venv/bin/python scripts/send_to_so101.py outputs/hand_demo_trajectory.npz \
  --execute --port /dev/tty.usbmodemXXXX --robot-id black_arm \
  --speed 0.5 --max-relative-target 5
```

The script prints current pose, waits for Enter, glides to the first
action over 3 s, then replays at half speed with a 5° per-command cap.
First real replay: no object, trajectory raised (record hand higher or
increase `--height-m` when generating), supervised.

Gate: arm follows the same path shape as MuJoCo, no safety-clamp spam,
no joint driving to a limit. Then lower to table height, then object,
then grasp.

## Step 6 — Only then training

Collect hand demonstrations through this same pipeline, export validated
trajectories to a LeRobot dataset (degrees, gripper 0..100, camera name
matching rollout, e.g. `observation.images.head` with rename_map if the
policy expects `observation.image`), train ACT, and roll out with
`--display_data=false` if control rate drops.

## Failure reading

- MuJoCo motion mirrored/rotated vs hand: calibration transform wrong.
- Path shifted by centimetres, worse when hand height changes:
  height/depth assumption wrong. This is the known core risk.
- IK failures/clamps: targets outside reachable workspace.
- MuJoCo good, real arm offset: arm calibration zero/signs differ.
- Real arm barely moves, goals near 0.x: radians/degrees leak.
- Gripper inverted: flip gripper mapping at export, verify dry-run.

## Videos -> LeRobot dataset

Yes: record hand videos, convert each video to one validated episode.

Recording rules:
- Same fixed camera position as calibration and later rollout.
- One complete task attempt per video; start/end with pinch visible.
- Keep thumb+index visible; avoid occluding the pinch with the object.
- Keep pinch near the calibrated height plane for v1.
- Vary object start positions across videos; keep task wording identical.

Gripper signal: calibration `"gripper_mode": "pinch"` (default) reads
thumb-index distance and is only correct for pinch demonstrations. For
whole-hand grasps use `"gripper_mode": "thumb_opposition"` (thumb tip to
middle-finger MCP, normalised by hand scale). On the 2026-12-22 banana
video pinch read median 83 while holding and 0 when empty; thumb
opposition read 38 while holding, 51 placing, 100 empty, and the
regenerated episode passed the MuJoCo rerun. Thresholds
(`opposition_close_ratio` 0.20, `opposition_open_ratio` 0.95) are fitted
to that one video — verify on the next recording with
`scripts/compare_gripper_signals.py` before trusting them generally.
Position still comes from the thumb-index midpoint either way.

Convert, in two steps (MediaPipe needs numpy<2, LeRobot 0.7.1 needs
numpy>=2, so they cannot share an environment):
```bash
# Step 1, train-by-hand env: videos -> validated episode exports
conda activate train-by-hand
python -m app.cli export-episodes --videos 'videos/*.mp4' \
  --calibration examples/home_top_down_calibration.json \
  --task 'Move the banana to the plate' --depth-model depth.onnx
# Step 2, lerobot-tbh env: exports -> LeRobot dataset
conda activate lerobot-tbh
python -m app.cli write-dataset --episodes outputs/episodes \
  --task 'Move the banana to the plate' \
  --repo-id tsvetomila/train-by-hand-banana \
  --root outputs/lerobot_dataset
```
Each episode must pass the MuJoCo gate or it is rejected and reported in
outputs/video_episodes/reports.json. Dataset frames:
observation.images.head = original video frame, observation.state =
joint command at t in degrees (gripper 0..100), action = command at t+1.

Height from depth (top camera): set calibration `"height_mode": "depth"`
and pass a local model file. The shipped default
`examples/home_top_down_calibration.json` already does this with
thumb-opposition gripper and no touch/marker requirement: if
`depth_signal_low/high` are absent, they are auto-estimated per video
from the depth signal's 10th/90th percentiles between assumed
`depth_z_low_m`/`depth_z_high_m` endpoints (7/20 cm). Supplying
`depth_signal_low`, `depth_signal_high`, `depth_z_low_m`,
`depth_z_high_m` from known heights replaces that assumption.

```bash
conda activate train-by-hand
python -m app.cli export-episodes --videos 'videos/*.mp4' \
  --calibration examples/home_top_down_calibration.json \
  --depth-model depth.onnx \
  --task 'Move the banana to the plate'
```

What it does, in order: Depth Anything V2 relative depth per sampled
frame -> median depth in a 40 px disc around the pinch midpoint minus
whole-frame median (table) -> two-point signal-to-height mapping ->
phase gate -> per-frame `height_m` for the same ray/plane conversion.
The phase gate exists because raw depth height rose while placing on
the 2026-12-22 banana video, so the gripper went up when it should
descend; while the gripper opens toward release, height is constrained
down to grasp height, and retreat upward is allowed after release.
That regression is covered by a unit test
(`test_placing_descends_despite_rising_depth`).

Episode targets are smoothed before IK (x/y EMA alpha 0.35, gripper
0.5; calibration `target_smooth_alpha` / `gripper_smooth_alpha`, set
1.0 to disable): unsmoothed landmark/depth jitter produced 740 deg/s
joint-velocity spikes on the banana video (740 -> 460 deg/s max; the
remaining peak is a genuinely fast hand segment, ~34 mm/frame, not
jitter — record demonstrations slower than you would move naturally).
Height z is not smoothed again here because depth height already is.

Calibrate the two points from your own setup, not from the banana
video's assumed values: record hand touching the table (signal_low,
z_low) and hand held at a known height, e.g. on a 15 cm box
(signal_high, z_high), same fixed camera. Validate at a third known
height before trusting centimetres. Relative depth drifts per frame;
this is a calibrated estimate, not metric depth. The script downloads
nothing: `--depth-model` is a local ONNX file you supply, and
`onnxruntime` comes from `requirements-camera.txt`.

## Real-time hand teleoperation (two cameras)

Camera 1 (hand): tracks your pinch; place for best hand visibility.
Camera 2 (scene/head): sees robot + object; this is the dataset/policy
view. With one camera the training images contain your hand while
rollout images contain the robot — the visual gap. Two cameras remove
that: you teleoperate by hand, the dataset looks like robot teleop data.

Sim first:
```bash
.venv/bin/python scripts/realtime_hand_teleop.py \
  --hand-camera 0 --calibration outputs/calibration.json
```
Real arm + record one episode:
```bash
.venv/bin/python scripts/realtime_hand_teleop.py \
  --hand-camera 0 --scene-camera 1 --calibration outputs/calibration.json \
  --robot --port /dev/tty.usbmodemXXXX --robot-id black_arm \
  --record-root outputs/teleop_dataset \
  --repo-id tsvetomila/train-by-hand-teleop \
  --task 'Move the banana to the plate'
```
Safety: workspace box, smoothing, 4 deg/step joint cap,
max_relative_target=5, hand-lost watchdog stops after 2 s, q stops.

## Video test order (fixed)
1. Hand video -> LeRobot dataset (videos_to_dataset.py).
2. Dataset actions -> MuJoCo SO-101 rerun (rerun_dataset_in_mujoco.py):
```bash
.venv/bin/python scripts/rerun_dataset_in_mujoco.py \
  --dataset-root outputs/lerobot_dataset \
  --repo-id tsvetomila/train-by-hand-banana --episode 0 --viewer
```
This tests exactly what training consumes, including units.

## MuJoCo setup (as in robo-course-aalto-spring2026 Practice 1)
```bash
conda create -y -n so101 python=3.12
conda activate so101
conda install ffmpeg=7.1.1 -c conda-forge
pip install 'lerobot[training,hardware,serial-motors]==0.7.1'
pip install mujoco==3.6.0
python -m mujoco.viewer --mjcf=model/scene.xml
```
Model: TheRobotStudio SO-ARM100 Simulation/SO101, in model/
(scene.xml + so101_new_calib.xml + assets/). Pipeline scripts use
model/scene.xml. Verified: synthetic tests pass and banana rerun passes
with mujoco 3.6.0 + course model.

## Touch calibration (optional, evaluate A/B)
Protocol v1: touch table 1s at start and end. Depth signal at touches
anchors height zero and removes drift (touch_anchor_correct).
Evaluate with vs without on same task: height error at grasp/release,
MuJoCo replay error, grasp success. Keep only if it measurably helps.
