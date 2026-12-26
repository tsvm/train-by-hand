# Train by Hand MuJoCo replay test — design

## Goal

Prove, before any policy training, that a recorded hand motion can be
retargeted to the SO-101 and replayed in MuJoCo as the same end-effector
motion, within explicit numerical thresholds.

This tests capture geometry, calibration, retargeting, IK, units, joint
order, gripper mapping and simulated actuator tracking. It does **not**
prove real-arm calibration, servo behaviour, grasp force, or policy
generalisation.

## Contract

- Hand point: midpoint of thumb tip (MediaPipe landmark 4) and index tip
  (landmark 8).
- Robot point: MuJoCo site `gripperframe` in the RobotStudio SO-101 model.
- Task: TCP **position** is primary. Orientation is weakly regularised
  toward the home gripper orientation; full hand orientation is not
  reproduced because the arm has five arm joints.
- Gripper: normalised `0 = closed`, `1 = open` in canonical data.
- Canonical joint trajectory: radians, joint order
  `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`.
- LeRobot/hardware export: arm joints converted once from radians to
  degrees; gripper exported as `0..100`. This boundary is unit-tested.
- No silent clamping. Limit/velocity interventions are counted in the
  report. A trajectory that needs frequent clamping fails.

## Pipeline

1. **Capture** (`scripts/record_hand.py`, optional camera dependencies):
   webcam → MediaPipe landmarks → raw JSONL. Raw landmarks, timestamps,
   camera intrinsics and calibration metadata are preserved.
2. **Hand geometry** (`train_by_hand/hand_input.py`): pinch midpoint →
   camera ray → intersection with a stated height plane in robot
   coordinates, or directly supplied robot-frame XYZ for synthetic/fake
   logs. Single-RGB depth is therefore explicit, not hidden: the caller
   must supply height above the table or another depth estimate.
3. **Retarget** (`train_by_hand/retarget.py`): target TCP positions →
   mink differential IK with configuration and velocity limits → canonical
   joint trajectory plus per-frame IK error and diagnostics.
4. **Store** (`train_by_hand/schema.py`): `.npz` canonical trajectory with
   timestamps, desired TCP, IK TCP, joint targets in radians, normalised
   gripper, diagnostics and JSON metadata. LeRobot is an export, not the
   source of truth.
5. **Replay** (`train_by_hand/replay.py`): stored joint targets only, sent
   through MuJoCo position actuators. The code never sets `qpos` during
   replay except to initialise the first configuration.
6. **Score** (`train_by_hand/scoring.py`): desired-vs-IK TCP error,
   desired-vs-simulated TCP error, joint tracking error, velocity,
   IK failures, clamp/limit events and gripper range. JSON report with
   pass/fail per criterion.

## Test ladder

1. Axis moves: +X, +Y, +Z synthetic TCP targets.
2. Line and circle synthetic trajectories.
3. Pick-and-place-shaped synthetic trajectory with gripper close/open.
4. Fake MediaPipe landmark log through the hand-geometry stage.
5. Real recorded hand log.
6. Only after MuJoCo passes: real follower, raised, slow, supervised.

## Initial pass thresholds

- IK success at least 98% of frames.
- Median desired-vs-simulated TCP error ≤ 10 mm.
- 95th-percentile TCP error ≤ 20 mm.
- Clamp/limit intervention ≤ 1% of frames.
- No joint-limit violations in canonical targets.
- Joint tracking RMS reported; no hard threshold yet because MuJoCo servo
  gains are not a verified match to the physical arm.

Thresholds are starting values for a banana-sized grasp, not universal
constants.

## Model provenance

MuJoCo Menagerie `robotstudio_so101`, derived from The Robot Studio's
SO-101 MJCF (`so101_new_calib.xml`), Apache-2.0. `scripts/fetch_model.py`
fetches a pinned commit into `model_cache/`. New-calibration zero is the
middle of each joint range; verify this matches the physical arm's LeRobot
calibration before hardware replay.

## Fake-camera test result (2026-12-21)

Virtual pinhole camera, 1 px noise + rounding, oracle per-frame height:
recovery median 1.13 mm / p95 2.42 mm; simulated TCP vs ground truth
median 2.66 mm / p95 5.70 mm; replay passed. With a wrong constant
height of 0.17 m, recovery error median 30.1 mm / p95 40.3 mm — depth/
height estimation, not IK or MuJoCo replay, is the dominant error source.
No rendered camera image: this machine has no OpenGL/EGL/OSMesa context;
the test is geometric projection, not MediaPipe on rendered pixels.
