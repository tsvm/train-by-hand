# Train by Hand — app modules

User-facing modules and the CLI. For installation and the step-by-step
flows (test from one video; create a LeRobot dataset for SO-101), see
the main [README](../README.md) — it is the single source of truth for
commands and sequence.

- `cli.py` — one entry point for all steps.
- `upload.py` — add a hand video with task metadata.
- `process.py` — video → landmarks → gripper → depth height → IK →
  SO-101 commands, with MuJoCo gate and quality checks.
- `visualize.py` — MuJoCo rerun, top + side views, GIF, viewer.
- `dataset.py` — one or many videos → LeRobot dataset.
- `replay_robot.py` — replay a validated episode on the real arm.
  Dry-run by default; `--execute` moves the arm.
- `policy.py` — train ACT; roll the policy out on the robot.
