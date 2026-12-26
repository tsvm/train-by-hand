#!/usr/bin/env python3
"""Compare pinch vs thumb-opposition gripper signals on a hand log.

Usage:
  .venv/bin/python scripts/compare_gripper_signals.py \
      outputs/banana_landmarks.json outputs/banana_calibration_assumed.json

Writes, next to the log:
  <stem>_gripper_compare.png   both signals over time
  <stem>_gripper_compare.json  segment medians + MuJoCo rerun verdict
  <stem>_opposition_trajectory.npz / _opposition_commands.csv
      the episode regenerated with thumb_opposition, same calibration

Segment medians assume the banana video layout (approach, hold/transport,
place, release, empty) only for the printed summary; the signals and the
MuJoCo rerun do not depend on those boundaries.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.hand_input import gripper_signal, hand_log_to_targets
from train_by_hand.replay import replay
from train_by_hand.retarget import load_model, retarget
from train_by_hand.schema import export_actions_csv
from train_by_hand.scoring import score

SEGMENTS = [("approach", 0, 6), ("hold/transport", 6, 50),
            ("place", 50, 85), ("release", 85, 100), ("empty", 115, 169)]


def main() -> int:
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        ROOT / "outputs/banana_landmarks.json"
    calib_path = Path(sys.argv[2]) if len(sys.argv) > 2 else \
        ROOT / "outputs/banana_calibration_assumed.json"
    frames = json.loads(log_path.read_text())
    if isinstance(frames, dict):
        frames = frames["frames"]
    calibration = json.loads(calib_path.read_text())

    pinch = gripper_signal(frames, {**calibration, "gripper_mode": "pinch"})
    opposition = gripper_signal(
        frames, {**calibration, "gripper_mode": "thumb_opposition"})

    summary = {}
    for name, sig in [("pinch", pinch), ("thumb_opposition", opposition)]:
        summary[name] = {
            seg: round(float(np.median(sig[a:min(b, len(sig))]) * 100), 1)
            for seg, a, b in SEGMENTS if a < len(sig)}
        print(name, summary[name])

    # Regenerate the episode with thumb_opposition, same assumed
    # calibration, and rerun it in MuJoCo from stored commands only.
    calib_opp = {**calibration, "gripper_mode": "thumb_opposition"}
    timestamps, targets, gripper = hand_log_to_targets(frames, calib_opp)
    model = load_model(str(ROOT / "model_cache/robotstudio_so101/scene.xml"))
    traj = retarget(model, timestamps, targets, gripper,
                    metadata={"gripper_mode": "thumb_opposition",
                              "source_log": str(log_path)})
    result = replay(model, traj)
    report = score(traj, result)
    print("MuJoCo rerun passed:", report["passed"],
          "| TCP median mm:", round(report["metrics"]["tcp_error_median_mm"], 2),
          "| gripper range:", [round(float(np.min(gripper)) * 100, 1),
                                round(float(np.max(gripper)) * 100, 1)])

    stem = log_path.with_suffix("")
    traj.save(Path(f"{stem}_opposition_trajectory.npz"))
    export_actions_csv(traj, Path(f"{stem}_opposition_commands.csv"))
    Path(f"{stem}_gripper_compare.json").write_text(json.dumps(
        {"segment_median_gripper_0_100": summary,
         "mujoco_rerun": report,
         "note": "Calibration still assumed (no marker in video); "
                 "thresholds fitted to this one video, verify on the "
                 "next recording before trusting them generally."},
        indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([f["timestamp"] for f in frames])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, pinch * 100, label="pinch (thumb-index)")
    ax.plot(t, opposition * 100, label="thumb opposition (new)")
    for seg, a, b in SEGMENTS:
        if a < len(t):
            ax.axvspan(t[a], t[min(b, len(t)) - 1], alpha=0.06)
            ax.text(t[a], 104, seg, fontsize=7, rotation=0)
    ax.set_xlabel("s"); ax.set_ylabel("gripper 0 closed .. 100 open")
    ax.set_ylim(-5, 115); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("Gripper signal on your banana video: pinch vs thumb opposition")
    fig.tight_layout()
    fig.savefig(f"{stem}_gripper_compare.png", dpi=150)
    print("wrote", f"{stem}_gripper_compare.png/.json,",
          f"{stem}_opposition_trajectory.npz/_commands.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
