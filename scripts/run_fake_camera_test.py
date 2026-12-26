#!/usr/bin/env python3
"""Core capture test: ground truth -> fake camera pixels -> landmarks ->
recovered targets -> mink IK -> MuJoCo actuator replay -> score vs truth.

Also reports sensitivity to a wrong constant-height depth assumption.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.fake_camera import make_fake_hand_log
from train_by_hand.hand_input import hand_log_to_targets
from train_by_hand.retarget import load_model, retarget
from train_by_hand.replay import replay
from train_by_hand.scoring import score
from train_by_hand.synthetic import make_case

SCENE = ROOT / "model" / "scene.xml"
OUT = ROOT / "outputs"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    timestamps, truth, gripper = make_case("pick_place")
    frames, calibration = make_fake_hand_log(timestamps, truth, gripper)
    with (OUT / "fake_camera_hand_log.jsonl").open("w") as f:
        for frame in frames:
            f.write(json.dumps(frame) + "\n")
    (OUT / "fake_camera_calibration.json").write_text(json.dumps(calibration, indent=2))

    # Recover from pixels only (+ calibration + oracle height).
    t_rec, recovered, grip_rec = hand_log_to_targets(frames, calibration)
    recovery_err_mm = np.linalg.norm(recovered - truth, axis=1) * 1000

    # Sensitivity: pretend height is constant 0.17 m (wrong during pick/place).
    bad_calib = copy.deepcopy(calibration)
    bad_calib["height_m"] = 0.17
    _, recovered_bad, _ = hand_log_to_targets(frames, bad_calib)
    bad_err_mm = np.linalg.norm(recovered_bad - truth, axis=1) * 1000

    model = load_model(str(SCENE))
    traj = retarget(model, t_rec, recovered, grip_rec,
                    metadata={"source": "fake_camera", "case": "pick_place"})
    traj.save(OUT / "fake_camera_trajectory.npz")
    replay_result = replay(model, traj)
    result = score(traj, replay_result)
    sim_vs_truth_mm = np.linalg.norm(replay_result["sim_tcp"] - truth, axis=1) * 1000

    report = {
        "camera": "virtual pinhole, 640x480, fx=fy=600, 1px Gaussian noise, pixel rounding",
        "depth_assumption": "oracle per-frame height (isolates geometry; depth estimation not tested)",
        "recovery_error_median_mm": float(np.median(recovery_err_mm)),
        "recovery_error_p95_mm": float(np.percentile(recovery_err_mm, 95)),
        "wrong_constant_height_error_median_mm": float(np.median(bad_err_mm)),
        "wrong_constant_height_error_p95_mm": float(np.percentile(bad_err_mm, 95)),
        "sim_vs_ground_truth_median_mm": float(np.median(sim_vs_truth_mm)),
        "sim_vs_ground_truth_p95_mm": float(np.percentile(sim_vs_truth_mm, 95)),
        "gripper_recovery_max_abs_error": float(np.max(np.abs(grip_rec - gripper))),
        "replay_score": result,
    }
    (OUT / "fake_camera_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "replay_score"}, indent=2))
    print("replay passed:", result["passed"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
