#!/usr/bin/env python3
"""End-to-end synthetic test: targets -> IK -> store -> MuJoCo replay -> score."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.retarget import load_model, retarget
from train_by_hand.replay import replay
from train_by_hand.schema import Trajectory, export_actions_csv
from train_by_hand.scoring import score
from train_by_hand.synthetic import CASES, make_case

SCENE = ROOT / "model" / "scene.xml"
OUT = ROOT / "outputs"


def main() -> int:
    if not SCENE.exists():
        print("Model missing. Run: .venv/bin/python scripts/fetch_model.py")
        return 2
    OUT.mkdir(exist_ok=True)
    model = load_model(str(SCENE))
    report = {}
    all_passed = True
    for case in CASES:
        timestamps, targets, gripper = make_case(case)
        traj = retarget(model, timestamps, targets, gripper,
                        metadata={"case": case, "source": "synthetic"})
        path = traj.save(OUT / f"{case}.npz")
        loaded = Trajectory.load(path)  # prove storage round-trip
        result = score(loaded, replay(model, loaded))
        report[case] = result
        all_passed &= result["passed"]
        m = result["metrics"]
        print(f"{case:12s} passed={result['passed']} "
              f"tcp_median={m['tcp_error_median_mm']:.2f}mm "
              f"tcp_p95={m['tcp_error_p95_mm']:.2f}mm "
              f"ik_success={m['ik_success_rate']:.3f} "
              f"joint_rms={m['joint_tracking_rms_deg']:.2f}deg")
    export_actions_csv(Trajectory.load(OUT / "pick_place.npz"),
                       OUT / "pick_place_actions.csv")
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Report: {OUT / 'report.json'}")
    print("ALL PASSED" if all_passed else "SOME CASES FAILED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
