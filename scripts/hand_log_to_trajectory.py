#!/usr/bin/env python3
"""Convert a raw hand-landmark JSONL log to a canonical trajectory via IK."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.hand_input import hand_log_to_targets, load_hand_log
from train_by_hand.retarget import load_model, retarget

SCENE = ROOT / "model" / "scene.xml"


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: hand_log_to_trajectory.py <hand_log.jsonl> <calibration.json> <out.npz>")
        return 2
    frames = load_hand_log(sys.argv[1])
    calibration = json.loads(Path(sys.argv[2]).read_text())
    timestamps, targets, gripper = hand_log_to_targets(frames, calibration)
    model = load_model(str(SCENE))
    traj = retarget(model, timestamps, targets, gripper,
                    metadata={"source": "hand_log", "frames": len(frames)})
    print(traj.save(sys.argv[3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
