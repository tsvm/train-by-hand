#!/usr/bin/env python3
"""Replay one canonical trajectory in MuJoCo and print its score."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.retarget import load_model
from train_by_hand.replay import replay
from train_by_hand.schema import Trajectory
from train_by_hand.scoring import score

SCENE = ROOT / "model" / "scene.xml"


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: replay_trajectory.py <trajectory.npz>")
        return 2
    model = load_model(str(SCENE))
    traj = Trajectory.load(sys.argv[1])
    result = score(traj, replay(model, traj))
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
