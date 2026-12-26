#!/usr/bin/env python3
"""Export canonical trajectory to hardware-boundary CSV (degrees, gripper 0..100)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.schema import Trajectory, export_actions_csv


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: export_actions.py <trajectory.npz> <actions.csv>")
        return 2
    out = export_actions_csv(Trajectory.load(sys.argv[1]), sys.argv[2])
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
