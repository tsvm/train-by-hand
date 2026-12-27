#!/usr/bin/env python3
"""Exported episodes -> LeRobot dataset. Run in the lerobot-tbh
environment (LeRobot 0.7.1, numpy>=2); no MediaPipe needed here.

Episodes come from the capture step in the train-by-hand environment:
  conda activate train-by-hand
  python -m app.cli export-episodes --videos 'videos/*.mp4' \
    --task "Move the banana to the plate" --depth-model depth.onnx

Then here:
  conda activate lerobot-tbh
  python scripts/episodes_to_dataset.py --episodes outputs/episodes \
    --task "Move the banana to the plate" \
    --repo-id you/train-by-hand --root outputs/dataset
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.dataset_io import load_episode_export, write_dataset


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True,
                    help="directory of *_episode.npz exports")
    ap.add_argument("--task", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", default="outputs/dataset")
    ap.add_argument("--fps", type=int,
                    help="default: fps stored in the first episode")
    args = ap.parse_args()

    paths = sorted(Path(args.episodes).glob("*_episode.npz"))
    if not paths:
        print(f"No *_episode.npz files in {args.episodes}. "
              "Run export-episodes in the train-by-hand environment first.")
        return 2
    episodes = [load_episode_export(p) for p in paths]
    fps = args.fps or episodes[0]["fps"]
    for p, ep in zip(paths, episodes):
        print(f"{p.name}: {len(ep['images'])} frames, task={ep['task']!r}")
    write_dataset(episodes, args.task, args.repo_id, args.root, fps)
    print(f"Dataset written: {args.root} ({len(episodes)} episodes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
