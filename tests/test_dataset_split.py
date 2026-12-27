"""Two-environment dataset split regression tests.

MediaPipe 0.10.21 needs numpy<2, LeRobot 0.7.1 needs numpy>=2, so
dataset creation is export-episodes (capture env) then write-dataset
(LeRobot env). The export format must round-trip images + commands,
and write_dataset must work from loaded exports with no MediaPipe.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.dataset_io import (load_episode_export,
                                      save_episode_export, write_dataset)


class FakeDataset:
    created = None

    def __init__(self):
        self.frames = []
        self.episodes = 0
        self.finalized = False

    @classmethod
    def create(cls, **kwargs):
        cls.created = kwargs
        cls.instance = cls()
        return cls.instance

    def add_frame(self, frame):
        self.frames.append(frame)

    def save_episode(self):
        self.episodes += 1

    def finalize(self):
        self.finalized = True


def fake_episode(n=5):
    return {
        "images": [np.full((480, 640, 3), i, dtype=np.uint8)
                   for i in range(n)],
        "commands_deg": np.arange(n * 6, dtype=np.float32).reshape(n, 6),
    }


class TestDatasetSplit(unittest.TestCase):
    def test_export_round_trip(self):
        ep = fake_episode()
        with tempfile.TemporaryDirectory() as tmp:
            path = save_episode_export(
                ep, Path(tmp) / "demo_episode.npz",
                "Move the banana to the plate", 30)
            loaded = load_episode_export(path)
        assert loaded["task"] == "Move the banana to the plate"
        assert loaded["fps"] == 30
        assert len(loaded["images"]) == 5
        assert loaded["images"][3].shape == (480, 640, 3)
        np.testing.assert_array_equal(loaded["commands_deg"],
                                      ep["commands_deg"])

    def test_write_dataset_from_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save_episode_export(
                fake_episode(), Path(tmp) / "demo_episode.npz", "task", 30)
            episodes = [load_episode_export(path)]
            write_dataset(episodes, "task", "you/train-by-hand",
                          Path(tmp) / "dataset", 30,
                          dataset_cls=FakeDataset)
        ds = FakeDataset.instance
        assert FakeDataset.created["robot_type"] == "so101_follower"
        assert len(ds.frames) == 5 and ds.episodes == 1 and ds.finalized
        # state at t, action at t+1, last frame repeats itself
        np.testing.assert_array_equal(
            ds.frames[0]["observation.state"],
            np.arange(6, dtype=np.float32))
        np.testing.assert_array_equal(
            ds.frames[0]["action"], np.arange(6, 12, dtype=np.float32))
        np.testing.assert_array_equal(ds.frames[-1]["action"],
                                      ds.frames[-1]["observation.state"])


if __name__ == "__main__":
    unittest.main()
