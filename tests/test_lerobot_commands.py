"""LeRobot 0.7.1 command-shape regression tests.

Verified against the lerobot==0.7.1 wheel source (2026-12-22):
- TrainPipelineConfig.validate() raises unless policy.repo_id is set
  when policy.push_to_hub is True (the default), so local training must
  pass --policy.push_to_hub=false.
- RolloutConfig validation: strategy "episodic" has dataset_mode
  "required" and raises without --dataset.repo_id; "base" records
  nothing. The robot camera key becomes observation.images.<key>, so
  the scene camera must be named "head" to match the dataset feature.
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.cli import rollout_command, train_command


class TestLeRobotCommands(unittest.TestCase):
    def test_train_command_trains_locally(self):
        cmd = train_command(SimpleNamespace(
            repo_id="you/train-by-hand", root="outputs/dataset",
            output_dir="outputs/train"))
        assert "--policy.push_to_hub=false" in cmd
        assert "--policy.type=act" in cmd
        assert "--dataset.repo_id=you/train-by-hand" in cmd

    def test_rollout_command_needs_no_dataset_and_has_head_camera(self):
        cmd = rollout_command(SimpleNamespace(
            checkpoint="outputs/train/checkpoints/last/pretrained_model",
            port="/dev/tty.usbmodemXXXX", robot_id="black_arm",
            camera_index=1, task="Move the banana to the plate"))
        assert "--strategy.type=base" in cmd
        assert not any(c.startswith("--dataset.") for c in cmd)
        camera = [c for c in cmd if c.startswith("--robot.cameras=")]
        assert len(camera) == 1
        assert "head:" in camera[0]
        assert "type: opencv" in camera[0]
        assert "index_or_path: 1" in camera[0]


if __name__ == "__main__":
    unittest.main()
