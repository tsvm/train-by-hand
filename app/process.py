"""Video -> landmarks/gripper/depth height/IK/MuJoCo gate.
Implementation: scripts/videos_to_dataset.py build_episode()."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from videos_to_dataset import build_episode, landmarks_from_images, read_video
__all__ = ["build_episode", "landmarks_from_images", "read_video"]
