"""MuJoCo visualization: rerun report/plot + viewer for model/scene.xml."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rerun_dataset_in_mujoco import rerun
__all__ = ["rerun"]
