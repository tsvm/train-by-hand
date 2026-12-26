"""Many videos -> LeRobot dataset. Implementation: videos_to_dataset."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from videos_to_dataset import write_dataset
__all__ = ["write_dataset"]
