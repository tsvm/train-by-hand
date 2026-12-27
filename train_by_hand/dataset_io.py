"""Episode export / LeRobot dataset writing, with no MediaPipe or
MuJoCo imports.

This module is the bridge between the two environments:
- capture env (train-by-hand, MediaPipe, numpy<2) exports episodes
  with save_episode_export();
- LeRobot env (lerobot-tbh, numpy>=2) reads them with
  load_episode_export() and writes the dataset with write_dataset().
"""
from pathlib import Path

import numpy as np

from train_by_hand import JOINT_NAMES

IMAGE_W, IMAGE_H = 640, 480


def save_episode_export(episode, path, task, fps):
    """Write one validated episode (images + commands) to a .npz that
    the LeRobot environment can read without MediaPipe.

    Frames are JPEG-encoded (quality 90): raw 640x480 frames made a
    125-frame export 73 MB, JPEG makes it a few MB. The LeRobot
    dataset re-encodes frames as video anyway."""
    import io

    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blobs, offsets = [], [0]
    for img in episode["images"]:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(img, dtype=np.uint8)).save(
            buf, format="JPEG", quality=90)
        blobs.append(buf.getvalue())
        offsets.append(offsets[-1] + len(blobs[-1]))
    np.savez(
        path,
        jpeg_bytes=np.frombuffer(b"".join(blobs), dtype=np.uint8),
        jpeg_offsets=np.array(offsets, dtype=np.int64),
        commands_deg=np.asarray(episode["commands_deg"], dtype=np.float32),
        task=np.array(task),
        fps=np.array(int(fps)),
    )
    return path


def load_episode_export(path):
    """Read an episode written by save_episode_export()."""
    import io

    from PIL import Image

    with np.load(path, allow_pickle=False) as data:
        raw = data["jpeg_bytes"].tobytes()
        offsets = data["jpeg_offsets"]
        images = [np.asarray(Image.open(
            io.BytesIO(raw[offsets[i]:offsets[i + 1]])).convert("RGB"))
            for i in range(len(offsets) - 1)]
        episode = {
            "images": images,
            "commands_deg": data["commands_deg"],
            "task": str(data["task"]),
            "fps": int(data["fps"]),
        }
    if len(episode["images"]) != len(episode["commands_deg"]):
        raise ValueError(
            f"{path}: {len(episode['images'])} images but "
            f"{len(episode['commands_deg'])} commands")
    return episode


def write_dataset(episodes, task, repo_id, root, fps, dataset_cls=None):
    if dataset_cls is None:
        try:
            from lerobot.datasets.lerobot_dataset import (
                LeRobotDataset as dataset_cls)
        except ImportError:
            try:
                from lerobot.common.datasets.lerobot_dataset import (
                    LeRobotDataset as dataset_cls)
            except ImportError:
                raise SystemExit(
                    "LeRobot is not installed in this environment.\n"
                    "Run write-dataset in the lerobot-tbh environment:\n"
                    "  conda activate lerobot-tbh\n"
                    "The train-by-hand environment is for test / "
                    "export-episodes / visualize.")
    features = {
        "observation.images.head": {"dtype": "video",
                                    "shape": (IMAGE_H, IMAGE_W, 3),
                                    "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (6,),
                              "names": list(JOINT_NAMES)},
        "action": {"dtype": "float32", "shape": (6,),
                   "names": list(JOINT_NAMES)},
    }
    dataset = dataset_cls.create(repo_id=repo_id, fps=fps, features=features,
                                 root=Path(root), robot_type="so101_follower",
                                 use_videos=True)
    for ep in episodes:
        cmds = ep["commands_deg"]
        for i, img in enumerate(ep["images"]):
            nxt = cmds[min(i + 1, len(cmds) - 1)]
            dataset.add_frame({
                "observation.images.head": img,
                "observation.state": cmds[i],
                "action": nxt,
                "task": task,
            })
        dataset.save_episode()
    if hasattr(dataset, "finalize"):
        dataset.finalize()
    return dataset
