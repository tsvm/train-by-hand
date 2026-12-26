#!/usr/bin/env python3
"""Fetch the pinned RobotStudio SO-101 MJCF from MuJoCo Menagerie."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "model_cache"
COMMIT = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"


def main() -> int:
    scene = CACHE / "robotstudio_so101" / "scene.xml"
    if scene.exists():
        print(f"Model already present: {scene}")
        return 0
    CACHE.mkdir(parents=True, exist_ok=True)
    clone_dir = CACHE / "mujoco_menagerie"
    if not clone_dir.exists():
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--sparse", REPO, str(clone_dir)],
            check=True)
    subprocess.run(["git", "-C", str(clone_dir), "sparse-checkout", "set",
                    "robotstudio_so101"], check=True)
    subprocess.run(["git", "-C", str(clone_dir), "checkout", COMMIT], check=True)
    src = clone_dir / "robotstudio_so101"
    dst = CACHE / "robotstudio_so101"
    if dst.exists():
        raise SystemExit(f"{dst} exists but scene.xml missing; inspect manually")
    src.rename(dst)
    print(f"Model ready: {scene}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
