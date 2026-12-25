"""Convert a LeRobot recording into the HDF5 episodes that utils.py reads.

    python convert_dataset.py --repo_id local/so101_cube_TIMESTAMP --out_dir data/so101
"""
import argparse
import json
import os

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from utils import save_episode

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def joint_order(features, key):
    """Column indices that put a LeRobot vector into JOINTS order."""
    names = list(features[key]["names"])
    wanted = [f"{j}.pos" for j in JOINTS]
    if sorted(names) != sorted(wanted):
        raise ValueError(f"unexpected columns in {key}: {names}")
    return [names.index(n) for n in wanted]


def to_uint8_hwc(image):
    """LeRobot gives (3, H, W), floats in [0, 1]. ACT files store (H, W, 3) uint8."""
    image = image.numpy()
    if image.dtype != np.uint8:
        image = (image * 255).round().clip(0, 255).astype(np.uint8)
    return image.transpose(1, 2, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo_id", required=True)
    p.add_argument("--root", help="dataset folder, if not in LeRobot's default cache")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cameras", nargs="+", default=["top", "wrist"])
    args = p.parse_args()

    if os.path.isdir(args.out_dir) and any(f.endswith(".hdf5") for f in os.listdir(args.out_dir)):
        raise SystemExit(f"{args.out_dir} already has episodes; choose an empty folder")
    os.makedirs(args.out_dir, exist_ok=True)

    total = LeRobotDataset(args.repo_id, root=args.root).meta.total_episodes
    start_poses = []
    for ep in range(total):
        ds = LeRobotDataset(args.repo_id, root=args.root, episodes=[ep])
        state_idx = joint_order(ds.meta.features, "observation.state")
        action_idx = joint_order(ds.meta.features, "action")

        qpos, actions = [], []
        images = {c: [] for c in args.cameras}
        for i in range(len(ds)):                  # one frame holds obs and action of the same t
            frame = ds[i]
            qpos.append(frame["observation.state"].numpy()[state_idx])
            actions.append(frame["action"].numpy()[action_idx])
            for c in args.cameras:
                images[c].append(to_uint8_hwc(frame[f"observation.images.{c}"]))

        images = {c: np.stack(v) for c, v in images.items()}
        save_episode(os.path.join(args.out_dir, f"episode_{ep}.hdf5"),
                     np.stack(qpos), images, np.stack(actions))
        start_poses.append(qpos[0])
        print(f"episode {ep}: {len(qpos)} steps, images {images[args.cameras[0]].shape[1:]}")

    # so101_env.py moves the arm here before each rollout
    with open(os.path.join(args.out_dir, "start_pose.json"), "w") as f:
        json.dump(np.mean(start_poses, axis=0).tolist(), f)


if __name__ == "__main__":
    main()