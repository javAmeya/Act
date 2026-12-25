"""Demonstration data: saving, normalization statistics and data loaders.

One file per demonstration, <dataset_dir>/episode_<i>.hdf5:
    /observations/qpos           (T, state_dim)   joint positions at each step
    /observations/images/<cam>   (T, H, W, 3)     uint8 RGB, same H and W for all cameras
    /action                      (T, state_dim)   joint command sent at that step
"""
import glob
import os

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def save_episode(path, qpos, images, actions):
    """Call this from your recording script. images = {camera name: (T, H, W, 3) uint8}."""
    with h5py.File(path, "w") as f:
        f.create_dataset("observations/qpos", data=np.asarray(qpos, dtype=np.float32))
        f.create_dataset("action", data=np.asarray(actions, dtype=np.float32))
        for name, frames in images.items():
            frames = np.asarray(frames, dtype=np.uint8)
            f.create_dataset(f"observations/images/{name}", data=frames,
                             chunks=(1, *frames.shape[1:]), compression="lzf")


def get_norm_stats(paths):
    """Mean and std of qpos and action over every timestep of every episode."""
    qpos, action = [], []
    for path in paths:
        with h5py.File(path, "r") as f:
            qpos.append(f["observations/qpos"][()])
            action.append(f["action"][()])
    stats = {}
    for name, data in (("qpos", np.concatenate(qpos)), ("action", np.concatenate(action))):
        stats[f"{name}_mean"] = data.mean(0).astype(np.float32)
        stats[f"{name}_std"] = np.clip(data.std(0), 1e-2, None).astype(np.float32)
    return stats


class EpisodicDataset(Dataset):
    """Each item: one random timestep of one episode, plus the action chunk after it."""

    def __init__(self, paths, camera_names, stats, chunk_size):
        self.paths, self.camera_names = paths, camera_names
        self.stats, self.chunk_size = stats, chunk_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with h5py.File(self.paths[index], "r") as f:
            episode_len = f["action"].shape[0]
            start = np.random.randint(episode_len)
            qpos = f["observations/qpos"][start]
            images = np.stack([f[f"observations/images/{c}"][start] for c in self.camera_names])
            action = f["action"][start:start + self.chunk_size]

        # pad the end of the episode up to chunk_size
        n = len(action)
        padded = np.zeros((self.chunk_size, action.shape[1]), dtype=np.float32)
        padded[:n] = (action - self.stats["action_mean"]) / self.stats["action_std"]
        is_pad = torch.arange(self.chunk_size) >= n

        qpos = (qpos - self.stats["qpos_mean"]) / self.stats["qpos_std"]
        image = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
        return torch.from_numpy(qpos).float(), image, torch.from_numpy(padded), is_pad


def load_data(dataset_dir, camera_names, chunk_size, batch_size, num_workers=2):
    paths = sorted(glob.glob(os.path.join(dataset_dir, "episode_*.hdf5")))
    if len(paths) < 2:
        raise ValueError(f"need at least 2 episodes in {dataset_dir}, found {len(paths)}")

    # 80% train, 20% validation, split by episode
    order = np.random.permutation(len(paths))
    n_train = int(0.8 * len(paths))
    stats = get_norm_stats(paths)

    loaders = []
    for ids, shuffle in ((order[:n_train], True), (order[n_train:], False)):
        dataset = EpisodicDataset([paths[i] for i in ids], camera_names, stats, chunk_size)
        loaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                                  num_workers=num_workers, pin_memory=torch.cuda.is_available()))
    return loaders[0], loaders[1], stats