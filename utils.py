# Adapted from https://github.com/tonyzhaozh/act (MIT License, Copyright (c) 2023 Tony Z. Zhao; see LICENSE)
import numpy as np
import torch
import os
import h5py
import glob
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

import IPython
e = IPython.embed

def expert_mask(root):
    # True = a human produced this action. Original demos have no flag, so every step counts.
    if 'is_intervention' in root:
        return root['is_intervention'][()].astype(bool)
    return np.ones(root['/action'].shape[0], dtype=bool)


class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(self, episode_paths, camera_names, norm_stats, max_len):
        super(EpisodicDataset).__init__()
        self.episode_paths = episode_paths
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.max_len = max_len
        self.is_sim = None
        self.__getitem__(0) # initialize self.is_sim

    def __len__(self):
        return len(self.episode_paths)

    def __getitem__(self, index):
        dataset_path = self.episode_paths[index]
        with h5py.File(dataset_path, 'r') as root:
            is_sim = root.attrs['sim']
            action_dim = root['/action'].shape[1]
            expert = expert_mask(root)
            # start only where the expert was driving
            start_ts = np.random.choice(np.flatnonzero(expert))
            # get observation at start_ts only
            qpos = root['/observations/qpos'][start_ts]
            image_dict = dict()
            for cam_name in self.camera_names:
                image_dict[cam_name] = root[f'/observations/images/{cam_name}'][start_ts]
            # this expert segment runs from seg_start up to (not including) seg_end
            not_expert = np.flatnonzero(~expert)
            seg_start = max(not_expert[not_expert < start_ts], default=-1) + 1
            seg_end = min(not_expert[not_expert > start_ts], default=len(expert))
            # real robot: same one-step shift as the original, but never into policy actions
            first = start_ts if is_sim else max(seg_start, start_ts - 1)
            action = root['/action'][first:seg_end]
            action_len = seg_end - first

        self.is_sim = is_sim
        padded_action = np.zeros((self.max_len, action_dim), dtype=np.float32)
        padded_action[:action_len] = action
        is_pad = np.zeros(self.max_len)
        is_pad[action_len:] = 1

        # new axis for different cameras
        all_cam_images = []
        for cam_name in self.camera_names:
            all_cam_images.append(image_dict[cam_name])
        all_cam_images = np.stack(all_cam_images, axis=0)

        # construct observations
        image_data = torch.from_numpy(all_cam_images)
        qpos_data = torch.from_numpy(qpos).float()
        action_data = torch.from_numpy(padded_action).float()
        is_pad = torch.from_numpy(is_pad).bool()

        # channel last
        image_data = torch.einsum('k h w c -> k c h w', image_data)

        # normalize image and change dtype to float
        image_data = image_data / 255.0
        action_data = (action_data - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        qpos_data = (qpos_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]

        return image_data, qpos_data, action_data, is_pad


def get_norm_stats(episode_paths):
    all_qpos_data = []
    all_action_data = []
    max_len = 0
    for dataset_path in episode_paths:
        with h5py.File(dataset_path, 'r') as root:
            qpos = root['/observations/qpos'][()]
            action = root['/action'][()]
            expert = expert_mask(root)
        max_len = max(max_len, len(action))
        all_qpos_data.append(torch.from_numpy(qpos[expert]))
        all_action_data.append(torch.from_numpy(action[expert]))
    all_qpos_data = torch.cat(all_qpos_data)
    all_action_data = torch.cat(all_action_data)

    # normalize action data
    action_mean = all_action_data.mean(dim=0)
    action_std = all_action_data.std(dim=0)
    action_std = torch.clip(action_std, 1e-2, np.inf) # clipping

    # normalize qpos data
    qpos_mean = all_qpos_data.mean(dim=0)
    qpos_std = all_qpos_data.std(dim=0)
    qpos_std = torch.clip(qpos_std, 1e-2, np.inf) # clipping

    stats = {"action_mean": action_mean.numpy(), "action_std": action_std.numpy(),
             "qpos_mean": qpos_mean.numpy(), "qpos_std": qpos_std.numpy(),
             "example_qpos": qpos}

    return stats, max_len


def find_corrected_episodes(dagger_dirs):
    # keep only rollouts where the human actually took over
    paths, expert_steps = [], []
    for folder in dagger_dirs:
        for path in sorted(glob.glob(os.path.join(folder, 'episode_*.hdf5'))):
            with h5py.File(path, 'r') as root:
                n = int(expert_mask(root).sum())
            if n > 0:
                paths.append(path)
                expert_steps.append(n)
    return paths, expert_steps


def split_train_val(num_items):
    train_ratio = 0.8
    shuffled_indices = np.random.permutation(num_items)
    num_train = max(1, int(train_ratio * num_items))
    return shuffled_indices[:num_train], shuffled_indices[num_train:]


def load_data(dataset_dir, num_episodes, camera_names, batch_size_train, batch_size_val,
              dagger_dirs=(), expert_sample_fraction=0.5):
    print(f'\nData from: {dataset_dir}\n')
    demo_paths = [os.path.join(dataset_dir, f'episode_{i}.hdf5') for i in range(num_episodes)]
    dagger_paths, expert_steps = find_corrected_episodes(dagger_dirs)
    print(f'{len(demo_paths)} demos, {len(dagger_paths)} corrected rollouts')

    # obtain normalization stats for qpos and action
    norm_stats, max_len = get_norm_stats(demo_paths + dagger_paths)

    # obtain train test split, separately for demos and corrections
    demo_train, demo_val = split_train_val(len(demo_paths))
    train_paths = [demo_paths[i] for i in demo_train]
    val_paths = [demo_paths[i] for i in demo_val]
    weights = None
    if dagger_paths:
        dag_train, dag_val = split_train_val(len(dagger_paths))
        train_paths += [dagger_paths[i] for i in dag_train]
        val_paths += [dagger_paths[i] for i in dag_val]
        # demos share (1 - fraction); corrections share fraction, longer ones drawn more often
        steps = np.array([expert_steps[i] for i in dag_train], dtype=np.float64)
        weights = np.concatenate([
            np.full(len(demo_train), (1 - expert_sample_fraction) / len(demo_train)),
            expert_sample_fraction * steps / steps.sum()])

    # construct dataset and dataloader
    train_dataset = EpisodicDataset(train_paths, camera_names, norm_stats, max_len)
    val_dataset = EpisodicDataset(val_paths, camera_names, norm_stats, max_len)
    sampler = None if weights is None else WeightedRandomSampler(weights, len(weights))
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=sampler is None, sampler=sampler, pin_memory=True, num_workers=1, prefetch_factor=1)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size_val, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)

    return train_dataloader, val_dataloader, norm_stats, train_dataset.is_sim


### env utils

def sample_box_pose():
    x_range = [0.0, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    cube_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    cube_quat = np.array([1, 0, 0, 0])
    return np.concatenate([cube_position, cube_quat])

def sample_insertion_pose():
    # Peg
    x_range = [0.1, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    peg_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    peg_quat = np.array([1, 0, 0, 0])
    peg_pose = np.concatenate([peg_position, peg_quat])

    # Socket
    x_range = [-0.2, -0.1]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    socket_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    socket_quat = np.array([1, 0, 0, 0])
    socket_pose = np.concatenate([socket_position, socket_quat])

    return peg_pose, socket_pose

### helper functions

def compute_dict_mean(epoch_dicts):
    result = {k: None for k in epoch_dicts[0]}
    num_items = len(epoch_dicts)
    for k in result:
        value_sum = 0
        for epoch_dict in epoch_dicts:
            value_sum += epoch_dict[k]
        result[k] = value_sum / num_items
    return result

def detach_dict(d):
    new_d = dict()
    for k, v in d.items():
        new_d[k] = v.detach()
    return new_d

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)