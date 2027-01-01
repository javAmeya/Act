"""ABC episodes on disk -> ACT training samples.

    <data_dir>/episode_<uuid>/
        states_actions.bin                float64 rows: 14 state, then 14 action
        combined_camera-images-rgb.mp4    cameras stacked vertically, 30 fps
        episode_metadata.json             task_name, cameras, num_steps
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler

from constants import CAMERAS, IMAGE_SIZE, STATE_DIM

ROW = 2 * STATE_DIM
VIDEO = "combined_camera-images-rgb.mp4"


def resize_pad(images, size=IMAGE_SIZE):
    """uint8 (N, 3, H, W) -> (N, 3, size, size), keeping aspect ratio, black padding."""
    h, w = images.shape[-2:]
    if (h, w) == (size, size):
        return images
    ratio = max(w / size, h / size)
    nh, nw = max(1, round(h / ratio)), max(1, round(w / ratio))
    x = F.interpolate(images.float(), size=(nh, nw), mode="bilinear",
                      align_corners=False, antialias=True)
    top, left = (size - nh) // 2, (size - nw) // 2
    x = F.pad(x, (left, size - nw - left, top, size - nh - top))
    return x.round().clamp(0, 255).to(torch.uint8)


def scan_episodes(data_dir, task_name=None):
    """All episodes of ONE task. ABC unpacks every task into the same folder."""
    episodes, found = [], set()
    for path in sorted(Path(data_dir).glob("episode_*")):
        table, video = path / "states_actions.bin", path / VIDEO
        if not (table.exists() and video.exists()):
            continue
        meta_file = path / "episode_metadata.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        name = meta.get("task_name", "unknown")
        found.add(name)
        if task_name and name != task_name:
            continue
        length = table.stat().st_size // (ROW * 8)
        if length:
            episodes.append({"path": path, "length": length, "task": name,
                             "cameras": meta.get("cameras") or CAMERAS})
    tasks = sorted({e["task"] for e in episodes})
    if not episodes:
        raise ValueError(f"no episodes for task {task_name!r} in {data_dir}; found: {sorted(found)}")
    if len(tasks) > 1:
        raise ValueError(f"several tasks in {data_dir}, pick one with --task_name: {tasks}")
    return episodes


def read_table(episode):
    raw = np.fromfile(episode["path"] / "states_actions.bin", dtype=np.float64)
    return raw[: episode["length"] * ROW].reshape(-1, ROW)


def get_norm_stats(episodes):
    data = np.concatenate([read_table(e) for e in episodes])
    stats = {}
    for name, part in (("qpos", data[:, :STATE_DIM]), ("action", data[:, STATE_DIM:])):
        stats[f"{name}_mean"] = part.mean(0).astype(np.float32)
        stats[f"{name}_std"] = np.clip(part.std(0), 1e-2, None).astype(np.float32)
    # the pose episodes begin from; evaluation has to start the arms there
    stats["start_qpos"] = np.mean([read_table(e)[0, :STATE_DIM] for e in episodes],
                                  axis=0).astype(np.float32)
    return stats


def decode_frame(episode, index, camera_names):
    """One timestep -> uint8 (num_cam, 3, 224, 224)."""
    from torchcodec.decoders import VideoDecoder

    # "approximate" skips a full-file scan; safe because the video is constant frame rate
    decoder = VideoDecoder(str(episode["path"] / VIDEO), seek_mode="approximate")
    frame = decoder[index]                                  # (3, n_cam * H, W)
    stored = episode["cameras"]
    h = frame.shape[1] // len(stored)
    views = [frame[:, i * h:(i + 1) * h] for i in (stored.index(c) for c in camera_names)]
    return resize_pad(torch.stack(views))


class FrameDataset(Dataset):
    """Each item is one timestep (any frame of any episode) and the action chunk after it."""

    def __init__(self, episodes, camera_names, stats, chunk_size):
        self.episodes, self.camera_names = episodes, camera_names
        self.stats, self.chunk_size = stats, chunk_size
        self.ends = np.cumsum([e["length"] for e in episodes])

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, i):
        e = int(np.searchsorted(self.ends, i, side="right"))
        episode = self.episodes[e]
        t = int(i - (self.ends[e - 1] if e else 0))

        n = min(self.chunk_size, episode["length"] - t)
        rows = np.fromfile(episode["path"] / "states_actions.bin", dtype=np.float64,
                           count=n * ROW, offset=t * ROW * 8).reshape(n, ROW)
        s = self.stats
        qpos = ((rows[0, :STATE_DIM] - s["qpos_mean"]) / s["qpos_std"]).astype(np.float32)

        # pad the end of the episode up to chunk_size
        action = np.zeros((self.chunk_size, STATE_DIM), dtype=np.float32)
        action[:n] = (rows[:, STATE_DIM:] - s["action_mean"]) / s["action_std"]
        is_pad = torch.arange(self.chunk_size) >= n

        image = decode_frame(episode, t, self.camera_names)     # stays uint8 until the GPU
        return torch.from_numpy(qpos), image, torch.from_numpy(action), is_pad


def load_data(train_dir, val_dir, task_name, camera_names, chunk_size, batch_size,
              num_samples, num_workers=8, val_samples=512):
    train_eps = scan_episodes(train_dir, task_name)
    task_name = train_eps[0]["task"]
    if val_dir and Path(val_dir).is_dir():
        val_eps = scan_episodes(val_dir, task_name)
    else:                                    # no validation folder: hold out 10% of episodes
        if len(train_eps) < 2:
            raise ValueError("need at least 2 episodes to hold one out for validation")
        order = np.random.permutation(len(train_eps))
        n_val = max(1, len(train_eps) // 10)
        val_eps = [train_eps[i] for i in order[:n_val]]
        train_eps = [train_eps[i] for i in order[n_val:]]

    stats = get_norm_stats(train_eps)
    train_set = FrameDataset(train_eps, camera_names, stats, chunk_size)
    val_set = FrameDataset(val_eps, camera_names, stats, chunk_size)
    # the same evenly spaced frames every time, so validation numbers are comparable
    ids = np.linspace(0, len(val_set) - 1, min(val_samples, len(val_set))).astype(int)
    val_set = torch.utils.data.Subset(val_set, ids.tolist())

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_set, drop_last=True,
                              sampler=RandomSampler(train_set, replacement=True, num_samples=num_samples),
                              persistent_workers=num_workers > 0, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    print(f"task {task_name}: {len(train_eps)} train / {len(val_eps)} val episodes, "
          f"{len(train_set)} train frames")
    return train_loader, val_loader, stats, task_name