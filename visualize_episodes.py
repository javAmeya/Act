"""Turn a converted episode into a video:  python visualize_episodes.py data/so101/episode_0.hdf5"""
import sys

import cv2
import h5py
import numpy as np

path = sys.argv[1]
with h5py.File(path, "r") as f:
    cameras = sorted(f["observations/images"])
    images = [f[f"observations/images/{c}"][()] for c in cameras]
    print("qpos", f["observations/qpos"].shape, "action", f["action"].shape, "cameras", cameras)

frames = np.concatenate(images, axis=2)                     # side by side
out = path.replace(".hdf5", ".mp4")
writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30,
                         (frames.shape[2], frames.shape[1]))
for frame in frames:
    writer.write(frame[..., ::-1].copy())                   # OpenCV wants BGR
writer.release()
print("wrote", out)