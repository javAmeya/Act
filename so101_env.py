"""Real SO-101 follower as the environment for imitate_episode.py --eval.

Settings come from environment variables (see the defaults below).
During a rollout type s + Enter for success, f + Enter to stop as a failure.
"""
import atexit
import json
import os
import select
import sys
import time

import numpy as np
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT = os.environ.get("FOLLOWER_PORT", "/dev/ttyACM0")
ROBOT_ID = os.environ.get("FOLLOWER_ID", "my_follower")
CAMERAS = {"top": int(os.environ.get("TOP_CAM", 0)), "wrist": int(os.environ.get("WRIST_CAM", 2))}
START_POSE_FILE = os.environ.get("START_POSE", "data/so101/start_pose.json")
WIDTH, HEIGHT, FPS = 640, 480, 30          # must match the recording
MAX_STEP = 8.0                             # safety: largest joint change per step

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
KEYS = [f"{j}.pos" for j in JOINTS]        # degrees, gripper 0-100, as LeRobot records them


class SO101Env:
    def __init__(self):
        cameras = {n: OpenCVCameraConfig(index_or_path=i, fps=FPS, width=WIDTH, height=HEIGHT)
                   for n, i in CAMERAS.items()}
        self.robot = SO101Follower(SO101FollowerConfig(
            port=PORT, id=ROBOT_ID, cameras=cameras, max_relative_target=MAX_STEP))
        self.robot.connect()
        self.park_pose = self.observe()["qpos"]
        if os.path.exists(START_POSE_FILE):
            with open(START_POSE_FILE) as f:
                self.start_pose = np.array(json.load(f), dtype=np.float32)
        else:
            print(f"{START_POSE_FILE} not found: using the current pose as the start pose")
            self.start_pose = self.park_pose
        atexit.register(self.close)

    def observe(self):
        obs = self.robot.get_observation()
        return {"qpos": np.array([obs[k] for k in KEYS], dtype=np.float32),
                "images": {n: obs[n] for n in CAMERAS}}

    def send(self, action):
        self.robot.send_action({k: float(v) for k, v in zip(KEYS, action)})

    def move_to(self, pose, seconds=2.0):
        start = self.observe()["qpos"]
        for a in np.linspace(0, 1, int(seconds * FPS))[1:]:
            self.send((1 - a) * start + a * np.asarray(pose))
            time.sleep(1 / FPS)

    def reset(self):
        self.move_to(self.start_pose)
        input("place the object, then press Enter to start: ")
        self.next_time = time.perf_counter()
        return self.observe()

    def step(self, action):
        """Returns (obs, result): True success, False failure, None keep going."""
        self.send(action)
        self.next_time += 1 / FPS
        delay = self.next_time - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            self.next_time = time.perf_counter()
        result = None
        if select.select([sys.stdin], [], [], 0)[0]:
            result = {"s": True, "f": False}.get(sys.stdin.readline().strip().lower())
        return self.observe(), result

    def close(self):
        """Return to where the arm was at launch; disconnecting turns the motors off."""
        try:
            self.move_to(self.park_pose)
        finally:
            self.robot.disconnect()


def make_env():
    return SO101Env()