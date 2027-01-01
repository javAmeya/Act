"""The ABC simulator's bimanual YAM, wrapped for imitate_episode.py --eval."""
import numpy as np
import torch

import abc_sim
from abc_sim.randomization.core import RandomizationSamplingError

from constants import SIM_HEIGHT, SIM_WIDTH
from utils import resize_pad


class YAMEnv:
    def __init__(self, task, camera_names, camera_backend="mujoco", start_qpos=None):
        self.camera_names = camera_names
        spec = abc_sim.get_task_spec(task)
        if spec.evaluator_name is None:
            raise ValueError(f"{spec.name} has no success check, so it cannot be scored")
        self.env = abc_sim.make_env(task=spec.name, render_cameras=True,
                                    camera_backend=camera_backend,
                                    camera_height=SIM_HEIGHT, camera_width=SIM_WIDTH)
        if start_qpos is not None:           # begin where the training episodes begin
            start = np.asarray(start_qpos, dtype=np.float32)
            self.env.get_init_q = lambda: start.copy()

    def reset(self, seed):
        self.env.forget_arm_state()          # every rollout starts from the home pose
        try:
            self.env.reset(seed=seed, randomize=True)
        except RandomizationSamplingError:   # a few seeds cannot place the objects
            self.env.forget_arm_state()
            self.env.reset(seed=seed + 100_000, randomize=True)

    def observe(self):
        obs = self.env.get_obs()
        self.last_images = torch.stack(
            [torch.from_numpy(np.ascontiguousarray(obs["images"][c])) for c in self.camera_names])
        return {"qpos": np.asarray(obs["state"], dtype=np.float32),
                "images": resize_pad(self.last_images)}

    def frame(self):
        """All cameras side by side, (H, W, 3), for videos."""
        self.observe()
        return torch.cat(list(self.last_images), dim=2).permute(1, 2, 0).numpy()

    def step(self, action):
        """Returns (success, done). Same stopping rule as ABC's eval."""
        self.env.step(action, render_obs=False)
        result = self.env.evaluate_task()
        info = result.to_info(squeeze=True)
        if "ever_failed" in info:            # keep-it-up tasks: over only once they fail
            done = bool(info["ever_failed"])
            return bool(info.get("ever_success", info["success"])) and not done, done
        success = bool(info.get("ever_success", info["success"]))
        return success, success

    def close(self):
        self.env.close()