"""Train ACT on ABC episodes, or evaluate a checkpoint in the ABC sim.

Train: python imitate_episode.py --ckpt_dir ckpt --dataset_dir $ABC_CACHE/train_sim \
           --val_dir $ABC_CACHE/val_sim --task_name sim_put_the_plastic_bottles_in_the_bin
Eval:  python imitate_episode.py --ckpt_dir ckpt --eval --sim_task put_plastic_bottles_in_bin
"""
import argparse
import json
import os
import pickle

import numpy as np
import torch

from constants import CAMERAS, GRIPPER_INDICES, STATE_DIM
from policy import ACTPolicy
from utils import get_norm_stats, load_data, scan_episodes


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def autocast(device):
    # bfloat16 only on GPUs with native support (Ampere and newer); a T4 stays in float32
    native = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=native)


def to_device(batch, device):
    qpos, image, actions, is_pad = (x.to(device, non_blocking=True) for x in batch)
    return qpos, image.float() / 255.0, actions, is_pad


# ---------------------------------------------------------------- training
@torch.no_grad()
def validate(policy, loader, device):
    """L1 with z = 0, which is how the policy actually runs."""
    policy.eval()
    total, count = 0.0, 0
    for batch in loader:
        qpos, image, actions, is_pad = to_device(batch, device)
        with autocast(device):
            pred = policy(qpos, image)
        error = (pred.float() - actions).abs()[~is_pad]        # (valid steps, 14)
        total, count = total + error.sum().item(), count + error.numel()
    policy.train()
    return total / count


def train(args):
    set_seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    train_loader, val_loader, stats, task_name = load_data(
        args.dataset_dir, args.val_dir, args.task_name, args.cameras, args.chunk_size,
        args.batch_size, args.num_steps * args.batch_size, args.num_workers)

    model_config = dict(state_dim=STATE_DIM, camera_names=args.cameras, num_queries=args.chunk_size,
                        lr=args.lr, lr_backbone=args.lr_backbone,
                        pretrained_backbone=not args.no_pretrained)
    with open(os.path.join(args.ckpt_dir, "dataset_stats.pkl"), "wb") as f:
        pickle.dump({**stats, "config": model_config, "task_name": task_name}, f)

    policy = ACTPolicy(model_config, kl_weight=args.kl_weight)
    device = next(policy.parameters()).device
    last = os.path.join(args.ckpt_dir, "last.pt")
    step, best = 0, float("inf")
    if args.resume:
        saved = torch.load(last, map_location=device)
        policy.load_state_dict(saved["model"])
        policy.optimizer.load_state_dict(saved["optimizer"])
        step, best = saved["step"], saved["best"]

    save = lambda name: torch.save(policy.state_dict(), os.path.join(args.ckpt_dir, name))
    policy.train()
    for batch in train_loader:
        if step >= args.num_steps:
            break
        with autocast(device):
            losses = policy(*to_device(batch, device))
        policy.optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        policy.optimizer.step()
        step += 1

        if step % args.log_every == 0:
            print(f"step {step}: l1 {losses['l1'].item():.4f} kl {losses['kl'].item():.4f}", flush=True)
        if step % args.save_every == 0 or step == args.num_steps:
            val = validate(policy, val_loader, device)
            print(f"step {step}: val l1 {val:.4f}", flush=True)
            if val < best:
                best = val
                save("policy_best.ckpt")
            if step % args.keep_every == 0 or step == args.num_steps:
                save(f"policy_step_{step}.ckpt")
            torch.save({"model": policy.state_dict(), "optimizer": policy.optimizer.state_dict(),
                        "step": step, "best": best}, last)


# ---------------------------------------------------------------- evaluation
class TemporalEnsembler:
    """Averages every chunk's prediction for the current step. Older predictions weigh more.

    Keeps only the last chunk_size chunks, so memory does not grow with episode length.
    """

    def __init__(self, chunk_size, state_dim, device, m=0.01):
        self.chunks = torch.zeros(chunk_size, chunk_size, state_dim, device=device)
        self.k, self.m = chunk_size, m

    def step(self, t, chunk):
        """chunk: (k, state_dim) predicted at step t. Returns the action for t."""
        self.chunks[t % self.k] = chunk
        ages = torch.arange(min(t, self.k - 1), -1, -1, device=chunk.device)   # oldest first
        preds = self.chunks[(t - ages) % self.k, ages]
        w = torch.exp(-self.m * torch.arange(len(ages), device=chunk.device))
        return (preds * (w / w.sum())[:, None]).sum(0)


@torch.no_grad()
def predict(policy, obs, stats, device):
    qpos = (obs["qpos"] - stats["qpos_mean"]) / stats["qpos_std"]
    qpos = torch.as_tensor(qpos, dtype=torch.float32, device=device)[None]
    image = obs["images"][None].to(device).float() / 255.0
    with autocast(device):
        return policy(qpos, image)[0].float()


def rollout(policy, env, seed, stats, args, video=None):
    """Run one episode in the sim. Returns True if the task succeeded."""
    device = next(policy.parameters()).device
    k = stats["config"]["num_queries"]
    horizon = min(args.execute_horizon, k)
    ensembler = TemporalEnsembler(k, STATE_DIM, device) if args.temporal_agg else None

    env.reset(seed)
    success = False
    for t in range(args.max_timesteps):
        if ensembler or t % horizon == 0:            # render and predict only when needed
            obs = env.observe()
            chunk = predict(policy, obs, stats, device)
        action = ensembler.step(t, chunk) if ensembler else chunk[t % horizon]
        action = action.cpu().numpy() * stats["action_std"] + stats["action_mean"]
        action[GRIPPER_INDICES] = np.clip(action[GRIPPER_INDICES], 0.0, 1.0)
        success, done = env.step(action)
        if video is not None and t % args.video_every == 0:
            video.append_data(env.frame())
        if done:
            break
    return success


def evaluate(args):
    from yam_env import YAMEnv          # needs abc_sim, which training does not

    set_seed(args.seed)
    with open(os.path.join(args.ckpt_dir, "dataset_stats.pkl"), "rb") as f:
        stats = pickle.load(f)
    config = stats["config"]
    policy = ACTPolicy({**config, "pretrained_backbone": False})
    device = next(policy.parameters()).device
    policy.load_state_dict(torch.load(os.path.join(args.ckpt_dir, args.ckpt_name), map_location=device))
    policy.eval()

    start_qpos = stats.get("start_qpos")
    if start_qpos is None:              # checkpoint trained before this was saved
        if not args.dataset_dir:
            raise SystemExit("add --dataset_dir <train_sim folder> to read the start pose")
        start_qpos = get_norm_stats(scan_episodes(args.dataset_dir, stats["task_name"]))["start_qpos"]
    env = YAMEnv(args.sim_task, config["camera_names"], args.camera_backend, start_qpos)
    results = []
    try:
        for i in range(args.num_rollouts):
            video = None
            if args.save_video:
                import imageio.v2 as imageio
                video = imageio.get_writer(os.path.join(args.ckpt_dir, f"rollout_{i}.mp4"),
                                           fps=30 // args.video_every, macro_block_size=1)
            results.append(rollout(policy, env, args.eval_seed + i, stats, args, video))
            if video is not None:
                video.close()
            print(f"rollout {i}: {'success' if results[-1] else 'fail'}", flush=True)
    finally:
        env.close()

    summary = {"sim_task": args.sim_task, "checkpoint": args.ckpt_name,
               "success_rate": float(np.mean(results)), "results": results}
    with open(os.path.join(args.ckpt_dir, "eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"success rate: {np.mean(results):.1%} ({sum(results)}/{len(results)})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    # training
    p.add_argument("--dataset_dir", help="ABC train folder, e.g. cache/train_sim")
    p.add_argument("--val_dir", help="ABC val folder; without it 10%% of episodes are held out")
    p.add_argument("--task_name", help="task_name in episode_metadata.json")
    p.add_argument("--cameras", nargs="+", default=CAMERAS)
    p.add_argument("--chunk_size", type=int, default=60)        # 2 s at 30 Hz
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_steps", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr_backbone", type=float, default=1e-5)
    p.add_argument("--kl_weight", type=float, default=10)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=1000)       # validate + resumable save
    p.add_argument("--keep_every", type=int, default=5000)       # numbered checkpoints
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--resume", action="store_true")
    # evaluation
    p.add_argument("--eval", action="store_true")
    p.add_argument("--sim_task", help="abc_sim task name")
    p.add_argument("--ckpt_name", default="policy_best.ckpt")
    p.add_argument("--num_rollouts", type=int, default=20)
    p.add_argument("--eval_seed", type=int, default=20260511)   # same as ABC's eval
    p.add_argument("--max_timesteps", type=int, default=3540)   # ABC's horizon, ~2 min
    p.add_argument("--execute_horizon", type=int, default=30)
    p.add_argument("--temporal_agg", action="store_true")
    p.add_argument("--camera_backend", default="mujoco", choices=["mjwarp", "mujoco"])
    p.add_argument("--save_video", action="store_true")
    p.add_argument("--video_every", type=int, default=3)
    args = p.parse_args()

    if args.eval:
        if not args.sim_task:
            p.error("--eval needs --sim_task")
        evaluate(args)
    else:
        if not args.dataset_dir:
            p.error("training needs --dataset_dir")
        train(args)


if __name__ == "__main__":
    main()