"""Train ACT on recorded demonstrations, or evaluate a checkpoint with rollouts.

Train:  python imitate_episode.py --ckpt_dir ckpt --dataset_dir data
Eval:   python imitate_episode.py --ckpt_dir ckpt --eval --env so101_env:make_env --temporal_agg
"""
import argparse
import importlib
import os
import pickle

import numpy as np
import torch

from utils import load_data
from policy import ACTPolicy


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def run_batch(policy, batch):
    device = next(policy.parameters()).device
    qpos, image, actions, is_pad = (x.to(device) for x in batch)
    return policy(qpos, image, actions, is_pad)


def train_step(policy, batch):
    policy.train()
    losses = run_batch(policy, batch)
    policy.optimizer.zero_grad()
    losses["loss"].backward()
    policy.optimizer.step()
    return {name: value.item() for name, value in losses.items()}


def mean_losses(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


@torch.no_grad()
def validate(policy, loader):
    policy.eval()
    return mean_losses([{k: v.item() for k, v in run_batch(policy, b).items()} for b in loader])


# ---------------------------------------------------------------- training
def train(args):
    set_seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    model_config = dict(state_dim=args.state_dim, camera_names=args.cameras,
                        num_queries=args.chunk_size, lr=args.lr, lr_backbone=args.lr,
                        pretrained_backbone=not args.no_pretrained)

    train_loader, val_loader, stats = load_data(args.dataset_dir, args.cameras, args.chunk_size,
                                                args.batch_size, args.num_workers)
    # evaluation needs the same statistics and model settings
    with open(os.path.join(args.ckpt_dir, "dataset_stats.pkl"), "wb") as f:
        pickle.dump({**stats, "config": model_config}, f)

    policy = ACTPolicy(model_config, kl_weight=args.kl_weight)
    save = lambda name: torch.save(policy.state_dict(), os.path.join(args.ckpt_dir, name))
    best_val = float("inf")

    for epoch in range(args.num_epochs):
        train_loss = mean_losses([train_step(policy, b) for b in train_loader])
        val_loss = validate(policy, val_loader)
        print(f"epoch {epoch}: train l1 {train_loss['l1']:.4f} kl {train_loss['kl']:.4f} | "
              f"val l1 {val_loss['l1']:.4f} loss {val_loss['loss']:.4f}", flush=True)

        if val_loss["loss"] < best_val:
            best_val = val_loss["loss"]
            save("policy_best.ckpt")
        if (epoch + 1) % args.save_every == 0:
            save(f"policy_epoch_{epoch + 1}.ckpt")
    save("policy_last.ckpt")


# ---------------------------------------------------------------- evaluation
class TemporalEnsembler:
    """Averages every chunk's prediction for the current step. Older predictions weigh more."""

    def __init__(self, max_steps, chunk_size, state_dim, device, m=0.01):
        self.table = torch.zeros(max_steps, max_steps + chunk_size, state_dim, device=device)
        self.filled = torch.zeros(max_steps, max_steps + chunk_size, dtype=torch.bool, device=device)
        self.chunk_size, self.m = chunk_size, m

    def step(self, t, chunk):
        """chunk: (chunk_size, state_dim) predicted at step t. Returns the action for t."""
        self.table[t, t:t + self.chunk_size] = chunk
        self.filled[t, t:t + self.chunk_size] = True
        preds = self.table[self.filled[:, t], t]                 # oldest first
        w = torch.exp(-self.m * torch.arange(len(preds), device=preds.device))
        return (preds * (w / w.sum()).unsqueeze(1)).sum(0)


@torch.no_grad()
def rollout(policy, env, stats, args):
    """Run one episode. Returns True if the task succeeded."""
    config = stats["config"]
    device = next(policy.parameters()).device
    k = config["num_queries"]
    ensembler = TemporalEnsembler(args.max_timesteps, k, config["state_dim"], device)

    obs = env.reset()
    for t in range(args.max_timesteps):
        # without ensembling: predict once, then execute the whole chunk
        if args.temporal_agg or t % k == 0:
            qpos = (np.asarray(obs["qpos"]) - stats["qpos_mean"]) / stats["qpos_std"]
            qpos = torch.as_tensor(qpos, dtype=torch.float32, device=device)[None]
            image = np.stack([obs["images"][c] for c in config["camera_names"]])
            image = torch.from_numpy(image).permute(0, 3, 1, 2)[None].float().to(device) / 255.0
            chunk = policy(qpos, image)[0]                       # (k, state_dim)

        action = ensembler.step(t, chunk) if args.temporal_agg else chunk[t % k]
        action = action.cpu().numpy() * stats["action_std"] + stats["action_mean"]
        obs, result = env.step(action)
        if result is not None:          # True = success, False = stopped as a failure
            return result
    return False


def evaluate(args):
    set_seed(1000)
    with open(os.path.join(args.ckpt_dir, "dataset_stats.pkl"), "rb") as f:
        stats = pickle.load(f)
    # weights come from the checkpoint, so skip the ImageNet download
    policy = ACTPolicy({**stats["config"], "pretrained_backbone": False})
    device = next(policy.parameters()).device
    path = os.path.join(args.ckpt_dir, args.ckpt_name)
    policy.load_state_dict(torch.load(path, map_location=device))
    policy.eval()

    module, function = args.env.split(":")
    env = getattr(importlib.import_module(module), function)()

    results = []
    for i in range(args.num_rollouts):
        results.append(rollout(policy, env, stats, args))
        print(f"rollout {i}: {'success' if results[-1] else 'fail'}", flush=True)
    print(f"success rate: {np.mean(results):.1%} ({sum(results)}/{len(results)})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    # training
    p.add_argument("--dataset_dir")
    p.add_argument("--state_dim", type=int, default=6)
    p.add_argument("--cameras", nargs="+", default=["top", "wrist"])
    p.add_argument("--chunk_size", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--kl_weight", type=float, default=10)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_pretrained", action="store_true")
    # evaluation
    p.add_argument("--eval", action="store_true")
    p.add_argument("--env", help="module:function that returns your environment")
    p.add_argument("--ckpt_name", default="policy_best.ckpt")
    p.add_argument("--num_rollouts", type=int, default=50)
    p.add_argument("--max_timesteps", type=int, default=900)
    p.add_argument("--temporal_agg", action="store_true")
    args = p.parse_args()

    if args.eval:
        if not args.env:
            p.error("--eval needs --env")
        evaluate(args)
    else:
        if not args.dataset_dir:
            p.error("training needs --dataset_dir")
        train(args)


if __name__ == "__main__":
    main()