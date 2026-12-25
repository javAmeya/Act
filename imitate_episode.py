"""Training step. The full training loop and evaluation come next."""


def train_step(policy, batch):
    """batch = (qpos, image, actions, is_pad). Updates the weights once."""
    policy.train()
    device = next(policy.parameters()).device
    qpos, image, actions, is_pad = (x.to(device) for x in batch)

    losses = policy(qpos, image, actions, is_pad)
    policy.optimizer.zero_grad()     # clear old gradients
    losses["loss"].backward()        # compute new gradients
    policy.optimizer.step()          # AdamW update
    return {name: value.item() for name, value in losses.items()}