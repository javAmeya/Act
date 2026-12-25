"""ACT policy: image normalization, losses, and action prediction."""
import torch
import torch.nn.functional as F
from torchvision import transforms

from detr.main import build_ACT_model_and_optimizer

# ImageNet statistics, to match the pretrained backbone
normalize_image = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                       std=[0.229, 0.224, 0.225])


def kl_divergence(mu, logvar):
    """KL(N(mu, var) || N(0, I)): summed over latent dims, averaged over the batch."""
    kld = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())      # (B, latent_dim)
    return kld.sum(dim=1).mean()


class ACTPolicy(torch.nn.Module):
    def __init__(self, config=None, kl_weight=10):
        super().__init__()
        self.model, self.optimizer = build_ACT_model_and_optimizer(config)
        self.kl_weight = kl_weight

    def forward(self, qpos, image, actions=None, is_pad=None):
        """
        qpos:    (B, state_dim), normalized
        image:   (B, num_cam, 3, H, W), floats in [0, 1]
        actions: (B, T, state_dim), normalized; None at inference
        is_pad:  (B, T) bool, True where padded
        training -> dict of losses; inference -> predicted actions (B, k, state_dim)
        """
        image = normalize_image(image)

        if actions is None:                                    # inference
            a_hat, _, _ = self.model(qpos, image)
            return a_hat

        k = self.model.num_queries                             # keep one chunk
        actions, is_pad = actions[:, :k], is_pad[:, :k]
        a_hat, mu, logvar = self.model(qpos, image, actions, is_pad)

        all_l1 = F.l1_loss(a_hat, actions, reduction="none")   # (B, k, state_dim)
        l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()           # padded steps add 0
        kl = kl_divergence(mu, logvar)
        return {"l1": l1, "kl": kl, "loss": l1 + self.kl_weight * kl}