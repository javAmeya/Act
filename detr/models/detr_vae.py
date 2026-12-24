"""ACT model. Stage 1: everything that goes INTO the transformer encoder."""
import torch
from torch import nn


class DETRVAE(nn.Module):
    def __init__(self, backbones, transformer, state_dim, camera_names):
        super().__init__()
        self.camera_names = camera_names
        self.transformer = transformer
        hidden_dim = transformer.d_model

        # one backbone, shared by all cameras
        self.backbones = nn.ModuleList(backbones)
        # 1x1 conv: CNN channels -> transformer hidden dim
        self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
        # joint positions -> one token
        self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)
        # latent z -> one token
        self.latent_dim = 32
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim)
        # learned positions for the two non-image tokens (latent, proprio)
        self.additional_pos_embed = nn.Embedding(2, hidden_dim)

    def forward(self, qpos, image, latent_sample=None):
        """
        qpos:          (B, state_dim)
        image:         (B, num_cam, 3, H, W), already ImageNet-normalized
        latent_sample: (B, latent_dim) from the CVAE encoder in training,
                       None at inference (z = 0)
        """
        bs = qpos.shape[0]
        if latent_sample is None:
            latent_sample = torch.zeros(bs, self.latent_dim, dtype=qpos.dtype, device=qpos.device)
        latent_input = self.latent_out_proj(latent_sample)          # (B, hidden_dim)

        all_cam_features, all_cam_pos = [], []
        for cam_id, _ in enumerate(self.camera_names):
            features, pos = self.backbones[0](image[:, cam_id])
            all_cam_features.append(self.input_proj(features[0]))   # (B, hidden_dim, h, w)
            all_cam_pos.append(pos[0])                              # (1, hidden_dim, h, w)

        proprio_input = self.input_proj_robot_state(qpos)           # (B, hidden_dim)

        # join the cameras side by side (along width)
        src = torch.cat(all_cam_features, dim=3)                    # (B, hidden_dim, h, w*num_cam)
        pos = torch.cat(all_cam_pos, dim=3)

        return self.transformer(src, pos, latent_input, proprio_input,
                                self.additional_pos_embed.weight)