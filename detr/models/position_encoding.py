"""2D sinusoidal positional encoding for CNN feature maps."""
import math

import torch
from torch import nn


class PositionEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats, temperature=10000):
        super().__init__()
        self.num_pos_feats = num_pos_feats   # hidden_dim // 2 (half for y, half for x)
        self.temperature = temperature

    def forward(self, x):
        # only the SHAPE (H, W) of x matters, not its values
        grid = torch.ones_like(x[0, [0]])                  # (1, H, W)
        y = grid.cumsum(1, dtype=torch.float32)            # row number 1..H
        x_ = grid.cumsum(2, dtype=torch.float32)           # column number 1..W

        # normalize to (0, 2*pi]
        y = y / (y[:, -1:, :] + 1e-6) * 2 * math.pi
        x_ = x_ / (x_[:, :, -1:] + 1e-6) * 2 * math.pi

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_[:, :, :, None] / dim_t
        pos_y = y[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=4).flatten(3)
        return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)   # (1, hidden_dim, H, W)