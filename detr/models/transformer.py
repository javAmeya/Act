"""Stage 1: turn the inputs into one token sequence. Encoder layers come next."""
import torch
from torch import nn


class Transformer(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.d_model = d_model

    def forward(self, src, pos_embed, latent_input, proprio_input, additional_pos_embed):
        bs = src.shape[0]
        # (B, C, H, W) -> (HW, B, C): every feature-map cell becomes a token
        src = src.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1).repeat(1, bs, 1)

        # put latent and proprio tokens in front
        additional_pos_embed = additional_pos_embed.unsqueeze(1).repeat(1, bs, 1)   # (2, B, C)
        pos_embed = torch.cat([additional_pos_embed, pos_embed], dim=0)
        additional_input = torch.stack([latent_input, proprio_input], dim=0)        # (2, B, C)
        src = torch.cat([additional_input, src], dim=0)

        return src, pos_embed        # both (2 + HW, B, C)