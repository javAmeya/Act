"""ACT transformer: token sequence + encoder. The decoder comes next."""
import copy

import torch
from torch import nn


class Transformer(nn.Module):
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=4,
                 dim_feedforward=3200, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers)

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, pos_embed, latent_input, proprio_input, additional_pos_embed):
        bs = src.shape[0]
        # (B, C, H, W) -> (HW, B, C): every feature-map cell becomes a token
        src = src.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1).repeat(1, bs, 1)

        # put latent and proprio tokens in front
        additional_pos_embed = additional_pos_embed.unsqueeze(1).repeat(1, bs, 1)   # (2, B, C)
        pos_embed = torch.cat([additional_pos_embed, pos_embed], dim=0)
        additional_input = torch.stack([latent_input, proprio_input], dim=0)        # (2, B, C)
        src = torch.cat([additional_input, src], dim=0)                             # (S, B, C)

        memory = self.encoder(src, pos=pos_embed)                                   # (S, B, C)
        return memory


class TransformerEncoder(nn.Module):
    """A stack of identical (but separately weighted) encoder layers."""

    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])

    def forward(self, src, pos=None, src_mask=None, src_key_padding_mask=None):
        output = src
        for layer in self.layers:
            output = layer(output, pos=pos, src_mask=src_mask,
                           src_key_padding_mask=src_key_padding_mask)
        return output


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=3200, dropout=0.1):
        super().__init__()
        # 1) self-attention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # 2) feed-forward: two linear layers with ReLU in between
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.activation = nn.ReLU()

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, pos=None, src_mask=None, src_key_padding_mask=None):
        # position is added to query and key only, NOT to value
        q = k = src if pos is None else src + pos
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        # residual + LayerNorm
        src = self.norm1(src + self.dropout1(src2))

        # feed-forward, applied to each token on its own
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        # residual + LayerNorm
        src = self.norm2(src + self.dropout2(src2))
        return src