"""ACT transformer: token sequence -> encoder -> decoder."""
import copy

import torch
from torch import nn


class Transformer(nn.Module):
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=4,
                 num_decoder_layers=1, dim_feedforward=3200, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers)

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, nn.LayerNorm(d_model))

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, pos_embed, latent_input, proprio_input, additional_pos_embed, query_embed):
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

        # one query per future timestep; the decoder content starts at zero
        query_pos = query_embed.unsqueeze(1).repeat(1, bs, 1)                       # (k, B, C)
        tgt = torch.zeros_like(query_pos)                                           # (k, B, C)
        hs = self.decoder(tgt, memory, pos=pos_embed, query_pos=query_pos)          # (k, B, C)
        return hs.transpose(0, 1)                                                   # (B, k, C)


def build_transformer(args):
    return Transformer(d_model=args.hidden_dim, nhead=args.nheads,
                       num_encoder_layers=args.enc_layers,
                       num_decoder_layers=args.dec_layers,
                       dim_feedforward=args.dim_feedforward, dropout=args.dropout)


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


class TransformerDecoder(nn.Module):
    """A stack of decoder layers, followed by one final LayerNorm."""

    def __init__(self, decoder_layer, num_layers, norm):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.norm = norm

    def forward(self, tgt, memory, pos=None, query_pos=None):
        output = tgt
        for layer in self.layers:
            output = layer(output, memory, pos=pos, query_pos=query_pos)
        return self.norm(output)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=3200, dropout=0.1):
        super().__init__()
        # 1) self-attention between the queries
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # 2) cross-attention: queries read the encoder memory
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # 3) feed-forward
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.activation = nn.ReLU()

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, pos=None, query_pos=None):
        """
        tgt:       (k, B, C) what each query has gathered so far
        memory:    (S, B, C) encoder output
        pos:       (S, B, C) positions of the memory tokens
        query_pos: (k, B, C) learned queries
        """
        # self-attention: the query is added to q and k, not to v
        q = k = tgt if query_pos is None else tgt + query_pos
        tgt2 = self.self_attn(q, k, value=tgt)[0]
        tgt = self.norm1(tgt + self.dropout1(tgt2))

        # cross-attention: Q from the decoder, K and V from the encoder
        tgt2 = self.multihead_attn(query=tgt if query_pos is None else tgt + query_pos,
                                   key=memory if pos is None else memory + pos,
                                   value=memory)[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))

        # feed-forward, applied to each query on its own
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.dropout3(tgt2))
        return tgt