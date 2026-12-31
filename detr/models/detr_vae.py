"""ACT model: CVAE encoder (training only) + observation transformer + action head."""
import torch
from torch import nn

from .backbone import build_backbone
from .transformer import TransformerEncoder, TransformerEncoderLayer, build_transformer


def reparametrize(mu, logvar):
    """z = mu + std * eps. Sampling this way lets gradients reach mu and logvar."""
    std = torch.exp(logvar / 2)
    eps = torch.randn_like(std)
    return mu + std * eps


def get_sinusoid_encoding_table(n_position, d_hid):
    """Fixed 1D sine/cosine positions, shape (1, n_position, d_hid)."""
    position = torch.arange(n_position, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(d_hid) // 2
    angle = position / torch.pow(10000.0, 2 * i.double() / d_hid)
    angle[:, 0::2] = torch.sin(angle[:, 0::2])
    angle[:, 1::2] = torch.cos(angle[:, 1::2])
    return angle.float().unsqueeze(0)


class DETRVAE(nn.Module):
    def __init__(self, backbones, transformer, state_dim, camera_names,
                 num_queries=100, latent_dim=32,
                 nhead=8, num_encoder_layers=4, dim_feedforward=3200, dropout=0.1):
        super().__init__()
        self.camera_names = camera_names
        self.transformer = transformer
        self.num_queries = num_queries          # action chunk length k
        hidden_dim = transformer.d_model

        # ---- CVAE encoder ----
        encoder_layer = TransformerEncoderLayer(hidden_dim, nhead, dim_feedforward, dropout)
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers)   # own weights
        self.cls_embed = nn.Embedding(1, hidden_dim)                  # learned [CLS] token
        self.encoder_action_proj = nn.Linear(state_dim, hidden_dim)   # actions 14 -> 512
        self.encoder_joint_proj = nn.Linear(state_dim, hidden_dim)    # qpos    14 -> 512
        self.latent_dim = latent_dim
        self.latent_proj = nn.Linear(hidden_dim, latent_dim * 2)      # -> mu and logvar
        # positions for [CLS], qpos, a_1..a_k
        self.register_buffer("pos_table",
                             get_sinusoid_encoding_table(1 + 1 + num_queries, hidden_dim))

        # ---- observation side ----
        self.backbones = nn.ModuleList(backbones)
        self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
        self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)
        self.latent_out_proj = nn.Linear(latent_dim, hidden_dim)      # z -> one token
        self.additional_pos_embed = nn.Embedding(2, hidden_dim)

        # ---- decoder side ----
        self.query_embed = nn.Embedding(num_queries, hidden_dim)      # k learned queries
        self.action_head = nn.Linear(hidden_dim, state_dim)           # 512 -> 14

    def encode(self, qpos, actions, is_pad):
        """
        qpos:    (B, state_dim)
        actions: (B, k, state_dim)   ground-truth action chunk
        is_pad:  (B, k) bool         True where the action is padding
        returns mu, logvar, each (B, latent_dim)
        """
        bs = qpos.shape[0]
        cls_token = self.cls_embed.weight.unsqueeze(0).repeat(bs, 1, 1)   # (B, 1, C)
        qpos_token = self.encoder_joint_proj(qpos).unsqueeze(1)           # (B, 1, C)
        action_tokens = self.encoder_action_proj(actions)                 # (B, k, C)

        src = torch.cat([cls_token, qpos_token, action_tokens], dim=1)    # (B, k+2, C)
        src = src.permute(1, 0, 2)                                        # (k+2, B, C)

        # [CLS] and qpos are never padding
        not_pad = torch.zeros(bs, 2, dtype=torch.bool, device=qpos.device)
        mask = torch.cat([not_pad, is_pad], dim=1)                        # (B, k+2)

        pos = self.pos_table.permute(1, 0, 2)                             # (k+2, 1, C)
        out = self.encoder(src, pos=pos, src_key_padding_mask=mask)

        cls_out = out[0]                                                  # (B, C)
        mu, logvar = self.latent_proj(cls_out).chunk(2, dim=-1)
        return mu, logvar

    def forward(self, qpos, image, actions=None, is_pad=None):
        """
        qpos:    (B, state_dim)
        image:   (B, num_cam, 3, H, W), already ImageNet-normalized
        actions: (B, k, state_dim) in training, None at inference
        is_pad:  (B, k) bool, required with actions
        returns a_hat (B, k, state_dim), mu, logvar
        """
        bs = qpos.shape[0]
        if actions is not None:                      # training: z from the CVAE encoder
            mu, logvar = self.encode(qpos, actions, is_pad)
            latent_sample = reparametrize(mu, logvar)
        else:                                        # inference: z = 0
            mu = logvar = None
            latent_sample = qpos.new_zeros(bs, self.latent_dim)
        latent_input = self.latent_out_proj(latent_sample)          # (B, C)

        # all cameras go through the shared backbone in one batch
        num_cam = len(self.camera_names)
        features, pos = self.backbones[0](image.flatten(0, 1))      # (B * num_cam, C, h, w)
        feat = self.input_proj(features[0])
        feat = feat.unflatten(0, (bs, num_cam))                     # (B, num_cam, C, h, w)

        proprio_input = self.input_proj_robot_state(qpos)

        # join the cameras side by side (along width)
        src = torch.cat(feat.unbind(1), dim=3)
        pos = torch.cat([pos[0]] * num_cam, dim=3)

        hs = self.transformer(src, pos, latent_input, proprio_input,
                              self.additional_pos_embed.weight,
                              self.query_embed.weight)                # (B, k, C)
        a_hat = self.action_head(hs)                                  # (B, k, state_dim)
        return a_hat, mu, logvar

def build(args):
    """Create the parts from the config and assemble the full ACT model."""
    backbones = [build_backbone(args)]          # one, shared by all cameras
    transformer = build_transformer(args)

    model = DETRVAE(backbones, transformer,
                    state_dim=args.state_dim,
                    camera_names=args.camera_names,
                    num_queries=args.num_queries,
                    latent_dim=args.latent_dim,
                    nhead=args.nheads,
                    num_encoder_layers=args.enc_layers,    # CVAE encoder
                    dim_feedforward=args.dim_feedforward,
                    dropout=args.dropout)

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters / 1e6))
    return model