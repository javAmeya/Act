"""Default config, plus construction of the ACT model and its optimizer."""
from types import SimpleNamespace

import torch

from .models.detr_vae import build as build_ACT_model

DEFAULTS = dict(
    # robot and data
    state_dim=14,               # bimanual YAM
    camera_names=["top", "left", "right"],
    num_queries=60,             # chunk size k
    # backbone
    backbone="resnet18",
    pretrained_backbone=True,
    # transformer
    hidden_dim=512,
    dim_feedforward=3200,
    nheads=8,
    enc_layers=4,
    dec_layers=1,
    dropout=0.1,
    latent_dim=32,
    # optimizer
    lr=5e-5,
    lr_backbone=1e-5,
    weight_decay=1e-4,
)


def build_ACT_model_and_optimizer(overrides=None):
    overrides = overrides or {}
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:                                  # catch misspelled settings
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    args = SimpleNamespace(**{**DEFAULTS, **overrides})

    model = build_ACT_model(args)
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    # the pretrained backbone gets its own learning rate
    param_dicts = [
        {"params": [p for n, p in model.named_parameters()
                    if "backbone" not in n and p.requires_grad]},
        {"params": [p for n, p in model.named_parameters()
                    if "backbone" in n and p.requires_grad],
         "lr": args.lr_backbone},
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay,
                                  fused=torch.cuda.is_available())
    return model, optimizer