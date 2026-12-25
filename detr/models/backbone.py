"""CNN backbone: one camera image -> feature map + positional encoding."""
import torch
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter

from .position_encoding import PositionEmbeddingSine


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d whose statistics and affine parameters never change."""

    def __init__(self, n):
        super().__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # pretrained checkpoints carry this key, which we have no buffer for
        state_dict.pop(prefix + "num_batches_tracked", None)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        scale = w * (rv + 1e-5).rsqrt()
        return x * scale + (b - rm * scale)


class Backbone(nn.Module):
    """ResNet cut after layer4 (no average pool, no classifier)."""

    def __init__(self, name="resnet18", pretrained=True):
        super().__init__()
        resnet = getattr(torchvision.models, name)(
            weights="IMAGENET1K_V1" if pretrained else None,
            norm_layer=FrozenBatchNorm2d)
        self.body = IntermediateLayerGetter(resnet, return_layers={"layer4": "0"})
        self.num_channels = 512 if name in ("resnet18", "resnet34") else 2048

    def forward(self, x):
        return self.body(x)          # {"0": (B, C, H/32, W/32)}


class Joiner(nn.Sequential):
    """Runs the backbone, then builds the positional encoding for its output."""

    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)
        self.num_channels = backbone.num_channels

    def forward(self, x):
        features, pos = [], []
        for feat in self[0](x).values():
            features.append(feat)
            pos.append(self[1](feat).to(feat.dtype))
        return features, pos

def build_backbone(args):
    position_embedding = PositionEmbeddingSine(args.hidden_dim // 2)
    backbone = Backbone(args.backbone, pretrained=args.pretrained_backbone)
    return Joiner(backbone, position_embedding)