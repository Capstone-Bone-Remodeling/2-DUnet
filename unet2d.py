"""unet2d.py: plain 2D U-Net following the nnU-Net template (no residual/dense/attention).

Built from the topology in plan.json (features and strides per stage, derived by
plan.py). Input (B, k*C, H, W) float32; output logits (B, 2, H, W), or with deep
supervision a list of logits from full resolution downwards:
[(B, 2, H, W), (B, 2, H/2, W/2), ...].

Design choices (nnU-Net Methods, "Network architecture" and "Network topology")
--------------------------------------------------------------------------------
* Each stage: 2 x (conv 3x3 -> instance norm (affine) -> leaky ReLU 0.01), in encoder
  and decoder. Instance norm because batches hold only ~2 images.
* Downsampling by the first conv of a stage with stride 2; upsampling by transposed
  conv, kernel 2, stride 2; skips concatenated at equal resolution.
* Features start at 32, double per downsampling, capped at 512.
* Deep supervision: 1x1 conv heads at every decoder resolution except the two lowest
  (contract.DS_EXCLUDE_LOWEST; the bottleneck counts as one, as in nnU-Net's code).
  With `deep_supervision=False` (inference) only the full-resolution head is used.
* He initialisation with the leaky ReLU slope (nnU-Net's InitWeights_He(1e-2)).
"""
from __future__ import annotations

import torch
import torch.nn as nn

import contract as C


class ConvBlock(nn.Module):
    """Conv2d (3x3, same padding) -> InstanceNorm2d (affine) -> LeakyReLU(0.01).

    (B, in_ch, H, W) -> (B, out_ch, H/stride, W/stride).
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, C.CONV_KERNEL, stride=stride,
                              padding=C.CONV_KERNEL // 2, bias=True)
        self.norm = nn.InstanceNorm2d(out_ch, eps=C.INSTANCE_NORM_EPS, affine=True)
        self.act = nn.LeakyReLU(C.LEAKY_RELU_SLOPE, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class Stage(nn.Module):
    """BLOCKS_PER_STAGE ConvBlocks at one resolution; only the first may be strided."""

    def __init__(self, in_ch: int, out_ch: int, first_stride: int = 1):
        super().__init__()
        blocks = [ConvBlock(in_ch, out_ch, first_stride)]
        blocks += [ConvBlock(out_ch, out_ch) for _ in range(C.BLOCKS_PER_STAGE - 1)]
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


def default_features(n_stages: int) -> list[int]:
    """[32, 64, 128, 256, 512, 512, ...]: doubled per stage, capped at MAX_FEATURES."""
    return [min(C.BASE_FEATURES * C.FEATURE_MULTIPLIER ** i, C.MAX_FEATURES)
            for i in range(n_stages)]


class UNet2D(nn.Module):
    """2D U-Net.

    in_channels: k*C. features: one per stage, e.g. [32, 64, ..., 512].
    strides: one per stage; strides[0] = 1, later stages 2 (stride of that stage's first conv).
    """

    def __init__(self, in_channels: int, features: list[int], strides: list[int],
                 num_classes: int = C.NUM_CLASSES, deep_supervision: bool = True):
        super().__init__()
        if len(features) != len(strides) or len(features) < 2:
            raise ValueError("need one feature size and one stride per stage, >= 2 stages")
        if strides[0] != 1:
            raise ValueError("the first stage must keep full resolution (stride 1)")
        self.features, self.strides = list(features), list(strides)
        self.deep_supervision = deep_supervision
        n = len(features)

        self.encoder = nn.ModuleList()
        prev = in_channels
        for f, s in zip(features, strides):
            self.encoder.append(Stage(prev, f, s))
            prev = f

        # Decoder level l (0 = full resolution) upsamples from level l+1.
        self.ups = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for level in range(n - 2, -1, -1):
            s = strides[level + 1]
            self.ups.append(nn.ConvTranspose2d(features[level + 1], features[level],
                                               kernel_size=s, stride=s, bias=False))
            self.decoder.append(Stage(2 * features[level], features[level]))

        # Heads for levels 0 .. n_heads-1 (the two lowest resolutions get none).
        self.n_heads = max(1, n - C.DS_EXCLUDE_LOWEST)
        self.heads = nn.ModuleList(nn.Conv2d(features[level], num_classes, 1, bias=True)
                                   for level in range(self.n_heads))
        self.apply(self._init_he)

    @staticmethod
    def _init_he(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, a=C.LEAKY_RELU_SLOPE)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    @property
    def divisor(self) -> int:
        """Input H and W must be divisible by this (product of all strides)."""
        d = 1
        for s in self.strides:
            d *= s
        return d

    def forward(self, x: torch.Tensor):
        """x (B, k*C, H, W) -> logits (B, 2, H, W), or a list from full resolution down
        if deep_supervision is on."""
        if x.shape[-2] % self.divisor or x.shape[-1] % self.divisor:
            raise ValueError(f"input H, W {tuple(x.shape[-2:])} must be divisible by "
                             f"{self.divisor}; pad the image (infer.py does this)")
        skips = []
        for stage in self.encoder:
            x = stage(x)
            skips.append(x)
        x = skips.pop()                       # bottleneck
        outputs = []
        n = len(self.features)
        for up, stage, level in zip(self.ups, self.decoder, range(n - 2, -1, -1)):
            x = stage(torch.cat([up(x), skips[level]], dim=1))
            if level < self.n_heads and (self.deep_supervision or level == 0):
                outputs.append(self.heads[level](x))
        outputs = outputs[::-1]               # full resolution first
        return outputs if self.deep_supervision else outputs[0]


def build_from_plan(plan: dict, k: int, deep_supervision: bool = True) -> UNet2D:
    """UNet2D for k input slices with the topology stored in plan.json."""
    return UNet2D(C.in_channels(k), plan["features"], plan["strides"],
                  deep_supervision=deep_supervision)
