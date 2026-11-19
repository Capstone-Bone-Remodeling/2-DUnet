# unet2d.py — the only project import is the contract
import torch
import torch.nn as nn
from contract import IN_CHANNELS, NUM_CLASSES

#class UNet2D(nn.Module):
    #def __init__(self, in_channels=IN_CHANNELS, num_classes=NUM_CLASSES, ...):



"""
Fixed Parameters:
  - 2 blocks per resolution
  -     ---each block = Conv -> InstanceNorm -> LeakyReLU(0.01)
  - downsampling = strided convolution
  - upsampling   = transposed convolution
  - 32 initial feature maps, 
   -------doubled per downsampling
   ------capped at 512 for 2D
  - deep supervision: auxiliary segmentation heads in the decoder

 fill from the dataset fingerprint.
"""

from typing import List, Sequence, Union

import torch
import torch.nn as nn

IntOrPair = Union[int, Sequence[int]]


#convolution block #1
class ConvBlock(nn.Module):
    """Conv2d -> InstanceNorm2d -> LeakyReLU. The atomic unit of every stage."""

    def __init__(self, in_ch: int, out_ch: int, kernel: IntOrPair = 3, stride: IntOrPair = 1):
        super().__init__()
        k = (kernel, kernel) if isinstance(kernel, int) else tuple(kernel)
        pad = tuple(ki // 2 for ki in k)  # "same" padding: output size depends only on stride
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=pad, bias=True)
        # Instance norm, not batch norm: batch size is ~2, so batch statistics are noise.
        self.norm = nn.InstanceNorm2d(out_ch, eps=1e-5, affine=True)
        self.act = nn.LeakyReLU(negative_slope=1e-2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class Stage(nn.Module):
    """n_blocks ConvBlocks at one resolution. Only the FIRST block strided 
    -----> downsampling is learned (strided conv)."""

    def __init__(self, in_ch: int, out_ch: int, n_blocks: int = 2,
                 kernel: IntOrPair = 3, first_stride: IntOrPair = 1):
        super().__init__()
        blocks = [ConvBlock(in_ch, out_ch, kernel, stride=first_stride)]
        blocks += [ConvBlock(out_ch, out_ch, kernel, stride=1) for _ in range(n_blocks - 1)]
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


#encoder/decoder
class Encoder(nn.Module):
    """returns every stage's output for skip commections"""

    def __init__(self, in_ch: int, features: List[int], kernels: List[IntOrPair],
                 strides: List[IntOrPair], n_blocks: int = 2):
        super().__init__()
        self.stages = nn.ModuleList()
        prev = in_ch
        for f, k, s in zip(features, kernels, strides):
            self.stages.append(Stage(prev, f, n_blocks, k, first_stride=s))
            prev = f

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips  # skips[-1] = bottom


class Decoder(nn.Module):
    """Per level: transposed conv -> concat skip -> Stage.
    A 1x1 conv segmentation head on every level for deep supervision."""

    def __init__(self, features: List[int], kernels: List[IntOrPair],
                 strides: List[IntOrPair], n_classes: int, n_blocks: int = 2,
                 deep_supervision: bool = True):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.ups, self.stages, self.heads = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        n = len(features)
        # Walk bottom to top
        for i in range(n - 1, 0, -1):
            below, above = features[i], features[i - 1]
            s = strides[i]  # stride that took us DOWN into level i; reverse it here
            self.ups.append(nn.ConvTranspose2d(below, above, kernel_size=s, stride=s, bias=False))
            # After concat with the skip, channels = above (upsampled) + above (skip).
            self.stages.append(Stage(2 * above, above, n_blocks, kernels[i - 1], first_stride=1))
            self.heads.append(nn.Conv2d(above, n_classes, kernel_size=1, bias=True))

    def forward(self, skips: List[torch.Tensor]) -> Union[torch.Tensor, List[torch.Tensor]]:
        x = skips[-1]
        outputs = []
        for j, (up, stage, head) in enumerate(zip(self.ups, self.stages, self.heads)):
            x = up(x)
            x = torch.cat([x, skips[-(j + 2)]], dim=1)  # channel-wise concat with matching skip
            x = stage(x)
            outputs.append(head(x))
        if not self.deep_supervision:
            return outputs[-1]
        # Highest resolution first. weighted by loss wrapper later
        # 1, 1/2, 1/4, ... normalized to sum to 1, and zeros the lowest one, giving
        # except two lowest resolutions
        return outputs[::-1]


#full network
class UNet2D(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, n_stages: int = 8,
                 base_features: int = 32, max_features: int = 512,
                 kernels: List[IntOrPair] = None, strides: List[IntOrPair] = None,
                 n_blocks: int = 2, deep_supervision: bool = True):
        super().__init__()
        features = [min(base_features * 2 ** i, max_features) for i in range(n_stages)]
        kernels = kernels or [3] * n_stages
        # Stage 0 keeps full resolution; every later stage halves it.
        strides = strides or [1] + [2] * (n_stages - 1)
        assert len(kernels) == len(strides) == n_stages, "need one kernel/stride per stage"

        self.encoder = Encoder(in_channels, features, kernels, strides, n_blocks)
        self.decoder = Decoder(features, kernels, strides, n_classes, n_blocks, deep_supervision)
        self.apply(self._init_he)

    @staticmethod
    def _init_he(m: nn.Module):
        # He (Kaiming) init matched to LeakyReLU slope, as in the nnU-Net codebase.
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, a=1e-2)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        return self.decoder(self.encoder(x))


#checks
if __name__ == "__main__":
    torch.manual_seed(0)
    n_stages = 8
    # Input must be divisible by 2**(n_stages-1) = 128 (512x512 slices work)
    # (512 / 128 = 4) --> 4x4 bottom.
    B, C, H, W, K = 2, 3, 512, 512, 3
    net = UNet2D(in_channels=C, n_classes=K, n_stages=n_stages)

    x = torch.randn(B, C, H, W)
    outs = net(x)

    # 1) 1 ckeck output/decoder level for deep-supervision outputs
    for i, o in enumerate(outs):
        expected = (B, K, H // 2 ** i, W // 2 ** i)
        assert o.shape == expected, f"output {i}: {o.shape} != {expected}"
    print(f"{len(outs)} outputs:", [tuple(o.shape[-2:]) for o in outs])

    # 2) ckeck stop downsampling at a 4-voxel feature map
    print("bottleneck:", tuple(net.encoder(x)[-1].shape))

    # 3) check gradients reach the first layer
    sum(o.mean() for o in outs).backward()
    g = net.encoder.stages[0].blocks[0].conv.weight.grad
    assert g is not None and g.abs().sum() > 0, "no gradient at first conv"

    print(f"params: {sum(p.numel() for p in net.parameters()):,}")
    print("all checks passed")
