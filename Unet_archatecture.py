import sys
print(sys.executable)

import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=(3,3,3), stride=(1,1,1)):
        super().__init__()
        pad = tuple(k // 2 for k in kernel)  # keeps size when stride=1
        self.conv = nn.Conv3d(in_ch, out_ch, kernel, stride, pad)
        self.norm = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))