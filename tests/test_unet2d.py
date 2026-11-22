import pytest
import torch

import contract as C
from unet2d import UNet2D, build_from_plan, default_features

PLAN_512 = {"features": [32, 64, 128, 256, 512, 512, 512, 512],
            "strides": [1, 2, 2, 2, 2, 2, 2, 2]}


def test_default_features_match_spec():
    assert default_features(8) == PLAN_512["features"]


def test_spec_topology_at_512_meta():
    """Expected topology at 512 x 512, checked without allocating a 512 px forward pass."""
    net = build_from_plan(PLAN_512, k=5)
    assert len(net.encoder) == 8 and net.divisor == 128          # 7 downsamplings, 512 -> 4 px
    assert net.encoder[0].blocks[0].conv.in_channels == 10       # k*C
    assert [s.blocks[0].conv.stride[0] for s in net.encoder] == PLAN_512["strides"]
    assert net.n_heads == 6                                       # two lowest resolutions excluded


@pytest.mark.parametrize("k", [1, 3, 5])
def test_forward_shapes_deep_supervision(k):
    torch.manual_seed(0)
    plan = {"features": [8, 16, 32, 32], "strides": [1, 2, 2, 2]}   # small for speed
    net = build_from_plan(plan, k)
    x = torch.randn(2, C.in_channels(k), 64, 64)
    outs = net(x)
    # 4 stages: decoder levels 0, 1, 2; heads on all but the two lowest (bottleneck, level 2)
    assert [tuple(o.shape) for o in outs] == [(2, 2, 64, 64), (2, 2, 32, 32)]
    net.deep_supervision = False
    assert tuple(net(x).shape) == (2, 2, 64, 64)


def test_blocks_are_conv_instancenorm_leakyrelu():
    net = build_from_plan({"features": [8, 16], "strides": [1, 2]}, k=1)
    block = net.encoder[0].blocks[0]
    assert block.conv.kernel_size == (3, 3) and block.conv.padding == (1, 1)
    assert isinstance(block.norm, torch.nn.InstanceNorm2d) and block.norm.affine
    assert block.act.negative_slope == pytest.approx(0.01)
    assert len(net.encoder[0].blocks) == 2
    up = net.ups[0]
    assert isinstance(up, torch.nn.ConvTranspose2d) and up.kernel_size == (2, 2) and up.stride == (2, 2)


def test_gradients_reach_every_parameter():
    net = build_from_plan({"features": [8, 16, 32], "strides": [1, 2, 2]}, k=3)
    outs = net(torch.randn(2, 6, 32, 32))
    sum(o.mean() for o in outs).backward()
    missing = [n for n, p in net.named_parameters() if p.grad is None]
    assert not missing, missing


def test_indivisible_input_rejected():
    net = build_from_plan({"features": [8, 16, 32], "strides": [1, 2, 2]}, k=1)
    with pytest.raises(ValueError, match="divisible"):
        net(torch.randn(1, 2, 30, 32))


def test_bad_topology_rejected():
    with pytest.raises(ValueError):
        UNet2D(2, [8, 16], [2, 2])
    with pytest.raises(ValueError):
        UNet2D(2, [8, 16, 32], [1, 2])
