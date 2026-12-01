"""The pure-PyTorch sparse convolution must match a dense Conv3d on the occupied voxels."""

import torch
import torch.nn.functional as F

from foar.model.sparse import SparseConv3d, SparseResNet14, SparseSumPool, SparseTensor


def random_cloud(n=300, batch=2, extent=12, channels=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    coords = torch.cat([torch.randint(0, batch, (n, 1), generator=g), torch.randint(-extent, extent, (n, 3), generator=g)], 1)
    feats = torch.randn(n, channels, generator=g, dtype=torch.float64)
    return coords.int(), feats


def to_dense(x: SparseTensor, batch: int, lo: int, size: int, stride: int = 1):
    c = x.C
    d = torch.zeros(batch, x.F.shape[1], size, size, size, dtype=x.F.dtype)
    idx = torch.div(c[:, 1:] - lo, stride, rounding_mode="floor")
    d[c[:, 0], :, idx[:, 0], idx[:, 1], idx[:, 2]] = x.F
    return d


def test_quantisation_averages_duplicates():
    coords = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.int32)
    feats = torch.tensor([[1.0], [3.0], [5.0]])
    x = SparseTensor.from_points(coords, feats)
    assert len(x.cset) == 2
    assert torch.equal(x.F.squeeze(1), torch.tensor([2.0, 5.0]))


def test_stride1_conv_matches_dense():
    coords, feats = random_cloud()
    x = SparseTensor.from_points(coords, feats)
    conv = SparseConv3d(5, 7, 3).double()
    y = conv(x)
    assert y.cset is x.cset
    lo, size = -14, 32
    dense_in = to_dense(x, 2, lo, size)
    # sparse kernel index k = (dx, dy, dz) lexicographic; out[o] = sum W[k] in[o + d]  == cross-correlation
    w = conv.weight.view(3, 3, 3, 5, 7).permute(4, 3, 0, 1, 2)
    dense_out = F.conv3d(dense_in, w, padding=1)
    c = x.C
    idx = c[:, 1:] - lo
    got = dense_out[c[:, 0], :, idx[:, 0], idx[:, 1], idx[:, 2]]
    torch.testing.assert_close(y.F.double(), got)


def test_stride2_conv_matches_dense():
    coords, feats = random_cloud(seed=1)
    x = SparseTensor.from_points(coords, feats)
    conv = SparseConv3d(5, 4, 3, stride=2).double()
    y = conv(x)
    assert y.stride == 2
    lo, size = -14, 32
    dense_in = to_dense(x, 2, lo, size)
    w = conv.weight.view(3, 3, 3, 5, 4).permute(4, 3, 0, 1, 2)
    dense_out = F.conv3d(dense_in, w, padding=1)  # stride-1 dense, sampled at the output coordinates
    c = y.C
    idx = c[:, 1:] - lo
    got = dense_out[c[:, 0], :, idx[:, 0], idx[:, 1], idx[:, 2]]
    torch.testing.assert_close(y.F.double(), got)
    # output coordinates are the input coordinates floored to multiples of 2
    expect = torch.unique(torch.cat([x.C[:, :1], torch.div(x.C[:, 1:], 2, rounding_mode="floor") * 2], 1), dim=0)
    assert torch.equal(torch.unique(y.C, dim=0), expect)


def test_sum_pool_conserves_mass():
    coords, feats = random_cloud(seed=2)
    x = SparseTensor.from_points(coords, feats)
    y = SparseSumPool(2)(x)
    for b in range(2):
        torch.testing.assert_close(y.F[y.C[:, 0] == b].sum(0), x.F[x.C[:, 0] == b].sum(0))


def test_resnet14_shapes_and_grad():
    coords, feats = random_cloud(n=2000, extent=120, channels=6, seed=3)
    x = SparseTensor.from_points(coords, feats.float())
    net = SparseResNet14(6, 32)
    y = net(x)
    assert y.stride == 32 and y.F.shape[1] == 32
    assert (y.C[:, 1:] % 32 == 0).all()
    y.F.sum().backward()
    assert net.conv1.weight.grad is not None and net.conv1.weight.grad.abs().sum() > 0
