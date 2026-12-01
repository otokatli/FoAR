"""Minimal sparse 3D convolution in pure PyTorch (replaces MinkowskiEngine).

Why pure PyTorch: MinkowskiEngine is unmaintained and does not build for CUDA 12.8+ /
Blackwell. The FoAR point-cloud backbone is small (a sparse ResNet14 that reduces the
cloud to <=100 tokens), so a gather -> matmul -> scatter-add implementation is fast on
an RTX 5090, needs no compiled extension, and runs everywhere PyTorch runs.

Semantics follow MinkowskiEngine's generalised sparse convolution:
  * coordinates are integer voxel indices (batch, x, y, z) at a "tensor stride" s
  * stride-1 convolutions keep the input coordinates
  * stride-k convolutions / pooling output at floor(c / (s*k)) * (s*k)
  * output[o] = sum_{d in kernel} W[d] * input[o + d * s * dilation]
"""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn as nn

_OFF = 1 << 15  # per-axis offset so coordinates in [-32768, 32767] pack into 16 bits
_MASK = (1 << 16) - 1
_uid = itertools.count()


def pack(coords: torch.Tensor) -> torch.Tensor:
    """(N, 4) int (b, x, y, z) -> (N,) int64 key, ordered batch-major."""
    c = coords.long()
    return (c[:, 0] << 48) | ((c[:, 1] + _OFF) << 32) | ((c[:, 2] + _OFF) << 16) | (c[:, 3] + _OFF)


def unpack(key: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [key >> 48, ((key >> 32) & _MASK) - _OFF, ((key >> 16) & _MASK) - _OFF, (key & _MASK) - _OFF], dim=1
    )


class CoordSet:
    """A set of unique sparse coordinates with cached lookups, kernel maps and downsampled children."""

    def __init__(self, keys: torch.Tensor, stride: int):
        # keys are unique and sorted (torch.unique sorts), so lookup is a binary search
        self.keys = keys
        self.coords = unpack(keys)
        self.stride = stride
        self.uid = next(_uid)
        self._kmaps: dict = {}
        self._down: dict = {}

    def __len__(self) -> int:
        return self.keys.shape[0]

    @property
    def batch(self) -> torch.Tensor:
        return self.coords[:, 0]

    def lookup(self, query_keys: torch.Tensor) -> torch.Tensor:
        """Row index of each query key, -1 if absent."""
        pos = torch.searchsorted(self.keys, query_keys).clamp_(max=len(self) - 1)
        found = self.keys[pos] == query_keys
        return torch.where(found, pos, torch.full_like(pos, -1))

    def downsample(self, factor: int) -> tuple["CoordSet", torch.Tensor]:
        """Child set at stride*factor and, for every row here, its parent row in the child."""
        if factor not in self._down:
            s = self.stride * factor
            c = self.coords.clone()
            c[:, 1:] = torch.div(c[:, 1:], s, rounding_mode="floor") * s
            keys, inverse = torch.unique(pack(c), sorted=True, return_inverse=True)
            self._down[factor] = (CoordSet(keys, s), inverse)
        return self._down[factor]

    def kernel_map(self, src: "CoordSet", kernel_size: int, dilation: int) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        """For each kernel offset: (offset index, src rows, rows of self). Cached per (src, k, dilation)."""
        cache_key = (src.uid, kernel_size, dilation)
        if cache_key not in self._kmaps:
            step = src.stride * dilation
            r = range(-(kernel_size // 2), kernel_size // 2 + 1) if kernel_size % 2 else range(kernel_size)
            maps = []
            for k, (dx, dy, dz) in enumerate(itertools.product(r, r, r)):
                if dx == dy == dz == 0 and src is self:
                    idx = torch.arange(len(self), device=self.keys.device)
                    maps.append((k, idx, idx))
                    continue
                shift = (dx * step << 32) + (dy * step << 16) + dz * step
                src_rows = src.lookup(self.keys + shift)
                hit = src_rows >= 0
                out_rows = torch.nonzero(hit).squeeze(1)
                if out_rows.numel():
                    maps.append((k, src_rows[out_rows], out_rows))
            self._kmaps[cache_key] = maps
        return self._kmaps[cache_key]


class SparseTensor:
    def __init__(self, feats: torch.Tensor, cset: CoordSet):
        assert feats.shape[0] == len(cset)
        self.F = feats
        self.cset = cset

    @property
    def C(self) -> torch.Tensor:
        return self.cset.coords

    @property
    def stride(self) -> int:
        return self.cset.stride

    def replace(self, feats: torch.Tensor) -> "SparseTensor":
        return SparseTensor(feats, self.cset)

    @staticmethod
    def from_points(coords: torch.Tensor, feats: torch.Tensor) -> "SparseTensor":
        """Quantise: merge points that share a voxel (features averaged), like ME's UNWEIGHTED_AVERAGE."""
        keys, inverse, counts = torch.unique(pack(coords), sorted=True, return_inverse=True, return_counts=True)
        f = feats.new_zeros(keys.shape[0], feats.shape[1]).index_add_(0, inverse, feats)
        f = f / counts.unsqueeze(1).to(f.dtype)
        return SparseTensor(f, CoordSet(keys, 1))


class SparseConv3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.kernel_size, self.stride, self.dilation = kernel_size, stride, dilation
        self.weight = nn.Parameter(torch.empty(kernel_size**3, in_ch, out_ch))
        self.bias = nn.Parameter(torch.zeros(out_ch)) if bias else None
        bound = 1.0 / math.sqrt(in_ch * kernel_size**3)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: SparseTensor) -> SparseTensor:
        out_set = x.cset if self.stride == 1 else x.cset.downsample(self.stride)[0]
        if self.kernel_size == 1 and self.stride == 1:
            out = x.F @ self.weight[0]
        else:
            out = None
            for k, src_rows, dst_rows in out_set.kernel_map(x.cset, self.kernel_size, self.dilation):
                y = x.F.index_select(0, src_rows) @ self.weight[k]
                if out is None:  # accumulate in fp32 even under bf16 autocast
                    out = torch.zeros(len(out_set), self.out_ch, device=y.device, dtype=torch.float32)
                out.index_add_(0, dst_rows, y.float())
            if out is None:
                out = torch.zeros(len(out_set), self.out_ch, device=x.F.device, dtype=torch.float32)
        if self.bias is not None:
            out = out + self.bias
        return SparseTensor(out, out_set)

    def extra_repr(self) -> str:
        return f"{self.in_ch}, {self.out_ch}, kernel_size={self.kernel_size}, stride={self.stride}"


class SparseSumPool(nn.Module):
    """Sum pooling with kernel == stride (each voxel falls into exactly one output voxel)."""

    def __init__(self, stride: int = 2):
        super().__init__()
        self.stride = stride

    def forward(self, x: SparseTensor) -> SparseTensor:
        out_set, parent = x.cset.downsample(self.stride)
        out = torch.zeros(len(out_set), x.F.shape[1], device=x.F.device, dtype=x.F.dtype).index_add_(0, parent, x.F)
        return SparseTensor(out, out_set)


class SparseBatchNorm(nn.BatchNorm1d):
    def forward(self, x: SparseTensor) -> SparseTensor:  # type: ignore[override]
        return x.replace(super().forward(x.F))


class SparseReLU(nn.Module):
    def forward(self, x: SparseTensor) -> SparseTensor:
        return x.replace(torch.relu(x.F))


class SparseSequential(nn.Sequential):
    pass


class BasicBlock(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None, bn_momentum: float = 0.1):
        super().__init__()
        self.conv1 = SparseConv3d(inplanes, planes, 3, stride=stride)
        self.norm1 = SparseBatchNorm(planes, momentum=bn_momentum)
        self.conv2 = SparseConv3d(planes, planes, 3, stride=1)
        self.norm2 = SparseBatchNorm(planes, momentum=bn_momentum)
        self.relu = SparseReLU()
        self.downsample = downsample

    def forward(self, x: SparseTensor) -> SparseTensor:
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        res = self.downsample(x) if self.downsample is not None else x
        assert res.cset is out.cset
        return self.relu(out.replace(out.F + res.F))


class SparseResNet14(nn.Module):
    """Same topology as the original MinkowskiEngine ResNet14 used by FoAR/RISE.

    conv(k3) -> BN -> ReLU -> sumpool/2 -> 4 x BasicBlock(stride 2) -> conv(k1, bias).
    Output tensor stride is 32 voxels.
    """

    PLANES = (64, 128, 256, 512)

    def __init__(self, in_channels: int = 6, out_channels: int = 512, bn_momentum: float = 0.02):
        super().__init__()
        self.conv1 = SparseConv3d(in_channels, 64, 3)
        self.bn1 = SparseBatchNorm(64, momentum=bn_momentum)
        self.relu = SparseReLU()
        self.pool = SparseSumPool(2)
        layers, inplanes = [], 64
        for planes in self.PLANES:
            down = SparseSequential(SparseConv3d(inplanes, planes, 1, stride=2), SparseBatchNorm(planes))
            layers.append(BasicBlock(inplanes, planes, stride=2, downsample=down))
            inplanes = planes
        self.layers = nn.ModuleList(layers)
        self.final = SparseConv3d(inplanes, out_channels, 1, bias=True)

    def forward(self, x: SparseTensor) -> SparseTensor:
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        for layer in self.layers:
            x = layer(x)
        return self.final(x)
