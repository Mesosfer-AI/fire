"""Wave 9 vision norms, channel/alpha dropouts, structural modules, and re-exports (all 28 `nn` modules)."""

from __future__ import annotations

import math
from typing import Any, Sequence

from . import _ffi, grid_metric_ops as GM, memory
from .nn import Module
from .nn_adv_losses_pool import (
    AdaptiveAvgPool1d,
    AdaptiveAvgPool3d,
    AdaptiveMaxPool1d,
    AdaptiveMaxPool3d,
    AvgPool1d,
    AvgPool3d,
    CosineSimilarity,
    GaussianNLLLoss,
    HingeEmbeddingLoss,
    MarginRankingLoss,
    MaxPool1d,
    MaxPool3d,
    MaxUnpool2d,
    PairwiseDistance,
    PoissonNLLLoss,
    TripletMarginLoss,
)
from .tensor import Generator, Tensor, ones, rand, zeros


# ============================================================================
# 3D Norms, LRN & ChannelShuffle (4)
# ============================================================================

class BatchNorm3d(Module):
    """3D Batch Normalization over `[N, C, D, H, W]` matching `torch.nn.BatchNorm3d`."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        *,
        device: str = "cpu",
    ) -> None:
        self.num_features, self.eps, self.momentum = int(num_features), float(eps), float(momentum)
        self.affine, self.track_running_stats = bool(affine), bool(track_running_stats)
        self.weight: Tensor | None = ones([self.num_features], device=device, requires_grad=True) if affine else None
        self.bias: Tensor | None = zeros([self.num_features], device=device, requires_grad=True) if affine else None
        self.register_buffer("running_mean", zeros([self.num_features], device=device) if track_running_stats else None)
        self.register_buffer("running_var", ones([self.num_features], device=device) if track_running_stats else None)

    def forward(self, x: Tensor) -> Tensor:
        return GM.batch_norm3d(
            x, self.running_mean, self.running_var, self.weight, self.bias,
            training=self.training or not self.track_running_stats, momentum=self.momentum, eps=self.eps,
        )


class InstanceNorm3d(Module):
    """3D Instance Normalization over `[N, C, D, H, W]` or `[C, D, H, W]` matching `torch.nn.InstanceNorm3d`."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = False,
        track_running_stats: bool = False,
        *,
        device: str = "cpu",
    ) -> None:
        self.num_features, self.eps, self.momentum = int(num_features), float(eps), float(momentum)
        self.affine, self.track_running_stats = bool(affine), bool(track_running_stats)
        self.weight: Tensor | None = ones([self.num_features], device=device, requires_grad=True) if affine else None
        self.bias: Tensor | None = zeros([self.num_features], device=device, requires_grad=True) if affine else None
        self.register_buffer("running_mean", zeros([self.num_features], device=device) if track_running_stats else None)
        self.register_buffer("running_var", ones([self.num_features], device=device) if track_running_stats else None)

    def forward(self, x: Tensor) -> Tensor:
        return GM.instance_norm3d(
            x, self.running_mean, self.running_var, self.weight, self.bias,
            use_input_stats=self.training or not self.track_running_stats, momentum=self.momentum, eps=self.eps,
        )


class LocalResponseNorm(Module):
    """Local Response Normalization matching `torch.nn.LocalResponseNorm`."""

    def __init__(self, size: int, alpha: float = 1e-4, beta: float = 0.75, k: float = 1.0) -> None:
        if int(size) <= 0:
            raise _ffi.FireError(f"LocalResponseNorm size must be > 0, got {size}", code="INVALID_ARGUMENT")
        self.size, self.alpha, self.beta, self.k = int(size), float(alpha), float(beta), float(k)

    def forward(self, input: Tensor) -> Tensor:
        return GM.local_response_norm(input, self.size, alpha=self.alpha, beta=self.beta, k=self.k)


class ChannelShuffle(Module):
    """Channel shuffle layer matching `torch.nn.ChannelShuffle`."""

    def __init__(self, groups: int) -> None:
        if int(groups) <= 0:
            raise _ffi.FireError(f"ChannelShuffle groups must be > 0, got {groups}", code="INVALID_ARGUMENT")
        self.groups = int(groups)

    def forward(self, input: Tensor) -> Tensor:
        return GM.channel_shuffle(input, self.groups)


# ============================================================================
# Channel & Self-Normalizing Dropouts (4)
# ============================================================================

class _ChannelDropoutBase(Module):
    _spatial_dims: int = 1
    _op_name: str = "DropoutNd"

    def __init__(self, p: float = 0.5, inplace: bool = False, *, seed: int = 0) -> None:
        _ = inplace
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise _ffi.FireError(f"{self._op_name} probability p must be in [0, 1], got {p}", code="INVALID_ARGUMENT")
        self.p = float(p)
        self._gen = Generator(seed)

    def forward(self, x: Tensor) -> Tensor:
        s = self._spatial_dims
        if x.ndim < s + 1 or x.ndim > s + 2:
            raise _ffi.FireError(
                f"{self._op_name} expects {s + 1}D or {s + 2}D input, got shape {x.shape}",
                code="SHAPE_MISMATCH",
            )
        if not self.training or self.p == 0.0 or x.numel == 0:
            return x
        if self.p == 1.0:
            return x * 0.0
        prefix = x.ndim - s
        mask_shape = (*x.shape[:prefix], *([1] * s))
        with memory.no_grad():
            if x.device == "meta":
                mask = zeros(mask_shape, dtype=x.dtype, device="meta")
            else:
                keep = rand(mask_shape, device=x.device, generator=self._gen) >= self.p
                mask = keep.to(dtype=x.dtype) * (1.0 / (1.0 - self.p))
        return x * mask


class Dropout1d(_ChannelDropoutBase):
    """1D channel dropout matching `torch.nn.Dropout1d`."""
    _spatial_dims, _op_name = 1, "Dropout1d"


class Dropout2d(_ChannelDropoutBase):
    """2D feature-map dropout matching `torch.nn.Dropout2d`."""
    _spatial_dims, _op_name = 2, "Dropout2d"


class Dropout3d(_ChannelDropoutBase):
    """3D feature-map dropout matching `torch.nn.Dropout3d`."""
    _spatial_dims, _op_name = 3, "Dropout3d"


class AlphaDropout(Module):
    """Self-normalizing SELU alpha dropout matching `torch.nn.AlphaDropout`."""

    ALPHA: float = -1.7580993408473766

    def __init__(self, p: float = 0.5, inplace: bool = False, *, seed: int = 0) -> None:
        _ = inplace
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise _ffi.FireError(f"AlphaDropout probability p must be in [0, 1], got {p}", code="INVALID_ARGUMENT")
        self.p = float(p)
        self._gen = Generator(seed)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0 or x.numel == 0:
            return x
        if self.p == 1.0:
            return x * 0.0
        keep_prob = 1.0 - self.p
        alpha = self.ALPHA
        a = (keep_prob + alpha * alpha * keep_prob * (1.0 - keep_prob)) ** -0.5
        b = -a * (1.0 - keep_prob) * alpha
        with memory.no_grad():
            if x.device == "meta":
                return x * zeros(x.shape, dtype=x.dtype, device="meta")
            keep = (rand(x.shape, device=x.device, generator=self._gen) >= self.p).to(dtype=x.dtype)
            shift = (1.0 - keep) * (a * alpha) + b
            scale = keep * a
        return x * scale + shift


# ============================================================================
# Structural Modules: Bilinear, Flatten, Unflatten, Identity (4)
# ============================================================================

class Bilinear(Module):
    """Bilinear transformation `y = x1^T A x2 + b` matching `torch.nn.Bilinear`."""

    def __init__(
        self,
        in1_features: int,
        in2_features: int,
        out_features: int,
        bias: bool = True,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        i1, i2, o = int(in1_features), int(in2_features), int(out_features)
        if i1 <= 0 or i2 <= 0 or o <= 0:
            raise _ffi.FireError(f"Bilinear dimensions must be > 0, got ({i1}, {i2}, {o})", code="INVALID_ARGUMENT")
        self.in1_features, self.in2_features, self.out_features = i1, i2, o
        bound = 1.0 / math.sqrt(i1)
        gen = Generator(seed)
        w = zeros([o, i1, i2], device=device)
        if device != "meta":
            w.uniform_(-bound, bound, generator=gen)
        self.weight = w.detach().requires_grad_(True)
        if bias:
            b = zeros([o], device=device)
            if device != "meta":
                b.uniform_(-bound, bound, generator=gen)
            self.bias: Tensor | None = b.detach().requires_grad_(True)
        else:
            self.bias = None

    @classmethod
    def from_tensors(cls, weight: Tensor, bias: Tensor | None = None) -> Bilinear:
        if weight.ndim != 3:
            raise _ffi.FireError(f"Bilinear weight must be 3D [out, in1, in2], got {weight.shape}", code="SHAPE_MISMATCH")
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
            raise _ffi.FireError(f"Bilinear bias must have shape ({weight.shape[0]},), got {bias.shape}", code="SHAPE_MISMATCH")
        obj = cls.__new__(cls)
        obj.out_features, obj.in1_features, obj.in2_features = int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2])
        obj.register_parameter("weight", weight)
        obj.register_parameter("bias", bias)
        return obj

    def forward(self, input1: Tensor, input2: Tensor) -> Tensor:
        return GM.bilinear(input1, input2, self.weight, self.bias)


class Flatten(Module):
    """Flattens a contiguous range of dimensions matching `torch.nn.Flatten`."""

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        self.start_dim, self.end_dim = int(start_dim), int(end_dim)

    def forward(self, input: Tensor) -> Tensor:
        if input.ndim == 0 and self.start_dim in (0, -1) and self.end_dim in (0, -1):
            return input.reshape([1])
        return input.flatten(self.start_dim, self.end_dim)


class Unflatten(Module):
    """Expands a single dimension into `unflattened_size` matching `torch.nn.Unflatten`."""

    def __init__(self, dim: int, unflattened_size: Sequence[int]) -> None:
        self.dim = int(dim)
        self.unflattened_size = tuple(int(d) for d in unflattened_size)
        if not self.unflattened_size:
            raise _ffi.FireError("Unflatten unflattened_size must be non-empty", code="INVALID_ARGUMENT")

    def forward(self, input: Tensor) -> Tensor:
        rank = input.ndim
        d = self.dim + rank if self.dim < 0 else self.dim
        if d < 0 or d >= rank:
            raise _ffi.FireError(f"Unflatten dim {self.dim} out of range for rank {rank}", code="OUT_OF_BOUNDS")
        dim_sz = input.shape[d]
        neg_idx: int | None = None
        known_prod = 1
        for i, s in enumerate(self.unflattened_size):
            if s == -1:
                if neg_idx is not None:
                    raise _ffi.FireError("Unflatten allows at most one -1 dimension", code="INVALID_ARGUMENT")
                neg_idx = i
            elif s < 0:
                raise _ffi.FireError(f"Unflatten invalid negative size {s}", code="INVALID_ARGUMENT")
            else:
                known_prod *= s
        if neg_idx is not None:
            if known_prod == 0 or dim_sz % known_prod != 0:
                raise _ffi.FireError(f"Cannot unflatten size {dim_sz} into {self.unflattened_size}", code="SHAPE_MISMATCH")
            resolved = list(self.unflattened_size)
            resolved[neg_idx] = dim_sz // known_prod
        else:
            if known_prod != dim_sz:
                raise _ffi.FireError(f"Cannot unflatten size {dim_sz} into {self.unflattened_size}", code="SHAPE_MISMATCH")
            resolved = list(self.unflattened_size)
        new_shape = (*input.shape[:d], *resolved, *input.shape[d + 1:])
        return input.reshape(new_shape)


class Identity(Module):
    """Placeholder identity layer matching `torch.nn.Identity`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _ = (args, kwargs)

    def forward(self, input: Tensor) -> Tensor:
        return input


__all__ = [
    "CosineSimilarity", "PairwiseDistance", "TripletMarginLoss", "MarginRankingLoss",
    "HingeEmbeddingLoss", "PoissonNLLLoss", "GaussianNLLLoss",
    "MaxPool1d", "AvgPool1d", "AdaptiveAvgPool1d", "AdaptiveMaxPool1d",
    "MaxPool3d", "AvgPool3d", "AdaptiveAvgPool3d", "AdaptiveMaxPool3d", "MaxUnpool2d",
    "BatchNorm3d", "InstanceNorm3d", "LocalResponseNorm", "ChannelShuffle",
    "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout",
    "Bilinear", "Flatten", "Unflatten", "Identity",
]
