"""Spatial vision `Module` layers (`Conv3d`, `ConvTranspose*`, pooling, `Upsample`, fold/shuffle)."""

from __future__ import annotations

import math
from typing import Sequence

from . import _ffi, functional_spatial as FS
from .nn import Module
from .nn_norm_pad import (
    BatchNorm1d,
    CircularPad1d,
    CircularPad2d,
    EmbeddingBag,
    InstanceNorm1d,
    InstanceNorm2d,
    ReflectionPad1d,
    ReflectionPad2d,
    ReplicationPad1d,
    ReplicationPad2d,
    SpectralNormLinear,
    WeightNormLinear,
    spectral_norm,
    weight_norm,
)
from .tensor import Tensor, randn, zeros


def _ntuple(val: int | Sequence[int], n: int, name: str) -> tuple[int, ...]:
    if isinstance(val, int) and not isinstance(val, bool):
        return (int(val),) * n
    if isinstance(val, (list, tuple)) and len(val) == n:
        return tuple(int(v) for v in val)
    raise _ffi.FireError(f"'{name}' must be an int or {n}-element sequence", code="INVALID_ARGUMENT")


class Conv3d(Module):
    """3D convolution layer matching `torch.nn.Conv3d`."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        groups: int = 1,
        bias: bool = True,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        kd, kh, kw = _ntuple(kernel_size, 3, "kernel_size")
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise _ffi.FireError("in_channels and out_channels must be divisible by groups", code="INVALID_ARGUMENT")
        scale = 1.0 / math.sqrt(max(1, (in_channels // groups) * kd * kh * kw))
        w = randn([out_channels, in_channels // groups, kd, kh, kw], seed=seed, device=device) * scale
        self.weight = w.detach().requires_grad_(True)
        self.bias: Tensor | None = zeros([out_channels], device=device, requires_grad=True) if bias else None
        self.stride = _ntuple(stride, 3, "stride")
        self.padding = _ntuple(padding, 3, "padding")
        self.dilation = _ntuple(dilation, 3, "dilation")
        self.groups = int(groups)

    def forward(self, x: Tensor) -> Tensor:
        return FS.conv3d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class ConvTranspose1d(Module):
    """1D transposed convolution layer matching `torch.nn.ConvTranspose1d`."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: int = 1,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        k = int(kernel_size)
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise _ffi.FireError("in_channels and out_channels must be divisible by groups", code="INVALID_ARGUMENT")
        scale = 1.0 / math.sqrt(max(1, (out_channels // groups) * k))
        w = randn([in_channels, out_channels // groups, k], seed=seed, device=device) * scale
        self.weight = w.detach().requires_grad_(True)
        self.bias: Tensor | None = zeros([out_channels], device=device, requires_grad=True) if bias else None
        self.stride, self.padding, self.output_padding = int(stride), int(padding), int(output_padding)
        self.dilation, self.groups = int(dilation), int(groups)

    def forward(self, x: Tensor) -> Tensor:
        return FS.conv_transpose1d(
            x, self.weight, self.bias, self.stride, self.padding, self.output_padding, self.groups, self.dilation
        )


class ConvTranspose2d(Module):
    """2D transposed convolution layer matching `torch.nn.ConvTranspose2d`."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        output_padding: int | Sequence[int] = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: int | Sequence[int] = 1,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        kh, kw = _ntuple(kernel_size, 2, "kernel_size")
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise _ffi.FireError("in_channels and out_channels must be divisible by groups", code="INVALID_ARGUMENT")
        scale = 1.0 / math.sqrt(max(1, (out_channels // groups) * kh * kw))
        w = randn([in_channels, out_channels // groups, kh, kw], seed=seed, device=device) * scale
        self.weight = w.detach().requires_grad_(True)
        self.bias: Tensor | None = zeros([out_channels], device=device, requires_grad=True) if bias else None
        self.stride = _ntuple(stride, 2, "stride")
        self.padding = _ntuple(padding, 2, "padding")
        self.output_padding = _ntuple(output_padding, 2, "output_padding")
        self.dilation = _ntuple(dilation, 2, "dilation")
        self.groups = int(groups)

    def forward(self, x: Tensor) -> Tensor:
        return FS.conv_transpose2d(
            x, self.weight, self.bias, self.stride, self.padding, self.output_padding, self.groups, self.dilation
        )


class ConvTranspose3d(Module):
    """3D transposed convolution layer matching `torch.nn.ConvTranspose3d`."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        output_padding: int | Sequence[int] = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: int | Sequence[int] = 1,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        kd, kh, kw = _ntuple(kernel_size, 3, "kernel_size")
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise _ffi.FireError("in_channels and out_channels must be divisible by groups", code="INVALID_ARGUMENT")
        scale = 1.0 / math.sqrt(max(1, (out_channels // groups) * kd * kh * kw))
        w = randn([in_channels, out_channels // groups, kd, kh, kw], seed=seed, device=device) * scale
        self.weight = w.detach().requires_grad_(True)
        self.bias: Tensor | None = zeros([out_channels], device=device, requires_grad=True) if bias else None
        self.stride = _ntuple(stride, 3, "stride")
        self.padding = _ntuple(padding, 3, "padding")
        self.output_padding = _ntuple(output_padding, 3, "output_padding")
        self.dilation = _ntuple(dilation, 3, "dilation")
        self.groups = int(groups)

    def forward(self, x: Tensor) -> Tensor:
        return FS.conv_transpose3d(
            x, self.weight, self.bias, self.stride, self.padding, self.output_padding, self.groups, self.dilation
        )


class AdaptiveAvgPool2d(Module):
    """2D adaptive average pooling matching `torch.nn.AdaptiveAvgPool2d`."""

    def __init__(self, output_size: int | Sequence[int]) -> None:
        self.output_size = _ntuple(output_size, 2, "output_size")

    def forward(self, x: Tensor) -> Tensor:
        return FS.adaptive_avg_pool2d(x, self.output_size)


class AdaptiveMaxPool2d(Module):
    """2D adaptive max pooling matching `torch.nn.AdaptiveMaxPool2d`."""

    def __init__(self, output_size: int | Sequence[int], return_indices: bool = False) -> None:
        self.output_size = _ntuple(output_size, 2, "output_size")
        self.return_indices = bool(return_indices)

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return FS.adaptive_max_pool2d(x, self.output_size, return_indices=self.return_indices)


class Upsample(Module):
    """Spatial upsampling layer matching `torch.nn.Upsample`."""

    def __init__(
        self,
        size: int | Sequence[int] | None = None,
        scale_factor: float | Sequence[float] | None = None,
        mode: str = "nearest",
        align_corners: bool | None = None,
    ) -> None:
        self.size = size
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x: Tensor) -> Tensor:
        return FS.interpolate(
            x, size=self.size, scale_factor=self.scale_factor, mode=self.mode, align_corners=self.align_corners
        )


class Unfold(Module):
    """Extracts sliding local blocks from a 4D tensor matching `torch.nn.Unfold`."""

    def __init__(
        self,
        kernel_size: int | Sequence[int],
        dilation: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        stride: int | Sequence[int] = 1,
    ) -> None:
        self.kernel_size = _ntuple(kernel_size, 2, "kernel_size")
        self.dilation = _ntuple(dilation, 2, "dilation")
        self.padding = _ntuple(padding, 2, "padding")
        self.stride = _ntuple(stride, 2, "stride")

    def forward(self, x: Tensor) -> Tensor:
        return FS.unfold(x, self.kernel_size, dilation=self.dilation, padding=self.padding, stride=self.stride)


class Fold(Module):
    """Combines sliding local blocks into a 4D tensor matching `torch.nn.Fold`."""

    def __init__(
        self,
        output_size: int | Sequence[int],
        kernel_size: int | Sequence[int],
        dilation: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        stride: int | Sequence[int] = 1,
    ) -> None:
        self.output_size = _ntuple(output_size, 2, "output_size")
        self.kernel_size = _ntuple(kernel_size, 2, "kernel_size")
        self.dilation = _ntuple(dilation, 2, "dilation")
        self.padding = _ntuple(padding, 2, "padding")
        self.stride = _ntuple(stride, 2, "stride")

    def forward(self, x: Tensor) -> Tensor:
        return FS.fold(
            x, self.output_size, self.kernel_size, dilation=self.dilation, padding=self.padding, stride=self.stride
        )


class PixelShuffle(Module):
    """Sub-pixel channel-to-space rearrangement matching `torch.nn.PixelShuffle`."""

    def __init__(self, upscale_factor: int) -> None:
        self.upscale_factor = int(upscale_factor)

    def forward(self, x: Tensor) -> Tensor:
        return FS.pixel_shuffle(x, self.upscale_factor)


class PixelUnshuffle(Module):
    """Space-to-channel inverse of `PixelShuffle` matching `torch.nn.PixelUnshuffle`."""

    def __init__(self, downscale_factor: int) -> None:
        self.downscale_factor = int(downscale_factor)

    def forward(self, x: Tensor) -> Tensor:
        return FS.pixel_unshuffle(x, self.downscale_factor)


__all__ = [
    "Conv3d", "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d",
    "AdaptiveAvgPool2d", "AdaptiveMaxPool2d", "Upsample", "Unfold", "Fold",
    "PixelShuffle", "PixelUnshuffle",
    "BatchNorm1d", "InstanceNorm1d", "InstanceNorm2d",
    "ReflectionPad1d", "ReflectionPad2d", "ReplicationPad1d", "ReplicationPad2d",
    "CircularPad1d", "CircularPad2d", "EmbeddingBag",
    "WeightNormLinear", "weight_norm", "SpectralNormLinear", "spectral_norm",
]
