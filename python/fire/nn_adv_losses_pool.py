"""Wave 9 metric/NLL loss and 1D/3D pooling/unpooling `nn.Module` layers (16 modules)."""

from __future__ import annotations

from typing import Sequence

from . import grid_metric_ops as GM
from .nn import Module
from .tensor import Tensor


# ============================================================================
# Metric, Ranking & NLL Loss Modules (7)
# ============================================================================

class CosineSimilarity(Module):
    """Cosine similarity along `dim` matching `torch.nn.CosineSimilarity`."""

    def __init__(self, dim: int = 1, eps: float = 1e-8) -> None:
        self.dim, self.eps = int(dim), float(eps)

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        return GM.cosine_similarity(x1, x2, dim=self.dim, eps=self.eps)


class PairwiseDistance(Module):
    """Pairwise Lp distance matching `torch.nn.PairwiseDistance`."""

    def __init__(self, p: float = 2.0, eps: float = 1e-6, keepdim: bool = False) -> None:
        self.p, self.eps, self.keepdim = float(p), float(eps), bool(keepdim)

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        return GM.pairwise_distance(x1, x2, p=self.p, eps=self.eps, keepdim=self.keepdim)


class TripletMarginLoss(Module):
    """Triplet margin ranking loss matching `torch.nn.TripletMarginLoss`."""

    def __init__(
        self,
        margin: float = 1.0,
        p: float = 2.0,
        eps: float = 1e-6,
        swap: bool = False,
        reduction: str = "mean",
    ) -> None:
        self.margin, self.p, self.eps = float(margin), float(p), float(eps)
        self.swap, self.reduction = bool(swap), reduction

    def forward(self, anchor: Tensor, positive: Tensor, negative: Tensor) -> Tensor:
        return GM.triplet_margin_loss(
            anchor, positive, negative,
            margin=self.margin, p=self.p, eps=self.eps, swap=self.swap, reduction=self.reduction,
        )


class MarginRankingLoss(Module):
    """Margin ranking loss matching `torch.nn.MarginRankingLoss`."""

    def __init__(self, margin: float = 0.0, reduction: str = "mean") -> None:
        self.margin, self.reduction = float(margin), reduction

    def forward(self, input1: Tensor, input2: Tensor, target: Tensor) -> Tensor:
        return GM.margin_ranking_loss(input1, input2, target, margin=self.margin, reduction=self.reduction)


class HingeEmbeddingLoss(Module):
    """Hinge embedding loss matching `torch.nn.HingeEmbeddingLoss`."""

    def __init__(self, margin: float = 1.0, reduction: str = "mean") -> None:
        self.margin, self.reduction = float(margin), reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return GM.hinge_embedding_loss(input, target, margin=self.margin, reduction=self.reduction)


class PoissonNLLLoss(Module):
    """Poisson negative log-likelihood loss matching `torch.nn.PoissonNLLLoss`."""

    def __init__(
        self, log_input: bool = True, full: bool = False, eps: float = 1e-8, reduction: str = "mean"
    ) -> None:
        self.log_input, self.full = bool(log_input), bool(full)
        self.eps, self.reduction = float(eps), reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return GM.poisson_nll_loss(
            input, target, log_input=self.log_input, full=self.full, eps=self.eps, reduction=self.reduction
        )


class GaussianNLLLoss(Module):
    """Gaussian negative log-likelihood loss matching `torch.nn.GaussianNLLLoss`."""

    def __init__(self, full: bool = False, eps: float = 1e-6, reduction: str = "mean") -> None:
        self.full, self.eps, self.reduction = bool(full), float(eps), reduction

    def forward(self, input: Tensor, target: Tensor, var: Tensor) -> Tensor:
        return GM.gaussian_nll_loss(input, target, var, full=self.full, eps=self.eps, reduction=self.reduction)


# ============================================================================
# 1D / 3D Pooling & 2D Unpooling Modules (9)
# ============================================================================

class MaxPool1d(Module):
    """1D max pooling matching `torch.nn.MaxPool1d`."""

    def __init__(
        self,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] | None = None,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        return_indices: bool = False,
        ceil_mode: bool = False,
    ) -> None:
        self.kernel_size, self.stride = kernel_size, stride
        self.padding, self.dilation = padding, dilation
        self.return_indices, self.ceil_mode = bool(return_indices), bool(ceil_mode)

    def forward(self, input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return GM.max_pool1d(
            input, self.kernel_size, stride=self.stride, padding=self.padding,
            dilation=self.dilation, ceil_mode=self.ceil_mode, return_indices=self.return_indices,
        )


class AvgPool1d(Module):
    """1D average pooling matching `torch.nn.AvgPool1d`."""

    def __init__(
        self,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] | None = None,
        padding: int | Sequence[int] = 0,
        ceil_mode: bool = False,
        count_include_pad: bool = True,
    ) -> None:
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.ceil_mode, self.count_include_pad = bool(ceil_mode), bool(count_include_pad)

    def forward(self, input: Tensor) -> Tensor:
        return GM.avg_pool1d(
            input, self.kernel_size, stride=self.stride, padding=self.padding,
            ceil_mode=self.ceil_mode, count_include_pad=self.count_include_pad,
        )


class AdaptiveAvgPool1d(Module):
    """1D adaptive average pooling matching `torch.nn.AdaptiveAvgPool1d`."""

    def __init__(self, output_size: int | Sequence[int]) -> None:
        self.output_size = output_size

    def forward(self, input: Tensor) -> Tensor:
        return GM.adaptive_avg_pool1d(input, self.output_size)


class AdaptiveMaxPool1d(Module):
    """1D adaptive max pooling matching `torch.nn.AdaptiveMaxPool1d`."""

    def __init__(self, output_size: int | Sequence[int], return_indices: bool = False) -> None:
        self.output_size, self.return_indices = output_size, bool(return_indices)

    def forward(self, input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return GM.adaptive_max_pool1d(input, self.output_size, return_indices=self.return_indices)


class MaxPool3d(Module):
    """3D max pooling matching `torch.nn.MaxPool3d`."""

    def __init__(
        self,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] | None = None,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        return_indices: bool = False,
        ceil_mode: bool = False,
    ) -> None:
        self.kernel_size, self.stride = kernel_size, stride
        self.padding, self.dilation = padding, dilation
        self.return_indices, self.ceil_mode = bool(return_indices), bool(ceil_mode)

    def forward(self, input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return GM.max_pool3d(
            input, self.kernel_size, stride=self.stride, padding=self.padding,
            dilation=self.dilation, ceil_mode=self.ceil_mode, return_indices=self.return_indices,
        )


class AvgPool3d(Module):
    """3D average pooling matching `torch.nn.AvgPool3d`."""

    def __init__(
        self,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] | None = None,
        padding: int | Sequence[int] = 0,
        ceil_mode: bool = False,
        count_include_pad: bool = True,
    ) -> None:
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.ceil_mode, self.count_include_pad = bool(ceil_mode), bool(count_include_pad)

    def forward(self, input: Tensor) -> Tensor:
        return GM.avg_pool3d(
            input, self.kernel_size, stride=self.stride, padding=self.padding,
            ceil_mode=self.ceil_mode, count_include_pad=self.count_include_pad,
        )


class AdaptiveAvgPool3d(Module):
    """3D adaptive average pooling matching `torch.nn.AdaptiveAvgPool3d`."""

    def __init__(self, output_size: int | Sequence[int]) -> None:
        self.output_size = output_size

    def forward(self, input: Tensor) -> Tensor:
        return GM.adaptive_avg_pool3d(input, self.output_size)


class AdaptiveMaxPool3d(Module):
    """3D adaptive max pooling matching `torch.nn.AdaptiveMaxPool3d`."""

    def __init__(self, output_size: int | Sequence[int], return_indices: bool = False) -> None:
        self.output_size, self.return_indices = output_size, bool(return_indices)

    def forward(self, input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return GM.adaptive_max_pool3d(input, self.output_size, return_indices=self.return_indices)


class MaxUnpool2d(Module):
    """2D max unpooling matching `torch.nn.MaxUnpool2d`."""

    def __init__(
        self,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] | None = None,
        padding: int | Sequence[int] = 0,
    ) -> None:
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding

    def forward(
        self, input: Tensor, indices: Tensor, output_size: Sequence[int] | None = None
    ) -> Tensor:
        return GM.max_unpool2d(
            input, indices, self.kernel_size, stride=self.stride, padding=self.padding, output_size=output_size
        )


__all__ = [
    "CosineSimilarity", "PairwiseDistance", "TripletMarginLoss", "MarginRankingLoss",
    "HingeEmbeddingLoss", "PoissonNLLLoss", "GaussianNLLLoss",
    "MaxPool1d", "AvgPool1d", "AdaptiveAvgPool1d", "AdaptiveMaxPool1d",
    "MaxPool3d", "AvgPool3d", "AdaptiveAvgPool3d", "AdaptiveMaxPool3d", "MaxUnpool2d",
]
