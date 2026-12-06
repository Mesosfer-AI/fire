"""Wave 11 `nn.Module` activation, pooling, margin-loss wrappers, `ParameterList`, and `ParameterDict`."""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from . import _ffi, functional as F, grid_metric_ops, memory, ops
from .nn import Module
from .tensor import Generator, Tensor

_SQRT_2_OVER_PI: float = math.sqrt(2.0 / math.pi)


def _default_softmax_dim(ndim: int) -> int:
    return 0 if ndim in (0, 1, 3) else 1


# ============================================================================
# Activation Module Wrappers
# ============================================================================

class ReLU(Module):
    """ReLU activation matching `torch.nn.ReLU`."""
    def __init__(self, inplace: bool = False) -> None: self.inplace = bool(inplace)
    def forward(self, input: Tensor) -> Tensor: return ops.relu(input)


class GELU(Module):
    """Gaussian Error Linear Unit matching `torch.nn.GELU`."""
    def __init__(self, approximate: str = "none") -> None:
        if approximate not in ("none", "tanh"):
            raise _ffi.FireError(f"GELU approximate must be 'none' or 'tanh', got '{approximate}'", code="INVALID_ARGUMENT")
        self.approximate = approximate
    def forward(self, input: Tensor) -> Tensor:
        if self.approximate == "tanh":
            return 0.5 * input * (1.0 + ops.tanh(_SQRT_2_OVER_PI * (input + 0.044715 * input * input * input)))
        return ops.gelu(input)


class SiLU(Module):
    """Sigmoid Linear Unit (`Swish`) matching `torch.nn.SiLU`."""
    def __init__(self, inplace: bool = False) -> None: self.inplace = bool(inplace)
    def forward(self, input: Tensor) -> Tensor: return ops.silu(input)


class Sigmoid(Module):
    """Logistic sigmoid activation matching `torch.nn.Sigmoid`."""
    def forward(self, input: Tensor) -> Tensor: return ops.sigmoid(input)


class Tanh(Module):
    """Hyperbolic tangent activation matching `torch.nn.Tanh`."""
    def forward(self, input: Tensor) -> Tensor: return ops.tanh(input)


class Softmax(Module):
    """Softmax activation matching `torch.nn.Softmax`."""
    def __init__(self, dim: int | None = None) -> None: self.dim = None if dim is None else int(dim)
    def forward(self, input: Tensor) -> Tensor:
        return ops.softmax(input, dim=_default_softmax_dim(input.ndim) if self.dim is None else self.dim)


class Softmax2d(Module):
    """Channel-wise softmax over 3D `[C, H, W]` or 4D `[N, C, H, W]` inputs matching `torch.nn.Softmax2d`."""
    def forward(self, input: Tensor) -> Tensor:
        if input.ndim not in (3, 4):
            raise _ffi.FireError(f"Softmax2d expects 3D or 4D input, got shape {input.shape}", code="SHAPE_MISMATCH")
        return ops.softmax(input, dim=-3)


class LogSoftmax(Module):
    """Log-Softmax activation matching `torch.nn.LogSoftmax`."""
    def __init__(self, dim: int | None = None) -> None: self.dim = None if dim is None else int(dim)
    def forward(self, input: Tensor) -> Tensor:
        return ops.log_softmax(input, dim=_default_softmax_dim(input.ndim) if self.dim is None else self.dim)


class Softmin(Module):
    """Softmin activation (`softmax(-x)`) matching `torch.nn.Softmin`."""
    def __init__(self, dim: int | None = None) -> None: self.dim = None if dim is None else int(dim)
    def forward(self, input: Tensor) -> Tensor:
        return F.softmin(input, dim=_default_softmax_dim(input.ndim) if self.dim is None else self.dim)


class ReLU6(Module):
    """Clamped ReLU6 activation matching `torch.nn.ReLU6`."""
    def __init__(self, inplace: bool = False) -> None: self.inplace = bool(inplace)
    def forward(self, input: Tensor) -> Tensor: return F.relu6(input)


class RReLU(Module):
    """Randomized Leaky ReLU matching `torch.nn.RReLU`."""

    def __init__(
        self, lower: float = 1.0 / 8.0, upper: float = 1.0 / 3.0, inplace: bool = False, *, seed: int = 0
    ) -> None:
        self.lower, self.upper, self.inplace = float(lower), float(upper), bool(inplace)
        self._gen = Generator(seed)

    def forward(self, input: Tensor) -> Tensor:
        return F.rrelu(input, lower=self.lower, upper=self.upper, training=self.training, generator=self._gen)


class Hardshrink(Module):
    """Hard shrinkage activation matching `torch.nn.Hardshrink`."""
    def __init__(self, lambd: float = 0.5) -> None: self.lambd = float(lambd)
    def forward(self, input: Tensor) -> Tensor: return F.hardshrink(input, lambd=self.lambd)


class Softshrink(Module):
    """Soft shrinkage activation matching `torch.nn.Softshrink`."""
    def __init__(self, lambd: float = 0.5) -> None: self.lambd = float(lambd)
    def forward(self, input: Tensor) -> Tensor: return F.softshrink(input, lambd=self.lambd)


class Tanhshrink(Module):
    """Tanh shrinkage activation `x - tanh(x)` matching `torch.nn.Tanhshrink`."""
    def forward(self, input: Tensor) -> Tensor: return F.tanhshrink(input)


class Threshold(Module):
    """Threshold activation matching `torch.nn.Threshold`."""
    def __init__(self, threshold: float, value: float, inplace: bool = False) -> None:
        self.threshold, self.value, self.inplace = float(threshold), float(value), bool(inplace)
    def forward(self, input: Tensor) -> Tensor: return F.threshold(input, self.threshold, self.value)


# ============================================================================
# Pooling & Unpooling Module Wrappers
# ============================================================================

class AvgPool2d(Module):
    """2D average pooling matching `torch.nn.AvgPool2d`."""
    def __init__(self, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None, padding: int | Sequence[int] = 0, ceil_mode: bool = False, count_include_pad: bool = True) -> None:
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.ceil_mode, self.count_include_pad = bool(ceil_mode), bool(count_include_pad)

    def forward(self, input: Tensor) -> Tensor:
        if input.ndim not in (3, 4):
            raise _ffi.FireError(f"AvgPool2d expects 3D or 4D input, got shape {input.shape}", code="SHAPE_MISMATCH")
        x4 = input.unsqueeze(0) if input.ndim == 3 else input
        if not self.ceil_mode:
            out = ops.avg_pool2d(x4, self.kernel_size, stride=self.stride, padding=self.padding, count_include_pad=self.count_include_pad)
        else:
            k, p = ops._pair(self.kernel_size, "kernel_size"), ops._pair(self.padding, "padding")
            s = k if self.stride is None else ops._pair(self.stride, "stride")
            out = grid_metric_ops.avg_pool3d(x4.unsqueeze(2), (1, *k), (1, *s), (0, *p), True, self.count_include_pad).squeeze(2)
        return out.squeeze(0) if input.ndim == 3 else out


class MaxPool2d(Module):
    """2D max pooling matching `torch.nn.MaxPool2d`."""
    def __init__(self, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None, padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1, return_indices: bool = False, ceil_mode: bool = False) -> None:
        self.kernel_size, self.stride, self.padding, self.dilation = kernel_size, stride, padding, dilation
        self.return_indices, self.ceil_mode = bool(return_indices), bool(ceil_mode)

    def forward(self, input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        if input.ndim not in (3, 4):
            raise _ffi.FireError(f"MaxPool2d expects 3D or 4D input, got shape {input.shape}", code="SHAPE_MISMATCH")
        x4 = input.unsqueeze(0) if input.ndim == 3 else input
        d = ops._pair(self.dilation, "dilation")
        if not self.ceil_mode and d == (1, 1):
            res = ops.max_pool2d(x4, self.kernel_size, stride=self.stride, padding=self.padding, return_indices=self.return_indices)
        else:
            k, p = ops._pair(self.kernel_size, "kernel_size"), ops._pair(self.padding, "padding")
            s = k if self.stride is None else ops._pair(self.stride, "stride")
            res = grid_metric_ops.max_pool3d(x4.unsqueeze(2), (1, *k), (1, *s), (0, *p), (1, *d), self.ceil_mode, self.return_indices)
            res = (res[0].squeeze(2), res[1].squeeze(2)) if self.return_indices else res.squeeze(2)
        if input.ndim == 3:
            return (res[0].squeeze(0), res[1].squeeze(0)) if self.return_indices else res.squeeze(0)
        return res


class _LPPoolBase(Module):
    _fn_name: str = ""
    def __init__(self, norm_type: float, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None, ceil_mode: bool = False) -> None:
        self.norm_type = float(norm_type)
        self.kernel_size, self.stride, self.ceil_mode = kernel_size, stride, bool(ceil_mode)
    def forward(self, input: Tensor) -> Tensor:
        return getattr(F, self._fn_name)(input, self.norm_type, self.kernel_size, stride=self.stride, ceil_mode=self.ceil_mode)


class LPPool1d(_LPPoolBase):
    """1D power-average pooling matching `torch.nn.LPPool1d`."""
    _fn_name = "lp_pool1d"
class LPPool2d(_LPPoolBase):
    """2D power-average pooling matching `torch.nn.LPPool2d`."""
    _fn_name = "lp_pool2d"
class LPPool3d(_LPPoolBase):
    """3D power-average pooling matching `torch.nn.LPPool3d`."""
    _fn_name = "lp_pool3d"


class _FractionalMaxPoolBase(Module):
    _fn_name: str = ""
    def __init__(self, kernel_size: int | Sequence[int], output_size: int | Sequence[int] | None = None, output_ratio: float | Sequence[float] | None = None, return_indices: bool = False, _random_samples: Tensor | None = None) -> None:
        self.kernel_size, self.output_size, self.output_ratio = kernel_size, output_size, output_ratio
        self.return_indices, self._random_samples = bool(return_indices), _random_samples
    def forward(self, input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return getattr(F, self._fn_name)(input, self.kernel_size, output_size=self.output_size, output_ratio=self.output_ratio, return_indices=self.return_indices, _random_samples=self._random_samples)


class FractionalMaxPool2d(_FractionalMaxPoolBase):
    """2D fractional max pooling matching `torch.nn.FractionalMaxPool2d`."""
    _fn_name = "fractional_max_pool2d"
class FractionalMaxPool3d(_FractionalMaxPoolBase):
    """3D fractional max pooling matching `torch.nn.FractionalMaxPool3d`."""
    _fn_name = "fractional_max_pool3d"


class _MaxUnpoolBase(Module):
    _fn_name: str = ""
    def __init__(self, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None, padding: int | Sequence[int] = 0) -> None:
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
    def forward(self, input: Tensor, indices: Tensor, output_size: Sequence[int] | None = None) -> Tensor:
        return getattr(F, self._fn_name)(input, indices, self.kernel_size, stride=self.stride, padding=self.padding, output_size=output_size)


class MaxUnpool1d(_MaxUnpoolBase):
    """1D partial inverse of `MaxPool1d` matching `torch.nn.MaxUnpool1d`."""
    _fn_name = "max_unpool1d"
class MaxUnpool3d(_MaxUnpoolBase):
    """3D partial inverse of `MaxPool3d` matching `torch.nn.MaxUnpool3d`."""
    _fn_name = "max_unpool3d"


# ============================================================================
# Loss Module Wrappers
# ============================================================================

class CrossEntropyLoss(Module):
    """Cross-entropy loss matching `torch.nn.CrossEntropyLoss`."""

    def __init__(
        self,
        weight: Tensor | None = None,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        self.register_buffer("weight", weight)
        self.ignore_index = int(ignore_index)
        self.reduction = reduction
        self.label_smoothing = float(label_smoothing)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if self.weight is not None:
            return Tensor._from_handle(_ffi.get_lib().fire_nn_cross_entropy_weighted(
                input.handle, target.handle, self.weight.handle,
                self.ignore_index, _ffi.parse_reduction(self.reduction), self.label_smoothing,
            ))
        return ops.cross_entropy(
            input, target, ignore_index=self.ignore_index, reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )


class MultiMarginLoss(Module):
    """Multi-class margin loss matching `torch.nn.MultiMarginLoss`."""

    def __init__(
        self, p: int = 1, margin: float = 1.0, weight: Tensor | None = None, reduction: str = "mean"
    ) -> None:
        self.p, self.margin, self.reduction = int(p), float(margin), reduction
        self.register_buffer("weight", weight)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.multi_margin_loss(
            input, target, p=self.p, margin=self.margin, weight=self.weight, reduction=self.reduction
        )


class MultiLabelMarginLoss(Module):
    """Multi-label hinge margin loss matching `torch.nn.MultiLabelMarginLoss`."""

    def __init__(self, reduction: str = "mean") -> None: self.reduction = reduction
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.multilabel_margin_loss(input, target, reduction=self.reduction)


class MultiLabelSoftMarginLoss(Module):
    """Multi-label soft margin loss matching `torch.nn.MultiLabelSoftMarginLoss`."""

    def __init__(self, weight: Tensor | None = None, reduction: str = "mean") -> None:
        self.register_buffer("weight", weight)
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.multilabel_soft_margin_loss(input, target, weight=self.weight, reduction=self.reduction)


class SoftMarginLoss(Module):
    """Two-class logistic margin loss matching `torch.nn.SoftMarginLoss`."""

    def __init__(self, reduction: str = "mean") -> None: self.reduction = reduction
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.soft_margin_loss(input, target, reduction=self.reduction)


class TripletMarginWithDistanceLoss(Module):
    """Triplet margin loss with custom differentiable distance callable (`torch.nn.TripletMarginWithDistanceLoss`)."""

    def __init__(
        self,
        *,
        distance_function: Callable[[Tensor, Tensor], Tensor] | None = None,
        margin: float = 1.0,
        swap: bool = False,
        reduction: str = "mean",
    ) -> None:
        self.distance_function = distance_function
        self.margin, self.swap, self.reduction = float(margin), bool(swap), reduction

    def forward(self, anchor: Tensor, positive: Tensor, negative: Tensor) -> Tensor:
        return F.triplet_margin_with_distance_loss(
            anchor, positive, negative, distance_function=self.distance_function,
            margin=self.margin, swap=self.swap, reduction=self.reduction,
        )


# ============================================================================
# ParameterList & ParameterDict Containers
# ============================================================================

class ParameterList(Module):
    """Indexed list container for parameter tensors matching `torch.nn.ParameterList`."""

    def __init__(self, values: Iterable[Tensor] | None = None) -> None:
        self._params_list: list[Tensor] = []
        if values is not None:
            self.extend(values)

    def append(self, value: Tensor) -> ParameterList:
        self._params_list.append(value)
        return self

    def extend(self, values: Iterable[Tensor]) -> ParameterList:
        self._params_list.extend(values)
        return self

    def __len__(self) -> int: return len(self._params_list)
    def __getitem__(self, idx: int) -> Tensor: return self._params_list[idx]
    def __setitem__(self, idx: int, value: Tensor) -> None: self._params_list[idx] = value
    def __iter__(self) -> Iterator[Tensor]: return iter(self._params_list)

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        return [(f"{prefix}.{i}" if prefix else str(i), p) for i, p in enumerate(self._params_list)]

    def to(
        self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None
    ) -> ParameterList:
        with memory.no_grad():
            for i, p in enumerate(self._params_list):
                req = p.requires_grad
                moved = p.detach().to(device_or_dtype, device=device, dtype=dtype)
                self._params_list[i] = moved.requires_grad_(True) if req else moved
        return self


class ParameterDict(Module):
    """Named mapping container for parameter tensors matching `torch.nn.ParameterDict`."""

    def __init__(self, parameters: Mapping[str, Tensor] | None = None) -> None:
        self._params_map: dict[str, Tensor] = dict(parameters) if parameters is not None else {}

    def __len__(self) -> int: return len(self._params_map)
    def __getitem__(self, key: str) -> Tensor: return self._params_map[key]
    def __setitem__(self, key: str, value: Tensor) -> None: self._params_map[key] = value
    def __delitem__(self, key: str) -> None: del self._params_map[key]
    def __contains__(self, key: object) -> bool: return key in self._params_map
    def __iter__(self) -> Iterator[str]: return iter(self._params_map)
    def keys(self) -> Any: return self._params_map.keys()
    def values(self) -> Any: return self._params_map.values()
    def items(self) -> Any: return self._params_map.items()
    def pop(self, key: str) -> Tensor: return self._params_map.pop(key)
    def update(self, parameters: Mapping[str, Tensor]) -> None: self._params_map.update(parameters)

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        return [(f"{prefix}.{k}" if prefix else k, p) for k, p in self._params_map.items()]

    def to(
        self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None
    ) -> ParameterDict:
        with memory.no_grad():
            for k, p in list(self._params_map.items()):
                req = p.requires_grad
                moved = p.detach().to(device_or_dtype, device=device, dtype=dtype)
                self._params_map[k] = moved.requires_grad_(True) if req else moved
        return self


__all__ = [
    "ReLU", "GELU", "SiLU", "Sigmoid", "Tanh", "Softmax", "Softmax2d", "LogSoftmax", "Softmin",
    "ReLU6", "RReLU", "Hardshrink", "Softshrink", "Tanhshrink", "Threshold",
    "AvgPool2d", "MaxPool2d", "LPPool1d", "LPPool2d", "LPPool3d",
    "FractionalMaxPool2d", "FractionalMaxPool3d", "MaxUnpool1d", "MaxUnpool3d",
    "CrossEntropyLoss", "MultiMarginLoss", "MultiLabelMarginLoss",
    "MultiLabelSoftMarginLoss", "SoftMarginLoss", "TripletMarginWithDistanceLoss",
    "ParameterList", "ParameterDict",
]
