"""Wave 11 lazy modules (`LazyLinear`, `LazyConv1d..3d`, `LazyBatchNorm1d..3d`) and 1D/2D/3D padding layers."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from . import _ffi, functional as F
from .nn import Linear, Module
from .nn_adv_layers import BatchNorm3d
from .nn_layers import BatchNorm2d, Conv1d, Conv2d
from .nn_norm_pad import BatchNorm1d
from .nn_vision import Conv3d
from .tensor import Tensor


def _pad_tuple(p: int | Sequence[int], n: int, name: str) -> tuple[int, ...]:
    if isinstance(p, int) and not isinstance(p, bool):
        return (int(p),) * n
    if isinstance(p, (list, tuple)) and len(p) == n:
        return tuple(int(v) for v in p)
    raise _ffi.FireError(f"{name} padding must be an int or {n}-tuple", code="INVALID_ARGUMENT")


class _LazyBase(Module):
    """Shared base for modules that materialize parameters lazily on their first `forward` call."""

    def __init__(self, device: str | None = None, dtype: str | None = None) -> None:
        self._device: str | None = device
        self._dtype: str | None = dtype
        self._inner: Module | None = None

    @property
    def is_initialized(self) -> bool:
        return self._inner is not None

    def _resolve_device(self, x: Tensor) -> str:
        return self._device if self._device is not None else x.device

    def _finalize_inner(self, inner: Module, x: Tensor) -> Module:
        inner.train(self.training)
        target_dtype = self._dtype if self._dtype is not None else (x.dtype if x.dtype != "f32" else None)
        if target_dtype is not None:
            inner.to(dtype=target_dtype)
        self._inner = inner
        return inner

    def train(self, mode: bool = True) -> _LazyBase:
        self._training = bool(mode)
        if self._inner is not None:
            self._inner.train(mode)
        return self

    def to(
        self,
        device_or_dtype: str | None = None,
        *,
        device: str | None = None,
        dtype: str | None = None,
    ) -> _LazyBase:
        if device_or_dtype is not None:
            key = str(device_or_dtype).strip().lower()
            if key in _ffi.DTYPE_TO_CODE:
                self._dtype = key
            else:
                self._device = key
        if device is not None:
            self._device = device
        if dtype is not None:
            self._dtype = dtype
        if self._inner is not None:
            self._inner.to(device_or_dtype, device=device, dtype=dtype)
        return self

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        return [] if self._inner is None else self._inner.named_parameters(prefix=prefix)

    def named_buffers(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        return [] if self._inner is None else self._inner.named_buffers(prefix=prefix)

    def _materialize_from_state(self, state: Mapping[str, Tensor], prefix: str = "") -> None:
        raise NotImplementedError

    def load_state_dict(self, state: Mapping[str, Tensor], strict: bool = True) -> dict[str, list[str]]:
        if self._inner is None:
            self._materialize_from_state(state)
        return super().load_state_dict(state, strict=strict)

    def __getattr__(self, name: str) -> Any:
        if name in ("weight", "bias", "running_mean", "running_var"):
            inner = self.__dict__.get("_inner")
            return None if inner is None else getattr(inner, name, None)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


# ============================================================================
# Lazy Linear & Convolution Modules
# ============================================================================

class LazyLinear(_LazyBase):
    """Linear layer inferring `in_features` lazily on first `forward` (`torch.nn.LazyLinear`)."""

    def __init__(
        self,
        out_features: int,
        bias: bool = True,
        *,
        seed: int = 0,
        device: str | None = None,
        dtype: str | None = None,
    ) -> None:
        if int(out_features) <= 0:
            raise _ffi.FireError(f"LazyLinear out_features must be > 0, got {out_features}", code="INVALID_ARGUMENT")
        super().__init__(device=device, dtype=dtype)
        self.out_features = int(out_features)
        self.has_bias = bool(bias)
        self._seed = int(seed)
        self._in_features: int | None = None

    @property
    def in_features(self) -> int | None:
        return self._in_features

    def _init_inner(self, in_features: int, ref: Tensor) -> Module:
        self._in_features = int(in_features)
        return self._finalize_inner(Linear(self._in_features, self.out_features, bias=self.has_bias, seed=self._seed, device=self._resolve_device(ref)), ref)

    def _materialize_from_state(self, state: Mapping[str, Tensor], prefix: str = "") -> None:
        w = state.get(f"{prefix}weight")
        if w is not None and w.ndim == 2 and w.shape[1] > 0:
            self._init_inner(int(w.shape[1]), w)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 2:
            raise _ffi.FireError(f"LazyLinear expects rank >= 2 input, got shape {x.shape}", code="SHAPE_MISMATCH")
        if self._inner is None:
            self._init_inner(int(x.shape[-1]), x)
        assert self._inner is not None
        return self._inner(x)


class LazyConv1d(_LazyBase):
    """1D convolution layer inferring `in_channels` lazily on first `forward` (`torch.nn.LazyConv1d`)."""

    def __init__(
        self,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        *,
        seed: int = 0,
        device: str | None = None,
        dtype: str | None = None,
    ) -> None:
        super().__init__(device=device, dtype=dtype)
        self.out_channels, self.kernel_size = int(out_channels), int(kernel_size)
        self.stride, self.padding, self.dilation, self.groups = int(stride), int(padding), int(dilation), int(groups)
        self.has_bias, self._seed = bool(bias), int(seed)
        self._in_channels: int | None = None

    @property
    def in_channels(self) -> int | None:
        return self._in_channels

    def _init_inner(self, in_channels: int, ref: Tensor) -> Module:
        self._in_channels = int(in_channels)
        conv = Conv1d(self._in_channels, self.out_channels, self.kernel_size, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups, bias=self.has_bias, seed=self._seed, device=self._resolve_device(ref))
        return self._finalize_inner(conv, ref)

    def _materialize_from_state(self, state: Mapping[str, Tensor], prefix: str = "") -> None:
        w = state.get(f"{prefix}weight")
        if w is not None and w.ndim == 3 and w.shape[1] > 0:
            self._init_inner(int(w.shape[1]) * self.groups, w)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim not in (2, 3):
            raise _ffi.FireError(f"LazyConv1d expects 2D or 3D input, got shape {x.shape}", code="SHAPE_MISMATCH")
        if self._inner is None:
            self._init_inner(int(x.shape[-2]), x)
        assert self._inner is not None
        return self._inner(x)


class LazyConv2d(_LazyBase):
    """2D convolution layer inferring `in_channels` lazily on first `forward` (`torch.nn.LazyConv2d`)."""

    def __init__(
        self,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        groups: int = 1,
        bias: bool = True,
        *,
        seed: int = 0,
        device: str | None = None,
        dtype: str | None = None,
    ) -> None:
        super().__init__(device=device, dtype=dtype)
        self.out_channels, self.kernel_size = int(out_channels), kernel_size
        self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, int(groups)
        self.has_bias, self._seed = bool(bias), int(seed)
        self._in_channels: int | None = None

    @property
    def in_channels(self) -> int | None:
        return self._in_channels

    def _init_inner(self, in_channels: int, ref: Tensor) -> Module:
        self._in_channels = int(in_channels)
        conv = Conv2d(self._in_channels, self.out_channels, self.kernel_size, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups, bias=self.has_bias, seed=self._seed, device=self._resolve_device(ref))
        return self._finalize_inner(conv, ref)

    def _materialize_from_state(self, state: Mapping[str, Tensor], prefix: str = "") -> None:
        w = state.get(f"{prefix}weight")
        if w is not None and w.ndim == 4 and w.shape[1] > 0:
            self._init_inner(int(w.shape[1]) * self.groups, w)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim not in (3, 4):
            raise _ffi.FireError(f"LazyConv2d expects 3D or 4D input, got shape {x.shape}", code="SHAPE_MISMATCH")
        if self._inner is None:
            self._init_inner(int(x.shape[-3]), x)
        assert self._inner is not None
        return self._inner(x)


class LazyConv3d(_LazyBase):
    """3D convolution layer inferring `in_channels` lazily on first `forward` (`torch.nn.LazyConv3d`)."""

    def __init__(
        self,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        groups: int = 1,
        bias: bool = True,
        *,
        seed: int = 0,
        device: str | None = None,
        dtype: str | None = None,
    ) -> None:
        super().__init__(device=device, dtype=dtype)
        self.out_channels, self.kernel_size = int(out_channels), kernel_size
        self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, int(groups)
        self.has_bias, self._seed = bool(bias), int(seed)
        self._in_channels: int | None = None

    @property
    def in_channels(self) -> int | None:
        return self._in_channels

    def _init_inner(self, in_channels: int, ref: Tensor) -> Module:
        self._in_channels = int(in_channels)
        conv = Conv3d(self._in_channels, self.out_channels, self.kernel_size, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups, bias=self.has_bias, seed=self._seed, device=self._resolve_device(ref))
        return self._finalize_inner(conv, ref)

    def _materialize_from_state(self, state: Mapping[str, Tensor], prefix: str = "") -> None:
        w = state.get(f"{prefix}weight")
        if w is not None and w.ndim == 5 and w.shape[1] > 0:
            self._init_inner(int(w.shape[1]) * self.groups, w)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim not in (4, 5):
            raise _ffi.FireError(f"LazyConv3d expects 4D or 5D input, got shape {x.shape}", code="SHAPE_MISMATCH")
        if self._inner is None:
            self._init_inner(int(x.shape[-4]), x)
        assert self._inner is not None
        return self._inner(x)


# ============================================================================
# Lazy BatchNorm Modules
# ============================================================================

class _LazyBatchNormBase(_LazyBase):
    _expected_ranks: tuple[int, ...] = ()
    _op_name: str = "LazyBatchNorm"

    def __init__(
        self,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        *,
        device: str | None = None,
        dtype: str | None = None,
    ) -> None:
        super().__init__(device=device, dtype=dtype)
        self.eps, self.momentum = float(eps), float(momentum)
        self.affine, self.track_running_stats = bool(affine), bool(track_running_stats)
        self._num_features: int | None = None

    @property
    def num_features(self) -> int | None:
        return self._num_features

    def _build_bn(self, num_features: int, device: str) -> Module:
        raise NotImplementedError

    def _materialize_from_state(self, state: Mapping[str, Tensor], prefix: str = "") -> None:
        ref = next(
            (state[f"{prefix}{k}"] for k in ("weight", "bias", "running_mean", "running_var") if f"{prefix}{k}" in state and state[f"{prefix}{k}"] is not None),
            None,
        )
        if ref is not None and ref.ndim == 1 and ref.shape[0] > 0:
            self._num_features = int(ref.shape[0])
            self._finalize_inner(self._build_bn(self._num_features, self._resolve_device(ref)), ref)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim not in self._expected_ranks:
            raise _ffi.FireError(
                f"{self._op_name} expects rank in {self._expected_ranks}, got shape {x.shape}", code="SHAPE_MISMATCH"
            )
        if self._inner is None:
            self._num_features = int(x.shape[1])
            bn = self._build_bn(self._num_features, self._resolve_device(x))
            self._finalize_inner(bn, x)
        assert self._inner is not None
        return self._inner(x)


class LazyBatchNorm1d(_LazyBatchNormBase):
    """1D BatchNorm inferring `num_features` lazily on first `forward` (`torch.nn.LazyBatchNorm1d`)."""

    _expected_ranks, _op_name = (2, 3), "LazyBatchNorm1d"

    def _build_bn(self, num_features: int, device: str) -> Module:
        return BatchNorm1d(
            num_features, eps=self.eps, momentum=self.momentum,
            affine=self.affine, track_running_stats=self.track_running_stats, device=device,
        )


class LazyBatchNorm2d(_LazyBatchNormBase):
    """2D BatchNorm inferring `num_features` lazily on first `forward` (`torch.nn.LazyBatchNorm2d`)."""

    _expected_ranks, _op_name = (4,), "LazyBatchNorm2d"

    def _build_bn(self, num_features: int, device: str) -> Module:
        return BatchNorm2d(
            num_features, eps=self.eps, momentum=self.momentum,
            affine=self.affine, track_running_stats=self.track_running_stats, device=device,
        )


class LazyBatchNorm3d(_LazyBatchNormBase):
    """3D BatchNorm inferring `num_features` lazily on first `forward` (`torch.nn.LazyBatchNorm3d`)."""

    _expected_ranks, _op_name = (5,), "LazyBatchNorm3d"

    def _build_bn(self, num_features: int, device: str) -> Module:
        return BatchNorm3d(
            num_features, eps=self.eps, momentum=self.momentum,
            affine=self.affine, track_running_stats=self.track_running_stats, device=device,
        )


# ============================================================================
# 1D / 2D / 3D Constant, Zero, Reflection, Replication & Circular Padding
# ============================================================================

class _PadModule(Module):
    _mode: str = "constant"
    _pad_len: int = 2
    _valid_ranks: tuple[int, ...] = (2, 3)

    def __init__(self, padding: int | Sequence[int], value: float = 0.0) -> None:
        self.padding = _pad_tuple(padding, self._pad_len, type(self).__name__)
        self.value = float(value)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim not in self._valid_ranks:
            raise _ffi.FireError(
                f"{type(self).__name__} expects rank in {self._valid_ranks}, got shape {x.shape}", code="SHAPE_MISMATCH"
            )
        return F.pad(x, self.padding, mode=self._mode, value=self.value)


class ConstantPad1d(_PadModule):
    """1D constant padding matching `torch.nn.ConstantPad1d`."""
    _mode, _pad_len, _valid_ranks = "constant", 2, (2, 3)


class ConstantPad2d(_PadModule):
    """2D constant padding matching `torch.nn.ConstantPad2d`."""
    _mode, _pad_len, _valid_ranks = "constant", 4, (3, 4)


class ConstantPad3d(_PadModule):
    """3D constant padding matching `torch.nn.ConstantPad3d`."""
    _mode, _pad_len, _valid_ranks = "constant", 6, (4, 5)


class ZeroPad1d(ConstantPad1d):
    """1D zero padding matching `torch.nn.ZeroPad1d`."""
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(padding, 0.0)


class ZeroPad2d(ConstantPad2d):
    """2D zero padding matching `torch.nn.ZeroPad2d`."""
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(padding, 0.0)


class ZeroPad3d(ConstantPad3d):
    """3D zero padding matching `torch.nn.ZeroPad3d`."""
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(padding, 0.0)


class ReflectionPad3d(_PadModule):
    """3D reflection padding matching `torch.nn.ReflectionPad3d`."""
    _mode, _pad_len, _valid_ranks = "reflect", 6, (4, 5)
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(padding, 0.0)


class ReplicationPad3d(_PadModule):
    """3D replication padding matching `torch.nn.ReplicationPad3d`."""
    _mode, _pad_len, _valid_ranks = "replicate", 6, (4, 5)
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(padding, 0.0)


class CircularPad3d(_PadModule):
    """3D circular padding matching `torch.nn.CircularPad3d`."""
    _mode, _pad_len, _valid_ranks = "circular", 6, (4, 5)
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(padding, 0.0)


__all__ = [
    "LazyLinear", "LazyConv1d", "LazyConv2d", "LazyConv3d",
    "LazyBatchNorm1d", "LazyBatchNorm2d", "LazyBatchNorm3d",
    "ZeroPad1d", "ZeroPad2d", "ZeroPad3d",
    "ConstantPad1d", "ConstantPad2d", "ConstantPad3d",
    "ReflectionPad3d", "ReplicationPad3d", "CircularPad3d",
]
