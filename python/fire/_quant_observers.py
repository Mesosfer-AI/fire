"""PTQ/QAT quantization observers (`MinMax`, `MovingAverageMinMax`, `PerChannelMinMax`, `Histogram`) & `FakeQuantize`."""

from __future__ import annotations

from ctypes import byref, c_double, c_int32, c_uint64
from enum import Enum
import math
from typing import Any

from . import _ffi, memory, ops
from .nn import Module
from .tensor import Tensor, tensor


class QScheme(str, Enum):
    """Quantization scheme identifiers matching `torch.qscheme`."""

    PER_TENSOR_AFFINE = "per_tensor_affine"
    PER_TENSOR_SYMMETRIC = "per_tensor_symmetric"
    PER_CHANNEL_AFFINE = "per_channel_affine"
    PER_CHANNEL_SYMMETRIC = "per_channel_symmetric"

    @property
    def is_symmetric(self) -> bool:
        return self in (QScheme.PER_TENSOR_SYMMETRIC, QScheme.PER_CHANNEL_SYMMETRIC)

    @property
    def is_per_channel(self) -> bool:
        return self in (QScheme.PER_CHANNEL_AFFINE, QScheme.PER_CHANNEL_SYMMETRIC)


per_tensor_affine = QScheme.PER_TENSOR_AFFINE
per_tensor_symmetric = QScheme.PER_TENSOR_SYMMETRIC
per_channel_affine = QScheme.PER_CHANNEL_AFFINE
per_channel_symmetric = QScheme.PER_CHANNEL_SYMMETRIC


def _validate_obs_cfg(op: str, quant_min: int, quant_max: int, eps: float) -> None:
    if int(quant_min) >= int(quant_max):
        raise _ffi.FireError(f"{op}: quant_min ({quant_min}) must be < quant_max ({quant_max})", code="INVALID_ARGUMENT")
    if not math.isfinite(eps) or eps <= 0.0:
        raise _ffi.FireError(f"{op}: eps ({eps}) must be finite and > 0", code="INVALID_ARGUMENT")


def fake_quantize_per_tensor_affine(
    input: Tensor, scale: float, zero_point: int, quant_min: int, quant_max: int
) -> Tensor:
    """Differentiable per-tensor affine fake quantization with Straight-Through Estimator (STE)."""
    return Tensor._from_handle(
        _ffi.get_lib().fire_fake_quantize_per_tensor(
            input.handle, float(scale), int(zero_point), int(quant_min), int(quant_max)
        )
    )


def fake_quantize_per_channel_affine(
    input: Tensor, scale: Tensor, zero_point: Tensor, axis: int, quant_min: int, quant_max: int
) -> Tensor:
    """Differentiable per-channel affine fake quantization with Straight-Through Estimator (STE)."""
    return Tensor._from_handle(
        _ffi.get_lib().fire_fake_quantize_per_channel(
            input.handle, scale.handle, zero_point.handle, int(axis), int(quant_min), int(quant_max)
        )
    )


def _native_minmax_qparams(x: Tensor, quant_min: int, quant_max: int, symmetric: bool, eps: float) -> tuple[float, int]:
    out_s, out_z = c_double(0.0), c_int32(0)
    _ffi.check_status(
        _ffi.get_lib().fire_minmax_observer_qparams(
            x.handle, int(quant_min), int(quant_max), int(bool(symmetric)), float(eps), byref(out_s), byref(out_z)
        )
    )
    return (float(out_s.value), int(out_z.value))


class MinMaxObserver(Module):
    """Per-tensor min/max PTQ/QAT observer backed by `fire_minmax_observer_qparams`."""

    def __init__(
        self,
        quant_min: int = 0,
        quant_max: int = 255,
        symmetric: bool = False,
        eps: float = 1e-7,
        *,
        qscheme: QScheme | str | None = None,
    ) -> None:
        if qscheme is not None:
            qs = QScheme(qscheme) if isinstance(qscheme, str) else qscheme
            symmetric = qs.is_symmetric
        _validate_obs_cfg("MinMaxObserver", quant_min, quant_max, eps)
        self.quant_min, self.quant_max = int(quant_min), int(quant_max)
        self.symmetric, self.eps = bool(symmetric), float(eps)
        self.qscheme = QScheme.PER_TENSOR_SYMMETRIC if self.symmetric else QScheme.PER_TENSOR_AFFINE
        self.min_val: float = float("inf")
        self.max_val: float = float("-inf")
        self._last_single: Tensor | None = None
        self._count: int = 0

    def reset(self) -> None:
        self.min_val, self.max_val = float("inf"), float("-inf")
        self._last_single, self._count = None, 0

    def observe(self, x: Tensor) -> Tensor:
        with memory.no_grad():
            xd = x.detach()
            if xd.numel > 0:
                flat = xd.to(device="cpu", dtype="f64").reshape(-1)
                cur_min = float(flat.min(0)[0].item())
                cur_max = float(flat.max(0)[0].item())
                self.min_val = min(self.min_val, cur_min)
                self.max_val = max(self.max_val, cur_max)
                self._count += 1
                self._last_single = xd if self._count == 1 else None
        return x

    def forward(self, x: Tensor) -> Tensor: return self.observe(x)

    def calculate_qparams(self) -> tuple[float, int]:
        if self._count == 0:
            return (1.0, max(self.quant_min, min(self.quant_max, 0)))
        if self._last_single is not None:
            return _native_minmax_qparams(self._last_single, self.quant_min, self.quant_max, self.symmetric, self.eps)
        bounds = tensor([self.min_val, self.max_val], dtype="f64", device="cpu")
        return _native_minmax_qparams(bounds, self.quant_min, self.quant_max, self.symmetric, self.eps)


class MovingAverageMinMaxObserver(MinMaxObserver):
    """Exponential moving-average min/max observer matching `torch.ao.quantization.MovingAverageMinMaxObserver`."""

    def __init__(
        self,
        averaging_constant: float = 0.01,
        quant_min: int = 0,
        quant_max: int = 255,
        symmetric: bool = False,
        eps: float = 1e-7,
        *,
        qscheme: QScheme | str | None = None,
    ) -> None:
        super().__init__(quant_min=quant_min, quant_max=quant_max, symmetric=symmetric, eps=eps, qscheme=qscheme)
        c = float(averaging_constant)
        if not math.isfinite(c) or c <= 0.0 or c > 1.0:
            raise _ffi.FireError(
                f"MovingAverageMinMaxObserver averaging_constant must be in (0, 1], got {averaging_constant}",
                code="INVALID_ARGUMENT",
            )
        self.averaging_constant = c

    def observe(self, x: Tensor) -> Tensor:
        with memory.no_grad():
            xd = x.detach()
            if xd.numel > 0:
                flat = xd.to(device="cpu", dtype="f64").reshape(-1)
                cur_min = float(flat.min(0)[0].item())
                cur_max = float(flat.max(0)[0].item())
                if self._count == 0:
                    self.min_val, self.max_val = cur_min, cur_max
                else:
                    c = self.averaging_constant
                    self.min_val = (1.0 - c) * self.min_val + c * cur_min
                    self.max_val = (1.0 - c) * self.max_val + c * cur_max
                self._count += 1
                self._last_single = None
        return x


class PerChannelMinMaxObserver(Module):
    """Per-channel min/max observer backed by `fire_per_channel_observer_qparams`."""

    def __init__(
        self,
        ch_axis: int = 0,
        quant_min: int = -128,
        quant_max: int = 127,
        symmetric: bool = True,
        eps: float = 1e-7,
        *,
        qscheme: QScheme | str | None = None,
    ) -> None:
        if qscheme is not None:
            qs = QScheme(qscheme) if isinstance(qscheme, str) else qscheme
            symmetric = qs.is_symmetric
        if int(ch_axis) < 0:
            raise _ffi.FireError(f"PerChannelMinMaxObserver ch_axis must be >= 0, got {ch_axis}", code="INVALID_ARGUMENT")
        _validate_obs_cfg("PerChannelMinMaxObserver", quant_min, quant_max, eps)
        self.ch_axis = int(ch_axis)
        self.quant_min, self.quant_max = int(quant_min), int(quant_max)
        self.symmetric, self.eps = bool(symmetric), float(eps)
        self.qscheme = QScheme.PER_CHANNEL_SYMMETRIC if self.symmetric else QScheme.PER_CHANNEL_AFFINE
        self._min_vals: Tensor | None = None
        self._max_vals: Tensor | None = None
        self._last_single: Tensor | None = None
        self._count: int = 0

    def reset(self) -> None:
        self._min_vals = self._max_vals = self._last_single = None
        self._count = 0

    def observe(self, x: Tensor) -> Tensor:
        with memory.no_grad():
            xd = x.detach()
            if xd.ndim == 0 or self.ch_axis >= xd.ndim:
                raise _ffi.FireError(
                    f"PerChannelMinMaxObserver ch_axis {self.ch_axis} out of range for shape {xd.shape}",
                    code="INVALID_ARGUMENT",
                )
            if xd.numel == 0:
                return x
            xc = xd.to(device="cpu", dtype="f64")
            if self.ch_axis != 0:
                xc = xc.movedim(self.ch_axis, 0)
            c = xc.shape[0]
            flat2d = xc.reshape([c, -1])
            c_min = flat2d.min(1)[0]
            c_max = flat2d.max(1)[0]
            if self._min_vals is None or self._max_vals is None:
                self._min_vals, self._max_vals = c_min, c_max
            else:
                self._min_vals = ops.minimum(self._min_vals, c_min)
                self._max_vals = ops.maximum(self._max_vals, c_max)
            self._count += 1
            self._last_single = xd if self._count == 1 else None
        return x

    def forward(self, x: Tensor) -> Tensor: return self.observe(x)

    def calculate_qparams(self) -> tuple[Tensor, Tensor]:
        if self._count == 0 or self._min_vals is None or self._max_vals is None:
            raise _ffi.FireError("PerChannelMinMaxObserver has not observed any tensors", code="INVALID_ARGUMENT")
        out_s, out_z = c_uint64(0), c_uint64(0)
        if self._last_single is not None:
            src, axis = self._last_single, self.ch_axis
        else:
            src, axis = ops.stack([self._min_vals, self._max_vals], dim=1), 0
        _ffi.check_status(
            _ffi.get_lib().fire_per_channel_observer_qparams(
                src.handle, axis, self.quant_min, self.quant_max, int(self.symmetric), self.eps,
                byref(out_s), byref(out_z),
            )
        )
        return (Tensor(int(out_s.value)), Tensor(int(out_z.value)))


class HistogramObserver(Module):
    """L2-error minimizing histogram PTQ observer backed by `fire_histogram_observer_qparams`."""

    def __init__(
        self,
        bins: int = 2048,
        quant_min: int = 0,
        quant_max: int = 255,
        symmetric: bool = False,
        eps: float = 1e-7,
        *,
        qscheme: QScheme | str | None = None,
    ) -> None:
        if qscheme is not None:
            qs = QScheme(qscheme) if isinstance(qscheme, str) else qscheme
            symmetric = qs.is_symmetric
        if int(bins) < 2:
            raise _ffi.FireError(f"HistogramObserver bins must be >= 2, got {bins}", code="INVALID_ARGUMENT")
        _validate_obs_cfg("HistogramObserver", quant_min, quant_max, eps)
        self.bins = int(bins)
        self.quant_min, self.quant_max = int(quant_min), int(quant_max)
        self.symmetric, self.eps = bool(symmetric), float(eps)
        self.qscheme = QScheme.PER_TENSOR_SYMMETRIC if self.symmetric else QScheme.PER_TENSOR_AFFINE
        self._batches: list[Tensor] = []

    def reset(self) -> None:
        self._batches.clear()

    def observe(self, x: Tensor) -> Tensor:
        with memory.no_grad():
            xd = x.detach()
            if xd.numel > 0:
                self._batches.append(xd if len(self._batches) == 0 else xd.reshape(-1))
        return x

    def forward(self, x: Tensor) -> Tensor: return self.observe(x)

    def calculate_qparams(self) -> tuple[float, int]:
        if not self._batches:
            return (1.0, max(self.quant_min, min(self.quant_max, 0)))
        src = (
            self._batches[0]
            if len(self._batches) == 1
            else ops.cat([b.to(device="cpu", dtype="f32").reshape(-1) for b in self._batches], dim=0)
        )
        out_s, out_z = c_double(0.0), c_int32(0)
        _ffi.check_status(
            _ffi.get_lib().fire_histogram_observer_qparams(
                src.handle, self.bins, self.quant_min, self.quant_max, int(self.symmetric), self.eps,
                byref(out_s), byref(out_z),
            )
        )
        return (float(out_s.value), int(out_z.value))


class FakeQuantize(Module):
    """QAT/PTQ fake-quantization module with pluggable observer and STE gradients."""

    def __init__(
        self,
        observer: Any = None,
        quant_min: int = 0,
        quant_max: int = 255,
        *,
        qscheme: QScheme | str = QScheme.PER_TENSOR_AFFINE,
        ch_axis: int = 0,
        symmetric: bool | None = None,
        eps: float = 1e-7,
    ) -> None:
        if isinstance(observer, (MinMaxObserver, MovingAverageMinMaxObserver, PerChannelMinMaxObserver, HistogramObserver)):
            obs = observer
        elif observer is None:
            qs = QScheme(qscheme) if isinstance(qscheme, str) else qscheme
            sym = qs.is_symmetric if symmetric is None else bool(symmetric)
            if qs.is_per_channel:
                obs = PerChannelMinMaxObserver(ch_axis=ch_axis, quant_min=quant_min, quant_max=quant_max, symmetric=sym, eps=eps)
            else:
                obs = MinMaxObserver(quant_min=quant_min, quant_max=quant_max, symmetric=sym, eps=eps)
        elif callable(observer):
            obs = observer()
        else:
            raise _ffi.FireError(f"Unsupported FakeQuantize observer {type(observer).__name__}", code="INVALID_ARGUMENT")
        self.activation_post_process = obs
        self.observer = obs
        self.qscheme: QScheme = obs.qscheme
        self.per_channel: bool = self.qscheme.is_per_channel
        self.ch_axis: int = getattr(obs, "ch_axis", 0)
        self.quant_min: int = obs.quant_min
        self.quant_max: int = obs.quant_max
        self.observer_enabled: bool = True
        self.fake_quant_enabled: bool = True
        self.scale: float | Tensor = 1.0
        self.zero_point: int | Tensor = max(self.quant_min, min(self.quant_max, 0))

    def enable_observer(self) -> None: self.observer_enabled = True
    def disable_observer(self) -> None: self.observer_enabled = False
    def enable_fake_quant(self) -> None: self.fake_quant_enabled = True
    def disable_fake_quant(self) -> None: self.fake_quant_enabled = False
    def calculate_qparams(self) -> tuple[Any, Any]: return self.observer.calculate_qparams()

    def set_qparams(self, scale: float | Tensor, zero_point: int | Tensor) -> None:
        self.scale, self.zero_point = scale, zero_point

    def forward(self, x: Tensor) -> Tensor:
        if self.observer_enabled:
            self.observer.observe(x.detach())
            self.scale, self.zero_point = self.observer.calculate_qparams()
        if not self.fake_quant_enabled:
            return x
        if self.per_channel:
            if not isinstance(self.scale, Tensor) or not isinstance(self.zero_point, Tensor):
                raise _ffi.FireError("Per-channel FakeQuantize requires calibrated Tensor scale/zero_point", code="INVALID_ARGUMENT")
            s = self.scale if self.scale.device == x.device else self.scale.to(device=x.device)
            z = self.zero_point if self.zero_point.device == x.device else self.zero_point.to(device=x.device)
            return fake_quantize_per_channel_affine(x, s, z, self.ch_axis, self.quant_min, self.quant_max)
        return fake_quantize_per_tensor_affine(x, float(self.scale), int(self.zero_point), self.quant_min, self.quant_max)


__all__ = [
    "QScheme", "per_tensor_affine", "per_tensor_symmetric", "per_channel_affine", "per_channel_symmetric",
    "fake_quantize_per_tensor_affine", "fake_quantize_per_channel_affine",
    "MinMaxObserver", "MovingAverageMinMaxObserver", "PerChannelMinMaxObserver", "HistogramObserver",
    "FakeQuantize",
]
