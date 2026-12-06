"""Low-bit quantization (`Int4Linear`, `Nf4Linear`), PTQ/QAT observers, `FakeQuantize`, and PEFT (`LoRA`/`DoRA`)."""

from __future__ import annotations

from . import _ffi
from ._quant_observers import (
    FakeQuantize,
    HistogramObserver,
    MinMaxObserver,
    MovingAverageMinMaxObserver,
    PerChannelMinMaxObserver,
    QScheme,
    fake_quantize_per_channel_affine,
    fake_quantize_per_tensor_affine,
    per_channel_affine,
    per_channel_symmetric,
    per_tensor_affine,
    per_tensor_symmetric,
)
from ._quant_peft import DoRALinear, DynamicQuantizedLinear, LoRALinear, dynamic_quantized_linear
from .nn import Linear, Module
from .tensor import Tensor


def _check_size(val: int, name: str) -> int:
    if isinstance(val, bool) or int(val) < 0 or int(val) > _ffi._MAX_SIZE_T:
        raise _ffi.FireError(f"{name} must be a non-negative integer, got {val}", code="INVALID_ARGUMENT")
    return int(val)


def int4_dequant(
    w_packed: Tensor,
    scales: Tensor,
    zeros_t: Tensor | None,
    out_features: int,
    in_features: int,
    group_size: int,
    *,
    dtype: str = "f32",
) -> Tensor:
    """Dequantizes packed INT4 weights `[out_features, ceil(in_features/2)]` into floating-point."""
    zh = 0 if zeros_t is None else zeros_t.handle
    of, inf, gs = _check_size(out_features, "out_features"), _check_size(in_features, "in_features"), _check_size(group_size, "group_size")
    return Tensor._from_handle(
        _ffi.get_lib().fire_int4_dequant(w_packed.handle, scales.handle, zh, of, inf, gs, _ffi.parse_dtype(dtype))
    )


def int4_linear(
    x: Tensor,
    w_packed: Tensor,
    scales: Tensor,
    zeros_t: Tensor | None,
    bias: Tensor | None,
    out_features: int,
    in_features: int,
    group_size: int,
) -> Tensor:
    """Fused INT4 dequantized linear projection `x @ W_hat.T + bias`."""
    zh = 0 if zeros_t is None else zeros_t.handle
    bh = 0 if bias is None else bias.handle
    of, inf, gs = _check_size(out_features, "out_features"), _check_size(in_features, "in_features"), _check_size(group_size, "group_size")
    return Tensor._from_handle(
        _ffi.get_lib().fire_int4_linear(x.handle, w_packed.handle, scales.handle, zh, bh, of, inf, gs)
    )


def nf4_dequant(
    w_packed: Tensor,
    absmax: Tensor,
    dq_scales: Tensor | None,
    out_features: int,
    in_features: int,
    block_size: int,
    dq_block_size: int = 0,
    *,
    dtype: str = "f32",
) -> Tensor:
    """Dequantizes QLoRA NF4 packed weights (with optional double quantization) into floating-point."""
    dqh = 0 if dq_scales is None else dq_scales.handle
    of, inf = _check_size(out_features, "out_features"), _check_size(in_features, "in_features")
    bs, dqbs = _check_size(block_size, "block_size"), _check_size(dq_block_size, "dq_block_size")
    return Tensor._from_handle(
        _ffi.get_lib().fire_nf4_dequant(w_packed.handle, absmax.handle, dqh, of, inf, bs, dqbs, _ffi.parse_dtype(dtype))
    )


def nf4_linear(
    x: Tensor,
    w_packed: Tensor,
    absmax: Tensor,
    dq_scales: Tensor | None,
    bias: Tensor | None,
    out_features: int,
    in_features: int,
    block_size: int,
    dq_block_size: int = 0,
) -> Tensor:
    """Fused QLoRA NF4 linear projection `x @ W_hat.T + bias`."""
    dqh = 0 if dq_scales is None else dq_scales.handle
    bh = 0 if bias is None else bias.handle
    of, inf = _check_size(out_features, "out_features"), _check_size(in_features, "in_features")
    bs, dqbs = _check_size(block_size, "block_size"), _check_size(dq_block_size, "dq_block_size")
    return Tensor._from_handle(
        _ffi.get_lib().fire_nf4_linear(x.handle, w_packed.handle, absmax.handle, dqh, bh, of, inf, bs, dqbs)
    )


class Int4Linear(Module):
    """Group-wise packed 4-bit integer quantized linear layer (~8x weight memory reduction)."""

    def __init__(
        self,
        handle: int,
        *,
        in_features: int = 0,
        out_features: int = 0,
        group_size: int = 4,
        symmetric: bool = True,
        device: str = "cpu",
    ) -> None:
        self._handle = _ffi.check_handle(handle)
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.group_size, self.symmetric, self.device = int(group_size), bool(symmetric), str(device)

    @classmethod
    def from_tensors(
        cls, weight: Tensor, bias: Tensor | None = None, group_size: int = 4, symmetric: bool = True
    ) -> Int4Linear:
        gs = _check_size(group_size, "group_size")
        if gs <= 0:
            raise _ffi.FireError(f"Int4Linear group_size must be > 0, got {gs}", code="INVALID_ARGUMENT")
        bh = 0 if bias is None else bias.handle
        h = _ffi.get_lib().fire_int4_linear_create(weight.handle, bh, gs, int(bool(symmetric)))
        out_f = weight.shape[0] if weight.ndim == 2 else 0
        in_f = weight.shape[1] if weight.ndim == 2 else 0
        return cls(h, in_features=in_f, out_features=out_f, group_size=gs, symmetric=symmetric, device=weight.device)

    quantize_from_tensors = from_tensors

    @classmethod
    def quantize_from_linear(cls, linear: Linear, group_size: int = 4, symmetric: bool = True) -> Int4Linear:
        return cls.from_tensors(linear.weight, linear.bias, group_size=group_size, symmetric=symmetric)

    from_linear = quantize_from_linear

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_int4_linear_free(h)
            except Exception:
                pass

    def weight_bytes(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_int4_linear_weight_bytes(self._handle))

    def dequantize_weight(self, dtype: str = "f32") -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_int4_linear_dequantize(self._handle, _ffi.parse_dtype(dtype)))

    def to(
        self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None
    ) -> Int4Linear:
        _ = dtype
        target = device
        if device_or_dtype is not None:
            key = str(device_or_dtype).strip().lower()
            if key not in _ffi.DTYPE_TO_CODE:
                if target is not None:
                    raise _ffi.FireError("Duplicate device argument in to()", code="INVALID_ARGUMENT")
                target = device_or_dtype
        if target is None:
            return self
        dev_code = _ffi.parse_device(target)
        new_h = _ffi.check_handle(_ffi.get_lib().fire_int4_linear_to_device(self._handle, dev_code))
        old_h = self._handle
        self._handle = new_h
        self.device = _ffi.CODE_TO_DEVICE[dev_code]
        if old_h:
            _ffi.get_lib().fire_int4_linear_free(old_h)
        return self

    def forward(self, x: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_int4_linear_forward(self._handle, x.handle))


class Nf4Linear(Module):
    """QLoRA 4-bit NormalFloat quantized linear layer with optional double quantization."""

    def __init__(
        self,
        handle: int,
        *,
        in_features: int = 0,
        out_features: int = 0,
        block_size: int = 64,
        double_quant: bool = False,
        dq_block_size: int = 256,
        device: str = "cpu",
    ) -> None:
        self._handle = _ffi.check_handle(handle)
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.block_size, self.double_quant = int(block_size), bool(double_quant)
        self.dq_block_size, self.device = int(dq_block_size), str(device)

    @classmethod
    def from_tensors(
        cls,
        weight: Tensor,
        bias: Tensor | None = None,
        block_size: int = 64,
        double_quant: bool = False,
        dq_block_size: int = 256,
    ) -> Nf4Linear:
        bs, dqbs = _check_size(block_size, "block_size"), _check_size(dq_block_size, "dq_block_size")
        if bs <= 0:
            raise _ffi.FireError(f"Nf4Linear block_size must be > 0, got {bs}", code="INVALID_ARGUMENT")
        if double_quant and dqbs <= 0:
            raise _ffi.FireError(f"Nf4Linear dq_block_size must be > 0, got {dqbs}", code="INVALID_ARGUMENT")
        bh = 0 if bias is None else bias.handle
        h = _ffi.get_lib().fire_nf4_linear_create(weight.handle, bh, bs, int(bool(double_quant)), dqbs)
        out_f = weight.shape[0] if weight.ndim == 2 else 0
        in_f = weight.shape[1] if weight.ndim == 2 else 0
        return cls(
            h, in_features=in_f, out_features=out_f,
            block_size=bs, double_quant=double_quant, dq_block_size=dqbs, device=weight.device,
        )

    quantize_from_tensors = from_tensors

    @classmethod
    def quantize_from_linear(
        cls, linear: Linear, block_size: int = 64, double_quant: bool = False, dq_block_size: int = 256
    ) -> Nf4Linear:
        return cls.from_tensors(
            linear.weight, linear.bias, block_size=block_size,
            double_quant=double_quant, dq_block_size=dq_block_size,
        )

    from_linear = quantize_from_linear

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_nf4_linear_free(h)
            except Exception:
                pass

    def weight_bytes(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_nf4_linear_weight_bytes(self._handle))

    def dequantize_weight(self, dtype: str = "f32") -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_nf4_linear_dequantize(self._handle, _ffi.parse_dtype(dtype)))

    def to(
        self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None
    ) -> Nf4Linear:
        _ = dtype
        target = device
        if device_or_dtype is not None:
            key = str(device_or_dtype).strip().lower()
            if key not in _ffi.DTYPE_TO_CODE:
                if target is not None:
                    raise _ffi.FireError("Duplicate device argument in to()", code="INVALID_ARGUMENT")
                target = device_or_dtype
        if target is None:
            return self
        dev_code = _ffi.parse_device(target)
        new_h = _ffi.check_handle(_ffi.get_lib().fire_nf4_linear_to_device(self._handle, dev_code))
        old_h = self._handle
        self._handle = new_h
        self.device = _ffi.CODE_TO_DEVICE[dev_code]
        if old_h:
            _ffi.get_lib().fire_nf4_linear_free(old_h)
        return self

    def forward(self, x: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_nf4_linear_forward(self._handle, x.handle))


__all__ = [
    "QScheme", "per_tensor_affine", "per_tensor_symmetric", "per_channel_affine", "per_channel_symmetric",
    "fake_quantize_per_tensor_affine", "fake_quantize_per_channel_affine",
    "int4_dequant", "int4_linear", "nf4_dequant", "nf4_linear", "dynamic_quantized_linear",
    "Int4Linear", "Nf4Linear",
    "MinMaxObserver", "MovingAverageMinMaxObserver", "PerChannelMinMaxObserver", "HistogramObserver",
    "FakeQuantize", "DynamicQuantizedLinear", "LoRALinear", "DoRALinear",
]
