"""Dynamic post-training quantized linear and PEFT adapters (`LoRALinear`, `DoRALinear`)."""

from __future__ import annotations

import math
from typing import Any

from . import _ffi, memory
from ._quant_observers import _native_minmax_qparams, fake_quantize_per_tensor_affine
from .nn import Dropout, Int8Linear, Linear, Module
from .tensor import Generator, Tensor, zeros


def dynamic_quantized_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Functional dynamic post-training quantized linear projection."""
    bh = 0 if bias is None else bias.handle
    return Tensor._from_handle(_ffi.get_lib().fire_dynamic_quantized_linear_forward(x.handle, weight.handle, bh))


class DynamicQuantizedLinear(Module):
    """Dynamic post-training quantized linear layer matching `torch.ao.nn.quantized.dynamic.Linear`."""

    def __init__(self, weight: Tensor, bias: Tensor | None = None) -> None:
        if weight.ndim != 2:
            raise _ffi.FireError(f"DynamicQuantizedLinear weight must be 2D [out, in], got {weight.shape}", code="SHAPE_MISMATCH")
        self._weight = weight.detach().clone()
        self._bias = None if bias is None else bias.detach().clone()
        self._int8 = Int8Linear.quantize(self._weight, self._bias)
        self.out_features, self.in_features = int(self._weight.shape[0]), int(self._weight.shape[1])

    @classmethod
    def from_linear(cls, linear: Linear) -> DynamicQuantizedLinear:
        return cls(linear.weight, linear.bias)

    @classmethod
    def from_tensors(cls, weight: Tensor, bias: Tensor | None = None) -> DynamicQuantizedLinear:
        return cls(weight, bias)

    def weight_bytes(self) -> int: return int(self._int8.weight_bytes)

    def to(
        self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None
    ) -> DynamicQuantizedLinear:
        with memory.no_grad():
            self._weight = self._weight.detach().to(device_or_dtype, device=device, dtype=dtype)
            if self._bias is not None:
                self._bias = self._bias.detach().to(device_or_dtype, device=device, dtype=dtype)
            self._int8 = Int8Linear.quantize(self._weight, self._bias)
        return self

    def forward(self, x: Tensor) -> Tensor:
        if x.device == "meta":
            return self._int8(x)
        scale, zp = _native_minmax_qparams(x.detach(), 0, 255, False, 1e-7)
        x_fq = fake_quantize_per_tensor_affine(x, scale, zp, 0, 255)
        return self._int8(x_fq)


def _base_dims_and_device(base: Any) -> tuple[int, int, str, str]:
    if isinstance(base, Linear):
        return (int(base.weight.shape[1]), int(base.weight.shape[0]), base.weight.device, base.weight.dtype)
    if hasattr(base, "in_features") and hasattr(base, "out_features"):
        return (int(base.in_features), int(base.out_features), str(getattr(base, "device", "cpu")), "f32")
    if isinstance(base, Int8Linear):
        return (0, 0, "cpu", "f32")
    raise _ffi.FireError(
        f"LoRALinear base must be Linear, Int8Linear, Int4Linear, or Nf4Linear; got {type(base).__name__}",
        code="INVALID_ARGUMENT",
    )


class LoRALinear(Module):
    """Parameter-efficient LoRA adapter wrapping FP, Int8, Int4, or NF4 base linear layers."""

    def __init__(
        self,
        base: Any,
        rank: int = 8,
        alpha: float = 1.0,
        dropout: float = 0.0,
        *,
        r: int | None = None,
        seed: int = 0,
        in_features: int | None = None,
        out_features: int | None = None,
    ) -> None:
        eff_rank = int(rank if r is None else r)
        if eff_rank <= 0:
            raise _ffi.FireError(f"LoRALinear rank must be > 0, got {eff_rank}", code="INVALID_ARGUMENT")
        if not math.isfinite(alpha):
            raise _ffi.FireError(f"LoRALinear alpha must be finite, got {alpha}", code="INVALID_ARGUMENT")
        in_f, out_f, dev, dt = _base_dims_and_device(base)
        if in_features is not None:
            in_f = int(in_features)
        if out_features is not None:
            out_f = int(out_features)
        if in_f <= 0 or out_f <= 0:
            raise _ffi.FireError("LoRALinear requires positive in_features and out_features", code="INVALID_ARGUMENT")
        self._base: Any = (
            Linear.from_tensors(base.weight.detach(), None if base.bias is None else base.bias.detach())
            if isinstance(base, Linear) else base
        )
        self.rank, self.alpha = eff_rank, float(alpha)
        self.scaling: float = self.alpha / float(self.rank)
        self.in_features, self.out_features = in_f, out_f
        self._merged: bool = False
        self._dropout: Dropout | None = Dropout(dropout, seed=seed + 1) if dropout > 0.0 else None
        bound = 1.0 / math.sqrt(in_f)
        la = zeros([eff_rank, in_f], dtype=dt, device=dev)
        if dev != "meta":
            la.uniform_(-bound, bound, generator=Generator(seed))
        self.register_parameter("lora_a", la.detach().requires_grad_(True))
        self.register_parameter("lora_b", zeros([out_f, eff_rank], dtype=dt, device=dev, requires_grad=True))

    @classmethod
    def from_tensors(
        cls,
        base: Any,
        lora_a: Tensor,
        lora_b: Tensor,
        alpha: float = 1.0,
        dropout: float = 0.0,
        *,
        seed: int = 0,
    ) -> LoRALinear:
        if lora_a.ndim != 2 or lora_b.ndim != 2 or lora_a.shape[0] != lora_b.shape[1]:
            raise _ffi.FireError(
                f"LoRALinear invalid adapter shapes lora_a={lora_a.shape}, lora_b={lora_b.shape}",
                code="SHAPE_MISMATCH",
            )
        rank = int(lora_a.shape[0])
        if rank <= 0:
            raise _ffi.FireError(f"LoRALinear rank must be > 0, got {rank}", code="INVALID_ARGUMENT")
        if not math.isfinite(alpha):
            raise _ffi.FireError(f"LoRALinear alpha must be finite, got {alpha}", code="INVALID_ARGUMENT")
        obj = cls.__new__(cls)
        obj._base = (
            Linear.from_tensors(base.weight.detach(), None if base.bias is None else base.bias.detach())
            if isinstance(base, Linear) else base
        )
        obj.rank, obj.alpha = rank, float(alpha)
        obj.scaling = obj.alpha / float(obj.rank)
        obj.in_features, obj.out_features = int(lora_a.shape[1]), int(lora_b.shape[0])
        obj._merged = False
        obj._dropout = Dropout(dropout, seed=seed + 1) if dropout > 0.0 else None
        obj.register_parameter("lora_a", lora_a)
        obj.register_parameter("lora_b", lora_b)
        return obj

    @property
    def base(self) -> Any: return self._base
    @property
    def is_merged(self) -> bool: return self._merged

    def merge(self) -> None:
        if not isinstance(self._base, Linear):
            raise _ffi.FireError("LoRALinear.merge() is only supported on FP Linear base", code="INVALID_ARGUMENT")
        if self._merged:
            raise _ffi.FireError("LoRALinear weights are already merged", code="INVALID_ARGUMENT")
        with memory.no_grad():
            delta = (self.lora_b.detach() @ self.lora_a.detach()) * self.scaling
            self._base.weight.add_(delta.to(dtype=self._base.weight.dtype))
        self._merged = True

    def unmerge(self) -> None:
        if not isinstance(self._base, Linear):
            raise _ffi.FireError("LoRALinear.unmerge() is only supported on FP Linear base", code="INVALID_ARGUMENT")
        if not self._merged:
            raise _ffi.FireError("LoRALinear weights are not merged", code="INVALID_ARGUMENT")
        with memory.no_grad():
            delta = (self.lora_b.detach() @ self.lora_a.detach()) * self.scaling
            self._base.weight.add_(delta.to(dtype=self._base.weight.dtype), alpha=-1.0)
        self._merged = False

    def to(
        self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None
    ) -> LoRALinear:
        if hasattr(self._base, "to"):
            self._base.to(device_or_dtype, device=device, dtype=dtype)
        super().to(device_or_dtype, device=device, dtype=dtype)
        return self

    def forward(self, x: Tensor) -> Tensor:
        base_out = self._base(x)
        if self._merged:
            return base_out
        xd = self._dropout(x) if (self._dropout is not None and self.training) else x
        lora_out = (xd @ self.lora_a.transpose(0, 1)) @ self.lora_b.transpose(0, 1)
        return base_out + lora_out * self.scaling


class DoRALinear(Module):
    """Weight-Decomposed Low-Rank Adaptation (`DoRA`) layer backed by `fire_dora_linear_forward`."""

    def __init__(self, base: Linear, rank: int = 8, alpha: float = 1.0, *, r: int | None = None, seed: int = 0) -> None:
        eff_rank = int(rank if r is None else r)
        if eff_rank <= 0:
            raise _ffi.FireError(f"DoRALinear rank must be > 0, got {eff_rank}", code="INVALID_ARGUMENT")
        if not math.isfinite(alpha):
            raise _ffi.FireError(f"DoRALinear alpha must be finite, got {alpha}", code="INVALID_ARGUMENT")
        w = base.weight.detach()
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        self._weight: Tensor = w
        self._bias: Tensor | None = None if base.bias is None else base.bias.detach()
        self.rank, self.alpha = eff_rank, float(alpha)
        self.scaling: float = self.alpha / float(self.rank)
        self.in_features, self.out_features = in_f, out_f
        bound = 1.0 / math.sqrt(in_f)
        la = zeros([eff_rank, in_f], dtype=w.dtype, device=w.device)
        if w.device != "meta":
            la.uniform_(-bound, bound, generator=Generator(seed))
        self.register_parameter("lora_a", la.detach().requires_grad_(True))
        self.register_parameter("lora_b", zeros([out_f, eff_rank], dtype=w.dtype, device=w.device, requires_grad=True))
        self.register_parameter("magnitude", w.vector_norm(2.0, dim=[1]).detach().requires_grad_(True))

    @classmethod
    def from_linear(cls, linear: Linear, rank: int = 8, alpha: float = 1.0, *, seed: int = 0) -> DoRALinear:
        return cls(linear, rank=rank, alpha=alpha, seed=seed)

    @classmethod
    def from_tensors(
        cls,
        weight: Tensor,
        bias: Tensor | None,
        lora_a: Tensor,
        lora_b: Tensor,
        magnitude: Tensor,
        alpha: float = 1.0,
    ) -> DoRALinear:
        if weight.ndim != 2 or lora_a.ndim != 2 or lora_b.ndim != 2 or magnitude.ndim != 1:
            raise _ffi.FireError(
                f"DoRALinear invalid tensor ranks: weight={weight.shape}, lora_a={lora_a.shape}, lora_b={lora_b.shape}, magnitude={magnitude.shape}",
                code="SHAPE_MISMATCH",
            )
        out_f, in_f, rank = int(weight.shape[0]), int(weight.shape[1]), int(lora_a.shape[0])
        if rank <= 0:
            raise _ffi.FireError(f"DoRALinear rank must be > 0, got {rank}", code="INVALID_ARGUMENT")
        if lora_a.shape[1] != in_f or lora_b.shape != (out_f, rank) or magnitude.shape != (out_f,):
            raise _ffi.FireError(
                f"DoRALinear shape mismatch: weight={weight.shape}, lora_a={lora_a.shape}, lora_b={lora_b.shape}, magnitude={magnitude.shape}",
                code="SHAPE_MISMATCH",
            )
        if not math.isfinite(alpha):
            raise _ffi.FireError(f"DoRALinear alpha must be finite, got {alpha}", code="INVALID_ARGUMENT")
        obj = cls.__new__(cls)
        obj._weight = weight.detach()
        obj._bias = None if bias is None else bias.detach()
        obj.out_features, obj.in_features = out_f, in_f
        obj.rank, obj.alpha = rank, float(alpha)
        obj.scaling = obj.alpha / float(obj.rank)
        obj.register_parameter("lora_a", lora_a)
        obj.register_parameter("lora_b", lora_b)
        obj.register_parameter("magnitude", magnitude)
        return obj

    @property
    def weight(self) -> Tensor: return self._weight
    @property
    def bias(self) -> Tensor | None: return self._bias

    def to(
        self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None
    ) -> DoRALinear:
        with memory.no_grad():
            self._weight = self._weight.detach().to(device_or_dtype, device=device, dtype=dtype)
            if self._bias is not None:
                self._bias = self._bias.detach().to(device_or_dtype, device=device, dtype=dtype)
        super().to(device_or_dtype, device=device, dtype=dtype)
        return self

    def effective_weight(self) -> Tensor:
        w_dir = self._weight + (self.lora_b @ self.lora_a) * self.scaling
        norms = w_dir.vector_norm(2.0, dim=[1], keepdim=True).clamp(min=1e-12)
        return self.magnitude.unsqueeze(1) * (w_dir / norms)

    def forward(self, x: Tensor) -> Tensor:
        bh = 0 if self._bias is None else self._bias.handle
        return Tensor._from_handle(
            _ffi.get_lib().fire_dora_linear_forward(
                x.handle, self._weight.handle, bh,
                self.lora_a.handle, self.lora_b.handle, self.magnitude.handle, float(self.alpha),
            )
        )


__all__ = ["dynamic_quantized_linear", "DynamicQuantizedLinear", "LoRALinear", "DoRALinear"]
