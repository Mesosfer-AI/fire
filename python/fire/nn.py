"""Neural network layers built on Fire tensors and native quantized inference kernels."""

from __future__ import annotations

import math
from typing import Any

from . import _ffi, ops
from .tensor import Tensor, ones, randn, tensor, zeros


class Module:
    """Base class for composable Fire neural network layers."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        params: list[tuple[str, Tensor]] = []
        for name, value in self.__dict__.items():
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(value, Tensor) and value.requires_grad:
                params.append((full, value))
            elif isinstance(value, Module):
                params.extend(value.named_parameters(prefix=full))
        return params

    def parameters(self) -> list[Tensor]:
        return [p for _, p in self.named_parameters()]


class Linear(Module):
    """Affine transformation `y = x @ weight.T + bias`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        scale = 1.0 / math.sqrt(max(1, in_features))
        w = randn([out_features, in_features], seed=seed, device=device) * tensor([scale], device=device)
        self.weight = w.detach().requires_grad_(True)
        self.bias: Tensor | None = (
            zeros([out_features], device=device, requires_grad=True) if bias else None
        )

    @classmethod
    def from_tensors(cls, weight: Tensor, bias: Tensor | None = None) -> Linear:
        obj = cls.__new__(cls)
        obj.weight = weight
        obj.bias = bias
        return obj

    def forward(self, x: Tensor) -> Tensor:
        shape = x.shape
        if len(shape) < 2:
            raise ValueError(f"Linear expects input rank >= 2, got shape {shape}")
        in_f = shape[-1]
        out_f = self.weight.shape[0]
        if len(shape) == 2:
            out = x @ self.weight.transpose(0, 1)
        else:
            batch_rows = 1
            for d in shape[:-1]:
                batch_rows *= d
            flat_out = x.reshape([batch_rows, in_f]) @ self.weight.transpose(0, 1)
            out = flat_out.reshape(list(shape[:-1]) + [out_f])
        if self.bias is not None:
            out = out + self.bias
        return out


class Int8Linear(Module):
    """Weight-only per-channel symmetric INT8 quantized linear layer (~4x weight memory reduction)."""

    __slots__ = ("_handle",)

    def __init__(self, handle: int) -> None:
        self._handle = _ffi.check_handle(handle)

    @classmethod
    def from_linear(cls, linear: Linear) -> Int8Linear:
        return cls.quantize(linear.weight, linear.bias)

    @classmethod
    def quantize(cls, weight: Tensor, bias: Tensor | None = None) -> Int8Linear:
        bh = 0 if bias is None else bias.handle
        return cls(_ffi.get_lib().fire_int8_linear_quantize(weight.handle, bh))

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_int8_linear_free(h)
            except Exception:
                pass

    @property
    def weight_bytes(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_int8_linear_weight_bytes(self._handle))

    def forward(self, x: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_int8_linear_forward(self._handle, x.handle))


class RMSNorm(Module):
    """Root Mean Square Layer Normalization over the trailing feature dimension."""

    def __init__(self, dim: int, eps: float = 1e-5, *, device: str = "cpu") -> None:
        self.weight = ones([dim], device=device, requires_grad=True)
        self.eps = float(eps)

    @classmethod
    def from_weight(cls, weight: Tensor, eps: float = 1e-5) -> RMSNorm:
        obj = cls.__new__(cls)
        obj.weight = weight
        obj.eps = float(eps)
        return obj

    def forward(self, x: Tensor) -> Tensor:
        return ops.rms_norm(x, self.weight, eps=self.eps)


class LayerNorm(Module):
    """Standard Layer Normalization over the trailing feature dimension."""

    def __init__(self, dim: int, eps: float = 1e-5, *, device: str = "cpu") -> None:
        self.weight = ones([dim], device=device, requires_grad=True)
        self.bias = zeros([dim], device=device, requires_grad=True)
        self.eps = float(eps)

    @classmethod
    def from_tensors(cls, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> LayerNorm:
        obj = cls.__new__(cls)
        obj.weight = weight
        obj.bias = bias
        obj.eps = float(eps)
        return obj

    def forward(self, x: Tensor) -> Tensor:
        return ops.layer_norm(x, self.weight, self.bias, eps=self.eps)


class Embedding(Module):
    """Token embedding lookup table backed by compact `I32` indexing."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        self.weight = randn([num_embeddings, embedding_dim], seed=seed, device=device, requires_grad=True)

    @classmethod
    def from_weight(cls, weight: Tensor) -> Embedding:
        obj = cls.__new__(cls)
        obj.weight = weight
        return obj

    def forward(self, indices: Tensor) -> Tensor:
        return ops.embedding(self.weight, indices)
