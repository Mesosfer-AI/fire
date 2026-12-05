"""Native Rust optimizers (`AdamW`, `AdamW8bit`, and `SGD`) exposed over FFI."""

from __future__ import annotations

from typing import Iterable

from . import _ffi
from .tensor import Tensor


class AdamW:
    """Decoupled FP32 AdamW optimizer matching PyTorch's `torch.optim.AdamW` update math."""

    __slots__ = ("_handle", "_params")

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self._params = list(params)
        arr, count = _ffi.handle_array([p.handle for p in self._params])
        self._handle = _ffi.check_handle(
            _ffi.get_lib().fire_adamw_new(
                arr, count, float(lr), float(betas[0]), float(betas[1]), float(eps), float(weight_decay)
            )
        )

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_adamw_free(h)
            except Exception:
                pass

    def step(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_adamw_step(self._handle))

    def zero_grad(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_adamw_zero_grad(self._handle))

    @property
    def state_bytes(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_adamw_state_bytes(self._handle))


class AdamW8bit:
    """Block-wise 8-bit quantized AdamW optimizer (~4x lower optimizer state memory)."""

    __slots__ = ("_handle", "_params")

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self._params = list(params)
        arr, count = _ffi.handle_array([p.handle for p in self._params])
        self._handle = _ffi.check_handle(
            _ffi.get_lib().fire_adamw8bit_new(
                arr, count, float(lr), float(betas[0]), float(betas[1]), float(eps), float(weight_decay)
            )
        )

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_adamw8bit_free(h)
            except Exception:
                pass

    def step(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_adamw8bit_step(self._handle))

    def zero_grad(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_adamw8bit_zero_grad(self._handle))

    @property
    def state_bytes(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_adamw8bit_state_bytes(self._handle))


class SGD:
    """Stochastic Gradient Descent with optional momentum and weight decay."""

    __slots__ = ("_handle", "_params")

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        self._params = list(params)
        arr, count = _ffi.handle_array([p.handle for p in self._params])
        self._handle = _ffi.check_handle(
            _ffi.get_lib().fire_sgd_new(arr, count, float(lr), float(momentum), float(weight_decay))
        )

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_sgd_free(h)
            except Exception:
                pass

    def step(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_sgd_step(self._handle))

    def zero_grad(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_sgd_zero_grad(self._handle))
