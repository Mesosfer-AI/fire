"""Automatic Mixed Precision (`autocast`) and dynamic loss scaling (`GradScaler`)."""

from __future__ import annotations

from contextlib import contextmanager
from ctypes import byref, c_double
from typing import Iterator

from . import _ffi
from .optim import AdamW, Muon, SGD
from .tensor import Tensor


def is_autocast_enabled() -> bool:
    """Returns `True` when thread-local AMP autocast is currently active."""
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_autocast_is_enabled()))


@contextmanager
def autocast(device_type: str = "cpu", dtype: str = "bf16", enabled: bool = True) -> Iterator[None]:
    """Context manager enabling mixed-precision autocast with target `dtype` (`bf16` or `f16`)."""
    _ = _ffi.parse_device(device_type)
    dt_code = _ffi.parse_dtype(dtype)
    _ffi.check_status(_ffi.get_lib().fire_autocast_enter(dt_code, int(bool(enabled))))
    try:
        yield
    finally:
        _ffi.check_status(_ffi.get_lib().fire_autocast_exit())


class GradScaler:
    """Dynamic loss scaler for mixed-precision training matching `torch.amp.GradScaler`."""

    __slots__ = ("_handle", "_enabled")

    def __init__(
        self,
        device: str = "cpu",
        *,
        init_scale: float = 65536.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        enabled: bool = True,
    ) -> None:
        _ = _ffi.parse_device(device)
        if growth_interval < 1:
            raise _ffi.FireError("GradScaler growth_interval must be >= 1", code="INVALID_ARGUMENT")
        self._enabled = bool(enabled)
        self._handle = _ffi.check_handle(
            _ffi.get_lib().fire_grad_scaler_new(
                float(init_scale), float(growth_factor), float(backoff_factor), int(growth_interval), int(self._enabled)
            )
        )

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_grad_scaler_free(h)
            except Exception:
                pass

    def is_enabled(self) -> bool:
        return self._enabled

    def get_scale(self) -> float:
        out = c_double(0.0)
        _ffi.check_status(_ffi.get_lib().fire_grad_scaler_get_scale(self._handle, byref(out)))
        return float(out.value)

    def scale(self, loss: Tensor) -> Tensor:
        """Multiplies scalar `loss` by the current dynamic scale factor."""
        return Tensor._from_handle(_ffi.get_lib().fire_grad_scaler_scale(self._handle, loss.handle))

    def unscale_(self, optimizer: AdamW | SGD | Muon) -> None:
        """Unscales gradients across all parameter groups of `optimizer` in place."""
        if not isinstance(optimizer, (AdamW, SGD, Muon)):
            raise _ffi.FireError(
                f"GradScaler.unscale_ unsupported optimizer type '{type(optimizer).__name__}'",
                code="INVALID_ARGUMENT",
            )
        arr, count = _ffi.handle_array([p.handle for p in optimizer.params])
        _ffi.check_nonneg(_ffi.get_lib().fire_grad_scaler_unscale_grads(self._handle, arr, count))

    def step(self, optimizer: AdamW | SGD | Muon) -> bool:
        """Unscales gradients, checks for inf/nan, and steps every group in `optimizer` if finite.

        Returns `True` when the optimizer stepped, or `False` if skipped due to overflow.
        """
        if not isinstance(optimizer, (AdamW, SGD, Muon)):
            raise _ffi.FireError(
                f"GradScaler.step unsupported optimizer type '{type(optimizer).__name__}'",
                code="INVALID_ARGUMENT",
            )
        lib = _ffi.get_lib()
        arr, count = _ffi.handle_array([p.handle for p in optimizer.params])
        found_inf = _ffi.check_nonneg(lib.fire_grad_scaler_unscale_grads(self._handle, arr, count))
        if found_inf != 0 or _ffi.check_nonneg(lib.fire_grad_scaler_found_inf(self._handle)) != 0:
            return False
        step_fn = getattr(lib, optimizer._step_fn)
        for h in optimizer._handles:
            _ffi.check_status(step_fn(h))
        return True

    def update(self) -> None:
        """Updates the dynamic scale factor based on whether the last step encountered inf/nan."""
        _ffi.check_status(_ffi.get_lib().fire_grad_scaler_update(self._handle))


__all__ = ["autocast", "is_autocast_enabled", "GradScaler"]
