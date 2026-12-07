"""Automatic Mixed Precision (`autocast`, `custom_fwd`, `custom_bwd`) and dynamic loss scaling (`GradScaler`)."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from ctypes import byref, c_double
import functools
import threading
from typing import Any, Callable, Iterator

from . import _ffi, types_surface
from .optim import AdamW, Muon, SGD
from .tensor import Tensor

_AUTOCAST_TLS = threading.local()
_FLOAT_DTYPES: frozenset[str] = frozenset({"f32", "f64", "f16", "bf16", "f8e4m3fn", "f8e5m2"})


def _autocast_stack() -> list[tuple[str, types_surface.dtype, bool]]:
    stack: list[tuple[str, types_surface.dtype, bool]] | None = getattr(_AUTOCAST_TLS, "stack", None)
    if stack is None:
        stack = []
        _AUTOCAST_TLS.stack = stack
    return stack


def _canon_device_type(device_type: str) -> str:
    _ = _ffi.parse_device(device_type)
    return types_surface.normalize_device(device_type).type


def is_autocast_enabled(device_type: str | None = None) -> bool:
    """Returns `True` when thread-local AMP autocast is currently active (filtered by `device_type` if given)."""
    if device_type is not None:
        canon = _canon_device_type(device_type)
        for dev, _, en in reversed(_autocast_stack()):
            if dev == canon:
                return en
        return False
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_autocast_is_enabled()))


def get_autocast_dtype(device_type: str = "cpu") -> types_surface.dtype:
    """Returns the current thread-local AMP autocast target dtype for `device_type` (defaults to `fire.bfloat16`)."""
    canon = _canon_device_type(device_type)
    for dev, dt, _ in reversed(_autocast_stack()):
        if dev == canon:
            return dt
    return types_surface.bfloat16


@contextmanager
def autocast(device_type: str = "cpu", dtype: str = "bf16", enabled: bool = True) -> Iterator[None]:
    """Context manager enabling mixed-precision autocast with target `dtype` (`bf16`, `f16`, or `f32`)."""
    canon_dev = _canon_device_type(device_type)
    dt_code = _ffi.parse_dtype(str(dtype))
    canon_dt = types_surface.normalize_dtype(_ffi.CODE_TO_DTYPE[dt_code])
    en = bool(enabled)
    _ffi.check_status(_ffi.get_lib().fire_autocast_enter(dt_code, int(en)))
    stack = _autocast_stack()
    stack.append((canon_dev, canon_dt, en))
    try:
        yield
    finally:
        if stack:
            stack.pop()
        _ffi.check_status(_ffi.get_lib().fire_autocast_exit())


def _cast_floating_value(value: Any, target_dtype: types_surface.dtype) -> Any:
    if isinstance(value, Tensor):
        dt = str(value.dtype)
        if dt in _FLOAT_DTYPES and dt != str(target_dtype):
            return value.to(dtype=str(target_dtype))
        return value
    if isinstance(value, (str, bytes, bytearray)):
        return value
    if isinstance(value, Mapping):
        return {k: _cast_floating_value(v, target_dtype) for k, v in value.items()}
    if isinstance(value, tuple):
        items = (_cast_floating_value(v, target_dtype) for v in value)
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_cast_floating_value(v, target_dtype) for v in value]
    return value


def custom_fwd(
    fwd: Callable[..., Any] | staticmethod[Any, Any] | None = None,
    *,
    device_type: str = "cpu",
    cast_inputs: Any = None,
) -> Any:
    """Decorator for `Function.forward` matching `torch.amp.custom_fwd`."""
    if not isinstance(device_type, str):
        raise ValueError(f"Expected `device_type` of type `str`, got `{type(device_type).__name__}`")
    canon_dev = _canon_device_type(device_type)
    target_dtype: types_surface.dtype | None = (
        None if cast_inputs is None else types_surface.normalize_dtype(cast_inputs)
    )
    if fwd is None:
        return functools.partial(custom_fwd, device_type=device_type, cast_inputs=cast_inputs)

    is_static = isinstance(fwd, staticmethod)
    fn: Callable[..., Any] = fwd.__func__ if is_static else fwd

    @functools.wraps(fn)
    def decorate_fwd(*args: Any, **kwargs: Any) -> Any:
        ctx = args[0]
        was_enabled = is_autocast_enabled(canon_dev)
        active_dtype = get_autocast_dtype(canon_dev)
        ctx._autocast_dtype = active_dtype
        ctx._dtype = active_dtype
        ctx._autocast_device_type = canon_dev
        ctx._amp_orig_input_dtypes = (
            tuple(str(a.dtype) if isinstance(a, Tensor) else None for a in args[1:]) if was_enabled else None
        )
        if target_dtype is None:
            ctx._fwd_used_autocast = was_enabled
            return fn(*args, **kwargs)
        ctx._fwd_used_autocast = False
        if was_enabled:
            cast_args = (ctx, *(_cast_floating_value(a, target_dtype) for a in args[1:]))
            cast_kwargs = _cast_floating_value(kwargs, target_dtype)
            with autocast(device_type=canon_dev, dtype=str(active_dtype), enabled=False):
                return fn(*cast_args, **cast_kwargs)
        return fn(*args, **kwargs)

    return staticmethod(decorate_fwd) if is_static else decorate_fwd


def _cast_grad_to_orig(g: Any, orig_dt: str | None) -> Any:
    if isinstance(g, Tensor) and orig_dt is not None and orig_dt in _FLOAT_DTYPES:
        cur = str(g.dtype)
        if cur in _FLOAT_DTYPES and cur != orig_dt:
            return g.to(dtype=orig_dt)
    return g


def custom_bwd(
    bwd: Callable[..., Any] | staticmethod[Any, Any] | None = None,
    *,
    device_type: str = "cpu",
) -> Any:
    """Decorator for `Function.backward` restoring the saved autocast state from `custom_fwd`."""
    if not isinstance(device_type, str):
        raise ValueError(f"Expected `device_type` of type `str`, got `{type(device_type).__name__}`")
    canon_dev = _canon_device_type(device_type)
    if bwd is None:
        return functools.partial(custom_bwd, device_type=device_type)

    is_static = isinstance(bwd, staticmethod)
    fn: Callable[..., Any] = bwd.__func__ if is_static else bwd

    @functools.wraps(fn)
    def decorate_bwd(*args: Any, **kwargs: Any) -> Any:
        ctx = args[0]
        used = bool(getattr(ctx, "_fwd_used_autocast", False))
        dt = getattr(ctx, "_autocast_dtype", getattr(ctx, "_dtype", types_surface.bfloat16))
        dev = getattr(ctx, "_autocast_device_type", canon_dev)
        with autocast(device_type=dev, dtype=str(dt), enabled=used):
            res = fn(*args, **kwargs)
        orig_dtypes = getattr(ctx, "_amp_orig_input_dtypes", None)
        if orig_dtypes:
            if isinstance(res, tuple):
                return tuple(_cast_grad_to_orig(g, orig_dtypes[i] if i < len(orig_dtypes) else None) for i, g in enumerate(res))
            if len(orig_dtypes) == 1:
                return _cast_grad_to_orig(res, orig_dtypes[0])
        return res

    return staticmethod(decorate_bwd) if is_static else decorate_bwd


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


__all__ = [
    "autocast", "is_autocast_enabled", "get_autocast_dtype",
    "custom_fwd", "custom_bwd", "GradScaler",
]
