"""Automatic Mixed Precision (`autocast`, `custom_fwd`, `custom_bwd`) and dynamic loss scaling (`GradScaler`)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from ctypes import byref, c_double, c_size_t, c_uint8
import functools
import math
import threading
from typing import Any, Callable, Iterator

from . import _ffi, types_surface
from .optim import AdamW, _GroupedOptimizer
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


def _extract_optimizer_params(optimizer: Any) -> list[Tensor]:
    if isinstance(optimizer, _GroupedOptimizer):
        return optimizer.params
    groups = getattr(optimizer, "param_groups", None)
    if groups is not None:
        params: list[Tensor] = []
        for g in groups:
            if not isinstance(g, Mapping) or "params" not in g:
                raise _ffi.FireError("GradScaler expected each param_group to be a mapping with 'params'", code="INVALID_ARGUMENT")
            params.extend(g["params"])
        return params
    raw_params = getattr(optimizer, "params", None)
    if raw_params is not None:
        return list(raw_params)
    raise _ffi.FireError(f"GradScaler unsupported optimizer type '{type(optimizer).__name__}'", code="INVALID_ARGUMENT")


def _is_deferrable_cuda_f32(p: Tensor, deferred_ids: set[int]) -> bool:
    return id(p) in deferred_ids and p.grad is not None and str(p.grad.dtype) == "f32" and str(p.grad.device).startswith("cuda")


def _build_deferred_flags(params: list[Tensor], deferred_ids: set[int]) -> tuple[Any, bool]:
    if not deferred_ids or not params:
        return (None, False)
    flags = [1 if _is_deferrable_cuda_f32(p, deferred_ids) else 0 for p in params]
    return ((c_uint8 * len(flags))(*flags), any(flags))


def _adamw_deferred_plan(optimizer: AdamW, deferred_ids: set[int]) -> tuple[list[Tensor], Any, set[int]]:
    params, flags, deferred_handles = [], [], set()
    for h, g in zip(optimizer._handles, optimizer._param_groups):
        g_params = list(g["params"])
        active = [p for p in g_params if p.grad is not None]
        defer_group = bool(deferred_ids and active and all(_is_deferrable_cuda_f32(p, deferred_ids) for p in active))
        if defer_group: deferred_handles.add(h)
        params.extend(g_params)
        flags.extend((1 if defer_group else 0) for _ in g_params)
    return (params, ((c_uint8 * len(flags))(*flags) if deferred_handles else None), deferred_handles)


def _check_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise _ffi.FireError(f"GradScaler '{name}' must be a finite number, got {val!r}", code="INVALID_ARGUMENT")
    return float(val)


def _read_scaler_state(handle: int) -> tuple[float, float, float, int, int]:
    floats, counts = (c_double * 3)(), (c_size_t * 2)()
    _ffi.check_status(_ffi.get_lib().fire_grad_scaler_get_state(handle, floats, counts))
    return (float(floats[0]), float(floats[1]), float(floats[2]), int(counts[0]), int(counts[1]))


def _write_scaler_state(handle: int, scale: Any, gf: Any, bf: Any, gi: Any, gt: Any) -> None:
    s_v, gf_v, bf_v = _check_float(scale, "scale"), _check_float(gf, "growth_factor"), _check_float(bf, "backoff_factor")
    gi_v, gt_v = _ffi.check_size_t(gi, "growth_interval"), _ffi.check_size_t(gt, "_growth_tracker")
    _ffi.check_status(_ffi.get_lib().fire_grad_scaler_set_state(handle, s_v, gf_v, bf_v, gi_v, gt_v))


class _ScalerBase:
    """Shared handle lifecycle and deferred-unscale state for `GradScaler` and `DynamicScaler`."""

    __slots__ = ("_handle", "_enabled", "_deferred_ids", "_grad_scale")

    def _init_native(self, init_scale: float, growth_factor: float, backoff_factor: float, growth_interval: int, enabled: bool) -> None:
        if growth_interval < 1:
            raise _ffi.FireError("GradScaler growth_interval must be >= 1", code="INVALID_ARGUMENT")
        self._enabled, self._deferred_ids, self._grad_scale = bool(enabled), set(), 1.0
        self._handle = _ffi.check_handle(
            _ffi.get_lib().fire_grad_scaler_new(
                float(init_scale), float(growth_factor), float(backoff_factor), int(growth_interval), int(self._enabled)
            )
        )

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try: _ffi.get_lib().fire_grad_scaler_free(h)
            except Exception: pass

    @property
    def grad_scale(self) -> float: return self._grad_scale

    def enable_deferred(self, param_ids: Iterable[int]) -> None:
        """Marks CUDA FP32 parameters to check read-only during unscale and scale inside deferred optimizers."""
        self._deferred_ids = {int(pid) for pid in param_ids}

    def _query_scale(self) -> float:
        out = c_double(0.0)
        _ffi.check_status(_ffi.get_lib().fire_grad_scaler_get_scale(self._handle, byref(out)))
        return float(out.value)

    def _unscale_params(self, params: list[Tensor], require_scale_called: int, flags_override: Any = False) -> tuple[int, float, bool]:
        arr, count = _ffi.handle_array([p.handle for p in params])
        flags_arr, has_deferred = _build_deferred_flags(params, self._deferred_ids) if flags_override is False else (flags_override, flags_override is not None)
        out_gs = c_double(1.0)
        found_inf = _ffi.check_nonneg(
            _ffi.get_lib().fire_grad_scaler_unscale_grads_ext(self._handle, arr, flags_arr, count, require_scale_called, byref(out_gs))
        )
        return (found_inf, float(out_gs.value), has_deferred)


class GradScaler(_ScalerBase):
    """Dynamic loss scaler for mixed-precision training matching `torch.amp.GradScaler`."""

    __slots__ = ("_deferred_handles", "_has_deferred_step")

    def __init__(
        self, device: str = "cpu", *, init_scale: float = 65536.0, growth_factor: float = 2.0,
        backoff_factor: float = 0.5, growth_interval: int = 2000, enabled: bool = True,
    ) -> None:
        _ = _ffi.parse_device(device)
        self._deferred_handles: dict[int, float] = {}
        self._has_deferred_step: bool = False
        self._init_native(init_scale, growth_factor, backoff_factor, growth_interval, enabled)

    def is_enabled(self) -> bool: return self._enabled
    def get_scale(self) -> float: return self._query_scale()

    def state_dict(self) -> dict[str, Any]:
        s, gf, bf, gi, gt = _read_scaler_state(self._handle)
        return {"scale": s, "growth_factor": gf, "backoff_factor": bf, "growth_interval": gi, "_growth_tracker": gt}

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        if not isinstance(state_dict, Mapping):
            raise _ffi.FireError("GradScaler.load_state_dict expects a mapping", code="INVALID_ARGUMENT")
        self._grad_scale = 1.0
        self._deferred_handles.clear()
        self._has_deferred_step = False
        if not self._enabled and not state_dict: return
        missing = [k for k in ("scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker") if k not in state_dict]
        if missing: raise _ffi.FireError(f"GradScaler.load_state_dict missing keys: {missing}", code="INVALID_ARGUMENT")
        _write_scaler_state(self._handle, state_dict["scale"], state_dict["growth_factor"], state_dict["backoff_factor"], state_dict["growth_interval"], state_dict["_growth_tracker"])

    def scale(self, loss: Tensor) -> Tensor:
        """Multiplies scalar `loss` by the current dynamic scale factor."""
        self._grad_scale = 1.0
        self._deferred_handles.clear()
        self._has_deferred_step = False
        return Tensor._from_handle(_ffi.get_lib().fire_grad_scaler_scale(self._handle, loss.handle))

    def _unscale_optimizer(self, optimizer: Any) -> tuple[int, set[int]]:
        if isinstance(optimizer, AdamW) and self._deferred_ids:
            params, flags_arr, def_handles = _adamw_deferred_plan(optimizer, self._deferred_ids)
            found_inf, out_gs, has_deferred = self._unscale_params(params, 1, flags_arr)
        else:
            params, def_handles = _extract_optimizer_params(optimizer), set()
            opt_def = getattr(optimizer, "_fire_deferred_param_ids", None)
            flags_arr, any_def = _build_deferred_flags(params, self._deferred_ids & set(opt_def)) if (self._deferred_ids and opt_def) else (None, False)
            found_inf, out_gs, has_deferred = self._unscale_params(params, 1, flags_arr if any_def else None)
        if found_inf != 0:
            self._grad_scale = 1.0; self._deferred_handles.clear(); self._has_deferred_step = False
            return (found_inf, set())
        if has_deferred:
            eff_gs = out_gs if (out_gs != 1.0 or self._grad_scale == 1.0) else self._grad_scale
            self._grad_scale = eff_gs; self._has_deferred_step = True
            for h in def_handles: self._deferred_handles[h] = eff_gs
        elif not self._deferred_handles and not self._has_deferred_step:
            self._grad_scale = 1.0
        return (found_inf, def_handles)

    def unscale_(self, optimizer: Any) -> None:
        """Unscales gradients across all parameter groups of `optimizer` in place (or read-only if deferred)."""
        self._unscale_optimizer(optimizer)

    def step(self, optimizer: Any, *args: Any, **kwargs: Any) -> bool:
        """Unscales gradients, checks for inf/nan, and steps `optimizer` if finite."""
        found_inf, _ = self._unscale_optimizer(optimizer)
        if found_inf != 0 or _ffi.check_nonneg(_ffi.get_lib().fire_grad_scaler_found_inf(self._handle)) != 0:
            self._grad_scale = 1.0; self._deferred_handles.clear(); self._has_deferred_step = False; return False
        if isinstance(optimizer, AdamW):
            def_map = {h: self._deferred_handles[h] for h in optimizer._handles if h in self._deferred_handles}
            if def_map and len(def_map) == len(optimizer._handles) and len(set(def_map.values())) == 1:
                gs = next(iter(def_map.values()))
                optimizer.step(*args, grad_scale=gs, **kwargs) if gs != 1.0 else optimizer.step(*args, **kwargs)
            elif def_map:
                lib = _ffi.get_lib()
                for h in optimizer._handles:
                    gs = def_map.get(h, 1.0)
                    _ffi.check_status(lib.fire_adamw_step_scaled(h, float(gs)) if gs != 1.0 else lib.fire_adamw_step(h))
            else: optimizer.step(*args, **kwargs)
        elif isinstance(optimizer, _GroupedOptimizer): optimizer.step()
        else: optimizer.step(*args, **kwargs)
        return True

    def update(self) -> None:
        """Updates the dynamic scale factor based on whether the last step encountered inf/nan."""
        _ffi.check_status(_ffi.get_lib().fire_grad_scaler_update(self._handle))
        self._grad_scale = 1.0; self._deferred_handles.clear(); self._has_deferred_step = False


class DynamicScaler(_ScalerBase):
    """Native NVRTC FFI dynamic loss scaler matching `benchmark/dynamic_scaler.DynamicScaler` without `nvcc`."""

    __slots__ = ("params",)

    def __init__(
        self, params_or_model: Any, *, init_scale: float = 256.0, growth_factor: float = 2.0,
        backoff_factor: float = 0.5, growth_interval: int = 100, enabled: bool = True,
    ) -> None:
        params_fn = getattr(params_or_model, "parameters", None)
        self.params: list[Tensor] = list(params_fn() if callable(params_fn) else params_or_model)
        self._init_native(init_scale, growth_factor, backoff_factor, growth_interval, enabled)

    @property
    def scale(self) -> float: return self._query_scale()

    @scale.setter
    def scale(self, value: float) -> None:
        _, gf, bf, gi, gt = _read_scaler_state(self._handle)
        _write_scaler_state(self._handle, value, gf, bf, gi, gt)

    @property
    def good_steps(self) -> int: return _read_scaler_state(self._handle)[4] if self._enabled else 0

    @good_steps.setter
    def good_steps(self, value: int) -> None:
        s, gf, bf, gi, _ = _read_scaler_state(self._handle)
        _write_scaler_state(self._handle, s, gf, bf, gi, value)

    @property
    def deferred_ids(self) -> set[int]: return self._deferred_ids

    def unscale(self) -> bool:
        """Unscales gradients (or checks deferred CUDA FP32 grads) and updates dynamic scale immediately."""
        self._grad_scale = 1.0
        found_inf, out_gs, _ = self._unscale_params(self.params, 0)
        _ffi.check_status(_ffi.get_lib().fire_grad_scaler_update(self._handle))
        if found_inf != 0:
            self._grad_scale = 1.0
            return False
        self._grad_scale = out_gs
        return True

    def state_dict(self) -> dict[str, Any]:
        s, gf, bf, gi, gt = _read_scaler_state(self._handle)
        return {"scale": s, "good_steps": gt, "growth_factor": gf, "backoff_factor": bf, "growth_interval": gi}

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        if not isinstance(state_dict, Mapping) or "scale" not in state_dict:
            raise _ffi.FireError("DynamicScaler.load_state_dict expects a mapping with 'scale'", code="INVALID_ARGUMENT")
        _, cur_gf, cur_bf, cur_gi, _ = _read_scaler_state(self._handle)
        if "good_steps" in state_dict: gt = state_dict["good_steps"]
        elif "_growth_tracker" in state_dict: gt = state_dict["_growth_tracker"]
        else: raise _ffi.FireError("DynamicScaler.load_state_dict requires 'good_steps' or '_growth_tracker'", code="INVALID_ARGUMENT")
        gi = state_dict.get("growth_interval", cur_gi)
        gi_v, gt_v = _ffi.check_size_t(gi, "growth_interval"), _ffi.check_size_t(gt, "good_steps")
        if gi_v < 1 or gt_v >= gi_v:
            raise _ffi.FireError("Invalid DynamicScaler good_steps/growth_interval state", code="INVALID_ARGUMENT")
        _write_scaler_state(
            self._handle, state_dict["scale"], state_dict.get("growth_factor", cur_gf),
            state_dict.get("backoff_factor", cur_bf), gi_v, gt_v,
        )
        self._grad_scale = 1.0


__all__ = [
    "autocast", "is_autocast_enabled", "get_autocast_dtype",
    "custom_fwd", "custom_bwd", "GradScaler", "DynamicScaler",
]
