"""Wave 13 longtail `Tensor` methods: pinned/async transfer, retain_grad, post-accumulate hooks, views, sparse & int16/uint reductions."""

from __future__ import annotations

import ctypes
from ctypes import c_void_p
import itertools
import math
import operator
import sys
from typing import Any, Callable, Sequence
import weakref

from . import (
    _ffi, _ffi_longtail_tensor, _tensor_surface, autograd_fn, factories,
    ops, ops_ext, ops_longtail, ops_math_surface, types_surface,
)
from .tensor import Tensor

_WAVE13_TENSOR_INSTALLED: bool = False
_WAVE13_POST_SURFACE_DONE: bool = False
_UNSET: Any = object()
_PY_SCALAR_TYPES: tuple[type, ...] = (float, int, bool, complex)
_SIGNED_PROMOTE_I64: frozenset[str] = frozenset({"bool", "i8", "u8", "i16", "i32"})
_UNSIGNED_PROMOTE_U64: frozenset[str] = frozenset({"u16", "u32"})
_F32_EXACT_MAX_ABS: dict[str, int] = {"bool": 1, "u8": 255, "i8": 128, "i16": 32768, "u16": 65535}
_F32_REDUCE_NATIVE_DEVICES: frozenset[str] = frozenset({"cpu", "cuda", "igpu"})

_is_finalizing = sys.is_finalizing
_POST_HOOK_TOKEN = itertools.count(1)
_POST_HOOK_REGISTRY: dict[int, tuple[Callable[[Tensor], Any], Any]] = {}


def _post_accum_trampoline(param_handle: int, token: int) -> int:
    if not token or not param_handle:
        return 0
    entry = _POST_HOOK_REGISTRY.get(int(token))
    if entry is None:
        return 0
    hook, param_ref = entry
    param = param_ref() if param_ref is not None else None
    borrowed = param is None
    if borrowed:
        param = Tensor(int(param_handle))
    try:
        hook(param)
        return 0
    except BaseException as exc:
        autograd_fn._record_callback_error(exc)
        return -1
    finally:
        if borrowed:
            param._handle = 0


def _post_free_trampoline(token: int) -> None:
    if token and _POST_HOOK_REGISTRY is not None and not _is_finalizing():
        _POST_HOOK_REGISTRY.pop(int(token), None)


_POST_ACCUM_CB = _ffi_longtail_tensor.POST_ACCUMULATE_HOOK_CB(_post_accum_trampoline)
_POST_FREE_CB = _ffi_longtail_tensor.FREE_CTX_CB(_post_free_trampoline)
_POST_ACCUM_CB_PTR = ctypes.cast(_POST_ACCUM_CB, c_void_p)
_POST_FREE_CB_PTR = ctypes.cast(_POST_FREE_CB, c_void_p)


def _short(self: Tensor) -> Tensor: return Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_tensor_short(self._handle))
def _is_pinned(self: Tensor) -> bool: return bool(_ffi.check_nonneg(_ffi_longtail_tensor.get_lib().fire_tensor_is_pinned(self._handle)))
def _pin_memory(self: Tensor) -> Tensor: return Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_tensor_pin_memory(self._handle))
def _retain_grad(self: Tensor) -> None: _ffi.check_status(_ffi_longtail_tensor.get_lib().fire_tensor_retain_grad(self._handle))
def _retains_grad(self: Tensor) -> bool: return bool(_ffi.check_nonneg(_ffi_longtail_tensor.get_lib().fire_tensor_retains_grad(self._handle)))


def _register_post_accumulate_grad_hook(
    self: Tensor, hook: Callable[[Tensor], Any]
) -> autograd_fn.RemovableHandle:
    if not callable(hook):
        raise _ffi.FireError("Post-accumulate grad hook must be callable", code="INVALID_ARGUMENT")
    lib = _ffi_longtail_tensor.get_lib()
    token = next(_POST_HOOK_TOKEN)
    try:
        param_ref: Any = weakref.ref(self)
    except TypeError:
        param_ref = None
    _POST_HOOK_REGISTRY[token] = (hook, param_ref)
    native_handle = lib.fire_tensor_register_post_accumulate_grad_hook(
        self._handle, _POST_ACCUM_CB_PTR, c_void_p(token), _POST_FREE_CB_PTR
    )
    if native_handle == 0:
        _POST_HOOK_REGISTRY.pop(token, None)
        _ffi.raise_last_error("fire_tensor_register_post_accumulate_grad_hook failed")
    nh = int(native_handle)

    def _remove() -> None:
        _ffi.check_status(lib.fire_hook_remove_and_free(nh))
        _POST_HOOK_REGISTRY.pop(token, None)

    return autograd_fn.RemovableHandle(_remove)


def _unfold(self: Tensor, dimension: int, size: int, step: int) -> Tensor:
    return Tensor._from_handle(
        _ffi_longtail_tensor.get_lib().fire_tensor_unfold_view(
            self._handle,
            ops_longtail._check_i64(dimension, "dimension"),
            _ffi.check_size_t(size, "size"),
            _ffi.check_size_t(step, "step"),
        )
    )


def _to_sparse_csc(self: Tensor) -> Any:
    from . import sparse
    return sparse.SparseCscTensor.from_dense(self)


def _to_sparse_csr(self: Tensor) -> Any: return _to_sparse_csc(self).to_csr()
def _to_sparse_coo(self: Tensor) -> Any: return _to_sparse_csc(self).to_csr().to_coo()
def _to_dense(self: Tensor) -> Tensor: return self


def _to_sparse(self: Tensor, sparse_dim: int | None = None) -> Any:
    if sparse_dim is not None:
        sd = ops_longtail._check_i64(sparse_dim, "sparse_dim")
        if sd != self.ndim:
            raise _ffi.FireError(f"to_sparse(): sparse_dim must equal ndim ({self.ndim}), got {sd}", code="INVALID_ARGUMENT")
    return _to_sparse_coo(self)


def _classify_to_arg0(a0: Any) -> str:
    if a0 is None:
        return "device"
    if (
        isinstance(a0, types_surface.dtype)
        or (isinstance(a0, type) and a0 in _PY_SCALAR_TYPES)
        or (type(a0).__module__ == "torch" and type(a0).__name__ == "dtype")
    ):
        return "dtype"
    if (
        isinstance(a0, types_surface.device)
        or (isinstance(a0, int) and not isinstance(a0, bool))
        or isinstance(getattr(a0, "type", None), str)
    ):
        return "device"
    if isinstance(a0, str):
        for kind, fn in (("device", types_surface.normalize_device), ("dtype", types_surface.normalize_dtype)):
            try:
                fn(a0)
                return kind
            except _ffi.FireError:
                pass
    raise _ffi.FireError(f"Unknown device or dtype '{a0}'", code="INVALID_ARGUMENT")


def _to_with_async(
    self: Tensor, *args: Any, device: Any = None, dtype: Any = None,
    non_blocking: Any = _UNSET, copy: Any = _UNSET, memory_format: Any = None,
) -> Tensor:
    _ = memory_format
    if len(args) > 4:
        raise TypeError(f"to() takes at most 4 positional arguments, got {len(args)}")
    target_dev, target_dt, nb_val, cp_val = device, dtype, non_blocking, copy

    def _take(nb_i: int, cp_i: int) -> None:
        nonlocal nb_val, cp_val
        if len(args) > nb_i:
            if nb_val is not _UNSET:
                raise TypeError("to() got multiple values for argument 'non_blocking'")
            nb_val = args[nb_i]
        if len(args) > cp_i:
            if cp_val is not _UNSET:
                raise TypeError("to() got multiple values for argument 'copy'")
            cp_val = args[cp_i]

    if args:
        a0 = args[0]
        if isinstance(a0, Tensor):
            if len(args) > 3:
                raise TypeError(f"to() with Tensor argument takes at most 3 positional arguments, got {len(args)}")
            if target_dev is not None or target_dt is not None:
                raise _ffi.FireError("Cannot combine tensor argument with device/dtype in to()", code="INVALID_ARGUMENT")
            target_dev, target_dt = a0.device, a0.dtype
            _take(1, 2)
        elif _classify_to_arg0(a0) == "dtype":
            if len(args) > 3:
                raise TypeError(f"to() with dtype argument takes at most 3 positional arguments, got {len(args)}")
            if target_dt is not None:
                raise _ffi.FireError("Duplicate dtype argument in to()", code="INVALID_ARGUMENT")
            target_dt = a0
            _take(1, 2)
        else:
            if a0 is not None:
                if target_dev is not None:
                    raise _ffi.FireError("Duplicate device argument in to()", code="INVALID_ARGUMENT")
                target_dev = a0
            if len(args) >= 2 and args[1] is not None:
                if target_dt is not None:
                    raise _ffi.FireError("Duplicate dtype argument in to()", code="INVALID_ARGUMENT")
                target_dt = args[1]
            _take(2, 3)

    eff_nb = False if nb_val is _UNSET else bool(nb_val)
    eff_copy = False if cp_val is _UNSET else bool(cp_val)
    dev_str = None if target_dev is None else str(types_surface.normalize_device(target_dev))
    dt_str = None if target_dt is None else str(types_surface.normalize_dtype(target_dt))

    if eff_nb and dev_str is not None:
        lib = _ffi_longtail_tensor.get_lib()
        dev_code, out = _ffi.parse_device(dev_str), self
        if dt_str is not None and dev_str == "cpu":
            out = Tensor._from_handle(lib.fire_tensor_to_device_async(out._handle, dev_code, 1))
            out = Tensor._from_handle(lib.fire_tensor_to_dtype(out._handle, _ffi.parse_dtype(dt_str)))
        else:
            if dt_str is not None:
                out = Tensor._from_handle(lib.fire_tensor_to_dtype(out._handle, _ffi.parse_dtype(dt_str)))
            out = Tensor._from_handle(lib.fire_tensor_to_device_async(out._handle, dev_code, 1))
    else:
        out = factories.tensor_to_impl(self, None, device=dev_str, dtype=dt_str)
    return out.clone() if (eff_copy and out.storage_id == self.storage_id) else out


def _cuda_with_async(self: Tensor, device: Any = None, non_blocking: bool = False) -> Tensor:
    if device is None:
        target = "cuda:0"
    elif isinstance(device, int) and not isinstance(device, bool):
        target = str(types_surface.normalize_device(device))
    else:
        dev_obj = types_surface.normalize_device(device)
        if dev_obj.type != "cuda":
            raise _ffi.FireError(f"cuda() expects a CUDA device, got '{device}'", code="INVALID_ARGUMENT")
        target = str(dev_obj)
    return self.to(device=target, non_blocking=non_blocking)


def _norm_axis(dim: Any, rank: int) -> int:
    if isinstance(dim, bool):
        raise _ffi.FireError("dim must be an int, not bool", code="INVALID_ARGUMENT")
    d = operator.index(dim)
    if rank == 0:
        if d in (-1, 0):
            return 0
        raise _ffi.FireError(f"Dimension {d} out of range for 0-D tensor", code="INVALID_ARGUMENT")
    ax = d + rank if d < 0 else d
    if ax < 0 or ax >= rank:
        raise _ffi.FireError(f"Dimension {d} out of range for rank {rank}", code="INVALID_ARGUMENT")
    return ax


def _sum_axes(x: Tensor, dim: int | Sequence[int] | None) -> list[int]:
    """Validates `dim` and returns sorted unique reduced axes (`[]` for 0-D tensors)."""
    rank = x.ndim
    if rank == 0:
        if dim is not None:
            ds = [dim] if (isinstance(dim, int) and not isinstance(dim, bool)) else list(dim)
            if len(ds) > 1:
                raise _ffi.FireError("Duplicate reduction dimension for 0-D tensor", code="INVALID_ARGUMENT")
            if len(ds) == 1:
                _norm_axis(ds[0], 0)
        return []
    if dim is None:
        return list(range(rank))
    if isinstance(dim, int) and not isinstance(dim, bool):
        return [_norm_axis(dim, rank)]
    raw_dims = list(dim)
    axes = list(range(rank)) if not raw_dims else sorted({_norm_axis(d, rank) for d in raw_dims})
    if raw_dims and len(axes) != len(raw_dims):
        raise _ffi.FireError("Duplicate reduction dimension", code="INVALID_ARGUMENT")
    return axes


def _f32_exact_sum(x: Tensor, dim: int | Sequence[int] | None, keepdim: bool) -> Tensor | None:
    """I64 sum via the parallel native F32 reduce, or None when F32 may be inexact.

    Exact because each output adds at most `extent` values of magnitude <= `max_abs`, so every
    partial sum is an integer below 2**24 regardless of reduction order.
    """
    max_abs = _F32_EXACT_MAX_ABS.get(str(x.dtype))
    if max_abs is None or str(x.device).split(":")[0] not in _F32_REDUCE_NATIVE_DEVICES:
        return None
    axes = _sum_axes(x, dim)
    if math.prod(x.shape[a] for a in axes) * max_abs >= 1 << 24:
        return None
    return ops.sum(x.to(dtype="f32"), dim=axes, keepdim=keepdim).to(dtype="i64")


def _sum_int64(x: Tensor, dim: int | Sequence[int] | None, keepdim: bool) -> Tensor:
    if str(x.device) == "meta":
        return ops.sum(x.to(dtype="f64"), dim=dim, keepdim=keepdim).to(dtype=str(x.dtype))
    axes = _sum_axes(x, dim)
    if x.ndim == 0:
        return x.clone()
    cur = x
    for ax in reversed(axes):
        n = cur.shape[ax]
        if n == 0:
            sh = list(cur.shape)
            sh[ax] = 1 if keepdim else -1
            cur = factories.zeros([d for d in sh if d >= 0], dtype=str(x.dtype), device=str(x.device))
        else:
            last = ops_ext.cumsum(cur, ax).select(ax, n - 1)
            cur = last.unsqueeze(ax) if keepdim else last
    return cur


def _promoted_int_dtype(t: Tensor, dtype: Any) -> str | None:
    if dtype is not None:
        return str(types_surface.normalize_dtype(dtype))
    cur = str(t.dtype)
    if cur in _SIGNED_PROMOTE_I64:
        return "i64"
    return "u64" if cur in _UNSIGNED_PROMOTE_U64 else None


def _tensor_sum(
    self: Any, dim: int | Sequence[int] | None = None, keepdim: bool = False, *, dtype: Any = None
) -> Any:
    if not isinstance(self, Tensor) and hasattr(self, "sum"):
        return self.sum(dim=dim, keepdim=keepdim)
    cur_dt = str(self.dtype)
    if dim is not None and not isinstance(dim, int):
        dim = tuple(dim)  # one-shot iterables are read by both the fast path and the fallback
    target = _promoted_int_dtype(self, dtype)
    if target is None:
        return _sum_int64(self, dim, keepdim) if cur_dt in ("i64", "u64") else ops.sum(self, dim=dim, keepdim=keepdim)
    int_target = target in ("i64", "u64") or target in _SIGNED_PROMOTE_I64 or target in _UNSIGNED_PROMOTE_U64
    # Negative i8/i16 sums cast to u64 must keep today's per-element u64 wraparound: skip them.
    if int_target and not (target == "u64" and cur_dt in ("i8", "i16")):
        fast = _f32_exact_sum(self, dim, keepdim)
        if fast is not None:
            return fast if target == "i64" else fast.to(dtype=target)
    if target in ("i64", "u64"):
        return _sum_int64(self.to(dtype=target), dim, keepdim)
    if target in _SIGNED_PROMOTE_I64 or target in _UNSIGNED_PROMOTE_U64:
        return _sum_int64(self.to(dtype="i64"), dim, keepdim).to(dtype=target)
    return ops.sum(self.to(dtype=target), dim=dim, keepdim=keepdim)


def _tensor_prod(self: Tensor, dim: int | None = None, keepdim: bool = False, *, dtype: Any = None) -> Tensor:
    target = _promoted_int_dtype(self, dtype)
    return ops_math_surface.prod(self, dim=dim, keepdim=keepdim, dtype=target if target is not None else dtype)


def _tensor_cumsum(self: Tensor, dim: int, *, dtype: Any = None) -> Tensor:
    target = _promoted_int_dtype(self, dtype)
    return ops_ext.cumsum(self if target is None else self.to(dtype=target), dim)


def _tensor_cumprod(self: Tensor, dim: int, *, dtype: Any = None) -> Tensor:
    target = _promoted_int_dtype(self, dtype)
    return ops_ext.cumprod(self if target is None else self.to(dtype=target), dim)


def _install_post_surface_patches(tensor_cls: Any) -> None:
    global _WAVE13_POST_SURFACE_DONE
    if _WAVE13_POST_SURFACE_DONE:
        return
    _WAVE13_POST_SURFACE_DONE = True
    setattr(tensor_cls, "to", _to_with_async)
    setattr(tensor_cls, "cuda", _cuda_with_async)
    setattr(tensor_cls, "prod", _tensor_prod)


def install_wave13_tensor_methods() -> None:
    """Dynamically attaches Wave 13 longtail methods, properties, hooks, and int16/uint reductions onto `Tensor`."""
    global _WAVE13_TENSOR_INSTALLED
    if _WAVE13_TENSOR_INSTALLED:
        return
    _WAVE13_TENSOR_INSTALLED = True

    setattr(Tensor, "retains_grad", property(_retains_grad))
    setattr(Tensor, "_version", property(lambda self: self.storage_version))
    for name, fn in {
        "short": _short, "is_pinned": _is_pinned, "pin_memory": _pin_memory,
        "retain_grad": _retain_grad, "register_post_accumulate_grad_hook": _register_post_accumulate_grad_hook,
        "unfold": _unfold, "unflatten": ops_longtail.unflatten, "sum_to_size": ops_longtail.sum_to_size,
        "split_with_sizes": ops_longtail.split_with_sizes, "narrow_copy": ops_longtail.narrow_copy,
        "expand_copy": ops_longtail.expand_copy, "is_same_size": ops_longtail.is_same_size,
        "isreal": ops_longtail.isreal,
        "to_sparse": _to_sparse, "to_sparse_coo": _to_sparse_coo, "to_sparse_csr": _to_sparse_csr,
        "to_sparse_csc": _to_sparse_csc, "to_dense": _to_dense,
        "kron": ops_longtail.kron, "ger": ops_longtail.ger, "msort": ops_longtail.msort,
        "renorm": ops_longtail.renorm, "hardshrink": ops_longtail.hardshrink,
        "sum": _tensor_sum, "cumsum": _tensor_cumsum, "cumprod": _tensor_cumprod,
    }.items():
        setattr(Tensor, name, fn)

    if getattr(Tensor, "_wave12_surface_attached", False):
        _install_post_surface_patches(Tensor)
    else:
        setattr(Tensor, "to", _to_with_async)
        setattr(Tensor, "prod", _tensor_prod)
        orig_attach = _tensor_surface.attach_surface_methods

        def _attach_then_patch(tensor_cls: Any) -> None:
            orig_attach(tensor_cls)
            _install_post_surface_patches(tensor_cls)

        _tensor_surface.attach_surface_methods = _attach_then_patch  # type: ignore[assignment]


__all__ = ["install_wave13_tensor_methods"]
