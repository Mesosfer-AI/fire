"""Wave 12 surface math, inverse hyperbolics, reductions, array helpers & PyTorch/NumPy aliases."""

from __future__ import annotations

import collections
from ctypes import byref, c_int64, c_uint64
import operator
from typing import Any, Sequence

from . import _ffi, factories, ops, ops_ext, types_surface
from ._ops_frombuffer import frombuffer
from .tensor import Tensor

AminmaxResult = collections.namedtuple("aminmax", ["min", "max"])

_FLOAT_DTYPES: frozenset[str] = frozenset({"f32", "f64", "f16", "bf16", "f8e4m3fn", "f8e5m2"})
_SIGNED_DTYPES: frozenset[str] = frozenset({
    "f32", "f64", "f16", "bf16", "f8e4m3fn", "f8e5m2", "i32", "i64", "i8", "c64", "c128",
})
_INT_RANK: dict[str, int] = {"bool": 0, "u8": 1, "i8": 2, "i32": 3, "i64": 4}
_FLOAT_RANK: dict[str, int] = {"f8e4m3fn": 0, "f8e5m2": 0, "f16": 1, "bf16": 2, "f32": 3, "f64": 4}


def _check_i64(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise _ffi.FireError(f"'{name}' must be an int, not bool", code="INVALID_ARGUMENT")
    try:
        iv = operator.index(val)
    except TypeError as exc:
        raise _ffi.FireError(f"'{name}' must be an int, got {val!r}", code="INVALID_ARGUMENT") from exc
    if iv < _ffi._I64_MIN or iv > _ffi._I64_MAX:
        raise _ffi.FireError(f"'{name}' ({iv}) overflows signed 64-bit int", code="INVALID_ARGUMENT")
    return iv

def _check_nonneg_int(val: Any, name: str) -> int:
    iv = _check_i64(val, name)
    if iv < 0:
        raise _ffi.FireError(f"'{name}' must be non-negative, got {iv}", code="INVALID_ARGUMENT")
    return iv

def _i64_dims_array(dim: int | Sequence[int] | None, *, allow_none: bool) -> tuple[Any, int]:
    if dim is None:
        if allow_none:
            return (None, 0)
        raise _ffi.FireError("'dim' must be an int or sequence of ints, not None", code="INVALID_ARGUMENT")
    if isinstance(dim, bool):
        raise _ffi.FireError("'dim' must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
    if isinstance(dim, int) or hasattr(dim, "__index__"):
        return ((c_int64 * 1)(_check_i64(dim, "dim")), 1)
    if isinstance(dim, Sequence) and not isinstance(dim, (str, bytes, bytearray)):
        vals = [_check_i64(d, "dim") for d in dim]
        return ((c_int64 * len(vals))(*vals), len(vals)) if vals else (None, 0)
    raise _ffi.FireError(f"'dim' must be an int or sequence of ints, got {type(dim).__name__}", code="INVALID_ARGUMENT")

def _canon_dtype(dtype: Any) -> str:
    try:
        return str(types_surface.normalize_dtype(dtype))
    except _ffi.FireError:
        if hasattr(dtype, "name") and isinstance(dtype.name, str):
            return str(types_surface.normalize_dtype(dtype.name))
        if isinstance(dtype, type) and hasattr(dtype, "__name__"):
            return str(types_surface.normalize_dtype(dtype.__name__))
        raise

def _canon_device(device: Any) -> str:
    return str(types_surface.normalize_device(device))

def _require_tensor(val: Any, op: str) -> Tensor:
    if not isinstance(val, Tensor):
        raise TypeError(f"{op}(): argument 'input' must be Tensor, not {type(val).__name__}")
    return val

def _is_ndarray(obj: Any) -> bool:
    return hasattr(obj, "__array_interface__") and hasattr(obj, "dtype") and hasattr(obj, "strides") and hasattr(obj, "flags")

def _promote_dtype(dt_a: str, dt_b: str) -> str:
    if dt_a == dt_b:
        return dt_a
    if dt_a in _ffi.COMPLEX_DTYPES or dt_b in _ffi.COMPLEX_DTYPES:
        return "c128" if ("c128" in (dt_a, dt_b) or "f64" in (dt_a, dt_b)) else "c64"
    a_flt, b_flt = dt_a in _FLOAT_DTYPES, dt_b in _FLOAT_DTYPES
    if a_flt and b_flt:
        if {dt_a, dt_b} in ({"f16", "bf16"}, {"f8e4m3fn", "f8e5m2"}):
            return "f32"
        return dt_a if _FLOAT_RANK[dt_a] >= _FLOAT_RANK[dt_b] else dt_b
    if a_flt or b_flt:
        return dt_a if a_flt else dt_b
    if {dt_a, dt_b} == {"u8", "i8"}:
        return "i32"
    return dt_a if _INT_RANK[dt_a] >= _INT_RANK[dt_b] else dt_b


# ============================================================================
# 1. Wave 12 Inverse Hyperbolics, Reductions & Array Helpers
# ============================================================================

def acosh(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_acosh(input.handle))
def asinh(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_asinh(input.handle))
def atanh(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_atanh(input.handle))
arccosh, arcsinh, arctanh = acosh, asinh, atanh


def logsumexp(input: Tensor, dim: int | Sequence[int], keepdim: bool = False) -> Tensor:
    arr, ndims = _i64_dims_array(dim, allow_none=False)
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_logsumexp(input.handle, arr, ndims, int(bool(keepdim))))

def amax(input: Tensor, dim: int | Sequence[int] | None = (), keepdim: bool = False) -> Tensor:
    arr, ndims = _i64_dims_array(dim, allow_none=True)
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_amax(input.handle, arr, ndims, int(bool(keepdim))))

def amin(input: Tensor, dim: int | Sequence[int] | None = (), keepdim: bool = False) -> Tensor:
    arr, ndims = _i64_dims_array(dim, allow_none=True)
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_amin(input.handle, arr, ndims, int(bool(keepdim))))

def aminmax(input: Tensor, *, dim: int | None = None, keepdim: bool = False) -> AminmaxResult:
    has_d, d_val = (0, 0) if dim is None else (1, _check_i64(dim, "dim"))
    out_min, out_max = c_uint64(0), c_uint64(0)
    _ffi.check_status(_ffi.get_lib().fire_tensor_aminmax(input.handle, has_d, d_val, int(bool(keepdim)), byref(out_min), byref(out_max)))
    mn, mx = _ffi.wrap_handles_safe((out_min.value, out_max.value), Tensor._from_handle)
    return AminmaxResult(mn, mx)

def prod(input: Tensor, dim: int | None = None, keepdim: bool = False, *, dtype: Any = None) -> Tensor:
    if dtype is not None:
        x = input.to(dtype=_canon_dtype(dtype))
    elif _canon_dtype(input.dtype) in ("bool", "u8", "i8", "i32"):
        x = input.to(dtype="i64")
    else:
        x = input
    lib = _ffi.get_lib()
    if dim is None:
        out = Tensor._from_handle(lib.fire_tensor_prod_all(x.handle))
        return out.reshape((1,) * x.ndim) if (keepdim and x.ndim > 0) else out
    return Tensor._from_handle(lib.fire_tensor_prod_dim(x.handle, _check_i64(dim, "dim"), int(bool(keepdim))))


def count_nonzero(input: Tensor, dim: int | Sequence[int] | None = None) -> Tensor:
    lib = _ffi.get_lib()
    if dim is None:
        return Tensor._from_handle(lib.fire_tensor_count_nonzero(input.handle, 0, 0))
    if isinstance(dim, bool):
        raise _ffi.FireError("'dim' must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
    if isinstance(dim, int) or hasattr(dim, "__index__"):
        return Tensor._from_handle(lib.fire_tensor_count_nonzero(input.handle, 1, _check_i64(dim, "dim")))
    if isinstance(dim, Sequence) and not isinstance(dim, (str, bytes, bytearray)):
        dims = [_check_i64(d, "dim") for d in dim]
        if not dims:
            return Tensor._from_handle(lib.fire_tensor_count_nonzero(input.handle, 0, 0))
        if len(dims) == 1:
            return Tensor._from_handle(lib.fire_tensor_count_nonzero(input.handle, 1, dims[0]))
        rank, seen, norm_dims = input.ndim, set(), []
        for d in dims:
            ax = d + rank if d < 0 else d
            if ax < 0 or ax >= rank:
                raise _ffi.FireError(f"count_nonzero(): dim {d} out of range for rank {rank}", code="INVALID_ARGUMENT")
            if ax in seen:
                raise _ffi.FireError(f"count_nonzero(): dim {d} appears multiple times", code="INVALID_ARGUMENT")
            seen.add(ax)
            norm_dims.append(ax)
        if _canon_dtype(input.dtype) in _ffi.COMPLEX_DTYPES:
            from . import fft
            nz = (fft.real(input) != 0).logical_or(fft.imag(input) != 0)
        else:
            nz = input != 0
        return nz.to("f64").sum(dim=norm_dims).to("i64")
    raise _ffi.FireError(f"'dim' must be an int or sequence of ints, got {type(dim).__name__}", code="INVALID_ARGUMENT")


def argwhere(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_argwhere(input.handle))
def fliplr(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_fliplr(input.handle))
def flipud(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_flipud(input.handle))


def broadcast_to(input: Tensor, shape: Sequence[int]) -> Tensor:
    if not isinstance(shape, Sequence) or isinstance(shape, (str, bytes, bytearray)):
        raise _ffi.FireError(f"broadcast_to(): shape must be a sequence of ints, got {type(shape).__name__}", code="INVALID_ARGUMENT")
    sh_arr, ndim = _ffi.shape_array([_check_nonneg_int(d, "shape") for d in shape])
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_broadcast_to(input.handle, sh_arr, ndim))


def broadcast_shapes(*shapes: Any) -> Any:
    from .types_surface import Size

    norm_shapes: list[tuple[int, ...]] = []
    for raw in shapes:
        if isinstance(raw, bool):
            raise _ffi.FireError(f"broadcast_shapes(): invalid shape {raw!r}", code="INVALID_ARGUMENT")
        if isinstance(raw, int) or hasattr(raw, "__index__"):
            norm_shapes.append((_check_nonneg_int(raw, "shape"),))
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
            norm_shapes.append(tuple(_check_nonneg_int(d, "shape") for d in raw))
        else:
            raise _ffi.FireError(f"broadcast_shapes(): expected int or sequence, got {type(raw).__name__}", code="INVALID_ARGUMENT")
    max_rank = max((len(s) for s in norm_shapes), default=0)
    out = [1] * max_rank
    for s in norm_shapes:
        off = max_rank - len(s)
        for i, d in enumerate(s):
            cur = out[off + i]
            if cur == 1:
                out[off + i] = d
            elif d != 1 and d != cur:
                raise _ffi.FireError(
                    f"Shape mismatch: objects cannot be broadcast to a single shape (dim {off + i}: {cur} vs {d})",
                    code="SHAPE_MISMATCH",
                )
    return Size(out)


# ============================================================================
# 2. PyTorch / NumPy Top-Level Constructors, Predicates & Aliases
# ============================================================================

def _convert_tensor(
    t: Tensor, target_dt: str | None, target_dev: str | None, copy: bool | None, requires_grad: bool
) -> Tensor:
    dt_arg = target_dt if (target_dt is not None and _canon_dtype(t.dtype) != target_dt) else None
    dev_arg = target_dev if (target_dev is not None and _canon_device(t.device) != target_dev) else None
    need_conv = dt_arg is not None or dev_arg is not None
    if copy is False and need_conv:
        raise _ffi.FireError("asarray(): copy=False cannot convert dtype or device", code="INVALID_ARGUMENT")
    if copy is True:
        out = t.detach().clone()
        if need_conv:
            out = out.to(device=dev_arg, dtype=dt_arg)
    elif need_conv:
        out = t.to(device=dev_arg, dtype=dt_arg)
    else:
        out = t.detach() if (requires_grad and not t.requires_grad) else t
    return out.requires_grad_(True) if (requires_grad and not out.requires_grad) else out


def asarray(
    obj: Any,
    *,
    dtype: Any = None,
    device: Any = None,
    copy: bool | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Converts `obj` to a `Tensor` with optional zero-copy enforcement (`torch.asarray`)."""
    target_dt = None if dtype is None else _canon_dtype(dtype)
    target_dev = None if device is None else _canon_device(device)
    if isinstance(obj, Tensor):
        return _convert_tensor(obj, target_dt, target_dev, copy, requires_grad)
    if _is_ndarray(obj):
        try:
            t = factories.from_numpy(obj)
        except (_ffi.FireError, AttributeError) as exc:
            if copy is False:
                raise _ffi.FireError("asarray(): copy=False cannot wrap array without copy", code="INVALID_ARGUMENT") from exc
            try:
                import numpy as np
                native_dt = obj.dtype.newbyteorder("=")
                t = factories.from_numpy(np.array(obj, dtype=native_dt, copy=True, order="C"))
            except Exception:
                eff_dt = target_dt
                if eff_dt is None:
                    try:
                        eff_dt = _canon_dtype(obj.dtype)
                    except _ffi.FireError:
                        eff_dt = None
                return factories.tensor(obj.tolist(), dtype=eff_dt, device=target_dev, requires_grad=requires_grad)
            return _convert_tensor(t, target_dt, target_dev, None, requires_grad)
        return _convert_tensor(t, target_dt, target_dev, copy, requires_grad)
    if copy is False:
        raise _ffi.FireError(f"asarray(): copy=False is not supported for {type(obj).__name__}", code="INVALID_ARGUMENT")
    if hasattr(obj, "item") and hasattr(obj, "dtype") and not hasattr(obj, "detach"):
        if target_dt is None:
            try:
                target_dt = _canon_dtype(obj.dtype)
            except _ffi.FireError:
                pass
        obj = obj.item()
    return factories.tensor(obj, dtype=target_dt, device=target_dev, requires_grad=requires_grad)


def as_tensor(data: Any, dtype: Any = None, device: Any = None) -> Tensor:
    """Converts `data` into a `Tensor`, sharing memory when possible (`torch.as_tensor`)."""
    return asarray(data, dtype=dtype, device=device, copy=None, requires_grad=False)


def is_tensor(obj: Any) -> bool: return isinstance(obj, Tensor)
def is_floating_point(input: Tensor) -> bool: return _canon_dtype(_require_tensor(input, "is_floating_point").dtype) in _FLOAT_DTYPES
def is_complex(input: Tensor) -> bool: return _canon_dtype(_require_tensor(input, "is_complex").dtype) in _ffi.COMPLEX_DTYPES
def is_signed(input: Tensor) -> bool: return _canon_dtype(_require_tensor(input, "is_signed").dtype) in _SIGNED_DTYPES
def is_inference_mode_enabled() -> bool: return ops.is_inference_mode()


def is_nonzero(input: Tensor) -> bool:
    t = _require_tensor(input, "is_nonzero")
    n = int(t.numel()) if callable(t.numel) else int(t.numel)
    if n != 1:
        msg = "Boolean value of Tensor with no values is ambiguous" if n == 0 else "Boolean value of Tensor with more than one value is ambiguous"
        raise _ffi.FireError(msg, code="INVALID_ARGUMENT")
    return bool(t.item() != 0)

def is_same_size(t1: Tensor, t2: Tensor) -> bool: return tuple(_require_tensor(t1, "is_same_size").shape) == tuple(_require_tensor(t2, "is_same_size").shape)
def concat(tensors: Sequence[Tensor], dim: int = 0) -> Tensor: return ops.cat(tensors, dim=dim)
concatenate = concat

def clip(input: Tensor, min: float | int | Tensor | None = None, max: float | int | Tensor | None = None) -> Tensor:
    if min is None and max is None:
        return input.clamp(min=min, max=max)
    if not isinstance(min, Tensor) and not isinstance(max, Tensor) and _canon_dtype(input.dtype) in _FLOAT_DTYPES:
        return input.clamp(min=min, max=max)
    out = input
    if min is not None:
        if isinstance(min, Tensor):
            out = ops.maximum(out, min)
        elif _canon_dtype(out.dtype) in _FLOAT_DTYPES:
            out = out.clamp(min=min)
        else:
            a, b = _pair_tensors(out, min)
            out = ops.maximum(a, b)
    if max is not None:
        if isinstance(max, Tensor):
            out = ops.minimum(out, max)
        elif _canon_dtype(out.dtype) in _FLOAT_DTYPES:
            out = out.clamp(max=max)
        else:
            a, b = _pair_tensors(out, max)
            out = ops.minimum(a, b)
    return out

def clamp_min(input: Tensor, min: float | int | Tensor) -> Tensor: return clip(input, min=min)
def clamp_max(input: Tensor, max: float | int | Tensor) -> Tensor: return clip(input, max=max)

def _tensor_with_scalar(t: Tensor, sc: float | int, *, promote_float: bool) -> tuple[Tensor, Tensor]:
    dt = _canon_dtype(t.dtype)
    is_real_flt_or_c = dt in _FLOAT_DTYPES or dt in _ffi.COMPLEX_DTYPES
    if (promote_float or isinstance(sc, float)) and not is_real_flt_or_c:
        target = factories._default_dtype()
    elif dt == "bool" and isinstance(sc, int) and not isinstance(sc, bool):
        target = "i64"
    else:
        target = dt
    tt = t if dt == target else t.to(dtype=target)
    return (tt, factories.full((), sc, dtype=target, device=tt.device))

def _pair_tensors(a: Tensor | float | int, b: Tensor | float | int, *, promote_float: bool = False) -> tuple[Tensor, Tensor]:
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        dt_a, dt_b = _canon_dtype(a.dtype), _canon_dtype(b.dtype)
        target = _promote_dtype(dt_a, dt_b)
        if promote_float and target not in _FLOAT_DTYPES and target not in _ffi.COMPLEX_DTYPES:
            target = factories._default_dtype()
        return (a if dt_a == target else a.to(dtype=target), b if dt_b == target else b.to(dtype=target))
    if isinstance(a, Tensor):
        return _tensor_with_scalar(a, b, promote_float=promote_float)
    if isinstance(b, Tensor):
        tb, ta = _tensor_with_scalar(b, a, promote_float=promote_float)
        return (ta, tb)
    raise TypeError("At least one operand must be a Tensor")

def true_divide(input: Tensor | float | int, other: Tensor | float | int) -> Tensor:
    a, b = _pair_tensors(input, other, promote_float=True)
    return ops.div(a, b)

def _rounded_divide(input: Tensor | float | int, other: Tensor | float | int, mode: str) -> Tensor:
    a, b = _pair_tensors(input, other, promote_float=False)
    dt = _canon_dtype(a.dtype)
    if dt in _ffi.COMPLEX_DTYPES:
        raise _ffi.FireError(f"divide(rounding_mode={mode!r}) does not support complex dtypes", code="DTYPE_MISMATCH")
    round_fn = ops_ext.floor if mode == "floor" else ops_ext.trunc
    if dt in _FLOAT_DTYPES:
        return round_fn(ops.div(a, b))
    out_dt = "i64" if dt == "bool" else dt
    return round_fn(ops.div(a.to(dtype="f64"), b.to(dtype="f64"))).to(dtype=out_dt)

def floor_divide(input: Tensor | float | int, other: Tensor | float | int) -> Tensor: return _rounded_divide(input, other, "floor")

def divide(input: Tensor | float | int, other: Tensor | float | int, *, rounding_mode: str | None = None) -> Tensor:
    if rounding_mode is None:
        return true_divide(input, other)
    if rounding_mode in ("trunc", "floor"):
        return _rounded_divide(input, other, rounding_mode)
    raise _ffi.FireError(f"divide(): expected rounding_mode None, 'trunc', or 'floor', got {rounding_mode!r}", code="INVALID_ARGUMENT")

def multiply(input: Tensor | float | int, other: Tensor | float | int) -> Tensor:
    if isinstance(input, Tensor) and isinstance(other, Tensor) and _canon_dtype(input.dtype) == _canon_dtype(other.dtype):
        return ops.mul(input, other)
    a, b = _pair_tensors(input, other)
    return ops.mul(a, b)

def subtract(input: Tensor | float | int, other: Tensor | float | int, *, alpha: float | int = 1) -> Tensor:
    rhs = other if alpha == 1 else (multiply(other, alpha) if isinstance(other, Tensor) else other * alpha)
    if isinstance(input, Tensor) and isinstance(rhs, Tensor) and _canon_dtype(input.dtype) == _canon_dtype(rhs.dtype):
        return ops.sub(input, rhs)
    a, b = _pair_tensors(input, rhs)
    return ops.sub(a, b)


def negative(input: Tensor) -> Tensor: return ops.neg(input)
def positive(input: Tensor) -> Tensor:
    t = _require_tensor(input, "positive")
    if _canon_dtype(t.dtype) == "bool":
        raise NotImplementedError("positive does not support bool tensors")
    return t
def greater(input: Tensor | float | int, other: Tensor | float | int) -> Tensor: return ops.gt(input, other) if isinstance(input, Tensor) else ops.lt(other, input)
def greater_equal(input: Tensor | float | int, other: Tensor | float | int) -> Tensor: return ops.ge(input, other) if isinstance(input, Tensor) else ops.le(other, input)
def less(input: Tensor | float | int, other: Tensor | float | int) -> Tensor: return ops.lt(input, other) if isinstance(input, Tensor) else ops.gt(other, input)
def less_equal(input: Tensor | float | int, other: Tensor | float | int) -> Tensor: return ops.le(input, other) if isinstance(input, Tensor) else ops.ge(other, input)
def not_equal(input: Tensor | float | int, other: Tensor | float | int) -> Tensor: return ops.ne(input, other) if isinstance(input, Tensor) else ops.ne(other, input)


__all__ = [
    "AminmaxResult",
    "acosh", "arccosh", "asinh", "arcsinh", "atanh", "arctanh",
    "logsumexp", "amax", "amin", "aminmax", "prod", "count_nonzero", "argwhere",
    "fliplr", "flipud", "broadcast_to", "broadcast_shapes",
    "as_tensor", "asarray", "frombuffer",
    "is_tensor", "is_floating_point", "is_complex", "is_signed", "is_nonzero",
    "is_same_size", "is_inference_mode_enabled",
    "concat", "concatenate", "clip", "clamp_min", "clamp_max",
    "divide", "floor_divide", "true_divide", "multiply", "subtract", "negative", "positive",
    "greater", "greater_equal", "less", "less_equal", "not_equal",
]
