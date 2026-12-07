"""Wave 13 longtail functional ops (`kron`, `ger`, `msort`, `renorm`, `hardshrink`, views & predicates)."""

from __future__ import annotations

from ctypes import c_int64, c_uint64
import operator
from typing import Any, Sequence

from . import _ffi, _ffi_longtail_tensor
from .tensor import Tensor


def _as_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise _ffi.FireError(f"'{name}' must be an int, not bool", code="INVALID_ARGUMENT")
    try:
        return operator.index(val)
    except TypeError as exc:
        raise _ffi.FireError(f"'{name}' must be an int, got {val!r}", code="INVALID_ARGUMENT") from exc


def _check_i64(val: Any, name: str) -> int:
    iv = _as_int(val, name)
    if iv < _ffi._I64_MIN or iv > _ffi._I64_MAX:
        raise _ffi.FireError(f"'{name}' ({iv}) overflows signed 64-bit int", code="INVALID_ARGUMENT")
    return iv


def _check_oob_usize(val: Any, name: str) -> int:
    iv = _as_int(val, name)
    if iv < 0 or iv > _ffi._MAX_SIZE_T:
        raise _ffi.FireError(f"'{name}' ({iv}) out of bounds", code="OUT_OF_BOUNDS")
    return iv


def _check_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _ffi.FireError(f"'{name}' must be a real number, got {val!r}", code="INVALID_ARGUMENT")
    return float(val)


def _i64_array(vals: Sequence[Any], name: str) -> tuple[Any, int]:
    if isinstance(vals, (str, bytes, bytearray)) or not isinstance(vals, Sequence):
        raise _ffi.FireError(f"'{name}' must be a sequence of ints", code="INVALID_ARGUMENT")
    ints = [_check_i64(v, name) for v in vals]
    return ((c_int64 * len(ints))(*ints), len(ints)) if ints else (None, 0)


def _unpack_varargs(args: tuple[Any, ...]) -> Sequence[Any]:
    if len(args) == 1 and isinstance(args[0], Sequence) and not isinstance(args[0], (str, bytes, bytearray)):
        return args[0]
    return args


def _maybe_out(res: Tensor, out: Tensor | None) -> Tensor:
    if out is None:
        return res
    if not isinstance(out, Tensor):
        raise _ffi.FireError(f"'out' must be a Tensor, got {type(out).__name__}", code="INVALID_ARGUMENT")
    if tuple(out.shape) != tuple(res.shape):
        raise _ffi.FireError(
            f"out tensor shape {tuple(out.shape)} does not match result shape {tuple(res.shape)}",
            code="SHAPE_MISMATCH",
        )
    out.copy_(res)
    return out


def kron(input: Tensor, other: Tensor, *, out: Tensor | None = None) -> Tensor:
    return _maybe_out(Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_kron(input._handle, other._handle)), out)

def ger(input: Tensor, vec2: Tensor, *, out: Tensor | None = None) -> Tensor:
    return _maybe_out(Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_ger(input._handle, vec2._handle)), out)

def msort(input: Tensor, *, out: Tensor | None = None) -> Tensor:
    return _maybe_out(Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_msort(input._handle)), out)

def renorm(input: Tensor, p: float, dim: int, maxnorm: float, *, out: Tensor | None = None) -> Tensor:
    h = _ffi_longtail_tensor.get_lib().fire_renorm(
        input._handle, _check_float(p, "p"), _check_i64(dim, "dim"), _check_float(maxnorm, "maxnorm")
    )
    return _maybe_out(Tensor._from_handle(h), out)

def hardshrink(input: Tensor, lambd: float = 0.5, *, out: Tensor | None = None) -> Tensor:
    return _maybe_out(
        Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_hardshrink(input._handle, _check_float(lambd, "lambd"))), out
    )

def unflatten(input: Tensor, dim: int, sizes: Sequence[int]) -> Tensor:
    arr, n = _i64_array(sizes, "sizes")
    return Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_tensor_unflatten(input._handle, _check_i64(dim, "dim"), arr, n))

def isreal(input: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_tensor_isreal(input._handle))

def narrow_copy(input: Tensor, dim: int, start: int, length: int, *, out: Tensor | None = None) -> Tensor:
    d, s = _check_i64(dim, "dim"), _as_int(start, "start")
    if s < 0:
        rank = input.ndim
        norm_d = d + rank if d < 0 else d
        if 0 <= norm_d < rank:
            s += int(input.shape[norm_d])
    h = _ffi_longtail_tensor.get_lib().fire_tensor_narrow_copy(
        input._handle, d, _check_oob_usize(s, "start"), _check_oob_usize(length, "length")
    )
    return _maybe_out(Tensor._from_handle(h), out)

def expand_copy(
    input: Tensor, *sizes: Any, size: Sequence[int] | None = None, implicit: bool = False, out: Tensor | None = None
) -> Tensor:
    _ = implicit
    if size is not None:
        if sizes:
            raise _ffi.FireError("Duplicate 'size' argument in expand_copy()", code="INVALID_ARGUMENT")
        raw: Sequence[Any] = size
    else:
        raw = _unpack_varargs(sizes)
    arr, rank = _i64_array(raw, "size")
    return _maybe_out(Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_tensor_expand_copy(input._handle, arr, rank)), out)

def split_with_sizes(input: Tensor, split_sizes: Sequence[int], dim: int = 0) -> tuple[Tensor, ...]:
    if isinstance(split_sizes, (str, bytes, bytearray)) or not isinstance(split_sizes, Sequence):
        raise _ffi.FireError("'split_sizes' must be a sequence of non-negative ints", code="INVALID_ARGUMENT")
    sz_arr, n = _ffi.shape_array([_ffi.check_size_t(s, "split_sizes") for s in split_sizes])
    out_buf = (c_uint64 * n)() if n > 0 else None
    cnt = _ffi.check_nonneg(
        _ffi_longtail_tensor.get_lib().fire_tensor_split_with_sizes(input._handle, sz_arr, n, _check_i64(dim, "dim"), out_buf, n)
    )
    return () if cnt == 0 else tuple(_ffi.wrap_handles_safe([int(out_buf[i]) for i in range(cnt)], Tensor._from_handle))  # type: ignore[index]

def sum_to_size(input: Tensor, *size: Any) -> Tensor:
    arr, rank = _ffi.shape_array([_ffi.check_size_t(d, "size") for d in _unpack_varargs(size)])
    return Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_tensor_sum_to_size(input._handle, arr, rank))

def is_same_size(input: Tensor, other: Tensor) -> bool:
    if not isinstance(other, Tensor):
        raise TypeError(f"is_same_size(): expected Tensor for 'other', got {type(other).__name__}")
    return bool(_ffi.check_nonneg(_ffi_longtail_tensor.get_lib().fire_tensor_is_same_size(input._handle, other._handle)))


__all__ = [
    "kron", "ger", "msort", "renorm", "hardshrink", "unflatten", "isreal",
    "narrow_copy", "expand_copy", "split_with_sizes", "sum_to_size", "is_same_size",
]
