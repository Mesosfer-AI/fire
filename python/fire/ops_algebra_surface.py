"""Wave 12 surface fused arithmetic, algebra, combinatorics, calculus, histograms & linalg ops."""

from __future__ import annotations

import collections
from ctypes import byref, c_double, c_int64, c_size_t, c_uint64
import operator
from typing import Any, NamedTuple, Sequence

from . import _ffi
from .tensor import Tensor

HistogramddResult = collections.namedtuple("histogramdd", ["hist", "bin_edges"])
LuUnpackResult = collections.namedtuple("lu_unpack", ["P", "L", "U"])


class PolarResult(NamedTuple):
    U: Tensor
    H: Tensor

    @property
    def P(self) -> Tensor:
        return self.H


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


def _check_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _ffi.FireError(f"'{name}' must be a real number, got {val!r}", code="INVALID_ARGUMENT")
    return float(val)


def addcmul(
    input: Tensor,
    tensor1: Tensor,
    tensor2: Tensor,
    *,
    value: float | int = 1,
) -> Tensor:
    """Computes broadcasted `input + value * (tensor1 * tensor2)` (`torch.addcmul`)."""
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_addcmul(input.handle, tensor1.handle, tensor2.handle, float(value))
    )


def addcdiv(
    input: Tensor,
    tensor1: Tensor,
    tensor2: Tensor,
    *,
    value: float | int = 1,
) -> Tensor:
    """Computes broadcasted `input + value * (tensor1 / tensor2)` (`torch.addcdiv`)."""
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_addcdiv(input.handle, tensor1.handle, tensor2.handle, float(value))
    )


def addmv(
    input: Tensor,
    mat: Tensor,
    vec: Tensor,
    *,
    beta: float | int = 1,
    alpha: float | int = 1,
) -> Tensor:
    """Computes `beta * input + alpha * (mat @ vec)` (`torch.addmv`)."""
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_addmv(input.handle, mat.handle, vec.handle, float(beta), float(alpha))
    )


def addbmm(
    input: Tensor,
    batch1: Tensor,
    batch2: Tensor,
    *,
    beta: float | int = 1,
    alpha: float | int = 1,
) -> Tensor:
    """Computes `beta * input + alpha * sum_b(batch1[b] @ batch2[b])` (`torch.addbmm`)."""
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_addbmm(input.handle, batch1.handle, batch2.handle, float(beta), float(alpha))
    )


def cross(input: Tensor, other: Tensor, dim: int | None = None) -> Tensor:
    """Computes the 3-element vector cross product along optional `dim` (`torch.linalg.cross`)."""
    has_d, d_val = (0, 0) if dim is None else (1, _check_i64(dim, "dim"))
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_linalg_cross(input.handle, other.handle, has_d, d_val))


def combinations(input: Tensor, r: int = 2, with_replacement: bool = False) -> Tensor:
    """Computes all length-`r` combinations of 1-D `input` (`torch.combinations`)."""
    rv = _ffi.check_size_t(r, "r")
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_combinations(input.handle, rv, int(bool(with_replacement))))


def gradient(
    input: Tensor,
    *,
    spacing: float | int | Sequence[float | int] = 1,
    dim: int | Sequence[int] | None = None,
    edge_order: int = 1,
) -> tuple[Tensor, ...]:
    """Estimates partial derivatives of `input` along `dim` (`torch.gradient`)."""
    eo = _ffi.check_size_t(edge_order, "edge_order")
    empty_dim = False
    if dim is None:
        dims_arr, n_dims, max_out = None, 0, input.ndim
    elif isinstance(dim, bool):
        raise _ffi.FireError("gradient(): 'dim' must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
    elif isinstance(dim, int) or hasattr(dim, "__index__"):
        d_val = _check_i64(dim, "dim")
        dims_arr, n_dims, max_out = (c_int64 * 1)(d_val), 1, 1
    elif isinstance(dim, Sequence) and not isinstance(dim, (str, bytes, bytearray)):
        dim_vals = [_check_i64(d, "dim") for d in dim]
        if not dim_vals:
            empty_dim = True
            dims_arr, n_dims, max_out = None, 0, 0
        else:
            dims_arr, n_dims, max_out = (c_int64 * len(dim_vals))(*dim_vals), len(dim_vals), len(dim_vals)
    else:
        raise _ffi.FireError(f"gradient(): invalid dim type {type(dim).__name__}", code="INVALID_ARGUMENT")

    if spacing is None:
        sp_arr, n_sp = None, 0
    elif isinstance(spacing, bool):
        raise _ffi.FireError("gradient(): 'spacing' must be a number or sequence, not bool", code="INVALID_ARGUMENT")
    elif isinstance(spacing, (int, float)):
        sp_arr, n_sp = (c_double * 1)(float(spacing)), 1
    elif isinstance(spacing, Sequence) and not isinstance(spacing, (str, bytes, bytearray)):
        sp_vals = [_check_float(s, "spacing") for s in spacing]
        if empty_dim:
            if sp_vals:
                raise _ffi.FireError(
                    f"gradient(): spacing length ({len(sp_vals)}) must match empty dim length (0)",
                    code="INVALID_ARGUMENT",
                )
        elif not sp_vals and max_out > 0:
            raise _ffi.FireError("gradient(): spacing sequence cannot be empty", code="INVALID_ARGUMENT")
        sp_arr = (c_double * len(sp_vals))(*sp_vals) if sp_vals else None
        n_sp = len(sp_vals)
    else:
        raise _ffi.FireError(
            f"gradient(): spacing must be a scalar or sequence of floats, got {type(spacing).__name__}",
            code="INVALID_ARGUMENT",
        )

    if empty_dim:
        if eo not in (1, 2):
            raise _ffi.FireError(f"gradient(): edge_order must be 1 or 2, got {eo}", code="INVALID_ARGUMENT")
        return ()

    out_buf = (c_uint64 * max_out)() if max_out > 0 else None
    out_count = c_size_t(0)
    _ffi.check_status(
        _ffi.get_lib().fire_tensor_gradient(
            input.handle, sp_arr, n_sp, dims_arr, n_dims, eo, out_buf, max_out, byref(out_count)
        )
    )
    cnt = int(out_count.value)
    if cnt == 0:
        return ()
    return tuple(_ffi.wrap_handles_safe([int(out_buf[i]) for i in range(cnt)], Tensor._from_handle))  # type: ignore[index]


def _parse_histogramdd_range(
    rng: Sequence[Any], n_dims: int
) -> tuple[Any, Any]:
    if isinstance(rng, (str, bytes, bytearray)) or not isinstance(rng, Sequence):
        raise _ffi.FireError("histogramdd(): range must be a sequence of bounds", code="INVALID_ARGUMENT")
    items = list(rng)
    if items and isinstance(items[0], Sequence) and not isinstance(items[0], (str, bytes, bytearray)):
        lo_vals: list[float] = []
        hi_vals: list[float] = []
        for pair in items:
            if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes, bytearray)) or len(pair) != 2:
                raise _ffi.FireError("histogramdd(): each range entry must be a (lo, hi) pair", code="INVALID_ARGUMENT")
            lo_vals.append(_check_float(pair[0], "range"))
            hi_vals.append(_check_float(pair[1], "range"))
    else:
        if len(items) % 2 != 0:
            raise _ffi.FireError(
                f"histogramdd(): flat range length must be even (2*D), got {len(items)}",
                code="INVALID_ARGUMENT",
            )
        lo_vals = [_check_float(items[2 * i], "range") for i in range(len(items) // 2)]
        hi_vals = [_check_float(items[2 * i + 1], "range") for i in range(len(items) // 2)]
    if len(lo_vals) != n_dims:
        raise _ffi.FireError(
            f"histogramdd(): range length ({len(lo_vals)}) must match bins length ({n_dims})",
            code="INVALID_ARGUMENT",
        )
    lo_arr = (c_double * n_dims)(*lo_vals) if n_dims > 0 else None
    hi_arr = (c_double * n_dims)(*hi_vals) if n_dims > 0 else None
    return (lo_arr, hi_arr)


def histogramdd(
    input: Tensor,
    bins: int | Sequence[int],
    *,
    range: Sequence[Any] | None = None,
    weight: Tensor | None = None,
    density: bool = False,
) -> HistogramddResult:
    """Computes a multidimensional histogram `(hist, bin_edges)` (`torch.histogramdd`)."""
    if weight is not None:
        raise _ffi.FireError("histogramdd(): weight parameter is not supported", code="INVALID_ARGUMENT")
    if isinstance(bins, bool):
        raise _ffi.FireError("histogramdd(): bins must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
    if isinstance(bins, int) or hasattr(bins, "__index__"):
        b_val = _ffi.check_size_t(bins, "bins")
        d_count = input.shape[-1] if input.ndim >= 2 else 1
        bins_list = [b_val] * d_count
    elif isinstance(bins, Sequence) and not isinstance(bins, (str, bytes, bytearray)):
        bins_list = [_ffi.check_size_t(b, "bins") for b in bins]
    else:
        raise _ffi.FireError(
            f"histogramdd(): bins must be an int or sequence of ints, got {type(bins).__name__}",
            code="INVALID_ARGUMENT",
        )

    bins_arr, n_bins = _ffi.shape_array(bins_list)
    if range is None:
        lo_arr, hi_arr, has_range = None, None, 0
    else:
        lo_arr, hi_arr = _parse_histogramdd_range(range, n_bins)
        has_range = 1

    out_hist = c_uint64(0)
    out_edges = (c_uint64 * n_bins)() if n_bins > 0 else None
    _ffi.check_status(
        _ffi.get_lib().fire_tensor_histogramdd(
            input.handle, bins_arr, n_bins, lo_arr, hi_arr, has_range,
            int(bool(density)), byref(out_hist), out_edges, n_bins,
        )
    )
    raw = [int(out_hist.value)]
    if out_edges is not None:
        raw.extend(int(h) for h in out_edges)
    wrapped = _ffi.wrap_handles_safe(raw, Tensor._from_handle)
    return HistogramddResult(wrapped[0], tuple(wrapped[1:]))


def cholesky_inverse(input: Tensor, upper: bool = False) -> Tensor:
    """Computes the inverse of a symmetric/Hermitian PD matrix from its Cholesky factor (`torch.cholesky_inverse`)."""
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_cholesky_inverse(input.handle, int(bool(upper))))


def lu_unpack(
    LU_data: Tensor,
    LU_pivots: Tensor,
    unpack_data: bool = True,
    unpack_pivots: bool = True,
) -> LuUnpackResult:
    """Unpacks LU factors `(LU_data, LU_pivots)` into `(P, L, U)` (`torch.lu_unpack`)."""
    do_data, do_pivots = bool(unpack_data), bool(unpack_pivots)
    out_p, out_l, out_u = c_uint64(0), c_uint64(0), c_uint64(0)
    _ffi.check_status(
        _ffi.get_lib().fire_tensor_lu_unpack(
            LU_data.handle, LU_pivots.handle,
            int(do_data), int(do_pivots),
            byref(out_p), byref(out_l), byref(out_u),
        )
    )
    active: list[int] = []
    if do_pivots:
        active.append(int(out_p.value))
    if do_data:
        active.append(int(out_l.value))
        active.append(int(out_u.value))
    wrapped = _ffi.wrap_handles_safe(active, Tensor._from_handle)
    p_t: Tensor | None = wrapped[0] if do_pivots else None
    off = 1 if do_pivots else 0
    l_t: Tensor | None = wrapped[off] if do_data else None
    u_t: Tensor | None = wrapped[off + 1] if do_data else None
    return LuUnpackResult(p_t, l_t, u_t)


def linalg_polar(A: Tensor) -> PolarResult:
    """Computes the right polar decomposition `A = U @ H` (`torch.linalg.polar`)."""
    out_u, out_h = c_uint64(0), c_uint64(0)
    _ffi.check_status(_ffi.get_lib().fire_tensor_linalg_polar(A.handle, byref(out_u), byref(out_h)))
    u_t, h_t = _ffi.wrap_handles_safe((out_u.value, out_h.value), Tensor._from_handle)
    return PolarResult(u_t, h_t)


def index_put(
    input: Tensor,
    indices: Sequence[Tensor],
    values: Tensor,
    accumulate: bool = False,
) -> Tensor:
    """Out-of-place multi-tensor indexed assignment or accumulation (`torch.index_put`)."""
    if isinstance(indices, (str, bytes, bytearray)) or not isinstance(indices, Sequence):
        raise _ffi.FireError("index_put(): indices must be a sequence of Tensor", code="INVALID_ARGUMENT")
    handles: list[int] = []
    for idx in indices:
        if not isinstance(idx, Tensor):
            raise _ffi.FireError(
                f"index_put(): indices must contain Tensor elements, got {type(idx).__name__}",
                code="INVALID_ARGUMENT",
            )
        handles.append(idx.handle)
    arr, n = _ffi.handle_array(handles)
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_index_put(input.handle, arr, n, values.handle, int(bool(accumulate)))
    )


__all__ = [
    "HistogramddResult", "LuUnpackResult", "PolarResult",
    "addcmul", "addcdiv", "addmv", "addbmm", "cross", "combinations",
    "gradient", "histogramdd", "cholesky_inverse", "lu_unpack", "linalg_polar", "index_put",
]
