"""Wave 11 Group 24 order statistics, NaN reductions, elementary math, view/split, scatter & BLAS ops."""

from __future__ import annotations

from ctypes import byref, c_double, c_uint64
from typing import Any, NamedTuple, Sequence

from . import _ffi, _ffi_dropin, ops_comp
from .tensor import Tensor


class MedianResult(NamedTuple):
    values: Tensor
    indices: Tensor


class KthvalueResult(NamedTuple):
    values: Tensor
    indices: Tensor


class ModeResult(NamedTuple):
    values: Tensor
    indices: Tensor


def _opt_dims_array(dim: int | Sequence[int] | None) -> tuple[Any, int, int]:
    if dim is None:
        return (None, 0, 0)
    if isinstance(dim, int) and not isinstance(dim, bool):
        arr, n = _ffi.signed_shape_array([int(dim)])
        return (arr, n, 1)
    arr, n = _ffi.signed_shape_array([_ffi.check_ssize_t(d, "dim") for d in dim])
    return (arr, n, 1)


def _resolve_correction(correction: int | None, unbiased: bool | None) -> int:
    if correction is not None and unbiased is not None:
        raise ValueError("Cannot specify both 'correction' and 'unbiased'")
    if correction is not None:
        return _ffi.check_size_t(correction, "correction")
    return 0 if unbiased is False else 1


# ============================================================================
# Order Statistics, NaN Reductions, Covariance & Stat-Mean
# ============================================================================

def median(input: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor | MedianResult:
    if dim is None:
        return Tensor._from_handle(_ffi.get_lib().fire_median_scalar(input.handle, 0))
    idx_h = c_uint64(0)
    val_h = _ffi.get_lib().fire_median_dim(input.handle, _ffi.check_ssize_t(dim, "dim"), int(bool(keepdim)), 0, byref(idx_h))
    return MedianResult(*_ffi.wrap_handles_safe((val_h, idx_h.value), Tensor._from_handle))


def nanmedian(input: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor | MedianResult:
    if dim is None:
        return Tensor._from_handle(_ffi.get_lib().fire_median_scalar(input.handle, 1))
    idx_h = c_uint64(0)
    val_h = _ffi.get_lib().fire_median_dim(input.handle, _ffi.check_ssize_t(dim, "dim"), int(bool(keepdim)), 1, byref(idx_h))
    return MedianResult(*_ffi.wrap_handles_safe((val_h, idx_h.value), Tensor._from_handle))


def kthvalue(input: Tensor, k: int, dim: int = -1, keepdim: bool = False) -> KthvalueResult:
    kv = _ffi.check_size_t(k, "k")
    idx_h = c_uint64(0)
    val_h = _ffi.get_lib().fire_kthvalue(input.handle, kv, _ffi.check_ssize_t(dim, "dim"), int(bool(keepdim)), byref(idx_h))
    return KthvalueResult(*_ffi.wrap_handles_safe((val_h, idx_h.value), Tensor._from_handle))


def mode(input: Tensor, dim: int = -1, keepdim: bool = False) -> ModeResult:
    idx_h = c_uint64(0)
    val_h = _ffi.get_lib().fire_mode(input.handle, _ffi.check_ssize_t(dim, "dim"), int(bool(keepdim)), byref(idx_h))
    return ModeResult(*_ffi.wrap_handles_safe((val_h, idx_h.value), Tensor._from_handle))


def _quantile_impl(
    input: Tensor,
    q: float | int | Sequence[float] | Tensor,
    dim: int | None,
    keepdim: bool,
    interpolation: str,
    ignore_nan: int,
) -> Tensor:
    key = interpolation.strip().lower()
    if key not in _ffi_dropin.QUANTILE_INTERP_CODES:
        raise _ffi.FireError(f"Invalid quantile interpolation '{interpolation}'", code="INVALID_ARGUMENT")
    if isinstance(q, Tensor):
        if q.ndim == 0:
            q_vals, is_scalar = [float(q.item())], 1
        elif q.ndim == 1:
            q_vals, is_scalar = [float(v) for v in q.tolist()], 0
        else:
            raise _ffi.FireError(f"quantile q tensor must be 0-D or 1-D, got {q.ndim}-D", code="INVALID_ARGUMENT")
    elif isinstance(q, (int, float)) and not isinstance(q, bool):
        q_vals, is_scalar = [float(q)], 1
    else:
        q_vals, is_scalar = [float(v) for v in q], 0
    q_arr = (c_double * len(q_vals))(*q_vals) if q_vals else None
    has_d, d_val = (0, 0) if dim is None else (1, _ffi.check_ssize_t(dim, "dim"))
    return Tensor._from_handle(
        _ffi.get_lib().fire_quantile(
            input.handle, q_arr, len(q_vals), is_scalar, has_d, d_val,
            int(bool(keepdim)), _ffi_dropin.QUANTILE_INTERP_CODES[key], ignore_nan,
        )
    )


def quantile(input: Tensor, q: float | int | Sequence[float] | Tensor, dim: int | None = None, keepdim: bool = False, *, interpolation: str = "linear") -> Tensor:
    return _quantile_impl(input, q, dim, keepdim, interpolation, 0)
def nanquantile(input: Tensor, q: float | int | Sequence[float] | Tensor, dim: int | None = None, keepdim: bool = False, *, interpolation: str = "linear") -> Tensor:
    return _quantile_impl(input, q, dim, keepdim, interpolation, 1)
def nansum(input: Tensor, dim: int | Sequence[int] | None = None, keepdim: bool = False, *, dtype: str | None = None) -> Tensor:
    x = input if dtype is None else input.to(dtype=dtype)
    arr, nd, has_d = _opt_dims_array(dim)
    return Tensor._from_handle(_ffi.get_lib().fire_nan_reduce(x.handle, arr, nd, has_d, int(bool(keepdim)), 0))
def nanmean(input: Tensor, dim: int | Sequence[int] | None = None, keepdim: bool = False, *, dtype: str | None = None) -> Tensor:
    x = input if dtype is None else input.to(dtype=dtype)
    arr, nd, has_d = _opt_dims_array(dim)
    return Tensor._from_handle(_ffi.get_lib().fire_nan_reduce(x.handle, arr, nd, has_d, int(bool(keepdim)), 1))
def cov(input: Tensor, *, correction: int = 1, fweights: Tensor | None = None, aweights: Tensor | None = None) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_cov(input.handle, _ffi.check_size_t(correction, "correction"), 0 if fweights is None else fweights.handle, 0 if aweights is None else aweights.handle))
def corrcoef(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_corrcoef(input.handle))


def _stat_mean_impl(input: Tensor, dim: int | Sequence[int] | None, correction: int | None, keepdim: bool, unbiased: bool | None, is_std: int) -> tuple[Tensor, Tensor]:
    arr, nd, has_d = _opt_dims_array(dim)
    corr = _resolve_correction(correction, unbiased)
    mean_h = c_uint64(0)
    stat_h = _ffi.get_lib().fire_stat_mean(input.handle, arr, nd, has_d, corr, int(bool(keepdim)), is_std, byref(mean_h))
    s_t, m_t = _ffi.wrap_handles_safe((stat_h, mean_h.value), Tensor._from_handle)
    return (s_t, m_t)


def std_mean(input: Tensor, dim: int | Sequence[int] | None = None, *, correction: int | None = None, keepdim: bool = False, unbiased: bool | None = None) -> tuple[Tensor, Tensor]:
    return _stat_mean_impl(input, dim, correction, keepdim, unbiased, 1)
def var_mean(input: Tensor, dim: int | Sequence[int] | None = None, *, correction: int | None = None, keepdim: bool = False, unbiased: bool | None = None) -> tuple[Tensor, Tensor]:
    return _stat_mean_impl(input, dim, correction, keepdim, unbiased, 0)


# ============================================================================
# Elementary Math & View / Split Helpers
# ============================================================================

def _unary_math(name: str, x: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_dropin_unary_math(_ffi_dropin.UNARY_MATH_CODES[name], x.handle))


def _binary_math(name: str, a: Tensor, b: Tensor) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_dropin_binary_math(_ffi_dropin.BINARY_MATH_CODES[name], a.handle, b.handle)
    )


def log2(input: Tensor) -> Tensor: return _unary_math("log2", input)
def log10(input: Tensor) -> Tensor: return _unary_math("log10", input)
def deg2rad(input: Tensor) -> Tensor: return _unary_math("deg2rad", input)
def rad2deg(input: Tensor) -> Tensor: return _unary_math("rad2deg", input)
def frac(input: Tensor) -> Tensor: return _unary_math("frac", input)
def logaddexp(input: Tensor, other: Tensor) -> Tensor: return _binary_math("logaddexp", input, other)
def logaddexp2(input: Tensor, other: Tensor) -> Tensor: return _binary_math("logaddexp2", input, other)
def fmax(input: Tensor, other: Tensor) -> Tensor: return _binary_math("fmax", input, other)
def fmin(input: Tensor, other: Tensor) -> Tensor: return _binary_math("fmin", input, other)


def float_power(input: Tensor, exponent: Tensor | float | int) -> Tensor:
    if isinstance(exponent, Tensor):
        return _binary_math("float_power", input, exponent)
    if isinstance(exponent, bool) or not isinstance(exponent, (int, float)):
        raise _ffi.FireError(f"Unsupported float_power exponent type: {type(exponent).__name__}", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_float_power_scalar(input.handle, float(exponent)))


def _axis_split(op_name: str, input: Tensor, indices_or_sections: int | Sequence[int] | Tensor, dim: int) -> tuple[Tensor, ...]:
    if isinstance(indices_or_sections, int) and not isinstance(indices_or_sections, bool):
        sec = _ffi.check_size_t(indices_or_sections, "sections")
        if sec <= 0 or input.shape[dim] % sec != 0:
            raise _ffi.FireError(
                f"{op_name}(): dimension {dim} of size {input.shape[dim]} is not evenly divisible by {sec}",
                code="INVALID_ARGUMENT",
            )
    return ops_comp.tensor_split(input, indices_or_sections, dim=dim)


def hsplit(input: Tensor, indices_or_sections: int | Sequence[int] | Tensor) -> tuple[Tensor, ...]:
    if input.ndim == 0:
        raise _ffi.FireError("hsplit(): requires a tensor with at least 1 dimension", code="INVALID_ARGUMENT")
    return _axis_split("hsplit", input, indices_or_sections, 0 if input.ndim == 1 else 1)


def vsplit(input: Tensor, indices_or_sections: int | Sequence[int] | Tensor) -> tuple[Tensor, ...]:
    if input.ndim < 2:
        raise _ffi.FireError(f"vsplit(): requires rank >= 2, got {input.ndim}D", code="INVALID_ARGUMENT")
    return _axis_split("vsplit", input, indices_or_sections, 0)


def dsplit(input: Tensor, indices_or_sections: int | Sequence[int] | Tensor) -> tuple[Tensor, ...]:
    if input.ndim < 3:
        raise _ffi.FireError(f"dsplit(): requires rank >= 3, got {input.ndim}D", code="INVALID_ARGUMENT")
    return _axis_split("dsplit", input, indices_or_sections, 2)


def _atleast_1d_one(t: Tensor) -> Tensor:
    return t.unsqueeze(0) if t.ndim == 0 else t


def _atleast_2d_one(t: Tensor) -> Tensor:
    if t.ndim == 0:
        return t.unsqueeze(0).unsqueeze(0)
    return t.unsqueeze(0) if t.ndim == 1 else t


def _atleast_3d_one(t: Tensor) -> Tensor:
    if t.ndim == 0:
        return t.unsqueeze(0).unsqueeze(0).unsqueeze(0)
    if t.ndim == 1:
        return t.unsqueeze(0).unsqueeze(2)
    return t.unsqueeze(2) if t.ndim == 2 else t


def atleast_1d(*tensors: Tensor) -> Tensor | tuple[Tensor, ...]:
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        return tuple(_atleast_1d_one(t) for t in tensors[0])
    return _atleast_1d_one(tensors[0]) if len(tensors) == 1 else tuple(_atleast_1d_one(t) for t in tensors)


def atleast_2d(*tensors: Tensor) -> Tensor | tuple[Tensor, ...]:
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        return tuple(_atleast_2d_one(t) for t in tensors[0])
    return _atleast_2d_one(tensors[0]) if len(tensors) == 1 else tuple(_atleast_2d_one(t) for t in tensors)


def atleast_3d(*tensors: Tensor) -> Tensor | tuple[Tensor, ...]:
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        return tuple(_atleast_3d_one(t) for t in tensors[0])
    return _atleast_3d_one(tensors[0]) if len(tensors) == 1 else tuple(_atleast_3d_one(t) for t in tensors)


def ravel(input: Tensor) -> Tensor:
    return input.reshape(input.numel)


def as_strided(
    input: Tensor, size: Sequence[int], stride: Sequence[int], storage_offset: int | None = None
) -> Tensor:
    if len(size) != len(stride):
        raise _ffi.FireError("as_strided(): size and stride must have equal length", code="INVALID_ARGUMENT")
    sz_arr, rank = _ffi.shape_array(size)
    st_arr, _ = _ffi.shape_array(stride)
    has_off, off_val = (0, 0) if storage_offset is None else (1, _ffi.check_size_t(storage_offset, "storage_offset"))
    return Tensor._from_handle(_ffi.get_lib().fire_as_strided(input.handle, sz_arr, st_arr, rank, has_off, off_val))


# ============================================================================
# Scatter, Segment, Indexing, View-Scatters & BLAS
# ============================================================================

def scatter_reduce(
    input: Tensor, dim: int, index: Tensor, src: Tensor, reduce: str, *, include_self: bool = True
) -> Tensor:
    key = reduce.strip().lower()
    if key not in _ffi_dropin.SCATTER_REDUCE_CODES:
        raise _ffi.FireError(f"Unsupported scatter_reduce mode '{reduce}'", code="INVALID_ARGUMENT")
    return Tensor._from_handle(
        _ffi.get_lib().fire_scatter_reduce(
            input.handle, _ffi.check_ssize_t(dim, "dim"), index.handle, src.handle,
            _ffi_dropin.SCATTER_REDUCE_CODES[key], int(bool(include_self)),
        )
    )


def index_reduce(
    input: Tensor, dim: int, index: Tensor, source: Tensor, reduce: str, *, include_self: bool = True
) -> Tensor:
    key = reduce.strip().lower()
    if key not in _ffi_dropin.SCATTER_REDUCE_CODES:
        raise _ffi.FireError(f"Unsupported index_reduce mode '{reduce}'", code="INVALID_ARGUMENT")
    return Tensor._from_handle(
        _ffi.get_lib().fire_index_reduce(
            input.handle, _ffi.check_ssize_t(dim, "dim"), index.handle, source.handle,
            _ffi_dropin.SCATTER_REDUCE_CODES[key], int(bool(include_self)),
        )
    )


def segment_reduce(
    data: Tensor,
    reduce: str,
    *,
    lengths: Tensor | None = None,
    offsets: Tensor | None = None,
    axis: int = 0,
    unsafe: bool = False,
    initial: float | None = None,
) -> Tensor:
    _ = unsafe
    key = reduce.strip().lower()
    if key not in _ffi_dropin.SEGMENT_REDUCE_CODES:
        raise _ffi.FireError(f"Unsupported segment_reduce mode '{reduce}'", code="INVALID_ARGUMENT")
    has_init, init_val = (0, 0.0) if initial is None else (1, float(initial))
    return Tensor._from_handle(
        _ffi.get_lib().fire_segment_reduce(
            data.handle, _ffi_dropin.SEGMENT_REDUCE_CODES[key],
            0 if lengths is None else lengths.handle,
            0 if offsets is None else offsets.handle,
            _ffi.check_ssize_t(axis, "axis"), has_init, init_val,
        )
    )


def take(input: Tensor, index: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_take(input.handle, index.handle))
def put(input: Tensor, index: Tensor, source: Tensor, accumulate: bool = False) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_put(input.handle, index.handle, source.handle, int(bool(accumulate))))
def put_(input: Tensor, index: Tensor, source: Tensor, accumulate: bool = False) -> Tensor:
    _ffi.check_status(_ffi.get_lib().fire_put_inplace(input.handle, index.handle, source.handle, int(bool(accumulate))))
    return input
def masked_scatter(input: Tensor, mask: Tensor, source: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_masked_scatter(input.handle, mask.handle, source.handle))


def unique_consecutive(
    input: Tensor,
    return_inverse: bool = False,
    return_counts: bool = False,
    dim: int | None = None,
) -> Tensor | tuple[Tensor, ...]:
    has_d, d_val = (0, 0) if dim is None else (1, _ffi.check_ssize_t(dim, "dim"))
    res = _ffi.take_json_string(
        _ffi.get_lib().fire_unique_consecutive_json(
            input.handle, int(bool(return_inverse)), int(bool(return_counts)), has_d, d_val
        )
    )
    raw = [int(res["output"])]
    if return_inverse:
        raw.append(int(res["inverse"]))
    if return_counts:
        raw.append(int(res["counts"]))
    wrapped = _ffi.wrap_handles_safe(raw, Tensor._from_handle)
    return wrapped[0] if len(wrapped) == 1 else tuple(wrapped)


def select_scatter(input: Tensor, src: Tensor, dim: int, index: int) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_select_scatter(
            input.handle, src.handle, _ffi.check_ssize_t(dim, "dim"), _ffi.check_ssize_t(index, "index")
        )
    )


def slice_scatter(
    input: Tensor,
    src: Tensor,
    dim: int = 0,
    start: int | None = None,
    end: int | None = None,
    step: int = 1,
) -> Tensor:
    has_s, s_val = (0, 0) if start is None else (1, _ffi.check_ssize_t(start, "start"))
    has_e, e_val = (0, 0) if end is None else (1, _ffi.check_ssize_t(end, "end"))
    return Tensor._from_handle(
        _ffi.get_lib().fire_slice_scatter(
            input.handle, src.handle, _ffi.check_ssize_t(dim, "dim"),
            has_s, s_val, has_e, e_val, _ffi.check_size_t(step, "step"),
        )
    )


def diagonal_scatter(input: Tensor, src: Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_diagonal_scatter(
            input.handle, src.handle, _ffi.check_ssize_t(offset, "offset"),
            _ffi.check_ssize_t(dim1, "dim1"), _ffi.check_ssize_t(dim2, "dim2"),
        )
    )


def _blas_bin(name: str, a: Tensor, b: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_blas_binary(_ffi_dropin.BLAS_BINARY_CODES[name], a.handle, b.handle))


def bmm(input: Tensor, mat2: Tensor) -> Tensor: return _blas_bin("bmm", input, mat2)
def mm(input: Tensor, mat2: Tensor) -> Tensor: return _blas_bin("mm", input, mat2)
def mv(input: Tensor, vec: Tensor) -> Tensor: return _blas_bin("mv", input, vec)
def dot(input: Tensor, other: Tensor) -> Tensor: return _blas_bin("dot", input, other)
def vdot(input: Tensor, other: Tensor) -> Tensor: return _blas_bin("vdot", input, other)
def inner(input: Tensor, other: Tensor) -> Tensor: return _blas_bin("inner", input, other)


def baddbmm(input: Tensor, batch1: Tensor, batch2: Tensor, *, beta: float = 1.0, alpha: float = 1.0) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_baddbmm(input.handle, batch1.handle, batch2.handle, float(beta), float(alpha)))
def addr(input: Tensor, vec1: Tensor, vec2: Tensor, *, beta: float = 1.0, alpha: float = 1.0) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_addr(input.handle, vec1.handle, vec2.handle, float(beta), float(alpha)))
def pdist(input: Tensor, p: float = 2.0) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_pdist(input.handle, float(p)))


__all__ = [
    "MedianResult", "KthvalueResult", "ModeResult",
    "median", "nanmedian", "kthvalue", "mode", "quantile", "nanquantile",
    "nansum", "nanmean", "cov", "corrcoef", "std_mean", "var_mean",
    "log2", "log10", "logaddexp", "logaddexp2", "deg2rad", "rad2deg", "frac", "fmax", "fmin", "float_power",
    "hsplit", "vsplit", "dsplit", "atleast_1d", "atleast_2d", "atleast_3d", "ravel", "as_strided",
    "scatter_reduce", "index_reduce", "segment_reduce", "take", "put", "put_", "masked_scatter",
    "unique_consecutive", "select_scatter", "slice_scatter", "diagonal_scatter",
    "bmm", "baddbmm", "mm", "mv", "dot", "vdot", "inner", "addr", "pdist",
]
