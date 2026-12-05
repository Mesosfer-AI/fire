"""Wave 7 High-Priority functional math, scan, transform, einsum, set, and scatter ops."""

from __future__ import annotations

from ctypes import byref, c_uint64
from typing import Any, Sequence

from . import _ffi, _ffi_hp
from .tensor import Tensor


def _unary_hp(name: str, x: Tensor) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_unary_hp(_ffi_hp.UNARY_HP_OP_CODES[name], x.handle)
    )


def _as_int_list(val: int | Sequence[int], name: str) -> list[int]:
    if isinstance(val, int) and not isinstance(val, bool):
        return [int(val)]
    if isinstance(val, (list, tuple)):
        return [int(v) for v in val]
    raise _ffi.FireError(f"'{name}' must be an int or sequence of ints", code="INVALID_ARGUMENT")


def _as_rhs_tensor(a: Tensor, b: Tensor | float | int) -> Tensor:
    if isinstance(b, Tensor):
        return b
    lifted = a._lift_scalar(b)
    if lifted is None:
        raise _ffi.FireError(f"Unsupported operand type: {type(b).__name__}", code="INVALID_ARGUMENT")
    return lifted


# Extended unary math ops (0=asin..13=sign)
def asin(x: Tensor) -> Tensor: return _unary_hp("asin", x)
def acos(x: Tensor) -> Tensor: return _unary_hp("acos", x)
def atan(x: Tensor) -> Tensor: return _unary_hp("atan", x)
def sinh(x: Tensor) -> Tensor: return _unary_hp("sinh", x)
def cosh(x: Tensor) -> Tensor: return _unary_hp("cosh", x)
def erf(x: Tensor) -> Tensor: return _unary_hp("erf", x)
def erfc(x: Tensor) -> Tensor: return _unary_hp("erfc", x)
def expm1(x: Tensor) -> Tensor: return _unary_hp("expm1", x)
def log1p(x: Tensor) -> Tensor: return _unary_hp("log1p", x)
def floor(x: Tensor) -> Tensor: return _unary_hp("floor", x)
def ceil(x: Tensor) -> Tensor: return _unary_hp("ceil", x)
def round(x: Tensor) -> Tensor: return _unary_hp("round", x)
def trunc(x: Tensor) -> Tensor: return _unary_hp("trunc", x)
def sign(x: Tensor) -> Tensor: return _unary_hp("sign", x)

arcsin, arccos, arctan = asin, acos, atan


def atan2(y: Tensor, x: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_atan2(y.handle, x.handle))


arctan2 = atan2


def fmod(a: Tensor, b: Tensor | float | int) -> Tensor:
    rhs = _as_rhs_tensor(a, b)
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_fmod(a.handle, rhs.handle))


def remainder(a: Tensor, b: Tensor | float | int) -> Tensor:
    rhs = _as_rhs_tensor(a, b)
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_remainder(a.handle, rhs.handle))


def lerp(start: Tensor, end: Tensor, weight: Tensor | float | int) -> Tensor:
    lib = _ffi.get_lib()
    if isinstance(weight, Tensor):
        return Tensor._from_handle(lib.fire_tensor_lerp_tensor(start.handle, end.handle, weight.handle))
    return Tensor._from_handle(lib.fire_tensor_lerp_scalar(start.handle, end.handle, float(weight)))


def nan_to_num(
    x: Tensor,
    nan: float | None = 0.0,
    posinf: float | None = None,
    neginf: float | None = None,
) -> Tensor:
    has_nan, nan_v = (0, 0.0) if nan is None else (1, float(nan))
    has_pos, pos_v = (0, 0.0) if posinf is None else (1, float(posinf))
    has_neg, neg_v = (0, 0.0) if neginf is None else (1, float(neginf))
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_nan_to_num(x.handle, has_nan, nan_v, has_pos, pos_v, has_neg, neg_v)
    )


# Scans, transforms, views, and general einsum
def cumsum(x: Tensor, dim: int) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_cumsum(x.handle, int(dim)))


def cumprod(x: Tensor, dim: int) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_cumprod(x.handle, int(dim)))


def roll(x: Tensor, shifts: int | Sequence[int], dims: int | Sequence[int] | None = None) -> Tensor:
    s_arr, s_len = _ffi.signed_shape_array(_as_int_list(shifts, "shifts"))
    if dims is None:
        d_arr, d_len = None, 0
    else:
        d_arr, d_len = _ffi.signed_shape_array(_as_int_list(dims, "dims"))
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_roll(x.handle, s_arr, s_len, d_arr, d_len))


def flip(x: Tensor, dims: int | Sequence[int]) -> Tensor:
    d_arr, d_len = _ffi.signed_shape_array(_as_int_list(dims, "dims"))
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_flip(x.handle, d_arr, d_len))


def repeat(x: Tensor, *repeats: Any) -> Tensor:
    reps = list(repeats[0]) if len(repeats) == 1 and isinstance(repeats[0], (list, tuple)) else list(repeats)
    r_arr, r_len = _ffi.shape_array([int(r) for r in reps])
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_repeat(x.handle, r_arr, r_len))


def tile(x: Tensor, dims: int | Sequence[int]) -> Tensor:
    r_arr, r_len = _ffi.shape_array(_as_int_list(dims, "dims"))
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_tile(x.handle, r_arr, r_len))


def unbind(x: Tensor, dim: int = 0) -> tuple[Tensor, ...]:
    rank = x.ndim
    if rank == 0:
        raise _ffi.FireError("unbind expects a tensor with ndim >= 1", code="INVALID_ARGUMENT")
    d = int(dim) + rank if int(dim) < 0 else int(dim)
    if d < 0 or d >= rank:
        raise _ffi.FireError(f"Dimension {dim} out of range for shape {x.shape}", code="INVALID_ARGUMENT")
    return tuple(x.select(d, i) for i in range(x.shape[d]))


def movedim(x: Tensor, source: int | Sequence[int], destination: int | Sequence[int]) -> Tensor:
    src = _as_int_list(source, "source")
    dst = _as_int_list(destination, "destination")
    if len(src) != len(dst):
        raise _ffi.FireError(
            f"movedim source and destination must have equal length, got {len(src)} and {len(dst)}",
            code="INVALID_ARGUMENT",
        )
    s_arr, n = _ffi.signed_shape_array(src)
    d_arr, _ = _ffi.signed_shape_array(dst)
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_movedim(x.handle, s_arr, d_arr, n))


moveaxis = movedim


def diag(x: Tensor, diagonal: int = 0) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_diag(x.handle, int(diagonal)))


def diagonal(x: Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_diagonal(x.handle, int(offset), int(dim1), int(dim2))
    )


def trace(x: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_trace(x.handle))


def einsum(equation: str, *operands: Any) -> Tensor:
    if len(operands) == 1 and isinstance(operands[0], (list, tuple)):
        ops_list = list(operands[0])
    else:
        ops_list = list(operands)
    arr, count = _ffi.handle_array([t.handle for t in ops_list])
    eq_bytes = str(equation).encode("utf-8")
    return Tensor._from_handle(_ffi.get_lib().fire_einsum(eq_bytes, arr, count))


# Set & discrete ops
def one_hot(indices: Tensor, num_classes: int = -1) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_one_hot(indices.handle, int(num_classes)))


def nonzero(x: Tensor, *, as_tuple: bool = False) -> Tensor | tuple[Tensor, ...]:
    nz = Tensor._from_handle(_ffi.get_lib().fire_tensor_nonzero(x.handle))
    if not as_tuple:
        return nz
    return tuple(nz.select(1, d) for d in range(x.ndim))


def unique(
    x: Tensor,
    sorted: bool = True,
    return_inverse: bool = False,
    return_counts: bool = False,
) -> Tensor | tuple[Tensor, ...]:
    inv_h = c_uint64(0)
    cnt_h = c_uint64(0)
    val_h = _ffi.check_handle(
        _ffi.get_lib().fire_tensor_unique(
            x.handle,
            int(bool(sorted)),
            int(bool(return_inverse)),
            int(bool(return_counts)),
            byref(inv_h) if return_inverse else None,
            byref(cnt_h) if return_counts else None,
        )
    )
    vals = Tensor(val_h)
    if not return_inverse and not return_counts:
        return vals
    out: list[Tensor] = [vals]
    if return_inverse:
        out.append(Tensor(int(inv_h.value)))
    if return_counts:
        out.append(Tensor(int(cnt_h.value)))
    return tuple(out)


def bincount(x: Tensor, weights: Tensor | None = None, minlength: int = 0) -> Tensor:
    ml = int(minlength)
    if ml < 0:
        raise _ffi.FireError(f"bincount minlength must be >= 0, got {ml}", code="INVALID_ARGUMENT")
    wh = 0 if weights is None else weights.handle
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_bincount(x.handle, wh, ml))


# Scatter & advanced indexing functional ops
def scatter(x: Tensor, dim: int, index: Tensor, src: Tensor | float | int) -> Tensor:
    lib = _ffi.get_lib()
    if isinstance(src, Tensor):
        return Tensor._from_handle(lib.fire_tensor_scatter(x.handle, int(dim), index.handle, src.handle))
    return Tensor._from_handle(lib.fire_tensor_scatter_scalar(x.handle, int(dim), index.handle, float(src)))


def take_along_dim(x: Tensor, indices: Tensor, dim: int | None = None) -> Tensor:
    if dim is None:
        return Tensor._from_handle(
            _ffi.get_lib().fire_tensor_take_along_dim(x.reshape(-1).handle, indices.reshape(-1).handle, 0)
        )
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_take_along_dim(x.handle, indices.handle, int(dim)))


def index_add(x: Tensor, dim: int, index: Tensor, source: Tensor, *, alpha: float = 1.0) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_index_add(x.handle, int(dim), index.handle, source.handle, float(alpha))
    )


def index_copy(x: Tensor, dim: int, index: Tensor, source: Tensor) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_index_copy(x.handle, int(dim), index.handle, source.handle)
    )


def index_fill(x: Tensor, dim: int, index: Tensor, value: float | int) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_index_fill(x.handle, int(dim), index.handle, float(value))
    )


def index_put(x: Tensor, indices: Sequence[Tensor], values: Tensor, accumulate: bool = False) -> Tensor:
    arr, n = _ffi.handle_array([idx.handle for idx in indices])
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_adv_index_put(x.handle, arr, n, values.handle, int(bool(accumulate)))
    )


# ROCm device availability queries
def rocm_is_available() -> bool:
    """Returns True if a live ROCm HIP runtime and at least one device are available."""
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_rocm_is_available()))


def rocm_device_count() -> int:
    """Returns the number of discovered ROCm devices (0 if unavailable)."""
    return _ffi.check_nonneg(_ffi.get_lib().fire_rocm_device_count())


__all__ = [
    "asin", "arcsin", "acos", "arccos", "atan", "arctan", "sinh", "cosh",
    "erf", "erfc", "expm1", "log1p", "floor", "ceil", "round", "trunc", "sign",
    "atan2", "arctan2", "fmod", "remainder", "lerp", "nan_to_num",
    "cumsum", "cumprod", "roll", "flip", "repeat", "tile", "unbind",
    "movedim", "moveaxis", "diag", "diagonal", "trace", "einsum",
    "one_hot", "nonzero", "unique", "bincount",
    "scatter", "take_along_dim", "index_add", "index_copy", "index_fill", "index_put",
    "rocm_is_available", "rocm_device_count",
]
