"""Wave 10 complementary tensor operations (scans, calculus, float/int/bitwise, layout & search)."""

from __future__ import annotations

from ctypes import byref, c_uint64
from typing import Any, NamedTuple, Sequence

from . import _ffi, _ffi_comp
from ._ops_comp_grid import (
    HistogramResult, _check_nonneg_int, _unpack_tensors, block_diag, bucketize, cartesian_prod,
    cdist, einsum_path, histc, histogram, isin, meshgrid, searchsorted, tensordot, vander,
)
from .factories import full
from .tensor import Tensor


class CummaxResult(NamedTuple):
    values: Tensor
    indices: Tensor


class CumminResult(NamedTuple):
    values: Tensor
    indices: Tensor


class FrexpResult(NamedTuple):
    mantissa: Tensor
    exponent: Tensor


def _check_i64_or_bool(val: Any, name: str) -> int:
    if isinstance(val, bool):
        return int(val)
    if _ffi.is_exact_int(val):
        return int(val)
    raise _ffi.FireError(f"'{name}' must be a Tensor, bool, or signed i64 int, got {val!r}", code="INVALID_ARGUMENT")


# ============================================================================
# Scans, Discrete Calculus & Float Manipulation
# ============================================================================

def cummax(input: Tensor, dim: int) -> CummaxResult:
    """Returns `(values, indices)` of cumulative maxima along `dim` (`torch.cummax`)."""
    d = _ffi.check_ssize_t(dim, "dim")
    idx_h = c_uint64(0)
    val_h = _ffi.get_lib().fire_tensor_cummax_cummin(input.handle, d, 1, byref(idx_h))
    return CummaxResult(*_ffi.wrap_handles_safe((val_h, idx_h.value), Tensor._from_handle))


def cummin(input: Tensor, dim: int) -> CumminResult:
    """Returns `(values, indices)` of cumulative minima along `dim` (`torch.cummin`)."""
    d = _ffi.check_ssize_t(dim, "dim")
    idx_h = c_uint64(0)
    val_h = _ffi.get_lib().fire_tensor_cummax_cummin(input.handle, d, 0, byref(idx_h))
    return CumminResult(*_ffi.wrap_handles_safe((val_h, idx_h.value), Tensor._from_handle))


def logcumsumexp(input: Tensor, dim: int) -> Tensor:
    """Computes cumulative log-sum-exp along `dim` (`torch.logcumsumexp`)."""
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_logcumsumexp(input.handle, _ffi.check_ssize_t(dim, "dim")))


def diff(
    input: Tensor,
    n: int = 1,
    dim: int = -1,
    prepend: Tensor | None = None,
    append: Tensor | None = None,
) -> Tensor:
    """Computes the `n`-th forward finite difference along `dim` (`torch.diff`)."""
    nv = _check_nonneg_int(n, "n")
    d = _ffi.check_ssize_t(dim, "dim")
    prep_h = 0 if prepend is None else prepend.handle
    app_h = 0 if append is None else append.handle
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_diff(input.handle, nv, d, prep_h, app_h))


def trapezoid(y: Tensor, x: Tensor | None = None, *, dx: float = 1.0, dim: int = -1) -> Tensor:
    """Computes composite trapezoidal integration along `dim` (`torch.trapezoid`)."""
    xh = 0 if x is None else x.handle
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_trapezoid(y.handle, xh, float(dx), _ffi.check_ssize_t(dim, "dim"), 0))


def cumulative_trapezoid(y: Tensor, x: Tensor | None = None, *, dx: float = 1.0, dim: int = -1) -> Tensor:
    """Computes cumulative trapezoidal integration along `dim` (`torch.cumulative_trapezoid`)."""
    xh = 0 if x is None else x.handle
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_trapezoid(y.handle, xh, float(dx), _ffi.check_ssize_t(dim, "dim"), 1))


def _float_binary(name: str, a: Tensor, b: Tensor) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_comp_float_binary(a.handle, b.handle, _ffi_comp.COMP_FLOAT_BINARY_CODES[name])
    )


def hypot(input: Tensor, other: Tensor) -> Tensor: return _float_binary("hypot", input, other)
def nextafter(input: Tensor, other: Tensor) -> Tensor: return _float_binary("nextafter", input, other)
def heaviside(input: Tensor, values: Tensor) -> Tensor: return _float_binary("heaviside", input, values)


def copysign(input: Tensor, other: Tensor | float | int) -> Tensor:
    if isinstance(other, Tensor):
        rhs = other
    elif not isinstance(other, bool) and isinstance(other, (int, float)):
        rhs = full((), float(other), dtype=input.dtype, device=input.device)
    else:
        raise _ffi.FireError(f"Unsupported copysign operand type: {type(other).__name__}", code="INVALID_ARGUMENT")
    return _float_binary("copysign", input, rhs)


def frexp(input: Tensor) -> FrexpResult:
    """Decomposes `input` into `(mantissa, exponent)` (`torch.frexp`)."""
    exp_h = c_uint64(0)
    mant_h = _ffi.get_lib().fire_tensor_frexp(input.handle, byref(exp_h))
    return FrexpResult(*_ffi.wrap_handles_safe((mant_h, exp_h.value), Tensor._from_handle))


def ldexp(input: Tensor, other: Tensor) -> Tensor:
    """Computes `input * 2**other` (`torch.ldexp`)."""
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_ldexp(input.handle, other.handle))


# ============================================================================
# Integer & Bitwise Operations
# ============================================================================

def _int_binary(name: str, a: Tensor | int, b: Tensor | int) -> Tensor:
    lib = _ffi.get_lib()
    code = _ffi_comp.COMP_INT_BINARY_CODES[name]
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        return Tensor._from_handle(lib.fire_tensor_comp_int_binary(a.handle, b.handle, code))
    if isinstance(a, Tensor):
        rhs = full((), _check_i64_or_bool(b, "other"), dtype=a.dtype, device=a.device)
        return Tensor._from_handle(lib.fire_tensor_comp_int_binary(a.handle, rhs.handle, code))
    if isinstance(b, Tensor):
        lhs = full((), _check_i64_or_bool(a, "input"), dtype=b.dtype, device=b.device)
        return Tensor._from_handle(lib.fire_tensor_comp_int_binary(lhs.handle, b.handle, code))
    ta = full((), _check_i64_or_bool(a, "input"), dtype="i64", device="cpu")
    tb = full((), _check_i64_or_bool(b, "other"), dtype="i64", device="cpu")
    return Tensor._from_handle(lib.fire_tensor_comp_int_binary(ta.handle, tb.handle, code))


def _bitwise_tensor_scalar(
    name: str,
    tensor: Tensor,
    scalar: int | bool,
    *,
    scalar_on_left: bool,
    commutative: bool,
    scalar_name: str,
) -> Tensor:
    lib = _ffi.get_lib()
    val = _check_i64_or_bool(scalar, scalar_name)
    dt = tensor.dtype
    is_bool_sc = isinstance(scalar, bool)
    is_shift = name in ("lshift", "rshift")
    if dt == "bool":
        if is_bool_sc and not is_shift:
            return Tensor._from_handle(
                lib.fire_tensor_bitwise_scalar(tensor.handle, val, _ffi_comp.BITWISE_SCALAR_CODES[name])
            )
        t_op = tensor.to(dtype="i64") if (is_shift and not is_bool_sc) else tensor
        sc_t = full((), val, dtype="i64", device=tensor.device)
        lhs, rhs = (sc_t, t_op) if scalar_on_left else (t_op, sc_t)
        return Tensor._from_handle(
            lib.fire_tensor_comp_int_binary(lhs.handle, rhs.handle, _ffi_comp.COMP_INT_BINARY_CODES[name])
        )
    if not scalar_on_left or commutative:
        return Tensor._from_handle(
            lib.fire_tensor_bitwise_scalar(tensor.handle, val, _ffi_comp.BITWISE_SCALAR_CODES[name])
        )
    lhs = full((), val, dtype=dt, device=tensor.device)
    return Tensor._from_handle(
        lib.fire_tensor_comp_int_binary(lhs.handle, tensor.handle, _ffi_comp.COMP_INT_BINARY_CODES[name])
    )


def _bitwise_op(
    name: str, input: Tensor | int | bool, other: Tensor | int | bool, *, commutative: bool
) -> Tensor:
    lib = _ffi.get_lib()
    if isinstance(input, Tensor) and isinstance(other, Tensor):
        a, b = input, other
        if name in ("lshift", "rshift"):
            if a.dtype == "bool" and b.dtype in _ffi.INT_DTYPES:
                a = a.to(dtype=b.dtype)
            elif b.dtype == "bool" and a.dtype in _ffi.INT_DTYPES:
                b = b.to(dtype=a.dtype)
        return Tensor._from_handle(
            lib.fire_tensor_comp_int_binary(a.handle, b.handle, _ffi_comp.COMP_INT_BINARY_CODES[name])
        )
    if isinstance(input, Tensor):
        return _bitwise_tensor_scalar(
            name, input, other, scalar_on_left=False, commutative=commutative, scalar_name="other"
        )
    if isinstance(other, Tensor):
        return _bitwise_tensor_scalar(
            name, other, input, scalar_on_left=True, commutative=commutative, scalar_name="input"
        )
    dt = "bool" if isinstance(input, bool) and isinstance(other, bool) else "i64"
    ta = full((), bool(input) if dt == "bool" else _check_i64_or_bool(input, "input"), dtype=dt, device="cpu")
    tb = full((), bool(other) if dt == "bool" else _check_i64_or_bool(other, "other"), dtype=dt, device="cpu")
    return Tensor._from_handle(
        lib.fire_tensor_comp_int_binary(ta.handle, tb.handle, _ffi_comp.COMP_INT_BINARY_CODES[name])
    )


def gcd(input: Tensor | int, other: Tensor | int) -> Tensor: return _int_binary("gcd", input, other)
def lcm(input: Tensor | int, other: Tensor | int) -> Tensor: return _int_binary("lcm", input, other)
def bitwise_and(input: Tensor | int | bool, other: Tensor | int | bool) -> Tensor: return _bitwise_op("and", input, other, commutative=True)
def bitwise_or(input: Tensor | int | bool, other: Tensor | int | bool) -> Tensor: return _bitwise_op("or", input, other, commutative=True)
def bitwise_xor(input: Tensor | int | bool, other: Tensor | int | bool) -> Tensor: return _bitwise_op("xor", input, other, commutative=True)
def bitwise_not(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_bitwise_not(input.handle))
def bitwise_left_shift(input: Tensor | int | bool, other: Tensor | int | bool) -> Tensor: return _bitwise_op("lshift", input, other, commutative=False)
def bitwise_right_shift(input: Tensor | int | bool, other: Tensor | int | bool) -> Tensor: return _bitwise_op("rshift", input, other, commutative=False)


# ============================================================================
# Layout Helpers
# ============================================================================

def _layout_cat(kind: str, tensors: Sequence[Tensor]) -> Tensor:
    arr, n = _ffi.handle_array([t.handle for t in tensors])
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_layout_cat(arr, n, _ffi_comp.LAYOUT_CAT_CODES[kind]))


def hstack(tensors: Sequence[Tensor]) -> Tensor: return _layout_cat("hstack", tensors)
def vstack(tensors: Sequence[Tensor]) -> Tensor: return _layout_cat("vstack", tensors)
def dstack(tensors: Sequence[Tensor]) -> Tensor: return _layout_cat("dstack", tensors)
def column_stack(tensors: Sequence[Tensor]) -> Tensor: return _layout_cat("column_stack", tensors)

row_stack = vstack


def tensor_split(
    input: Tensor,
    indices_or_sections: int | Sequence[int] | Tensor,
    dim: int = 0,
) -> tuple[Tensor, ...]:
    """Splits `input` into views along `dim` (`torch.tensor_split`)."""
    lib = _ffi.get_lib()
    d = _ffi.check_ssize_t(dim, "dim")
    spec: Any = indices_or_sections
    if isinstance(spec, Tensor):
        if spec.dtype not in _ffi.INT_DTYPES:
            raise _ffi.FireError(f"tensor_split tensor spec must have integer dtype, got '{spec.dtype}'", code="INVALID_ARGUMENT")
        if spec.ndim == 0:
            spec = int(spec.item())
        elif spec.ndim == 1:
            spec = [int(v) for v in spec.tolist()]
        else:
            raise _ffi.FireError("tensor_split tensor spec must be 0-D or 1-D", code="INVALID_ARGUMENT")
    if isinstance(spec, int) and not isinstance(spec, bool):
        n_sec = _ffi.check_size_t(spec, "indices_or_sections")
        if n_sec <= 0:
            raise _ffi.FireError(f"tensor_split sections must be > 0, got {spec}", code="INVALID_ARGUMENT")
        out_arr = (c_uint64 * n_sec)()
        n_out = _ffi.check_nonneg(lib.fire_tensor_split_sections(input.handle, n_sec, d, out_arr, n_sec))
        return tuple(_ffi.wrap_handles_safe(out_arr[:n_out], Tensor._from_handle))
    if isinstance(spec, (list, tuple)):
        idxs = [_ffi.check_ssize_t(v, "indices_or_sections") for v in spec]
        idx_arr, n_idx = _ffi.signed_shape_array(idxs)
        max_out = n_idx + 1
        out_arr = (c_uint64 * max_out)()
        n_out = _ffi.check_nonneg(
            lib.fire_tensor_split_indices(input.handle, idx_arr, n_idx, d, out_arr, max_out)
        )
        return tuple(_ffi.wrap_handles_safe(out_arr[:n_out], Tensor._from_handle))
    raise _ffi.FireError("tensor_split requires an int, 1-D Tensor, or sequence of ints", code="INVALID_ARGUMENT")


def rot90(input: Tensor, k: int = 1, dims: Sequence[int] = (0, 1)) -> Tensor:
    """Rotates `input` by `k * 90` degrees in the `(dims[0], dims[1])` plane (`torch.rot90`)."""
    if not _ffi.is_exact_int(k):
        raise _ffi.FireError(f"rot90 'k' must be a signed 64-bit int, got {k!r}", code="INVALID_ARGUMENT")
    if len(dims) != 2:
        raise _ffi.FireError(f"rot90 dims must have length 2, got {len(dims)}", code="INVALID_ARGUMENT")
    d0 = _ffi.check_ssize_t(dims[0], "dims[0]")
    d1 = _ffi.check_ssize_t(dims[1], "dims[1]")
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_rot90(input.handle, k, d0, d1))


def broadcast_tensors(*tensors: Any) -> list[Tensor]:
    """Broadcasts input tensors to their common shape (`torch.broadcast_tensors`)."""
    ts = _unpack_tensors(tensors)
    in_arr, n = _ffi.handle_array([t.handle for t in ts])
    out_arr = (c_uint64 * n)() if n > 0 else None
    _ffi.check_status(_ffi.get_lib().fire_tensor_broadcast_tensors(in_arr, n, out_arr))
    return _ffi.wrap_handles_safe(out_arr, Tensor._from_handle) if out_arr is not None else []


__all__ = [
    "HistogramResult", "CummaxResult", "CumminResult", "FrexpResult",
    "cdist", "tensordot", "einsum_path", "searchsorted", "bucketize", "histc", "histogram",
    "isin", "meshgrid", "cartesian_prod", "block_diag", "vander",
    "cummax", "cummin", "logcumsumexp", "diff", "trapezoid", "cumulative_trapezoid",
    "hypot", "copysign", "nextafter", "heaviside", "frexp", "ldexp",
    "gcd", "lcm", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
    "bitwise_left_shift", "bitwise_right_shift",
    "hstack", "vstack", "row_stack", "dstack", "column_stack",
    "tensor_split", "rot90", "broadcast_tensors",
]
