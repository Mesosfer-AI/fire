"""Wave 13 dynamic `Tensor` in-place view mutators (`*_`) and extended in-place value mutation methods."""

from __future__ import annotations

import operator
from typing import Any, Callable

from . import _ffi, _ffi_longtail_tensor, factories
from .tensor import Tensor

_WAVE13_INPLACE_INSTALLED: bool = False

_SCATTER_REDUCE_CODES: dict[str, int] = {"sum": 0, "prod": 1, "mean": 2, "amax": 3, "amin": 4}
_INDEX_REDUCE_CODES: dict[str, int] = {"prod": 0, "mean": 1, "amax": 2, "amin": 3, "sum": 4}


def _lib() -> Any:
    return _ffi_longtail_tensor.get_lib()


def _check_i64(val: Any, name: str, *, allow_bool: bool = False) -> int:
    if isinstance(val, bool) and not allow_bool:
        raise _ffi.FireError(f"'{name}' must be an int, not bool", code="INVALID_ARGUMENT")
    try:
        iv = int(val) if isinstance(val, bool) else operator.index(val)
    except TypeError as exc:
        raise _ffi.FireError(f"'{name}' must be an int, got {val!r}", code="INVALID_ARGUMENT") from exc
    if iv < _ffi._I64_MIN or iv > _ffi._I64_MAX:
        raise _ffi.FireError(f"'{name}' ({iv}) overflows signed 64-bit int", code="INVALID_ARGUMENT")
    return iv


def _check_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _ffi.FireError(f"'{name}' must be a real number, got {val!r}", code="INVALID_ARGUMENT")
    return float(val)


def _require_tensor(val: Any, op: str, arg: str) -> Tensor:
    if not isinstance(val, Tensor):
        raise _ffi.FireError(f"{op}(): expected Tensor for '{arg}', got {type(val).__name__}", code="INVALID_ARGUMENT")
    return val


# ============================================================================
# 1. In-Place View Mutators
# ============================================================================

def _squeeze_(self: Tensor, dim: int | None = None) -> Tensor:
    has_d, d_val = (0, 0) if dim is None else (1, _check_i64(dim, "dim"))
    _ffi.check_status(_lib().fire_tensor_squeeze_inplace(self._handle, has_d, d_val))
    return self


def _unsqueeze_(self: Tensor, dim: int) -> Tensor:
    _ffi.check_status(_lib().fire_tensor_unsqueeze_inplace(self._handle, _check_i64(dim, "dim")))
    return self


def _transpose_(self: Tensor, dim0: int, dim1: int) -> Tensor:
    _ffi.check_status(
        _lib().fire_tensor_transpose_inplace(self._handle, _check_i64(dim0, "dim0"), _check_i64(dim1, "dim1"))
    )
    return self


def _t_(self: Tensor) -> Tensor:
    _ffi.check_status(_lib().fire_tensor_t_inplace(self._handle))
    return self


def _swapaxes_(self: Tensor, axis0: int, axis1: int) -> Tensor:
    _ffi.check_status(
        _lib().fire_tensor_swapaxes_inplace(self._handle, _check_i64(axis0, "axis0"), _check_i64(axis1, "axis1"))
    )
    return self


def _swapdims_(self: Tensor, dim0: int, dim1: int) -> Tensor:
    _ffi.check_status(
        _lib().fire_tensor_swapdims_inplace(self._handle, _check_i64(dim0, "dim0"), _check_i64(dim1, "dim1"))
    )
    return self


# ============================================================================
# 2. Structural / Reduction / Indexing In-Place Mutators
# ============================================================================

def _tril_(self: Tensor, diagonal: int = 0) -> Tensor:
    _ffi.check_status(_lib().fire_tensor_tril_inplace(self._handle, _check_i64(diagonal, "diagonal")))
    return self


def _triu_(self: Tensor, diagonal: int = 0) -> Tensor:
    _ffi.check_status(_lib().fire_tensor_triu_inplace(self._handle, _check_i64(diagonal, "diagonal")))
    return self


def _cumsum_(self: Tensor, dim: int) -> Tensor:
    _ffi.check_status(_lib().fire_tensor_cumsum_inplace(self._handle, _check_i64(dim, "dim")))
    return self


def _cumprod_(self: Tensor, dim: int) -> Tensor:
    _ffi.check_status(_lib().fire_tensor_cumprod_inplace(self._handle, _check_i64(dim, "dim")))
    return self


def _renorm_(self: Tensor, p: float, dim: int, maxnorm: float) -> Tensor:
    _ffi.check_status(
        _lib().fire_tensor_renorm_inplace(
            self._handle, _check_float(p, "p"), _check_i64(dim, "dim"), _check_float(maxnorm, "maxnorm")
        )
    )
    return self


def _nan_to_num_(
    self: Tensor, nan: float | None = None, posinf: float | None = None, neginf: float | None = None
) -> Tensor:
    has_n, n_v = (0, 0.0) if nan is None else (1, _check_float(nan, "nan"))
    has_p, p_v = (0, 0.0) if posinf is None else (1, _check_float(posinf, "posinf"))
    has_m, m_v = (0, 0.0) if neginf is None else (1, _check_float(neginf, "neginf"))
    _ffi.check_status(_lib().fire_tensor_nan_to_num_inplace(self._handle, has_n, n_v, has_p, p_v, has_m, m_v))
    return self


def _masked_scatter_(self: Tensor, mask: Tensor, source: Tensor) -> Tensor:
    _require_tensor(mask, "masked_scatter_", "mask")
    _require_tensor(source, "masked_scatter_", "source")
    _ffi.check_status(_lib().fire_tensor_masked_scatter_inplace(self._handle, mask._handle, source._handle))
    return self


def _scatter_reduce_(
    self: Tensor, dim: int, index: Tensor, src: Tensor, reduce: str, *, include_self: bool = True
) -> Tensor:
    _require_tensor(index, "scatter_reduce_", "index")
    _require_tensor(src, "scatter_reduce_", "src")
    if not isinstance(reduce, str) or reduce.strip().lower() not in _SCATTER_REDUCE_CODES:
        raise _ffi.FireError(f"Unsupported scatter_reduce_ mode '{reduce}'", code="INVALID_ARGUMENT")
    _ffi.check_status(
        _lib().fire_tensor_scatter_reduce_inplace(
            self._handle, _check_i64(dim, "dim"), index._handle, src._handle,
            _SCATTER_REDUCE_CODES[reduce.strip().lower()], int(bool(include_self)),
        )
    )
    return self


def _index_reduce_(
    self: Tensor, dim: int, index: Tensor, source: Tensor, reduce: str, *, include_self: bool = True
) -> Tensor:
    _require_tensor(index, "index_reduce_", "index")
    _require_tensor(source, "index_reduce_", "source")
    if not isinstance(reduce, str) or reduce.strip().lower() not in _INDEX_REDUCE_CODES:
        raise _ffi.FireError(f"Unsupported index_reduce_ mode '{reduce}'", code="INVALID_ARGUMENT")
    _ffi.check_status(
        _lib().fire_tensor_index_reduce_inplace(
            self._handle, _check_i64(dim, "dim"), index._handle, source._handle,
            _INDEX_REDUCE_CODES[reduce.strip().lower()], int(bool(include_self)),
        )
    )
    return self


# ============================================================================
# 3. Bitwise, Comparison, Logical, Float/Special Math & BLAS Factories
# ============================================================================

def _make_unary_ext(name: str, op_code: int) -> Callable[[Tensor], Tensor]:
    def _fn(self: Tensor) -> Tensor:
        _ffi.check_status(_lib().fire_tensor_unary_ext_inplace(self._handle, op_code, 0, 0.0, 0))
        return self

    _fn.__name__, _fn.__qualname__ = name, f"Tensor.{name}"
    return _fn


def _logit_(self: Tensor, eps: float | None = None) -> Tensor:
    has_p, p_v = (0, 0.0) if eps is None else (1, _check_float(eps, "eps"))
    _ffi.check_status(_lib().fire_tensor_unary_ext_inplace(self._handle, 2, has_p, p_v, 0))
    return self


def _polygamma_(self: Tensor, n: int) -> Tensor:
    _ffi.check_status(_lib().fire_tensor_unary_ext_inplace(self._handle, 7, 1, 0.0, _check_i64(n, "n")))
    return self


def _make_bitwise_ext(name: str, op_code: int, *, allow_bool: bool) -> Callable[[Tensor, Any], Tensor]:
    def _fn(self: Tensor, other: Any) -> Tensor:
        lib = _lib()
        if isinstance(other, Tensor):
            _ffi.check_status(lib.fire_tensor_binary_ext_inplace(self._handle, other._handle, op_code))
        else:
            sv = _check_i64(other, "other", allow_bool=allow_bool)
            _ffi.check_status(lib.fire_tensor_scalar_ext_inplace(self._handle, op_code, float(sv), sv))
        return self

    _fn.__name__, _fn.__qualname__ = name, f"Tensor.{name}"
    return _fn


def _make_cmp_ext(name: str, op_code: int) -> Callable[[Tensor, Any], Tensor]:
    def _fn(self: Tensor, other: Any) -> Tensor:
        lib = _lib()
        if isinstance(other, Tensor):
            _ffi.check_status(lib.fire_tensor_binary_ext_inplace(self._handle, other._handle, op_code))
        elif isinstance(other, (int, float, bool)):
            i64_v = int(other) if (isinstance(other, (int, bool)) and _ffi._I64_MIN <= int(other) <= _ffi._I64_MAX) else 0
            _ffi.check_status(lib.fire_tensor_scalar_ext_inplace(self._handle, op_code, float(other), i64_v))
        else:
            raise _ffi.FireError(f"{name}(): unsupported operand type '{type(other).__name__}'", code="INVALID_ARGUMENT")
        return self

    _fn.__name__, _fn.__qualname__ = name, f"Tensor.{name}"
    return _fn


def _make_logical_ext(name: str, op_code: int) -> Callable[[Tensor, Any], Tensor]:
    def _fn(self: Tensor, other: Any) -> Tensor:
        if isinstance(other, Tensor):
            rhs = other
        elif isinstance(other, (bool, int, float)):
            rhs = factories.full((), bool(other), dtype="bool", device=str(self.device))
        else:
            raise _ffi.FireError(f"{name}(): unsupported operand type '{type(other).__name__}'", code="INVALID_ARGUMENT")
        _ffi.check_status(_lib().fire_tensor_binary_ext_inplace(self._handle, rhs._handle, op_code))
        return self

    _fn.__name__, _fn.__qualname__ = name, f"Tensor.{name}"
    return _fn


def _make_bin_or_scalar_ext(name: str, bin_code: int, scalar_code: int) -> Callable[[Tensor, Any], Tensor]:
    def _fn(self: Tensor, other: Any) -> Tensor:
        lib = _lib()
        if isinstance(other, Tensor):
            _ffi.check_status(lib.fire_tensor_binary_ext_inplace(self._handle, other._handle, bin_code))
        elif isinstance(other, (int, float)) and not isinstance(other, bool):
            i64_v = int(other) if _ffi.is_exact_int(other) else 0
            _ffi.check_status(lib.fire_tensor_scalar_ext_inplace(self._handle, scalar_code, float(other), i64_v))
        else:
            raise _ffi.FireError(f"{name}(): unsupported operand type '{type(other).__name__}'", code="INVALID_ARGUMENT")
        return self

    _fn.__name__, _fn.__qualname__ = name, f"Tensor.{name}"
    return _fn


def _make_float_bin_ext(name: str, op_code: int, *, lift_scalar: str | None = None) -> Callable[[Tensor, Any], Tensor]:
    def _fn(self: Tensor, other: Any) -> Tensor:
        if isinstance(other, Tensor):
            rhs = other
        elif lift_scalar is not None and isinstance(other, (int, float)) and not isinstance(other, bool):
            dt = str(self.dtype) if lift_scalar == "self" else lift_scalar
            val = _check_i64(other, "other") if dt == "i64" else float(other)
            rhs = factories.full((), val, dtype=dt, device=str(self.device))
        else:
            raise _ffi.FireError(f"{name}(): expected Tensor for 'other', got {type(other).__name__}", code="INVALID_ARGUMENT")
        _ffi.check_status(_lib().fire_tensor_binary_ext_inplace(self._handle, rhs._handle, op_code))
        return self

    _fn.__name__, _fn.__qualname__ = name, f"Tensor.{name}"
    return _fn


def _make_blas_ext(name: str, op_code: int, arg1: str, arg2: str) -> Callable[..., Tensor]:
    def _fn(self: Tensor, a: Tensor, b: Tensor, *, beta: float = 1.0, alpha: float = 1.0) -> Tensor:
        _require_tensor(a, name, arg1)
        _require_tensor(b, name, arg2)
        _ffi.check_status(
            _lib().fire_tensor_blas_ext_inplace(
                self._handle, a._handle, b._handle, op_code, _check_float(beta, "beta"), _check_float(alpha, "alpha")
            )
        )
        return self

    _fn.__name__, _fn.__qualname__ = name, f"Tensor.{name}"
    return _fn


def install_wave13_inplace_methods() -> None:
    """Dynamically attaches all Wave 13 view-mutator and extended value in-place methods onto `Tensor`."""
    global _WAVE13_INPLACE_INSTALLED
    if _WAVE13_INPLACE_INSTALLED:
        return
    _WAVE13_INPLACE_INSTALLED = True

    methods: dict[str, Any] = {
        # View mutators
        "squeeze_": _squeeze_, "unsqueeze_": _unsqueeze_, "transpose_": _transpose_,
        "t_": _t_, "swapaxes_": _swapaxes_, "swapdims_": _swapdims_,
        # Structural / reduction / indexing
        "tril_": _tril_, "triu_": _triu_, "cumsum_": _cumsum_, "cumprod_": _cumprod_,
        "renorm_": _renorm_, "nan_to_num_": _nan_to_num_, "masked_scatter_": _masked_scatter_,
        "scatter_reduce_": _scatter_reduce_, "index_reduce_": _index_reduce_,
        # Bitwise
        "bitwise_and_": _make_bitwise_ext("bitwise_and_", 0, allow_bool=True),
        "bitwise_or_": _make_bitwise_ext("bitwise_or_", 1, allow_bool=True),
        "bitwise_xor_": _make_bitwise_ext("bitwise_xor_", 2, allow_bool=True),
        "bitwise_left_shift_": _make_bitwise_ext("bitwise_left_shift_", 3, allow_bool=False),
        "bitwise_right_shift_": _make_bitwise_ext("bitwise_right_shift_", 4, allow_bool=False),
        "bitwise_not_": _make_unary_ext("bitwise_not_", 0),
        # Comparisons & logical
        "eq_": _make_cmp_ext("eq_", 5), "ne_": _make_cmp_ext("ne_", 6),
        "lt_": _make_cmp_ext("lt_", 7), "le_": _make_cmp_ext("le_", 8),
        "gt_": _make_cmp_ext("gt_", 9), "ge_": _make_cmp_ext("ge_", 10),
        "logical_and_": _make_logical_ext("logical_and_", 11),
        "logical_or_": _make_logical_ext("logical_or_", 12),
        "logical_xor_": _make_logical_ext("logical_xor_", 13),
        "logical_not_": _make_unary_ext("logical_not_", 1),
        # Float & special math
        "atan2_": _make_float_bin_ext("atan2_", 14),
        "fmod_": _make_bin_or_scalar_ext("fmod_", 15, 11),
        "remainder_": _make_bin_or_scalar_ext("remainder_", 16, 12),
        "copysign_": _make_float_bin_ext("copysign_", 17, lift_scalar="self"),
        "nextafter_": _make_float_bin_ext("nextafter_", 18),
        "hypot_": _make_float_bin_ext("hypot_", 19),
        "ldexp_": _make_float_bin_ext("ldexp_", 20, lift_scalar="i64"),
        "xlogy_": _make_float_bin_ext("xlogy_", 21, lift_scalar="self"),
        "logit_": _logit_,
        "i0_": _make_unary_ext("i0_", 3),
        "erfinv_": _make_unary_ext("erfinv_", 4),
        "digamma_": _make_unary_ext("digamma_", 5),
        "lgamma_": _make_unary_ext("lgamma_", 6),
        "polygamma_": _polygamma_,
        # BLAS
        "addmm_": _make_blas_ext("addmm_", 0, "mat1", "mat2"),
        "baddbmm_": _make_blas_ext("baddbmm_", 1, "batch1", "batch2"),
        "addmv_": _make_blas_ext("addmv_", 2, "mat", "vec"),
        "addbmm_": _make_blas_ext("addbmm_", 3, "batch1", "batch2"),
        "addr_": _make_blas_ext("addr_", 4, "vec1", "vec2"),
    }
    for name, fn in methods.items():
        setattr(Tensor, name, fn)


__all__ = ["install_wave13_inplace_methods"]
