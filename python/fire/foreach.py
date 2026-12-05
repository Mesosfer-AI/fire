"""Multi-tensor fused foreach operations (`_foreach_*` / `_foreach_*_`, `_foreach_norm`)."""

from __future__ import annotations

from ctypes import c_uint64
from typing import Sequence

from . import _ffi, _ffi_hp
from .tensor import Tensor


def _ensure_same_len(a: Sequence[Tensor], b: Sequence[Tensor], op_name: str) -> int:
    if len(a) != len(b):
        raise _ffi.FireError(
            f"{op_name} expects tensor lists of equal length, got {len(a)} and {len(b)}",
            code="INVALID_ARGUMENT",
        )
    return len(a)


def _binary_dispatch(
    op_name: str,
    tensors: Sequence[Tensor],
    other: float | int | Sequence[Tensor],
    *,
    alpha: float = 1.0,
    inplace: bool = False,
) -> tuple[Tensor, ...] | None:
    ts = list(tensors)
    n = len(ts)
    if n == 0:
        return None if inplace else ()
    code = _ffi_hp.FOREACH_BINARY_OP_CODES[op_name]
    a_arr, _ = _ffi.handle_array([t.handle for t in ts])
    out_arr = None if inplace else (c_uint64 * n)()
    lib = _ffi.get_lib()
    if isinstance(other, (int, float)) and not isinstance(other, bool):
        scalar = float(other) * float(alpha) if op_name in ("add", "sub") else float(other)
        _ffi.check_status(lib.fire_foreach_scalar(code, a_arr, n, scalar, int(inplace), out_arr))
    else:
        bs = list(other)
        _ensure_same_len(ts, bs, f"_foreach_{op_name}")
        b_arr, _ = _ffi.handle_array([t.handle for t in bs])
        _ffi.check_status(lib.fire_foreach_list(code, a_arr, b_arr, n, float(alpha), int(inplace), out_arr))
    if inplace:
        return None
    assert out_arr is not None
    return tuple(Tensor(int(out_arr[i])) for i in range(n))


def _unary_dispatch(
    op_name: str,
    tensors: Sequence[Tensor],
    *,
    bound: float = 0.0,
    inplace: bool = False,
) -> tuple[Tensor, ...] | None:
    ts = list(tensors)
    n = len(ts)
    if n == 0:
        return None if inplace else ()
    code = _ffi_hp.FOREACH_UNARY_OP_CODES[op_name]
    arr, _ = _ffi.handle_array([t.handle for t in ts])
    out_arr = None if inplace else (c_uint64 * n)()
    _ffi.check_status(_ffi.get_lib().fire_foreach_unary(code, arr, n, float(bound), int(inplace), out_arr))
    if inplace:
        return None
    assert out_arr is not None
    return tuple(Tensor(int(out_arr[i])) for i in range(n))


def _lerp_dispatch(
    tensors1: Sequence[Tensor],
    tensors2: Sequence[Tensor],
    weight: float | int | Sequence[Tensor],
    *,
    inplace: bool = False,
) -> tuple[Tensor, ...] | None:
    s_list, e_list = list(tensors1), list(tensors2)
    n = _ensure_same_len(s_list, e_list, "_foreach_lerp")
    if n == 0:
        return None if inplace else ()
    s_arr, _ = _ffi.handle_array([t.handle for t in s_list])
    e_arr, _ = _ffi.handle_array([t.handle for t in e_list])
    out_arr = None if inplace else (c_uint64 * n)()
    lib = _ffi.get_lib()
    if isinstance(weight, (int, float)) and not isinstance(weight, bool):
        _ffi.check_status(lib.fire_foreach_lerp_scalar(s_arr, e_arr, n, float(weight), int(inplace), out_arr))
    else:
        w_list = list(weight)
        _ensure_same_len(s_list, w_list, "_foreach_lerp")
        w_arr, _ = _ffi.handle_array([t.handle for t in w_list])
        _ffi.check_status(lib.fire_foreach_lerp_list(s_arr, e_arr, w_arr, n, int(inplace), out_arr))
    if inplace:
        return None
    assert out_arr is not None
    return tuple(Tensor(int(out_arr[i])) for i in range(n))


def _foreach_add(tensors: Sequence[Tensor], other: float | int | Sequence[Tensor], *, alpha: float = 1.0) -> tuple[Tensor, ...]:
    res = _binary_dispatch("add", tensors, other, alpha=alpha, inplace=False)
    assert res is not None
    return res


def _foreach_add_(tensors: Sequence[Tensor], other: float | int | Sequence[Tensor], *, alpha: float = 1.0) -> None:
    _binary_dispatch("add", tensors, other, alpha=alpha, inplace=True)


def _foreach_sub(tensors: Sequence[Tensor], other: float | int | Sequence[Tensor], *, alpha: float = 1.0) -> tuple[Tensor, ...]:
    res = _binary_dispatch("sub", tensors, other, alpha=alpha, inplace=False)
    assert res is not None
    return res


def _foreach_sub_(tensors: Sequence[Tensor], other: float | int | Sequence[Tensor], *, alpha: float = 1.0) -> None:
    _binary_dispatch("sub", tensors, other, alpha=alpha, inplace=True)


def _foreach_mul(tensors: Sequence[Tensor], other: float | int | Sequence[Tensor]) -> tuple[Tensor, ...]:
    res = _binary_dispatch("mul", tensors, other, inplace=False)
    assert res is not None
    return res


def _foreach_mul_(tensors: Sequence[Tensor], other: float | int | Sequence[Tensor]) -> None:
    _binary_dispatch("mul", tensors, other, inplace=True)


def _foreach_div(tensors: Sequence[Tensor], other: float | int | Sequence[Tensor]) -> tuple[Tensor, ...]:
    res = _binary_dispatch("div", tensors, other, inplace=False)
    assert res is not None
    return res


def _foreach_div_(tensors: Sequence[Tensor], other: float | int | Sequence[Tensor]) -> None:
    _binary_dispatch("div", tensors, other, inplace=True)


def _foreach_lerp(tensors1: Sequence[Tensor], tensors2: Sequence[Tensor], weight: float | int | Sequence[Tensor]) -> tuple[Tensor, ...]:
    res = _lerp_dispatch(tensors1, tensors2, weight, inplace=False)
    assert res is not None
    return res


def _foreach_lerp_(tensors1: Sequence[Tensor], tensors2: Sequence[Tensor], weight: float | int | Sequence[Tensor]) -> None:
    _lerp_dispatch(tensors1, tensors2, weight, inplace=True)


def _foreach_copy_(self_tensors: Sequence[Tensor], src_tensors: Sequence[Tensor]) -> None:
    dst, src = list(self_tensors), list(src_tensors)
    n = _ensure_same_len(dst, src, "_foreach_copy_")
    if n == 0:
        return
    d_arr, _ = _ffi.handle_array([t.handle for t in dst])
    s_arr, _ = _ffi.handle_array([t.handle for t in src])
    _ffi.check_status(_ffi.get_lib().fire_foreach_copy_(d_arr, s_arr, n))


def _foreach_zero_(tensors: Sequence[Tensor]) -> None:
    ts = list(tensors)
    n = len(ts)
    if n == 0:
        return
    arr, _ = _ffi.handle_array([t.handle for t in ts])
    _ffi.check_status(_ffi.get_lib().fire_foreach_zero_(arr, n))


def _foreach_neg(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    res = _unary_dispatch("neg", tensors, inplace=False)
    assert res is not None
    return res


def _foreach_neg_(tensors: Sequence[Tensor]) -> None:
    _unary_dispatch("neg", tensors, inplace=True)


def _foreach_abs(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    res = _unary_dispatch("abs", tensors, inplace=False)
    assert res is not None
    return res


def _foreach_abs_(tensors: Sequence[Tensor]) -> None:
    _unary_dispatch("abs", tensors, inplace=True)


def _foreach_sqrt(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    res = _unary_dispatch("sqrt", tensors, inplace=False)
    assert res is not None
    return res


def _foreach_sqrt_(tensors: Sequence[Tensor]) -> None:
    _unary_dispatch("sqrt", tensors, inplace=True)


def _foreach_reciprocal(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    res = _unary_dispatch("reciprocal", tensors, inplace=False)
    assert res is not None
    return res


def _foreach_reciprocal_(tensors: Sequence[Tensor]) -> None:
    _unary_dispatch("reciprocal", tensors, inplace=True)


def _foreach_clamp_min(tensors: Sequence[Tensor], scalar: float) -> tuple[Tensor, ...]:
    res = _unary_dispatch("clamp_min", tensors, bound=float(scalar), inplace=False)
    assert res is not None
    return res


def _foreach_clamp_min_(tensors: Sequence[Tensor], scalar: float) -> None:
    _unary_dispatch("clamp_min", tensors, bound=float(scalar), inplace=True)


def _foreach_clamp_max(tensors: Sequence[Tensor], scalar: float) -> tuple[Tensor, ...]:
    res = _unary_dispatch("clamp_max", tensors, bound=float(scalar), inplace=False)
    assert res is not None
    return res


def _foreach_clamp_max_(tensors: Sequence[Tensor], scalar: float) -> None:
    _unary_dispatch("clamp_max", tensors, bound=float(scalar), inplace=True)


def _foreach_norm(tensors: Sequence[Tensor], ord: float | str = 2.0) -> tuple[Tensor, ...]:
    ts = list(tensors)
    n = len(ts)
    if n == 0:
        return ()
    if isinstance(ord, str):
        key = ord.strip().lower()
        if key == "inf":
            ord_val = float("inf")
        elif key == "-inf":
            ord_val = float("-inf")
        else:
            raise _ffi.FireError(f"Invalid _foreach_norm ord '{ord}'", code="INVALID_ARGUMENT")
    else:
        ord_val = float(ord)
    arr, _ = _ffi.handle_array([t.handle for t in ts])
    out_arr = (c_uint64 * n)()
    _ffi.check_status(_ffi.get_lib().fire_foreach_norm(arr, n, ord_val, out_arr))
    return tuple(Tensor(int(out_arr[i])) for i in range(n))


# Non-underscored module aliases
add, add_ = _foreach_add, _foreach_add_
sub, sub_ = _foreach_sub, _foreach_sub_
mul, mul_ = _foreach_mul, _foreach_mul_
div, div_ = _foreach_div, _foreach_div_
lerp, lerp_ = _foreach_lerp, _foreach_lerp_
copy_, zero_ = _foreach_copy_, _foreach_zero_
neg, neg_ = _foreach_neg, _foreach_neg_
abs, abs_ = _foreach_abs, _foreach_abs_
sqrt, sqrt_ = _foreach_sqrt, _foreach_sqrt_
reciprocal, reciprocal_ = _foreach_reciprocal, _foreach_reciprocal_
clamp_min, clamp_min_ = _foreach_clamp_min, _foreach_clamp_min_
clamp_max, clamp_max_ = _foreach_clamp_max, _foreach_clamp_max_
norm = _foreach_norm

__all__ = [
    "_foreach_add", "_foreach_add_", "_foreach_sub", "_foreach_sub_",
    "_foreach_mul", "_foreach_mul_", "_foreach_div", "_foreach_div_",
    "_foreach_lerp", "_foreach_lerp_", "_foreach_copy_", "_foreach_zero_",
    "_foreach_neg", "_foreach_neg_", "_foreach_abs", "_foreach_abs_",
    "_foreach_sqrt", "_foreach_sqrt_", "_foreach_reciprocal", "_foreach_reciprocal_",
    "_foreach_clamp_min", "_foreach_clamp_min_", "_foreach_clamp_max", "_foreach_clamp_max_",
    "_foreach_norm",
    "add", "add_", "sub", "sub_", "mul", "mul_", "div", "div_",
    "lerp", "lerp_", "copy_", "zero_", "neg", "neg_", "abs", "abs_",
    "sqrt", "sqrt_", "reciprocal", "reciprocal_", "clamp_min", "clamp_min_",
    "clamp_max", "clamp_max_", "norm",
]
