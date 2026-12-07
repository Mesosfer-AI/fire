"""Wave 11 Group 26A linear algebra extensions (`fire.linalg` + top-level `geqrf`/`ormqr`/`cholesky_solve`/`svd_lowrank`/`pca_lowrank`/`lobpcg`)."""

from __future__ import annotations

from ctypes import byref, c_uint64
import math
from typing import Any, NamedTuple, Sequence

from . import _ffi, ops, ops_comp
from .tensor import Tensor, ones, zeros


class LinAlgError(_ffi.FireError):
    """Exception raised by linear algebra routines on singular/non-SPD matrices (`torch.linalg.LinAlgError`)."""

    def __init__(self, message: str, code: str = "INVALID_ARGUMENT") -> None:
        super().__init__(message, code=code)


class GeqrfResult(NamedTuple):
    a: Tensor
    tau: Tensor


class LdlFactorResult(NamedTuple):
    LD: Tensor
    pivots: Tensor


class LdlFactorExResult(NamedTuple):
    LD: Tensor
    pivots: Tensor
    info: Tensor


class CholeskyExResult(NamedTuple):
    L: Tensor
    info: Tensor


class LuFactorExResult(NamedTuple):
    LU: Tensor
    pivots: Tensor
    info: Tensor


class SolveExResult(NamedTuple):
    result: Tensor
    info: Tensor


def _check_info_nonzero(info: Tensor, msg: str) -> None:
    if info.device != "meta" and info.numel > 0 and bool((info != 0).any().item()):
        raise LinAlgError(msg)


def _encode_norm_ord(ord: Any) -> bytes | None:
    if ord is None:
        return None
    if isinstance(ord, str):
        return ord.strip().encode("utf-8")
    if isinstance(ord, bool) or not isinstance(ord, (int, float)):
        raise _ffi.FireError(f"Unsupported linalg.norm ord '{ord}'", code="INVALID_ARGUMENT")
    if math.isnan(ord):
        raise _ffi.FireError("linalg.norm: ord cannot be NaN", code="INVALID_ARGUMENT")
    if math.isinf(ord):
        return b"inf" if ord > 0 else b"-inf"
    return str(ord).encode("utf-8")


# ============================================================================
# Matrix Functions, Rank, Multi-Dot, Vecdot, Norm & Aliases
# ============================================================================

def matrix_exp(A: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_matrix_exp(A.handle))


def matrix_sqrth(A: Tensor, *, out: Tensor | None = None) -> Tensor:
    """Computes the Hermitian / symmetric PSD matrix square root (`torch.linalg.matrix_sqrth`)."""
    from . import _ffi_longtail_tensor
    res = Tensor._from_handle(_ffi_longtail_tensor.get_lib().fire_linalg_matrix_sqrth(A.handle))
    if out is None:
        return res
    if not isinstance(out, Tensor):
        raise _ffi.FireError(f"matrix_sqrth(): 'out' must be a Tensor, got {type(out).__name__}", code="INVALID_ARGUMENT")
    if tuple(out.shape) != tuple(res.shape):
        raise _ffi.FireError(
            f"matrix_sqrth(): out tensor shape {tuple(out.shape)} does not match result shape {tuple(res.shape)}",
            code="SHAPE_MISMATCH",
        )
    out.copy_(res)
    return out


def matrix_power(A: Tensor, n: int) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_matrix_power(A.handle, _ffi.check_ssize_t(n, "n")))


def matrix_rank(
    A: Tensor,
    *,
    atol: float | None = None,
    rtol: float | None = None,
    hermitian: bool = False,
    tol: float | None = None,
) -> Tensor:
    eff_atol = tol if (atol is None and tol is not None) else atol
    has_a, a_val = (0, 0.0) if eff_atol is None else (1, float(eff_atol))
    has_r, r_val = (0, 0.0) if rtol is None else (1, float(rtol))
    return Tensor._from_handle(
        _ffi.get_lib().fire_linalg_matrix_rank(A.handle, has_a, a_val, has_r, r_val, int(bool(hermitian)))
    )


def multi_dot(tensors: Sequence[Tensor]) -> Tensor:
    arr, count = _ffi.handle_array([t.handle for t in tensors])
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_multi_dot(arr, count))


def vecdot(x: Tensor, y: Tensor, *, dim: int = -1) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_vecdot(x.handle, y.handle, _ffi.check_ssize_t(dim, "dim")))


def norm(
    A: Tensor,
    ord: str | int | float | None = None,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
) -> Tensor:
    ord_b = _encode_norm_ord(ord)
    if dim is None:
        d_arr, nd, has_d = None, 0, 0
    elif isinstance(dim, int) and not isinstance(dim, bool):
        d_arr, nd = _ffi.signed_shape_array([int(dim)])
        has_d = 1
    else:
        d_arr, nd = _ffi.signed_shape_array([_ffi.check_ssize_t(d, "dim") for d in dim])
        has_d = 1
    return Tensor._from_handle(
        _ffi.get_lib().fire_linalg_norm(A.handle, ord_b, d_arr, nd, has_d, int(bool(keepdim)))
    )


def diagonal(A: Tensor, *, offset: int = 0, dim1: int = -2, dim2: int = -1) -> Tensor:
    return ops.diagonal(A, offset=offset, dim1=dim1, dim2=dim2)


def matmul(input: Tensor, other: Tensor) -> Tensor:
    return ops.matmul(input, other)


def vander(x: Tensor, *, N: int | None = None) -> Tensor:
    """Generates an increasing Vandermonde matrix `[..., M, N]` (`torch.linalg.vander`)."""
    if x.ndim == 0:
        raise _ffi.FireError("linalg.vander expects rank >= 1 tensor", code="SHAPE_MISMATCH")
    if x.ndim == 1:
        return ops_comp.vander(x, N=N, increasing=True)
    cols = x.shape[-1] if N is None else _ffi.check_size_t(N, "N")
    out_shape = (*x.shape, cols)
    if x.dtype in _ffi.INT_DTYPES or x.dtype == "bool":
        return ops_comp.vander(x.reshape(x.numel), N=cols, increasing=True).reshape(out_shape)
    if cols == 0:
        return zeros(out_shape, dtype=x.dtype, device=x.device)
    if cols == 1:
        return ones(out_shape, dtype=x.dtype, device=x.device)
    powers: list[Tensor] = [ones(x.shape, dtype=x.dtype, device=x.device), x]
    for k in range(2, cols):
        half = k // 2
        powers.append(powers[half] * powers[k - half])
    return ops.stack(powers, dim=-1)


# ============================================================================
# Householder QR, LDL, Checked Cholesky / LU / Solve, Tensor Solve/Inv
# ============================================================================

def geqrf(input: Tensor) -> GeqrfResult:
    tau_h = c_uint64(0)
    a_h = _ffi.get_lib().fire_geqrf(input.handle, byref(tau_h))
    return GeqrfResult(*_ffi.wrap_handles_safe((a_h, tau_h.value), Tensor._from_handle))


def householder_product(input: Tensor, tau: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_householder_product(input.handle, tau.handle))


def ormqr(input: Tensor, tau: Tensor, other: Tensor, left: bool = True, transpose: bool = False) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_ormqr(input.handle, tau.handle, other.handle, int(bool(left)), int(bool(transpose)))
    )


def ldl_factor_ex(A: Tensor, *, hermitian: bool = False, check_errors: bool = False) -> LdlFactorExResult:
    piv_h, info_h = c_uint64(0), c_uint64(0)
    ld_h = _ffi.get_lib().fire_linalg_ldl_factor_ex(A.handle, int(bool(hermitian)), byref(piv_h), byref(info_h))
    ld_t, piv_t, info_t = _ffi.wrap_handles_safe((ld_h, piv_h.value, info_h.value), Tensor._from_handle)
    if check_errors:
        _check_info_nonzero(info_t, "linalg.ldl_factor_ex: singular factorization")
    return LdlFactorExResult(ld_t, piv_t, info_t)


def ldl_factor(A: Tensor, *, hermitian: bool = False) -> LdlFactorResult:
    res = ldl_factor_ex(A, hermitian=hermitian, check_errors=True)
    return LdlFactorResult(res.LD, res.pivots)


def ldl_solve(LD: Tensor, pivots: Tensor, B: Tensor, *, hermitian: bool = False) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_linalg_ldl_solve(LD.handle, pivots.handle, B.handle, int(bool(hermitian)))
    )


def cholesky_ex(A: Tensor, *, upper: bool = False, check_errors: bool = False) -> CholeskyExResult:
    info_h = c_uint64(0)
    l_h = _ffi.get_lib().fire_linalg_cholesky_ex(A.handle, int(bool(upper)), byref(info_h))
    l_t, info_t = _ffi.wrap_handles_safe((l_h, info_h.value), Tensor._from_handle)
    if check_errors:
        _check_info_nonzero(info_t, "linalg.cholesky_ex: matrix is not positive-definite")
    return CholeskyExResult(l_t, info_t)


def cholesky_solve(B: Tensor, L: Tensor, upper: bool = False) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_cholesky_solve(B.handle, L.handle, int(bool(upper))))


def lu_factor_ex(A: Tensor, *, pivot: bool = True, check_errors: bool = False) -> LuFactorExResult:
    if not pivot:
        raise _ffi.FireError("linalg.lu_factor_ex requires pivot=True", code="INVALID_ARGUMENT")
    piv_h, info_h = c_uint64(0), c_uint64(0)
    lu_h = _ffi.get_lib().fire_linalg_lu_factor_ex(A.handle, byref(piv_h), byref(info_h))
    lu_t, piv_t, info_t = _ffi.wrap_handles_safe((lu_h, piv_h.value, info_h.value), Tensor._from_handle)
    if check_errors:
        _check_info_nonzero(info_t, "linalg.lu_factor_ex: matrix is singular")
    return LuFactorExResult(lu_t, piv_t, info_t)


def solve_ex(A: Tensor, B: Tensor, *, left: bool = True, check_errors: bool = False) -> SolveExResult:
    info_h = c_uint64(0)
    sol_h = _ffi.get_lib().fire_linalg_solve_ex(A.handle, B.handle, int(bool(left)), byref(info_h))
    sol_t, info_t = _ffi.wrap_handles_safe((sol_h, info_h.value), Tensor._from_handle)
    if check_errors:
        _check_info_nonzero(info_t, "linalg.solve_ex: matrix is singular")
    return SolveExResult(sol_t, info_t)


def tensorsolve(A: Tensor, B: Tensor, dims: Sequence[int] | None = None) -> Tensor:
    if dims is None:
        arr, nd, has_d = None, 0, 0
    else:
        arr, nd = _ffi.signed_shape_array([_ffi.check_ssize_t(d, "dims") for d in dims])
        has_d = 1
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_tensorsolve(A.handle, B.handle, arr, nd, has_d))


def tensorinv(A: Tensor, ind: int = 2) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_tensorinv(A.handle, _ffi.check_size_t(ind, "ind")))


# ============================================================================
# Low-Rank SVD / PCA & LOBPCG Eigensolver
# ============================================================================

def svd_lowrank(A: Tensor, q: int | None = 6, niter: int = 2, M: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    has_q, q_val = (0, 0) if q is None else (1, _ffi.check_size_t(q, "q"))
    s_h, v_h = c_uint64(0), c_uint64(0)
    u_h = _ffi.get_lib().fire_svd_pca_lowrank(
        A.handle, has_q, q_val, _ffi.check_size_t(niter, "niter"), 0, 0,
        0 if M is None else M.handle, byref(s_h), byref(v_h),
    )
    u_t, s_t, v_t = _ffi.wrap_handles_safe((u_h, s_h.value, v_h.value), Tensor._from_handle)
    return (u_t, s_t, v_t)


def pca_lowrank(A: Tensor, q: int | None = None, center: bool = True, niter: int = 2) -> tuple[Tensor, Tensor, Tensor]:
    has_q, q_val = (0, 0) if q is None else (1, _ffi.check_size_t(q, "q"))
    s_h, v_h = c_uint64(0), c_uint64(0)
    u_h = _ffi.get_lib().fire_svd_pca_lowrank(
        A.handle, has_q, q_val, _ffi.check_size_t(niter, "niter"), 1, int(bool(center)), 0, byref(s_h), byref(v_h)
    )
    u_t, s_t, v_t = _ffi.wrap_handles_safe((u_h, s_h.value, v_h.value), Tensor._from_handle)
    return (u_t, s_t, v_t)


def lobpcg(
    A: Tensor,
    k: int | None = None,
    B: Tensor | None = None,
    X: Tensor | None = None,
    n: int | None = None,
    iK: Tensor | None = None,
    niter: int | None = None,
    tol: float | None = None,
    largest: bool | None = None,
    method: str | None = None,
    tracker: Any = None,
    ortho_iparams: Any = None,
    ortho_fparams: Any = None,
    ortho_bparams: Any = None,
) -> tuple[Tensor, Tensor]:
    _ = (n, iK, method, tracker, ortho_iparams, ortho_fparams, ortho_bparams)
    kv = 1 if k is None else _ffi.check_size_t(k, "k")
    lg = True if largest is None else bool(largest)
    tol_v = 0.0 if tol is None else float(tol)
    nit = 1000 if niter is None else _ffi.check_size_t(niter, "niter")
    vecs_h = c_uint64(0)
    vals_h = _ffi.get_lib().fire_lobpcg(
        A.handle, kv, 0 if B is None else B.handle, 0 if X is None else X.handle,
        int(lg), tol_v, nit, byref(vecs_h),
    )
    w_t, v_t = _ffi.wrap_handles_safe((vals_h, vecs_h.value), Tensor._from_handle)
    return (w_t, v_t)


__all__ = [
    "LinAlgError", "GeqrfResult", "LdlFactorResult", "LdlFactorExResult",
    "CholeskyExResult", "LuFactorExResult", "SolveExResult",
    "matrix_exp", "matrix_sqrth", "matrix_power", "matrix_rank", "multi_dot", "vecdot", "norm",
    "diagonal", "matmul", "vander",
    "geqrf", "householder_product", "ormqr",
    "ldl_factor", "ldl_factor_ex", "ldl_solve",
    "cholesky_ex", "cholesky_solve", "lu_factor_ex", "solve_ex",
    "tensorsolve", "tensorinv", "svd_lowrank", "pca_lowrank", "lobpcg",
]
