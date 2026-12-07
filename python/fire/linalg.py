"""Full PyTorch-compatible linear algebra (`fire.linalg`) backed by native Fire FFI."""

from __future__ import annotations

from ctypes import byref, c_uint64
from typing import Any, NamedTuple, Sequence

from . import _ffi, _ffi_med
from .ops import vector_norm
from .tensor import Tensor


class QRResult(NamedTuple):
    Q: Tensor
    R: Tensor


class SVDResult(NamedTuple):
    U: Tensor
    S: Tensor
    Vh: Tensor


class LUFactorResult(NamedTuple):
    LU: Tensor
    pivots: Tensor


class LUResult(NamedTuple):
    P: Tensor
    L: Tensor
    U: Tensor


class EighResult(NamedTuple):
    eigenvalues: Tensor
    eigenvectors: Tensor


class EigResult(NamedTuple):
    eigenvalues: Tensor
    eigenvectors: Tensor


class InvExResult(NamedTuple):
    inverse: Tensor
    info: Tensor


class SlogdetResult(NamedTuple):
    sign: Tensor
    logabsdet: Tensor


class LstsqResult(NamedTuple):
    solution: Tensor
    residuals: Tensor
    rank: Tensor
    singular_values: Tensor


def _normalize_ord_key(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().lower()
    return val


def _parse_uplo(UPLO: str) -> int:
    key = UPLO.strip().upper()
    if key == "L":
        return 0
    if key == "U":
        return 1
    raise _ffi.FireError(f"UPLO must be 'L' or 'U', got '{UPLO}'", code="INVALID_ARGUMENT")


def qr(A: Tensor, mode: str = "reduced") -> QRResult:
    key = mode.strip().lower()
    if key not in _ffi_med.QR_MODE_CODES:
        raise _ffi.FireError(f"Unsupported qr mode '{mode}'", code="INVALID_ARGUMENT")
    q_h, r_h = c_uint64(0), c_uint64(0)
    _ffi.check_status(
        _ffi.get_lib().fire_linalg_qr(A.handle, _ffi_med.QR_MODE_CODES[key], byref(q_h), byref(r_h))
    )
    return QRResult(*_ffi.wrap_handles_safe((q_h.value, r_h.value), Tensor._from_handle))


def svd(A: Tensor, full_matrices: bool = True) -> SVDResult:
    u_h, s_h, vh_h = c_uint64(0), c_uint64(0), c_uint64(0)
    _ffi.check_status(
        _ffi.get_lib().fire_linalg_svd(A.handle, int(bool(full_matrices)), byref(u_h), byref(s_h), byref(vh_h))
    )
    return SVDResult(*_ffi.wrap_handles_safe((u_h.value, s_h.value, vh_h.value), Tensor._from_handle))


def svdvals(A: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_svdvals(A.handle))


def cholesky(A: Tensor, *, upper: bool = False) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_cholesky(A.handle, int(bool(upper))))


def lu_factor(A: Tensor) -> LUFactorResult:
    lu_h, piv_h = c_uint64(0), c_uint64(0)
    _ffi.check_status(_ffi.get_lib().fire_linalg_lu_factor(A.handle, byref(lu_h), byref(piv_h)))
    return LUFactorResult(*_ffi.wrap_handles_safe((lu_h.value, piv_h.value), Tensor._from_handle))


def lu(A: Tensor) -> LUResult:
    p_h, l_h, u_h = c_uint64(0), c_uint64(0), c_uint64(0)
    _ffi.check_status(_ffi.get_lib().fire_linalg_lu(A.handle, byref(p_h), byref(l_h), byref(u_h)))
    return LUResult(*_ffi.wrap_handles_safe((p_h.value, l_h.value, u_h.value), Tensor._from_handle))


def lu_solve(LU: Tensor, pivots: Tensor, B: Tensor, *, left: bool = True, adjoint: bool = False) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_linalg_lu_solve(
            LU.handle, pivots.handle, B.handle, int(bool(left)), int(bool(adjoint))
        )
    )


def solve(A: Tensor, B: Tensor, *, left: bool = True) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_solve(A.handle, B.handle, int(bool(left))))


def solve_triangular(
    A: Tensor, B: Tensor, *, upper: bool, left: bool = True, unitriangular: bool = False
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_linalg_solve_triangular(
            A.handle, B.handle, int(bool(upper)), int(bool(left)), int(bool(unitriangular))
        )
    )


def inv(A: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_inv(A.handle))


def inv_ex(A: Tensor, *, check_errors: bool = False) -> InvExResult:
    info_h = c_uint64(0)
    inv_h = _ffi.get_lib().fire_linalg_inv_ex(A.handle, byref(info_h))
    inv_t, info_t = _ffi.wrap_handles_safe((inv_h, info_h.value), Tensor._from_handle)
    if check_errors and info_t.device != "meta" and info_t.numel > 0 and bool((info_t != 0).any().item()):
        raise LinAlgError("linalg.inv_ex: matrix is singular")
    return InvExResult(inv_t, info_t)


def pinv(A: Tensor, rcond: float | None = None, *, hermitian: bool = False) -> Tensor:
    has_r, r_val = (0, 0.0) if rcond is None else (1, float(rcond))
    return Tensor._from_handle(
        _ffi.get_lib().fire_linalg_pinv(A.handle, has_r, r_val, int(bool(hermitian)))
    )


def eigh(A: Tensor, UPLO: str = "L") -> EighResult:
    w_h, v_h = c_uint64(0), c_uint64(0)
    _ffi.check_status(_ffi.get_lib().fire_linalg_eigh(A.handle, _parse_uplo(UPLO), byref(w_h), byref(v_h)))
    return EighResult(*_ffi.wrap_handles_safe((w_h.value, v_h.value), Tensor._from_handle))


def eigvalsh(A: Tensor, UPLO: str = "L") -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_eigvalsh(A.handle, _parse_uplo(UPLO)))


def eig(A: Tensor) -> EigResult:
    v_h = c_uint64(0)
    w_h = _ffi.get_lib().fire_linalg_eig(A.handle, byref(v_h))
    return EigResult(*_ffi.wrap_handles_safe((w_h, v_h.value), Tensor._from_handle))


def eigvals(A: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_eig(A.handle, None))


def det(A: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_det(A.handle))


def slogdet(A: Tensor) -> SlogdetResult:
    s_h, lad_h = c_uint64(0), c_uint64(0)
    _ffi.check_status(_ffi.get_lib().fire_linalg_slogdet(A.handle, byref(s_h), byref(lad_h)))
    return SlogdetResult(*_ffi.wrap_handles_safe((s_h.value, lad_h.value), Tensor._from_handle))


def matrix_norm(
    A: Tensor,
    ord: str | int | float = "fro",
    dim: Sequence[int] = (-2, -1),
    keepdim: bool = False,
) -> Tensor:
    key = _normalize_ord_key(ord)
    if key not in _ffi_med.MATRIX_NORM_ORD_CODES:
        raise _ffi.FireError(f"Unsupported matrix_norm ord '{ord}'", code="INVALID_ARGUMENT")
    dims = list(dim)
    if len(dims) != 2:
        raise _ffi.FireError("matrix_norm dim must have length 2", code="INVALID_ARGUMENT")
    d0, d1 = _ffi.check_ssize_t(dims[0], "dim[0]"), _ffi.check_ssize_t(dims[1], "dim[1]")
    return Tensor._from_handle(
        _ffi.get_lib().fire_linalg_matrix_norm(
            A.handle, _ffi_med.MATRIX_NORM_ORD_CODES[key], d0, d1, int(bool(keepdim))
        )
    )


def cond(A: Tensor, p: str | int | float | None = None) -> Tensor:
    key = _normalize_ord_key(p)
    if key not in _ffi_med.COND_ORD_CODES:
        raise _ffi.FireError(f"Unsupported cond ord '{p}'", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_linalg_cond(A.handle, _ffi_med.COND_ORD_CODES[key]))


def lstsq(A: Tensor, B: Tensor, rcond: float | None = None) -> LstsqResult:
    has_r, r_val = (0, 0.0) if rcond is None else (1, float(rcond))
    sol_h, res_h, rnk_h, sv_h = c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0)
    _ffi.check_status(
        _ffi.get_lib().fire_linalg_lstsq(
            A.handle, B.handle, has_r, r_val, byref(sol_h), byref(res_h), byref(rnk_h), byref(sv_h)
        )
    )
    return LstsqResult(*_ffi.wrap_handles_safe((sol_h.value, res_h.value, rnk_h.value, sv_h.value), Tensor._from_handle))


def kron(input: Tensor, other: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_kron(input.handle, other.handle))


from .ops_algebra_surface import PolarResult, cross as _surface_cross, linalg_polar as polar


def cross(input: Tensor, other: Tensor, dim: int = -1) -> Tensor:
    """Computes the 3-element vector cross product along `dim` (`torch.linalg.cross`)."""
    return _surface_cross(input, other, dim=dim)


from .linalg_dropin import (
    CholeskyExResult, GeqrfResult, LdlFactorExResult, LdlFactorResult, LinAlgError,
    LuFactorExResult, SolveExResult, cholesky_ex, cholesky_solve, diagonal, geqrf,
    householder_product, ldl_factor, ldl_factor_ex, ldl_solve, lobpcg, lu_factor_ex,
    matmul, matrix_exp, matrix_power, matrix_rank, matrix_sqrth, multi_dot, norm, ormqr, pca_lowrank,
    solve_ex, svd_lowrank, tensorinv, tensorsolve, vander, vecdot,
)

__all__ = [
    "LinAlgError", "QRResult", "SVDResult", "LUFactorResult", "LUResult", "EighResult", "EigResult",
    "InvExResult", "SlogdetResult", "LstsqResult", "GeqrfResult", "LdlFactorResult",
    "LdlFactorExResult", "CholeskyExResult", "LuFactorExResult", "SolveExResult", "PolarResult",
    "qr", "svd", "svdvals", "cholesky", "cholesky_ex", "cholesky_solve", "lu_factor", "lu_factor_ex",
    "lu", "lu_solve", "solve", "solve_ex", "solve_triangular", "inv", "inv_ex", "pinv",
    "eig", "eigvals", "eigh", "eigvalsh", "det", "slogdet", "matrix_norm", "norm", "cond", "lstsq",
    "cross", "polar", "vector_norm", "kron", "matmul", "diagonal", "vander", "matrix_exp", "matrix_sqrth", "matrix_power",
    "matrix_rank", "multi_dot", "vecdot", "geqrf", "householder_product", "ormqr",
    "ldl_factor", "ldl_factor_ex", "ldl_solve", "tensorsolve", "tensorinv",
    "svd_lowrank", "pca_lowrank", "lobpcg",
]
