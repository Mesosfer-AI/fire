"""PyTorch-compatible special mathematical functions (`fire.special`) backed by native FFI."""

from __future__ import annotations

import math

from . import _ffi, _ffi_comp, distributions
from .factories import full
from .ops_ext import erf, erfc
from .tensor import Tensor

_INV_SQRT2: float = math.sqrt(0.5)


def _special_unary(name: str, input: Tensor) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_special_unary(input.handle, _ffi_comp.SPECIAL_UNARY_CODES[name])
    )


def _promote_float_pair(a: Tensor | float | int, b: Tensor | float | int) -> tuple[Tensor, Tensor]:
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        return (a, b)
    if isinstance(a, Tensor):
        if isinstance(b, bool) or not isinstance(b, (int, float)):
            raise _ffi.FireError(f"Unsupported scalar operand type: {type(b).__name__}", code="INVALID_ARGUMENT")
        return (a, full((), float(b), dtype=a.dtype, device=a.device))
    if isinstance(b, Tensor):
        if isinstance(a, bool) or not isinstance(a, (int, float)):
            raise _ffi.FireError(f"Unsupported scalar operand type: {type(a).__name__}", code="INVALID_ARGUMENT")
        return (full((), float(a), dtype=b.dtype, device=b.device), b)
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        raise _ffi.FireError("Expected Tensor or real scalar operands", code="INVALID_ARGUMENT")
    return (full((), float(a), dtype="f32", device="cpu"), full((), float(b), dtype="f32", device="cpu"))


def _special_binary(name: str, a: Tensor | float | int, b: Tensor | float | int) -> Tensor:
    ta, tb = _promote_float_pair(a, b)
    return Tensor._from_handle(
        _ffi.get_lib().fire_special_binary(ta.handle, tb.handle, _ffi_comp.SPECIAL_BINARY_CODES[name])
    )


def _ortho_poly(kind: str, x: Tensor | float | int, n: Tensor | int) -> Tensor:
    if isinstance(x, Tensor):
        tx = x
    elif not isinstance(x, bool) and isinstance(x, (int, float)):
        dev = n.device if isinstance(n, Tensor) else "cpu"
        tx = full((), float(x), dtype="f32", device=dev)
    else:
        raise _ffi.FireError(f"Unsupported x type: {type(x).__name__}", code="INVALID_ARGUMENT")

    if isinstance(n, Tensor):
        tn = n
    elif _ffi.is_exact_int(n):
        tn = full((), n, dtype="i64", device=tx.device)
    else:
        raise _ffi.FireError(f"Unsupported degree n type: {type(n).__name__}", code="INVALID_ARGUMENT")

    return Tensor._from_handle(
        _ffi.get_lib().fire_special_ortho_poly(tx.handle, tn.handle, _ffi_comp.SPECIAL_ORTHO_CODES[kind])
    )


def _as_float_tensor(x: Tensor) -> Tensor:
    if x.dtype in _ffi.INT_DTYPES or x.dtype == "bool":
        return x.to(dtype="f32")
    return x


# Unary special functions
def entr(input: Tensor) -> Tensor: return _special_unary("entr", input)
def expit(input: Tensor) -> Tensor: return _special_unary("expit", input)
def exp2(input: Tensor) -> Tensor: return _special_unary("exp2", input)
def erfcx(input: Tensor) -> Tensor: return _special_unary("erfcx", input)
def ndtr(input: Tensor) -> Tensor: return _special_unary("ndtr", input)
def log_ndtr(input: Tensor) -> Tensor: return _special_unary("log_ndtr", input)
def sinc(input: Tensor) -> Tensor: return _special_unary("sinc", input)
def i0(input: Tensor) -> Tensor: return _special_unary("i0", input)
def i0e(input: Tensor) -> Tensor: return _special_unary("i0e", input)
def i1(input: Tensor) -> Tensor: return _special_unary("i1", input)
def i1e(input: Tensor) -> Tensor: return _special_unary("i1e", input)
def bessel_j0(input: Tensor) -> Tensor: return _special_unary("bessel_j0", input)
def bessel_j1(input: Tensor) -> Tensor: return _special_unary("bessel_j1", input)
def bessel_y0(input: Tensor) -> Tensor: return _special_unary("bessel_y0", input)
def bessel_y1(input: Tensor) -> Tensor: return _special_unary("bessel_y1", input)
def lgamma(input: Tensor) -> Tensor: return _special_unary("lgamma", input)
def digamma(input: Tensor) -> Tensor: return _special_unary("digamma", input)

gammaln = lgamma
psi = digamma


def ndtri(input: Tensor) -> Tensor:
    """Inverse standard normal CDF matching `torch.special.ndtri`."""
    xf = _as_float_tensor(input)
    zero = full((), 0.0, dtype=xf.dtype, device=xf.device)
    one = full((), 1.0, dtype=xf.dtype, device=xf.device)
    return distributions.Normal(zero, one).icdf(xf)


def erfinv(input: Tensor) -> Tensor:
    """Inverse error function matching `torch.special.erfinv`."""
    xf = _as_float_tensor(input)
    p = (xf + 1.0) * 0.5
    zero = full((), 0.0, dtype=xf.dtype, device=xf.device)
    scale = full((), _INV_SQRT2, dtype=xf.dtype, device=xf.device)
    return distributions.Normal(zero, scale).icdf(p)


# Parameterized special functions
def logit(input: Tensor, eps: float | None = None) -> Tensor:
    has_eps, eps_val = (0, 0.0) if eps is None else (1, float(eps))
    return Tensor._from_handle(_ffi.get_lib().fire_special_logit(input.handle, has_eps, eps_val))


def polygamma(n: int, input: Tensor) -> Tensor:
    nv = _ffi.check_size_t(n, "n")
    return Tensor._from_handle(_ffi.get_lib().fire_special_polygamma(nv, input.handle))


def multigammaln(input: Tensor, p: int) -> Tensor:
    pv = _ffi.check_size_t(p, "p")
    if pv < 1:
        raise _ffi.FireError(f"multigammaln dimension p must be an int >= 1, got {p!r}", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_special_multigammaln(input.handle, pv))


# Binary special functions
def xlogy(input: Tensor | float | int, other: Tensor | float | int) -> Tensor:
    return _special_binary("xlogy", input, other)


def xlog1py(input: Tensor | float | int, other: Tensor | float | int) -> Tensor:
    return _special_binary("xlog1py", input, other)


def gammainc(input: Tensor | float | int, other: Tensor | float | int) -> Tensor:
    return _special_binary("gammainc", input, other)


def gammaincc(input: Tensor | float | int, other: Tensor | float | int) -> Tensor:
    return _special_binary("gammaincc", input, other)


def zeta(input: Tensor | float | int, other: Tensor | float | int) -> Tensor:
    return _special_binary("zeta", input, other)


# Orthogonal polynomials
def chebyshev_polynomial_t(x: Tensor | float | int, n: Tensor | int) -> Tensor:
    return _ortho_poly("chebyshev_t", x, n)


def chebyshev_polynomial_u(x: Tensor | float | int, n: Tensor | int) -> Tensor:
    return _ortho_poly("chebyshev_u", x, n)


def hermite_polynomial_h(x: Tensor | float | int, n: Tensor | int) -> Tensor:
    return _ortho_poly("hermite_h", x, n)


def hermite_polynomial_he(x: Tensor | float | int, n: Tensor | int) -> Tensor:
    return _ortho_poly("hermite_he", x, n)


def laguerre_polynomial_l(x: Tensor | float | int, n: Tensor | int) -> Tensor:
    return _ortho_poly("laguerre_l", x, n)


def legendre_polynomial_p(x: Tensor | float | int, n: Tensor | int) -> Tensor:
    return _ortho_poly("legendre_p", x, n)


__all__ = [
    "erf", "erfc", "erfinv", "ndtri", "lgamma", "gammaln", "digamma", "psi",
    "entr", "logit", "expit", "exp2", "erfcx", "ndtr", "log_ndtr", "sinc",
    "i0", "i0e", "i1", "i1e", "bessel_j0", "bessel_j1", "bessel_y0", "bessel_y1",
    "polygamma", "multigammaln", "xlogy", "xlog1py", "gammainc", "gammaincc", "zeta",
    "chebyshev_polynomial_t", "chebyshev_polynomial_u",
    "hermite_polynomial_h", "hermite_polynomial_he",
    "laguerre_polynomial_l", "legendre_polynomial_p",
]
