"""Exact forward-mode analytical AD (`DualTensor`) and transparent op dispatch for `fire.func`."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from . import _ffi, functional, ops
from .tensor import Tensor, zeros_like

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_DISPATCH_INSTALLED: bool = False


def _broadcast_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    ra, rb = len(a), len(b)
    out: list[int] = []
    for i in range(1, max(ra, rb) + 1):
        da = a[ra - i] if i <= ra else 1
        db = b[rb - i] if i <= rb else 1
        if da == db or da == 1 or db == 1:
            out.append(db if da == 1 else da)
        else:
            raise _ffi.FireError(f"Cannot broadcast shapes {a} and {b}", code="SHAPE_MISMATCH")
    out.reverse()
    return tuple(out)


def _expand(t: Tensor, target: tuple[int, ...]) -> Tensor:
    return t if t.shape == target else t.expand(target)


def _as_dual(val: Any, ref: Tensor) -> DualTensor | None:
    if isinstance(val, DualTensor):
        return val
    if isinstance(val, Tensor):
        return DualTensor(val, zeros_like(val))
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        lifted = ref._lift_scalar(val)
        return None if lifted is None else DualTensor(lifted, zeros_like(lifted))
    return None


class DualTensor:
    """Forward-mode dual tensor carrying exact `(primal, tangent)` pairs over `fire.Tensor`."""

    __slots__ = ("primal", "tangent")

    def __init__(self, primal: Tensor, tangent: Tensor | None = None) -> None:
        if not isinstance(primal, Tensor):
            raise _ffi.FireError(f"DualTensor primal must be Tensor, got {type(primal).__name__}", code="INVALID_ARGUMENT")
        if tangent is None:
            tan = zeros_like(primal)
        else:
            if not isinstance(tangent, Tensor):
                raise _ffi.FireError(f"DualTensor tangent must be Tensor, got {type(tangent).__name__}", code="INVALID_ARGUMENT")
            if primal.shape != tangent.shape:
                raise _ffi.FireError(f"DualTensor shape mismatch {primal.shape} vs {tangent.shape}", code="SHAPE_MISMATCH")
            if primal.dtype != tangent.dtype:
                raise _ffi.FireError(f"DualTensor dtype mismatch {primal.dtype} vs {tangent.dtype}", code="DTYPE_MISMATCH")
            tan = tangent
        self.primal: Tensor = primal
        self.tangent: Tensor = tan

    @classmethod
    def constant(cls, primal: Tensor) -> DualTensor: return cls(primal, zeros_like(primal))

    @property
    def shape(self) -> tuple[int, ...]: return self.primal.shape
    @property
    def ndim(self) -> int: return self.primal.ndim
    @property
    def numel(self) -> int: return self.primal.numel
    @property
    def dtype(self) -> str: return self.primal.dtype
    @property
    def device(self) -> str: return self.primal.device
    @property
    def requires_grad(self) -> bool: return self.primal.requires_grad
    @property
    def T(self) -> DualTensor: return DualTensor(self.primal.T, self.tangent.T)
    @property
    def mT(self) -> DualTensor: return DualTensor(self.primal.mT, self.tangent.mT)

    def detach(self) -> DualTensor: return DualTensor(self.primal.detach(), self.tangent.detach())
    def clone(self) -> DualTensor: return DualTensor(self.primal.clone(), self.tangent.clone())
    def contiguous(self) -> DualTensor: return DualTensor(self.primal.contiguous(), self.tangent.contiguous())
    def to(self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None) -> DualTensor:
        return DualTensor(self.primal.to(device_or_dtype, device=device, dtype=dtype), self.tangent.to(device_or_dtype, device=device, dtype=dtype))

    def __add__(self, other: Any) -> Any:
        rhs = _as_dual(other, self.primal)
        if rhs is None:
            return NotImplemented
        sh = _broadcast_shape(self.primal.shape, rhs.primal.shape)
        return DualTensor(self.primal + rhs.primal, _expand(self.tangent, sh) + _expand(rhs.tangent, sh))

    def __radd__(self, other: Any) -> Any: return self.__add__(other)

    def __sub__(self, other: Any) -> Any:
        rhs = _as_dual(other, self.primal)
        if rhs is None:
            return NotImplemented
        sh = _broadcast_shape(self.primal.shape, rhs.primal.shape)
        return DualTensor(self.primal - rhs.primal, _expand(self.tangent, sh) - _expand(rhs.tangent, sh))

    def __rsub__(self, other: Any) -> Any:
        lhs = _as_dual(other, self.primal)
        return NotImplemented if lhs is None else lhs.__sub__(self)

    def __mul__(self, other: Any) -> Any:
        rhs = _as_dual(other, self.primal)
        if rhs is None:
            return NotImplemented
        return DualTensor(self.primal * rhs.primal, self.tangent * rhs.primal + self.primal * rhs.tangent)

    def __rmul__(self, other: Any) -> Any: return self.__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        rhs = _as_dual(other, self.primal)
        if rhs is None:
            return NotImplemented
        return DualTensor(self.primal / rhs.primal, (self.tangent * rhs.primal - self.primal * rhs.tangent) / (rhs.primal * rhs.primal))

    def __rtruediv__(self, other: Any) -> Any:
        lhs = _as_dual(other, self.primal)
        return NotImplemented if lhs is None else lhs.__truediv__(self)

    def matmul(self, other: DualTensor | Tensor) -> DualTensor:
        if isinstance(other, DualTensor):
            return DualTensor(self.primal @ other.primal, self.tangent @ other.primal + self.primal @ other.tangent)
        if isinstance(other, Tensor):
            return DualTensor(self.primal @ other, self.tangent @ other)
        raise _ffi.FireError(f"Unsupported matmul operand {type(other).__name__}", code="INVALID_ARGUMENT")

    def __matmul__(self, other: Any) -> Any:
        return self.matmul(other) if isinstance(other, (DualTensor, Tensor)) else NotImplemented

    def __rmatmul__(self, other: Any) -> Any:
        if isinstance(other, Tensor):
            return DualTensor(other @ self.primal, other @ self.tangent)
        return other.matmul(self) if isinstance(other, DualTensor) else NotImplemented

    def __neg__(self) -> DualTensor: return DualTensor(-self.primal, -self.tangent)
    def __abs__(self) -> DualTensor: return DualTensor(abs(self.primal), ops.sign(self.primal) * self.tangent)

    def pow(self, exponent: DualTensor | Tensor | float | int) -> DualTensor:
        res = self.__pow__(exponent)
        if res is NotImplemented:
            raise _ffi.FireError(f"Unsupported pow exponent {type(exponent).__name__}", code="INVALID_ARGUMENT")
        return res

    def __pow__(self, exponent: Any) -> Any:
        if isinstance(exponent, (int, float)) and not isinstance(exponent, bool):
            p = float(exponent)
            if p == 0.0:
                return DualTensor(self.primal ** 0.0, zeros_like(self.primal))
            if p == 1.0:
                return DualTensor(self.primal.clone(), self.tangent.clone())
            if p == 2.0:
                return DualTensor(self.primal * self.primal, (2.0 * self.primal) * self.tangent)
            return DualTensor(self.primal ** p, (p * (self.primal ** (p - 1.0))) * self.tangent)
        if isinstance(exponent, Tensor):
            return DualTensor(self.primal ** exponent, (exponent * (self.primal ** (exponent - 1.0))) * self.tangent)
        if isinstance(exponent, DualTensor):
            out_p = self.primal ** exponent.primal
            t1 = (exponent.primal * (self.primal ** (exponent.primal - 1.0))) * self.tangent
            return DualTensor(out_p, t1 + (out_p * self.primal.log()) * exponent.tangent)
        return NotImplemented

    def __rpow__(self, base: Any) -> Any:
        lhs = _as_dual(base, self.primal)
        return NotImplemented if lhs is None else lhs.__pow__(self)

    def sin(self) -> DualTensor: return DualTensor(self.primal.sin(), self.primal.cos() * self.tangent)
    def cos(self) -> DualTensor: return DualTensor(self.primal.cos(), (-self.primal.sin()) * self.tangent)
    def exp(self) -> DualTensor:
        y = self.primal.exp()
        return DualTensor(y, y * self.tangent)
    def log(self) -> DualTensor: return DualTensor(self.primal.log(), self.tangent / self.primal)
    def sqrt(self) -> DualTensor:
        y = self.primal.sqrt()
        return DualTensor(y, (0.5 * self.tangent) / y)
    def rsqrt(self) -> DualTensor:
        y = self.primal.rsqrt()
        return DualTensor(y, (-0.5 * y * y * y) * self.tangent)
    def tanh(self) -> DualTensor:
        y = self.primal.tanh()
        return DualTensor(y, (1.0 - y * y) * self.tangent)
    def sigmoid(self) -> DualTensor:
        y = self.primal.sigmoid()
        return DualTensor(y, (y * (1.0 - y)) * self.tangent)
    def relu(self) -> DualTensor: return DualTensor(self.primal.relu(), (self.primal > 0.0).to(dtype=self.primal.dtype) * self.tangent)
    def silu(self) -> DualTensor:
        s = self.primal.sigmoid()
        y = self.primal * s
        return DualTensor(y, (s + y * (1.0 - s)) * self.tangent)
    def gelu(self) -> DualTensor:
        x = self.primal
        cdf = 0.5 * (1.0 + ops.erf(x * _INV_SQRT2))
        pdf = (-0.5 * (x * x)).exp() * _INV_SQRT2PI
        return DualTensor(x.gelu(), (cdf + x * pdf) * self.tangent)
    def square(self) -> DualTensor: return DualTensor(self.primal.square(), (2.0 * self.primal) * self.tangent)
    def reciprocal(self) -> DualTensor:
        y = self.primal.reciprocal()
        return DualTensor(y, (-y * y) * self.tangent)

    def clamp(self, min: float | None = None, max: float | None = None) -> DualTensor:
        y = self.primal.clamp(min=min, max=max)
        mask: Tensor | None = (self.primal >= float(min)) if min is not None else None
        if max is not None:
            hi = self.primal <= float(max)
            mask = hi if mask is None else mask.logical_and(hi)
        return DualTensor(y, self.tangent if mask is None else mask.to(dtype=self.primal.dtype) * self.tangent)

    def softmax(self, dim: int = -1) -> DualTensor:
        y = self.primal.softmax(dim=dim)
        return DualTensor(y, y * (self.tangent - (y * self.tangent).sum(dim=dim, keepdim=True)))

    def log_softmax(self, dim: int = -1) -> DualTensor:
        y = self.primal.log_softmax(dim=dim)
        return DualTensor(y, self.tangent - (y.exp() * self.tangent).sum(dim=dim, keepdim=True))

    def sum(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> DualTensor:
        return DualTensor(self.primal.sum(dim=dim, keepdim=keepdim), self.tangent.sum(dim=dim, keepdim=keepdim))
    def mean(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> DualTensor:
        return DualTensor(self.primal.mean(dim=dim, keepdim=keepdim), self.tangent.mean(dim=dim, keepdim=keepdim))
    def reshape(self, *shape: Any) -> DualTensor: return DualTensor(self.primal.reshape(*shape), self.tangent.reshape(*shape))
    def view(self, *shape: Any) -> DualTensor: return DualTensor(self.primal.view(*shape), self.tangent.view(*shape))
    def transpose(self, dim0: int, dim1: int) -> DualTensor: return DualTensor(self.primal.transpose(dim0, dim1), self.tangent.transpose(dim0, dim1))
    def permute(self, *dims: Any) -> DualTensor: return DualTensor(self.primal.permute(*dims), self.tangent.permute(*dims))
    def unsqueeze(self, dim: int) -> DualTensor: return DualTensor(self.primal.unsqueeze(dim), self.tangent.unsqueeze(dim))
    def squeeze(self, dim: int | None = None) -> DualTensor: return DualTensor(self.primal.squeeze(dim), self.tangent.squeeze(dim))
    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> DualTensor: return DualTensor(self.primal.flatten(start_dim, end_dim), self.tangent.flatten(start_dim, end_dim))
    def select(self, dim: int, index: int) -> DualTensor: return DualTensor(self.primal.select(dim, index), self.tangent.select(dim, index))
    def narrow(self, dim: int, start: int, length: int) -> DualTensor: return DualTensor(self.primal.narrow(dim, start, length), self.tangent.narrow(dim, start, length))
    def slice(self, dim: int, start: int | None = None, end: int | None = None, step: int = 1) -> DualTensor:
        return DualTensor(self.primal.slice(dim, start, end, step), self.tangent.slice(dim, start, end, step))
    def expand(self, *shape: Any) -> DualTensor: return DualTensor(self.primal.expand(*shape), self.tangent.expand(*shape))
    def chunk(self, chunks: int, dim: int = 0) -> tuple[DualTensor, ...]:
        return tuple(DualTensor(p, t) for p, t in zip(self.primal.chunk(chunks, dim=dim), self.tangent.chunk(chunks, dim=dim)))
    def split(self, split_size: int | Sequence[int], dim: int = 0) -> tuple[DualTensor, ...]:
        return tuple(DualTensor(p, t) for p, t in zip(self.primal.split(split_size, dim=dim), self.tangent.split(split_size, dim=dim)))
    def __getitem__(self, key: Any) -> DualTensor: return DualTensor(self.primal[key], self.tangent[key])
    def __repr__(self) -> str: return f"DualTensor(primal={self.primal!r}, tangent={self.tangent!r})"


def make_dual(primal: Tensor, tangent: Tensor) -> DualTensor: return DualTensor(primal, tangent)
def unpack_dual(x: DualTensor | Tensor) -> tuple[Tensor, Tensor | None]:
    return (x.primal, x.tangent) if isinstance(x, DualTensor) else (x, None)


def _dual_rms_norm(x: DualTensor, weight: DualTensor | Tensor | None = None, eps: float = 1e-5) -> DualTensor:
    out = x * ((x * x).mean(dim=-1, keepdim=True) + eps).rsqrt()
    return out if weight is None else out * weight


def _dual_layer_norm(x: DualTensor, weight: Any = None, bias: Any = None, eps: float = 1e-5) -> DualTensor:
    centered = x - x.mean(dim=-1, keepdim=True)
    out = centered * ((centered * centered).mean(dim=-1, keepdim=True) + eps).rsqrt()
    if weight is not None:
        out = out * weight
    return out if bias is None else out + bias


def install_dual_dispatch(fire_pkg: Any) -> None:
    """Installs `DualTensor` dispatch hooks on `Tensor`, `ops`, `functional`, and `fire`."""
    global _DISPATCH_INSTALLED
    if _DISPATCH_INSTALLED:
        return
    _DISPATCH_INSTALLED = True

    orig_mm, orig_mm_m = Tensor.__matmul__, Tensor.matmul
    Tensor.__matmul__ = lambda self, other: NotImplemented if isinstance(other, DualTensor) else orig_mm(self, other)  # type: ignore[method-assign]
    Tensor.matmul = lambda self, other: DualTensor(orig_mm_m(self, other.primal), orig_mm_m(self, other.tangent)) if isinstance(other, DualTensor) else orig_mm_m(self, other)  # type: ignore[method-assign]

    def _u(name: str, orig: Callable[..., Any]) -> Callable[..., Any]:
        return lambda x, *a, **kw: getattr(x, name)(*a, **kw) if isinstance(x, DualTensor) else orig(x, *a, **kw)

    def _b(op_fn: Callable[[Any, Any], Any], orig: Callable[..., Any]) -> Callable[..., Any]:
        return lambda a, b, *ar, **kw: op_fn(a, b) if (isinstance(a, DualTensor) or isinstance(b, DualTensor)) else orig(a, b, *ar, **kw)

    for name in (
        "neg", "abs", "sin", "cos", "exp", "log", "sqrt", "rsqrt", "tanh", "sigmoid",
        "relu", "silu", "gelu", "square", "reciprocal", "clamp", "sum", "mean", "softmax", "log_softmax",
    ):
        w = _u(name, getattr(ops, name))
        setattr(ops, name, w)
        for mod in (fire_pkg, functional):
            if hasattr(mod, name):
                setattr(mod, name, w)

    for name, fn in (
        ("add", lambda a, b: a + b), ("sub", lambda a, b: a - b), ("mul", lambda a, b: a * b),
        ("div", lambda a, b: a / b), ("matmul", lambda a, b: a @ b), ("pow", lambda a, b: a ** b),
    ):
        w = _b(fn, getattr(ops, name))
        setattr(ops, name, w)
        if hasattr(fire_pkg, name):
            setattr(fire_pkg, name, w)

    for name in ("cat", "stack"):
        orig_seq = getattr(ops, name)

        def _seq(tensors: Sequence[Any], dim: int = 0, _orig: Callable[..., Tensor] = orig_seq) -> Any:
            seq = list(tensors)
            if any(isinstance(t, DualTensor) for t in seq):
                ps = [t.primal if isinstance(t, DualTensor) else t for t in seq]
                ts = [t.tangent if isinstance(t, DualTensor) else zeros_like(t) for t in seq]
                return DualTensor(_orig(ps, dim=dim), _orig(ts, dim=dim))
            return _orig(seq, dim=dim)

        setattr(ops, name, _seq)
        setattr(fire_pkg, name, _seq)

    orig_ln, orig_rms = ops.layer_norm, ops.rms_norm
    ln_w = lambda x, weight=None, bias=None, eps=1e-5: _dual_layer_norm(x if isinstance(x, DualTensor) else DualTensor.constant(x), weight, bias, eps=eps) if any(isinstance(v, DualTensor) for v in (x, weight, bias)) else orig_ln(x, weight, bias, eps=eps)
    rms_w = lambda x, weight=None, eps=1e-5: _dual_rms_norm(x if isinstance(x, DualTensor) else DualTensor.constant(x), weight, eps=eps) if any(isinstance(v, DualTensor) for v in (x, weight)) else orig_rms(x, weight, eps=eps)
    for mod in (ops, functional, fire_pkg):
        if hasattr(mod, "layer_norm"):
            setattr(mod, "layer_norm", ln_w)
        if hasattr(mod, "rms_norm"):
            setattr(mod, "rms_norm", rms_w)


__all__ = ["DualTensor", "make_dual", "unpack_dual", "install_dual_dispatch"]
