"""Exact forward-mode analytical AD (`DualTensor`) and transparent op dispatch for `fire.func`."""

from __future__ import annotations

import math
import sys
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


def _live_dual(v: Any) -> Any:
    if isinstance(v, DualTensor) and v._dual_level is not None:
        fad = sys.modules.get("fire.autograd.forward_ad") or sys.modules.get("fire.forward_ad")
        if fad is not None and not fad._is_live_level(v._dual_level, v._dual_gen):
            return v.primal
    return v


def _align_duals(vals: Sequence[Any]) -> tuple[list[Any], tuple[int | None, int | None] | None]:
    live = [_live_dual(v) for v in vals]
    duals = [v for v in live if isinstance(v, DualTensor)]
    if not duals:
        return live, None
    leveled = [d for d in duals if d._dual_level is not None]
    if not leveled:
        return live, (None, None)
    top = max(leveled, key=lambda d: (d._dual_level, d._dual_gen or 0))  # type: ignore[arg-type,return-value]
    lvl, gen = top._dual_level, top._dual_gen
    aligned = [
        v.primal if isinstance(v, DualTensor) and (v._dual_level != lvl or v._dual_gen != gen) else v
        for v in live
    ]
    return aligned, (lvl, gen)


def _prep_bin(a: Any, b: Any) -> tuple[Any, Any, tuple[int | None, int | None] | None]:
    (la, lb), tag = _align_duals((a, b))
    if tag is None:
        return la, lb, None
    ref = la.primal if isinstance(la, DualTensor) else lb.primal
    return _as_dual(la, ref), _as_dual(lb, ref), tag


def _wrap_dual(primal: Tensor, tangent: Tensor, *sources: Any) -> Any:
    live_duals = [v for v in (_live_dual(s) for s in sources) if isinstance(v, DualTensor)]
    if not live_duals and any(isinstance(s, DualTensor) for s in sources):
        return primal
    lvl: int | None = None
    gen: int | None = None
    for src in live_duals:
        if src._dual_level is not None:
            s_lvl, s_gen = src._dual_level, src._dual_gen
            if lvl is None or s_lvl > lvl or (s_lvl == lvl and (s_gen or 0) > (gen or 0)):
                lvl, gen = s_lvl, s_gen
    return DualTensor(primal, tangent, _dual_level=lvl, _dual_gen=gen)


def _dual_add(a: Any, b: Any) -> Any:
    da, db, tag = _prep_bin(a, b)
    if tag is None:
        return da.__add__(db) if isinstance(da, Tensor) else db.__radd__(da)
    if da is None or db is None:
        return NotImplemented
    sh = _broadcast_shape(da.primal.shape, db.primal.shape)
    return DualTensor(da.primal + db.primal, _expand(da.tangent, sh) + _expand(db.tangent, sh), _dual_level=tag[0], _dual_gen=tag[1])


def _dual_sub(a: Any, b: Any) -> Any:
    da, db, tag = _prep_bin(a, b)
    if tag is None:
        return da.__sub__(db) if isinstance(da, Tensor) else db.__rsub__(da)
    if da is None or db is None:
        return NotImplemented
    sh = _broadcast_shape(da.primal.shape, db.primal.shape)
    return DualTensor(da.primal - db.primal, _expand(da.tangent, sh) - _expand(db.tangent, sh), _dual_level=tag[0], _dual_gen=tag[1])


def _dual_mul(a: Any, b: Any) -> Any:
    da, db, tag = _prep_bin(a, b)
    if tag is None:
        return da.__mul__(db) if isinstance(da, Tensor) else db.__rmul__(da)
    if da is None or db is None:
        return NotImplemented
    return DualTensor(da.primal * db.primal, da.tangent * db.primal + da.primal * db.tangent, _dual_level=tag[0], _dual_gen=tag[1])


def _dual_truediv(a: Any, b: Any) -> Any:
    da, db, tag = _prep_bin(a, b)
    if tag is None:
        return da.__truediv__(db) if isinstance(da, Tensor) else db.__rtruediv__(da)
    if da is None or db is None:
        return NotImplemented
    return DualTensor(
        da.primal / db.primal,
        (da.tangent * db.primal - da.primal * db.tangent) / (db.primal * db.primal),
        _dual_level=tag[0], _dual_gen=tag[1],
    )


def _dual_matmul(a: Any, b: Any) -> Any:
    (la, lb), tag = _align_duals((a, b))
    if not isinstance(la, (DualTensor, Tensor)) or not isinstance(lb, (DualTensor, Tensor)):
        return NotImplemented
    if tag is None:
        return la @ lb
    if isinstance(la, DualTensor) and isinstance(lb, DualTensor):
        return DualTensor(la.primal @ lb.primal, la.tangent @ lb.primal + la.primal @ lb.tangent, _dual_level=tag[0], _dual_gen=tag[1])
    if isinstance(la, DualTensor):
        return DualTensor(la.primal @ lb, la.tangent @ lb, _dual_level=tag[0], _dual_gen=tag[1])
    return DualTensor(la @ lb.primal, la @ lb.tangent, _dual_level=tag[0], _dual_gen=tag[1])


def _dual_pow(a: Any, b: Any) -> Any:
    (la, lb), tag = _align_duals((a, b))
    if tag is None:
        return la.__pow__(lb) if isinstance(la, Tensor) else lb.__rpow__(la)
    if isinstance(la, DualTensor):
        if isinstance(lb, (int, float)) and not isinstance(lb, bool):
            p = float(lb)
            if p == 0.0:
                return DualTensor(la.primal ** 0.0, zeros_like(la.primal), _dual_level=tag[0], _dual_gen=tag[1])
            if p == 1.0:
                return DualTensor(la.primal.clone(), la.tangent.clone(), _dual_level=tag[0], _dual_gen=tag[1])
            if p == 2.0:
                return DualTensor(la.primal * la.primal, (2.0 * la.primal) * la.tangent, _dual_level=tag[0], _dual_gen=tag[1])
            return DualTensor(la.primal ** p, (p * (la.primal ** (p - 1.0))) * la.tangent, _dual_level=tag[0], _dual_gen=tag[1])
        if isinstance(lb, Tensor):
            return DualTensor(la.primal ** lb, (lb * (la.primal ** (lb - 1.0))) * la.tangent, _dual_level=tag[0], _dual_gen=tag[1])
        if isinstance(lb, DualTensor):
            out_p = la.primal ** lb.primal
            t1 = (lb.primal * (la.primal ** (lb.primal - 1.0))) * la.tangent
            return DualTensor(out_p, t1 + (out_p * la.primal.log()) * lb.tangent, _dual_level=tag[0], _dual_gen=tag[1])
        return NotImplemented
    da = _as_dual(la, lb.primal)
    if da is None:
        return NotImplemented
    out_p = da.primal ** lb.primal
    return DualTensor(out_p, (out_p * da.primal.log()) * lb.tangent, _dual_level=tag[0], _dual_gen=tag[1])


class DualTensor:
    """Forward-mode dual tensor carrying exact `(primal, tangent)` pairs over `fire.Tensor`."""

    __slots__ = ("primal", "tangent", "_dual_level", "_dual_gen")

    def __init__(
        self, primal: Tensor, tangent: Tensor | None = None, *, _dual_level: int | None = None, _dual_gen: int | None = None
    ) -> None:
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
        self._dual_level: int | None = _dual_level
        self._dual_gen: int | None = _dual_gen

    @classmethod
    def constant(cls, primal: Tensor) -> DualTensor: return cls(primal, zeros_like(primal))

    @property
    def level(self) -> int | None: return self._dual_level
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
    def T(self) -> DualTensor: return _wrap_dual(self.primal.T, self.tangent.T, self)
    @property
    def mT(self) -> DualTensor: return _wrap_dual(self.primal.mT, self.tangent.mT, self)

    def detach(self) -> DualTensor: return _wrap_dual(self.primal.detach(), self.tangent.detach(), self)
    def clone(self) -> DualTensor: return _wrap_dual(self.primal.clone(), self.tangent.clone(), self)
    def contiguous(self) -> DualTensor: return _wrap_dual(self.primal.contiguous(), self.tangent.contiguous(), self)
    def to(self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None) -> DualTensor:
        return _wrap_dual(self.primal.to(device_or_dtype, device=device, dtype=dtype), self.tangent.to(device_or_dtype, device=device, dtype=dtype), self)

    def __add__(self, other: Any) -> Any: return _dual_add(self, other)
    def __radd__(self, other: Any) -> Any: return _dual_add(other, self)
    def __sub__(self, other: Any) -> Any: return _dual_sub(self, other)
    def __rsub__(self, other: Any) -> Any: return _dual_sub(other, self)
    def __mul__(self, other: Any) -> Any: return _dual_mul(self, other)
    def __rmul__(self, other: Any) -> Any: return _dual_mul(other, self)
    def __truediv__(self, other: Any) -> Any: return _dual_truediv(self, other)
    def __rtruediv__(self, other: Any) -> Any: return _dual_truediv(other, self)

    def matmul(self, other: DualTensor | Tensor) -> Any:
        res = _dual_matmul(self, other)
        if res is NotImplemented:
            raise _ffi.FireError(f"Unsupported matmul operand {type(other).__name__}", code="INVALID_ARGUMENT")
        return res

    def __matmul__(self, other: Any) -> Any: return _dual_matmul(self, other)
    def __rmatmul__(self, other: Any) -> Any: return _dual_matmul(other, self)

    def __neg__(self) -> DualTensor: return _wrap_dual(-self.primal, -self.tangent, self)
    def __abs__(self) -> DualTensor: return _wrap_dual(abs(self.primal), ops.sign(self.primal) * self.tangent, self)

    def pow(self, exponent: DualTensor | Tensor | float | int) -> Any:
        res = _dual_pow(self, exponent)
        if res is NotImplemented:
            raise _ffi.FireError(f"Unsupported pow exponent {type(exponent).__name__}", code="INVALID_ARGUMENT")
        return res

    def __pow__(self, exponent: Any) -> Any: return _dual_pow(self, exponent)
    def __rpow__(self, base: Any) -> Any: return _dual_pow(base, self)

    def sin(self) -> DualTensor: return _wrap_dual(self.primal.sin(), self.primal.cos() * self.tangent, self)
    def cos(self) -> DualTensor: return _wrap_dual(self.primal.cos(), (-self.primal.sin()) * self.tangent, self)
    def exp(self) -> DualTensor:
        y = self.primal.exp()
        return _wrap_dual(y, y * self.tangent, self)
    def log(self) -> DualTensor: return _wrap_dual(self.primal.log(), self.tangent / self.primal, self)
    def sqrt(self) -> DualTensor:
        y = self.primal.sqrt()
        return _wrap_dual(y, (0.5 * self.tangent) / y, self)
    def rsqrt(self) -> DualTensor:
        y = self.primal.rsqrt()
        return _wrap_dual(y, (-0.5 * y * y * y) * self.tangent, self)
    def tanh(self) -> DualTensor:
        y = self.primal.tanh()
        return _wrap_dual(y, (1.0 - y * y) * self.tangent, self)
    def sigmoid(self) -> DualTensor:
        y = self.primal.sigmoid()
        return _wrap_dual(y, (y * (1.0 - y)) * self.tangent, self)
    def relu(self) -> DualTensor: return _wrap_dual(self.primal.relu(), (self.primal > 0.0).to(dtype=self.primal.dtype) * self.tangent, self)
    def silu(self) -> DualTensor:
        s = self.primal.sigmoid()
        y = self.primal * s
        return _wrap_dual(y, (s + y * (1.0 - s)) * self.tangent, self)
    def gelu(self) -> DualTensor:
        x = self.primal
        cdf = 0.5 * (1.0 + ops.erf(x * _INV_SQRT2))
        pdf = (-0.5 * (x * x)).exp() * _INV_SQRT2PI
        return _wrap_dual(x.gelu(), (cdf + x * pdf) * self.tangent, self)
    def square(self) -> DualTensor: return _wrap_dual(self.primal.square(), (2.0 * self.primal) * self.tangent, self)
    def reciprocal(self) -> DualTensor:
        y = self.primal.reciprocal()
        return _wrap_dual(y, (-y * y) * self.tangent, self)

    def clamp(self, min: float | None = None, max: float | None = None) -> DualTensor:
        y = self.primal.clamp(min=min, max=max)
        mask: Tensor | None = (self.primal >= float(min)) if min is not None else None
        if max is not None:
            hi = self.primal <= float(max)
            mask = hi if mask is None else mask.logical_and(hi)
        return _wrap_dual(y, self.tangent if mask is None else mask.to(dtype=self.primal.dtype) * self.tangent, self)

    def softmax(self, dim: int = -1) -> DualTensor:
        y = self.primal.softmax(dim=dim)
        return _wrap_dual(y, y * (self.tangent - (y * self.tangent).sum(dim=dim, keepdim=True)), self)

    def log_softmax(self, dim: int = -1) -> DualTensor:
        y = self.primal.log_softmax(dim=dim)
        return _wrap_dual(y, self.tangent - (y.exp() * self.tangent).sum(dim=dim, keepdim=True), self)

    def sum(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> DualTensor:
        return _wrap_dual(self.primal.sum(dim=dim, keepdim=keepdim), self.tangent.sum(dim=dim, keepdim=keepdim), self)
    def mean(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> DualTensor:
        return _wrap_dual(self.primal.mean(dim=dim, keepdim=keepdim), self.tangent.mean(dim=dim, keepdim=keepdim), self)
    def reshape(self, *shape: Any) -> DualTensor: return _wrap_dual(self.primal.reshape(*shape), self.tangent.reshape(*shape), self)
    def view(self, *shape: Any) -> DualTensor: return _wrap_dual(self.primal.view(*shape), self.tangent.view(*shape), self)
    def transpose(self, dim0: int, dim1: int) -> DualTensor: return _wrap_dual(self.primal.transpose(dim0, dim1), self.tangent.transpose(dim0, dim1), self)
    def permute(self, *dims: Any) -> DualTensor: return _wrap_dual(self.primal.permute(*dims), self.tangent.permute(*dims), self)
    def unsqueeze(self, dim: int) -> DualTensor: return _wrap_dual(self.primal.unsqueeze(dim), self.tangent.unsqueeze(dim), self)
    def squeeze(self, dim: int | None = None) -> DualTensor: return _wrap_dual(self.primal.squeeze(dim), self.tangent.squeeze(dim), self)
    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> DualTensor: return _wrap_dual(self.primal.flatten(start_dim, end_dim), self.tangent.flatten(start_dim, end_dim), self)
    def select(self, dim: int, index: int) -> DualTensor: return _wrap_dual(self.primal.select(dim, index), self.tangent.select(dim, index), self)
    def narrow(self, dim: int, start: int, length: int) -> DualTensor: return _wrap_dual(self.primal.narrow(dim, start, length), self.tangent.narrow(dim, start, length), self)
    def slice(self, dim: int, start: int | None = None, end: int | None = None, step: int = 1) -> DualTensor:
        return _wrap_dual(self.primal.slice(dim, start, end, step), self.tangent.slice(dim, start, end, step), self)
    def expand(self, *shape: Any) -> DualTensor: return _wrap_dual(self.primal.expand(*shape), self.tangent.expand(*shape), self)
    def chunk(self, chunks: int, dim: int = 0) -> tuple[DualTensor, ...]:
        return tuple(_wrap_dual(p, t, self) for p, t in zip(self.primal.chunk(chunks, dim=dim), self.tangent.chunk(chunks, dim=dim)))
    def split(self, split_size: int | Sequence[int], dim: int = 0) -> tuple[DualTensor, ...]:
        return tuple(_wrap_dual(p, t, self) for p, t in zip(self.primal.split(split_size, dim=dim), self.tangent.split(split_size, dim=dim)))
    def __getitem__(self, key: Any) -> DualTensor: return _wrap_dual(self.primal[key], self.tangent[key], self)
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
    Tensor.matmul = lambda self, other: _dual_matmul(self, other) if isinstance(other, DualTensor) else orig_mm_m(self, other)  # type: ignore[method-assign]

    def _u(name: str, orig: Callable[..., Any]) -> Callable[..., Any]:
        def _wrapped(x: Any, *a: Any, **kw: Any) -> Any:
            lx = _live_dual(x)
            return getattr(lx, name)(*a, **kw) if isinstance(lx, DualTensor) else orig(lx, *a, **kw)
        return _wrapped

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
            aligned, tag = _align_duals(list(tensors))
            if tag is None:
                return _orig(aligned, dim=dim)
            ps = [t.primal if isinstance(t, DualTensor) else t for t in aligned]
            ts = [t.tangent if isinstance(t, DualTensor) else zeros_like(t) for t in aligned]
            return DualTensor(_orig(ps, dim=dim), _orig(ts, dim=dim), _dual_level=tag[0], _dual_gen=tag[1])

        setattr(ops, name, _seq)
        setattr(fire_pkg, name, _seq)

    orig_ln, orig_rms = ops.layer_norm, ops.rms_norm

    def ln_w(x: Any, weight: Any = None, bias: Any = None, eps: float = 1e-5) -> Any:
        (ax, aw, ab), tag = _align_duals((x, weight, bias))
        if tag is None:
            return orig_ln(ax, aw, ab, eps=eps) if (aw is not None and ab is not None) else _dual_layer_norm(DualTensor.constant(ax), aw, ab, eps=eps).primal
        r = _dual_layer_norm(ax if isinstance(ax, DualTensor) else DualTensor.constant(ax), aw, ab, eps=eps)
        return DualTensor(r.primal, r.tangent, _dual_level=tag[0], _dual_gen=tag[1])

    def rms_w(x: Any, weight: Any = None, eps: float = 1e-5) -> Any:
        (ax, aw), tag = _align_duals((x, weight))
        if tag is None:
            return orig_rms(ax, aw, eps=eps)
        r = _dual_rms_norm(ax if isinstance(ax, DualTensor) else DualTensor.constant(ax), aw, eps=eps)
        return DualTensor(r.primal, r.tangent, _dual_level=tag[0], _dual_gen=tag[1])
    for mod in (ops, functional, fire_pkg):
        if hasattr(mod, "layer_norm"):
            setattr(mod, "layer_norm", ln_w)
        if hasattr(mod, "rms_norm"):
            setattr(mod, "rms_norm", rms_w)


__all__ = ["DualTensor", "make_dual", "unpack_dual", "install_dual_dispatch"]
