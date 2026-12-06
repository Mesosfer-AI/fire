"""Bijective transforms, domain constraints, `biject_to`/`transform_to`, and `TransformedDistribution`."""

from __future__ import annotations

import math
from typing import Any, Sequence

from . import _ffi, _ffi_dropin, linalg, linalg_dropin, memory
from .distributions import Distribution, _as_pair, _as_tensor
from .distributions_ext import _bcast_shapes, _dist_has_rsample, _dist_shapes
from .tensor import Generator, Tensor, tensor, zeros, zeros_like


# ============================================================================
# Constraints (`fire.distributions.constraints`)
# ============================================================================

class Constraint:
    """Base domain/support constraint matching `torch.distributions.constraints.Constraint`."""
    is_discrete: bool = False
    event_dim: int = 0
    def check(self, value: Tensor) -> Tensor: raise NotImplementedError

class _Real(Constraint):
    def check(self, value: Tensor) -> Tensor: return value == value

class _GreaterThan(Constraint):
    def __init__(self, lower_bound: float) -> None: self.lower_bound = float(lower_bound)
    def check(self, value: Tensor) -> Tensor: return value > self.lower_bound

class _GreaterThanEq(Constraint):
    def __init__(self, lower_bound: float) -> None: self.lower_bound = float(lower_bound)
    def check(self, value: Tensor) -> Tensor: return value >= self.lower_bound

class _LessThan(Constraint):
    def __init__(self, upper_bound: float) -> None: self.upper_bound = float(upper_bound)
    def check(self, value: Tensor) -> Tensor: return value < self.upper_bound

class _Interval(Constraint):
    def __init__(self, lower_bound: float, upper_bound: float) -> None:
        self.lower_bound, self.upper_bound = float(lower_bound), float(upper_bound)
    def check(self, value: Tensor) -> Tensor:
        return (value >= self.lower_bound).logical_and(value <= self.upper_bound)

class _Simplex(Constraint):
    event_dim = 1
    def check(self, value: Tensor) -> Tensor:
        if value.ndim < 1: raise _ffi.FireError(f"simplex constraint expects rank >= 1, got {value.shape}", code="SHAPE_MISMATCH")
        fv = value if value.dtype in ("f16", "bf16", "f32", "f64") else value.to("f64")
        return (fv >= 0.0).all(dim=-1).logical_and(abs(fv.sum(dim=-1) - 1.0) < 1e-6)

class _LowerCholesky(Constraint):
    event_dim = 2
    def check(self, value: Tensor) -> Tensor:
        if value.ndim < 2: raise _ffi.FireError(f"lower_cholesky constraint expects rank >= 2, got {value.shape}", code="SHAPE_MISMATCH")
        if value.shape[-2] != value.shape[-1]: return zeros(value.shape[:-2], dtype="bool", device=value.device)
        return (value.tril(0) == value).all(dim=-1).all(dim=-1).logical_and((value.diagonal(0, -2, -1) > 0.0).all(dim=-1))

class _PositiveDefinite(Constraint):
    event_dim = 2
    def check(self, value: Tensor) -> Tensor:
        if value.ndim < 2: raise _ffi.FireError(f"positive_definite constraint expects rank >= 2, got {value.shape}", code="SHAPE_MISMATCH")
        if value.shape[-2] != value.shape[-1]: return zeros(value.shape[:-2], dtype="bool", device=value.device)
        fv = value if value.dtype in ("f16", "bf16", "f32", "f64") else value.to("f64")
        vt = fv.transpose(-2, -1)
        sym = (abs(fv - vt) <= (abs(vt) * 1e-5 + 1e-6)).all(dim=-1).all(dim=-1)
        fin = fv.isfinite().all(dim=-1).all(dim=-1)
        _, info = linalg_dropin.cholesky_ex((fv + vt) * 0.5, check_errors=False)
        return sym.logical_and(fin).logical_and(info == 0)

class _IntegerInterval(Constraint):
    is_discrete = True
    def __init__(self, lower_bound: int, upper_bound: int) -> None:
        self.lower_bound, self.upper_bound = int(lower_bound), int(upper_bound)
    def check(self, value: Tensor) -> Tensor:
        in_range = (value >= self.lower_bound).logical_and(value <= self.upper_bound)
        return in_range.logical_and(value.floor() == value).logical_and(value.isinf().logical_not()) if value.dtype in ("f16", "bf16", "f32", "f64") else in_range

class _NonNegativeInteger(Constraint):
    is_discrete = True
    def check(self, value: Tensor) -> Tensor:
        nonneg = value >= 0
        return nonneg.logical_and(value.floor() == value).logical_and(value.isinf().logical_not()) if value.dtype in ("f16", "bf16", "f32", "f64") else nonneg

class _Boolean(Constraint):
    is_discrete = True
    def check(self, value: Tensor) -> Tensor:
        return (value == value) if value.dtype == "bool" else (value == 0).logical_or(value == 1)


real, positive, greater_than, greater_than_eq, less_than = _Real(), _GreaterThan(0.0), _GreaterThan, _GreaterThanEq, _LessThan
unit_interval, interval, simplex, lower_cholesky, positive_definite = _Interval(0.0, 1.0), _Interval, _Simplex(), _LowerCholesky(), _PositiveDefinite()
integer_interval, nonnegative_integer, boolean = _IntegerInterval, _NonNegativeInteger(), _Boolean()


# ============================================================================
# Bijective Transforms (`fire.distributions.transforms`)
# ============================================================================

def _sum_rightmost(value: Tensor, dim: int) -> Tensor:
    if dim <= 0: return value
    if dim > value.ndim: raise _ffi.FireError(f"Cannot sum {dim} rightmost dims from shape {value.shape}", code="SHAPE_MISMATCH")
    return value.sum(dim=tuple(range(value.ndim - dim, value.ndim)), keepdim=False)


class Transform:
    """Base differentiable transform backed by a native `fire-distributions` handle."""
    domain_event_dim = codomain_event_dim = 0
    bijective: bool = True
    sign: float | None = None

    def __init__(self, handle: int) -> None: self._handle = _ffi.check_handle(handle)

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try: _ffi.get_lib().fire_transform_free(h)
            except Exception: pass

    @property
    def handle(self) -> int: return self._handle
    @property
    def inv(self) -> _InverseTransform: return _InverseTransform(self)
    def __call__(self, x: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_transform_call(self._handle, x.handle))
    def _inverse(self, y: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_transform_inv(self._handle, y.handle))
    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_transform_ladj(self._handle, x.handle, y.handle))


class _InverseTransform:
    """Inverse view `t.inv` of a `Transform`, matching `torch.distributions.transforms._InverseTransform`."""

    def __init__(self, base: Transform) -> None:
        self._inv = base
        self.domain_event_dim, self.codomain_event_dim = base.codomain_event_dim, base.domain_event_dim
        self.bijective, self.sign = base.bijective, base.sign

    @property
    def inv(self) -> Transform: return self._inv
    def __call__(self, y: Tensor) -> Tensor: return self._inv._inverse(y)
    def _inverse(self, x: Tensor) -> Tensor: return self._inv(x)
    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor: return -self._inv.log_abs_det_jacobian(y, x)


def _new_transform(
    kind: str, t1: int = 0, t2: int = 0, event_dim: int = 0,
    shape_in: Sequence[int] | None = None, shape_out: Sequence[int] | None = None, parts: Sequence[int] | None = None,
) -> int:
    in_arr, in_rank = _ffi.shape_array(shape_in) if shape_in is not None else (None, 0)
    out_arr, out_rank = _ffi.shape_array(shape_out) if shape_out is not None else (None, 0)
    p_arr, p_len = _ffi.handle_array(parts) if parts is not None else (None, 0)
    return _ffi.get_lib().fire_transform_new(
        _ffi_dropin.TRANSFORM_CODES[kind], t1, t2, int(event_dim), in_arr, in_rank, out_arr, out_rank, p_arr, p_len
    )


class IdentityTransform(Transform):
    sign = 1.0
    def __init__(self) -> None: super().__init__(_new_transform("identity"))

class AffineTransform(Transform):
    def __init__(self, loc: Tensor | float | int, scale: Tensor | float | int, event_dim: int = 0) -> None:
        ed = _ffi.check_size_t(event_dim, "event_dim")
        self.loc, self.scale = _as_pair(loc, scale)
        self.domain_event_dim = self.codomain_event_dim = ed
        super().__init__(_new_transform("affine", self.loc.handle, self.scale.handle, ed))

class ExpTransform(Transform):
    sign = 1.0
    def __init__(self) -> None: super().__init__(_new_transform("exp"))

class PowerTransform(Transform):
    def __init__(self, exponent: Tensor | float | int) -> None:
        self.exponent = _as_tensor(exponent)
        super().__init__(_new_transform("power", self.exponent.handle))

class SigmoidTransform(Transform):
    sign = 1.0
    def __init__(self) -> None: super().__init__(_new_transform("sigmoid"))

class TanhTransform(Transform):
    sign = 1.0
    def __init__(self) -> None: super().__init__(_new_transform("tanh"))

class SoftplusTransform(Transform):
    sign = 1.0
    def __init__(self) -> None: super().__init__(_new_transform("softplus"))

class AbsTransform(Transform):
    bijective = False
    def __init__(self) -> None: super().__init__(_new_transform("abs"))

class ReshapeTransform(Transform):
    def __init__(self, in_shape: Sequence[int], out_shape: Sequence[int]) -> None:
        self.in_shape, self.out_shape = tuple(int(d) for d in in_shape), tuple(int(d) for d in out_shape)
        self.domain_event_dim, self.codomain_event_dim = len(self.in_shape), len(self.out_shape)
        super().__init__(_new_transform("reshape", shape_in=self.in_shape, shape_out=self.out_shape))

class StickBreakingTransform(Transform):
    domain_event_dim = codomain_event_dim = 1
    def __init__(self) -> None: super().__init__(_new_transform("stick_breaking"))

class LowerCholeskyTransform(Transform):
    domain_event_dim = codomain_event_dim = 2
    def __init__(self) -> None: super().__init__(_new_transform("lower_cholesky"))

class PositiveDefiniteTransform(Transform):
    """Transform from unconstrained square matrices to symmetric positive-definite matrices (`L @ L.mT`)."""
    domain_event_dim = codomain_event_dim = 2
    bijective = False
    def __init__(self) -> None: self._handle, self._chol = 0, LowerCholeskyTransform()
    def __call__(self, x: Tensor) -> Tensor:
        l = self._chol(x)
        return l @ l.transpose(-2, -1)
    def _inverse(self, y: Tensor) -> Tensor: return self._chol._inverse(linalg.cholesky(y))
    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        raise _ffi.FireError("PositiveDefiniteTransform is not bijective; log_abs_det_jacobian is undefined", code="INVALID_ARGUMENT")

class ComposeTransform(Transform):
    def __init__(self, parts: Sequence[Transform | _InverseTransform]) -> None:
        self.parts, dom, cod = list(parts), 0, 0
        for p in reversed(self.parts): dom = p.domain_event_dim + max(0, dom - p.codomain_event_dim)
        for p in self.parts: cod = p.codomain_event_dim + max(0, cod - p.domain_event_dim)
        self.domain_event_dim, self.codomain_event_dim, self.bijective = dom, cod, all(p.bijective for p in self.parts)
        if all(isinstance(p, Transform) and p.handle != 0 for p in self.parts):
            super().__init__(_new_transform("compose", parts=[p.handle for p in self.parts]))  # type: ignore[union-attr]
        else: self._handle = 0

    def __call__(self, x: Tensor) -> Tensor:
        if self._handle: return super().__call__(x)
        cur = x
        for p in self.parts: cur = p(cur)
        return cur

    def _inverse(self, y: Tensor) -> Tensor:
        if self._handle: return super()._inverse(y)
        cur = y
        for p in reversed(self.parts): cur = p._inverse(cur)
        return cur

    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        if self._handle: return super().log_abs_det_jacobian(x, y)
        if not self.parts: return zeros_like(x)
        cur, ev, total = x, self.domain_event_dim, None
        for p in self.parts:
            nxt = p(cur)
            ev = p.codomain_event_dim + max(0, ev - p.domain_event_dim)
            ladj = _sum_rightmost(p.log_abs_det_jacobian(cur, nxt), max(0, ev - p.codomain_event_dim))
            total = ladj if total is None else total + ladj
            cur = nxt
        assert total is not None
        return total


def biject_to(constraint: Constraint) -> Transform:
    """Returns a smooth bijection mapping unconstrained reals onto `constraint`."""
    if isinstance(constraint, _Real): return IdentityTransform()
    if isinstance(constraint, (_GreaterThan, _GreaterThanEq)):
        lb = constraint.lower_bound
        if not math.isfinite(lb): raise _ffi.FireError(f"biject_to: lower bound must be finite, got {lb}", code="INVALID_ARGUMENT")
        if lb == 0.0 and isinstance(constraint, _GreaterThan): return ExpTransform()
        return ComposeTransform([ExpTransform(), AffineTransform(tensor(lb, dtype="f64"), tensor(1.0, dtype="f64"))])
    if isinstance(constraint, _LessThan):
        ub = constraint.upper_bound
        if not math.isfinite(ub): raise _ffi.FireError(f"biject_to: upper bound must be finite, got {ub}", code="INVALID_ARGUMENT")
        return ComposeTransform([ExpTransform(), AffineTransform(tensor(ub, dtype="f64"), tensor(-1.0, dtype="f64"))])
    if isinstance(constraint, _Interval):
        a, b = constraint.lower_bound, constraint.upper_bound
        if not math.isfinite(a) or not math.isfinite(b) or a >= b: raise _ffi.FireError(f"biject_to: Interval requires finite a < b, got ({a}, {b})", code="INVALID_ARGUMENT")
        if a == 0.0 and b == 1.0: return SigmoidTransform()
        return ComposeTransform([SigmoidTransform(), AffineTransform(tensor(a, dtype="f64"), tensor(b - a, dtype="f64"))])
    if isinstance(constraint, _Simplex): return StickBreakingTransform()
    if isinstance(constraint, _LowerCholesky): return LowerCholeskyTransform()
    raise _ffi.FireError(f"biject_to: no smooth bijection registered for {type(constraint).__name__}", code="INVALID_ARGUMENT")


def transform_to(constraint: Constraint) -> Transform:
    """Returns a differentiable transform mapping unconstrained reals onto `constraint`."""
    return PositiveDefiniteTransform() if isinstance(constraint, _PositiveDefinite) else biject_to(constraint)


def _transform_shape(t: Transform | _InverseTransform, shape: tuple[int, ...], inverse: bool = False) -> tuple[int, ...]:
    if isinstance(t, _InverseTransform): return _transform_shape(t._inv, shape, not inverse)
    if isinstance(t, AffineTransform): return _bcast_shapes(shape, t.loc.shape, t.scale.shape)
    if isinstance(t, PowerTransform): return _bcast_shapes(shape, t.exponent.shape)
    if isinstance(t, ReshapeTransform):
        src, dst = (t.out_shape, t.in_shape) if inverse else (t.in_shape, t.out_shape)
        n = len(src)
        if len(shape) < n or (n > 0 and shape[-n:] != src):
            raise _ffi.FireError(f"ReshapeTransform expected trailing {src}, got {shape}", code="SHAPE_MISMATCH")
        return (shape[:-n] if n else shape) + dst
    if isinstance(t, StickBreakingTransform):
        if not shape or shape[-1] < (2 if inverse else 1):
            raise _ffi.FireError("StickBreakingTransform incompatible event shape", code="SHAPE_MISMATCH")
        return shape[:-1] + (shape[-1] + (-1 if inverse else 1),)
    if isinstance(t, ComposeTransform):
        cur = shape
        for p in (reversed(t.parts) if inverse else t.parts): cur = _transform_shape(p, cur, inverse)
        return cur
    return shape


class TransformedDistribution:
    """Distribution obtained by pushing `base_distribution` through `transforms`."""

    def __init__(self, base_distribution: Any, transforms: Transform | _InverseTransform | Sequence[Transform | _InverseTransform]) -> None:
        self.base_dist = base_distribution
        self.transforms: list[Transform | _InverseTransform] = [transforms] if isinstance(transforms, (Transform, _InverseTransform)) else list(transforms)
        self._base_batch_shape, self._base_event_shape = _dist_shapes(base_distribution)
        dom = cod = 0
        for t in reversed(self.transforms): dom = t.domain_event_dim + max(0, dom - t.codomain_event_dim)
        for t in self.transforms: cod = t.codomain_event_dim + max(0, cod - t.domain_event_dim)
        base_shape, be = self._base_batch_shape + self._base_event_shape, len(self._base_event_shape)
        if len(base_shape) < dom:
            raise _ffi.FireError(f"TransformedDistribution base shape {base_shape} has fewer dims than required {dom}", code="SHAPE_MISMATCH")
        fwd = base_shape
        for t in self.transforms: fwd = _transform_shape(t, fwd, False)
        exp_base = fwd
        for t in reversed(self.transforms): exp_base = _transform_shape(t, exp_base, True)
        if len(exp_base) < be or (be > 0 and exp_base[-be:] != self._base_event_shape):
            raise _ffi.FireError(f"TransformedDistribution cannot broadcast base event_shape {self._base_event_shape}", code="SHAPE_MISMATCH")
        self._expanded_base_batch = exp_base[:-be] if be else exp_base
        if len(self._expanded_base_batch) < len(self._base_batch_shape):
            raise _ffi.FireError(f"TransformedDistribution expanded base batch {self._expanded_base_batch} narrower than {self._base_batch_shape}", code="SHAPE_MISMATCH")
        extra_prefix = len(self._expanded_base_batch) - len(self._base_batch_shape)
        for i, b_dim in enumerate(self._base_batch_shape):
            t_dim = self._expanded_base_batch[extra_prefix + i]
            if b_dim != t_dim and b_dim != 1:
                raise _ffi.FireError(f"TransformedDistribution cannot expand base batch_shape {self._base_batch_shape} to {self._expanded_base_batch}", code="SHAPE_MISMATCH")
        ev_dim = max(cod, max(0, be + cod - dom))
        if len(fwd) < ev_dim:
            raise _ffi.FireError(f"TransformedDistribution forward shape {fwd} has fewer dims than event_dim {ev_dim}", code="SHAPE_MISMATCH")
        cut = len(fwd) - ev_dim
        self._batch_shape, self._event_shape = fwd[:cut], fwd[cut:]

    @property
    def batch_shape(self) -> tuple[int, ...]: return self._batch_shape
    @property
    def event_shape(self) -> tuple[int, ...]: return self._event_shape
    @property
    def has_rsample(self) -> bool: return _dist_has_rsample(self.base_dist)

    def _can_use_native(self) -> bool:
        return getattr(self.base_dist, "_handle", 0) != 0 and all(isinstance(t, Transform) and t.handle != 0 for t in self.transforms)

    def _sample_base(self, sample_shape: Sequence[int], generator: Generator | None, reparameterized: bool) -> Tensor:
        s_shape = tuple(int(d) for d in sample_shape)
        s_rank, b_rank, target_b_rank = len(s_shape), len(self._base_batch_shape), len(self._expanded_base_batch)
        extra_prefix = max(0, target_b_rank - b_rank)
        is_exp: list[bool] = []
        exp_idx: list[int] = []
        exp_sz: list[int] = []
        for i, b_dim in enumerate(self._base_batch_shape):
            t_dim = self._expanded_base_batch[extra_prefix + i]
            if b_dim == 1 and t_dim != 1: is_exp.append(True); exp_idx.append(i); exp_sz.append(t_dim)
            else: is_exp.append(False)
        m = len(exp_idx)
        draw_shape = (*s_shape, *self._expanded_base_batch[:extra_prefix], *exp_sz)
        x = self.base_dist.rsample(draw_shape, generator=generator) if reparameterized else self.base_dist.sample(draw_shape, generator=generator)
        if m == 0: return x
        for i in reversed(exp_idx): x = x.squeeze(s_rank + extra_prefix + m + i)
        perm = list(range(s_rank + extra_prefix))
        exp_pos, kept_pos = s_rank + extra_prefix, s_rank + extra_prefix + m
        for expanded in is_exp:
            if expanded: perm.append(exp_pos); exp_pos += 1
            else: perm.append(kept_pos); kept_pos += 1
        perm.extend(range(s_rank + target_b_rank, s_rank + target_b_rank + len(self._base_event_shape)))
        return x.permute(perm) if any(dst != src for dst, src in enumerate(perm)) else x

    def _native_eval(self, op: str, value: Tensor | None = None, sample_shape: Sequence[int] = (), generator: Generator | None = None) -> Tensor:
        t_arr, n_t = _ffi.handle_array([t.handle for t in self.transforms])  # type: ignore[union-attr]
        sh_arr, sh_rank = _ffi.shape_array(sample_shape) if sample_shape else (None, 0)
        return Tensor._from_handle(
            _ffi.get_lib().fire_transformed_dist_eval(
                self.base_dist.handle, t_arr, n_t, _ffi_dropin.DIST_EVAL_OP_CODES[op],
                0 if value is None else value.handle, sh_arr, sh_rank, 0 if generator is None else generator.handle,
            )
        )

    def sample(self, sample_shape: Sequence[int] = (), *, generator: Generator | None = None) -> Tensor:
        if self._can_use_native(): return self._native_eval("sample", sample_shape=sample_shape, generator=generator)
        with memory.no_grad():
            x = self._sample_base(sample_shape, generator, False)
            for t in self.transforms: x = t(x)
            return x

    def rsample(self, sample_shape: Sequence[int] = (), *, generator: Generator | None = None) -> Tensor:
        if self._can_use_native(): return self._native_eval("rsample", sample_shape=sample_shape, generator=generator)
        x = self._sample_base(sample_shape, generator, True)
        for t in self.transforms: x = t(x)
        return x

    def log_prob(self, value: Tensor | float | int) -> Tensor:
        v = _as_tensor(value, dtype=getattr(self.base_dist, "_ref_dtype", "f32"), device=getattr(self.base_dist, "_ref_device", "cpu"))
        if self._can_use_native(): return self._native_eval("log_prob", value=v)
        ev_rank = len(self._event_shape)
        if v.ndim < ev_rank or (ev_rank > 0 and v.shape[-ev_rank:] != self._event_shape):
            raise _ffi.FireError(f"TransformedDistribution.log_prob expected trailing event_shape {self._event_shape}, got {v.shape}", code="SHAPE_MISMATCH")
        x, event_dim, ladj_total = v, ev_rank, None
        for t in reversed(self.transforms):
            y_k = x
            x = t._inverse(y_k)
            ladj = _sum_rightmost(t.log_abs_det_jacobian(x, y_k), max(0, event_dim - t.codomain_event_dim))
            ladj_total = ladj if ladj_total is None else ladj_total + ladj
            event_dim = max(0, event_dim + t.domain_event_dim - t.codomain_event_dim)
        lp = _sum_rightmost(self.base_dist.log_prob(x), max(0, event_dim - len(self._base_event_shape)))
        return lp if ladj_total is None else lp - ladj_total

    @property
    def mean(self) -> Tensor:
        if not self.transforms: return self.base_dist.mean
        raise _ffi.FireError("TransformedDistribution.mean is not analytically defined in general", code="INVALID_ARGUMENT")
    @property
    def variance(self) -> Tensor:
        if not self.transforms: return self.base_dist.variance
        raise _ffi.FireError("TransformedDistribution.variance is not analytically defined in general", code="INVALID_ARGUMENT")
    @property
    def stddev(self) -> Tensor: return self.variance.sqrt()
    def entropy(self) -> Tensor:
        if not self.transforms: return self.base_dist.entropy()
        raise _ffi.FireError("TransformedDistribution.entropy is not analytically defined in general", code="INVALID_ARGUMENT")


CONSTRAINT_EXPORTS = [
    "Constraint", "real", "positive", "greater_than", "greater_than_eq", "less_than",
    "unit_interval", "interval", "simplex", "lower_cholesky", "positive_definite",
    "integer_interval", "nonnegative_integer", "boolean",
]
TRANSFORM_EXPORTS = [
    "Transform", "IdentityTransform", "AffineTransform", "ExpTransform", "PowerTransform",
    "SigmoidTransform", "TanhTransform", "SoftplusTransform", "AbsTransform",
    "ReshapeTransform", "StickBreakingTransform", "LowerCholeskyTransform",
    "PositiveDefiniteTransform", "ComposeTransform",
]
__all__ = [*TRANSFORM_EXPORTS, "biject_to", "transform_to", "TransformedDistribution"]
