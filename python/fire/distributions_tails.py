"""Wave 12 probability distribution transforms (6) and extended distribution tails (9)."""

from __future__ import annotations

from typing import Any, Sequence

from . import _ffi, memory, ops
from .distributions import _as_pair, _as_tensor
from .distributions_ext import LKJCholesky, LogisticNormal, _bcast_shapes, _probs_or_logits
from .distributions_transforms import (
    Constraint, Transform, _InverseTransform, _sum_rightmost, positive, real, simplex, unit_interval,
)
from .tensor import Generator, Tensor, zeros


def _resolve_axis(dim: int, ndim: int, op: str) -> int:
    axis = dim if dim >= 0 else ndim + dim
    if axis < 0 or axis >= ndim:
        raise _ffi.FireError(f"{op}: dim {dim} out of range for rank {ndim}", code="INVALID_ARGUMENT")
    return axis


# --- Additional Domain / Support Constraints ---

class _RealVector(Constraint):
    event_dim = 1
    def check(self, value: Tensor) -> Tensor:
        if value.ndim < 1: raise _ffi.FireError(f"real_vector expects rank >= 1, got {value.shape}", code="SHAPE_MISMATCH")
        return (value == value).all(dim=-1)

class _CorrCholesky(Constraint):
    event_dim = 2
    def check(self, value: Tensor) -> Tensor:
        if value.ndim < 2: raise _ffi.FireError(f"corr_cholesky expects rank >= 2, got {value.shape}", code="SHAPE_MISMATCH")
        if value.shape[-2] != value.shape[-1]: return zeros(value.shape[:-2], dtype="bool", device=value.device)
        fv = value if value.dtype in ("f16", "bf16", "f32", "f64") else value.to("f64")
        return (fv.tril(0) == fv).all(dim=-1).all(dim=-1).logical_and((fv.diagonal(0, -2, -1) > 0.0).all(dim=-1)).logical_and(
            (abs((fv * fv).sum(dim=-1) - 1.0) < 1e-4).all(dim=-1)
        )

class _IndependentConstraint(Constraint):
    def __init__(self, base_constraint: Constraint, reinterpreted_batch_ndims: int) -> None:
        self.base_constraint = base_constraint
        self.reinterpreted_batch_ndims = _ffi.check_size_t(reinterpreted_batch_ndims, "reinterpreted_batch_ndims")
    @property
    def is_discrete(self) -> bool: return bool(self.base_constraint.is_discrete)
    @property
    def event_dim(self) -> int: return int(self.base_constraint.event_dim) + self.reinterpreted_batch_ndims
    def check(self, value: Tensor) -> Tensor:
        res = self.base_constraint.check(value)
        for _ in range(self.reinterpreted_batch_ndims): res = res.all(dim=-1)
        return res

class _CatConstraint(Constraint):
    def __init__(self, cseq: Sequence[Constraint], dim: int = 0, lengths: Sequence[int] | None = None) -> None:
        self.cseq, self.dim = list(cseq), int(dim)
        self.lengths = [1] * len(self.cseq) if lengths is None else [int(l) for l in lengths]
        if len(self.lengths) != len(self.cseq):
            raise _ffi.FireError(f"constraints.cat lengths ({len(self.lengths)}) != constraints ({len(self.cseq)})", code="INVALID_ARGUMENT")
    @property
    def is_discrete(self) -> bool: return any(c.is_discrete for c in self.cseq)
    @property
    def event_dim(self) -> int: return max((int(c.event_dim) for c in self.cseq), default=0)
    def check(self, value: Tensor) -> Tensor:
        axis = _resolve_axis(self.dim, value.ndim, "constraints.cat")
        total = sum(self.lengths)
        if value.shape[axis] != total:
            raise _ffi.FireError(f"constraints.cat expected size {total} along dim {axis}, got {value.shape[axis]}", code="SHAPE_MISMATCH")
        if not self.cseq:
            raise _ffi.FireError("constraints.cat requires a non-empty constraint sequence", code="INVALID_ARGUMENT")
        ev, checks, start = self.event_dim, [], 0
        for c, ln in zip(self.cseq, self.lengths):
            res = c.check(value.narrow(axis, start, ln))
            for _ in range(ev - int(c.event_dim)):
                res = res.all(dim=-1)
            checks.append(res)
            start += ln
        out_dim = (axis - value.ndim) + ev
        if out_dim < 0:
            return ops.cat(checks, dim=out_dim)
        acc = checks[0]
        for chk in checks[1:]:
            acc = acc.logical_and(chk)
        return acc

class _StackConstraint(Constraint):
    def __init__(self, cseq: Sequence[Constraint], dim: int = 0) -> None:
        self.cseq, self.dim = list(cseq), int(dim)
    @property
    def is_discrete(self) -> bool: return any(c.is_discrete for c in self.cseq)
    @property
    def event_dim(self) -> int:
        d = max((int(c.event_dim) for c in self.cseq), default=0)
        return d + (1 if self.dim + d < 0 else 0)
    def check(self, value: Tensor) -> Tensor:
        axis = _resolve_axis(self.dim, value.ndim, "constraints.stack")
        return ops.stack([c.check(value.select(axis, i)) for i, c in enumerate(self.cseq)], dim=self.dim)

real_vector, corr_cholesky = _RealVector(), _CorrCholesky()
independent, cat, stack = _IndependentConstraint, _CatConstraint, _StackConstraint

def _constraint_for(t: Any, attr: str, ev_attr: str) -> Constraint:
    c = getattr(t, attr, None)
    if isinstance(c, Constraint): return c
    ev = int(getattr(t, ev_attr, 0))
    return real if ev == 0 else _IndependentConstraint(real, ev)


# --- Wave 12 Distribution Transforms (6) ---

class _PyInverseTransform(_InverseTransform):
    @property
    def domain(self) -> Constraint: return _constraint_for(self._inv, "codomain", "codomain_event_dim")
    @property
    def codomain(self) -> Constraint: return _constraint_for(self._inv, "domain", "domain_event_dim")
    def _call(self, y: Tensor) -> Tensor: return self._inv._inverse(y)

class _PyTransform(Transform):
    """Base for Wave 12 transforms inheriting `Transform` without a native handle."""
    domain: Constraint = real
    codomain: Constraint = real
    def __init__(self, cache_size: int = 0) -> None:
        self._handle, self._cache_size = 0, int(cache_size)
    @property
    def inv(self) -> _PyInverseTransform: return _PyInverseTransform(self)
    def with_cache(self, cache_size: int = 1) -> _PyTransform:
        self._cache_size = int(cache_size)
        return self
    def _call(self, x: Tensor) -> Tensor: raise NotImplementedError
    def __call__(self, x: Tensor) -> Tensor: return self._call(x)

class SoftmaxTransform(_PyTransform):
    """Non-bijective softmax transform from R^K to the probability simplex."""
    domain, codomain, domain_event_dim, codomain_event_dim, bijective, sign = real_vector, simplex, 1, 1, False, None
    def _call(self, x: Tensor) -> Tensor:
        if x.ndim < 1: raise _ffi.FireError(f"SoftmaxTransform expected rank >= 1, got {x.shape}", code="SHAPE_MISMATCH")
        return ops.softmax(x, dim=-1)
    def _inverse(self, y: Tensor) -> Tensor:
        if y.ndim < 1: raise _ffi.FireError(f"SoftmaxTransform.inv expected rank >= 1, got {y.shape}", code="SHAPE_MISMATCH")
        return y.log()
    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        raise NotImplementedError("SoftmaxTransform is not bijective; log_abs_det_jacobian is undefined")

class CorrCholeskyTransform(_PyTransform):
    """Bijective transform from `[..., D*(D-1)/2]` to correlation Cholesky factors `[..., D, D]`."""
    domain, codomain, domain_event_dim, codomain_event_dim, bijective, sign = real_vector, corr_cholesky, 1, 2, True, None
    def _call(self, x: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_dist_transform_corr_cholesky(x.handle, 0))
    def _inverse(self, y: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_dist_transform_corr_cholesky(y.handle, 1))
    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_dist_transform_corr_cholesky_ladj(x.handle, y.handle))

class CatTransform(_PyTransform):
    """Applies a sequence of transforms to contiguous slices along `dim` and concatenates."""
    def __init__(self, tseq: Sequence[Transform | _InverseTransform], dim: int = 0, lengths: Sequence[int] | None = None, cache_size: int = 0) -> None:
        super().__init__(cache_size=cache_size)
        self.transforms, self.dim = list(tseq), int(dim)
        if not self.transforms: raise _ffi.FireError("CatTransform requires a non-empty transform sequence", code="INVALID_ARGUMENT")
        self.lengths = [1] * len(self.transforms) if lengths is None else [int(l) for l in lengths]
        if len(self.lengths) != len(self.transforms):
            raise _ffi.FireError(f"CatTransform lengths ({len(self.lengths)}) != transforms ({len(self.transforms)})", code="INVALID_ARGUMENT")
        self.domain_event_dim = max(int(t.domain_event_dim) for t in self.transforms)
        self.codomain_event_dim = max(int(t.codomain_event_dim) for t in self.transforms)
        self.bijective = all(bool(t.bijective) for t in self.transforms)
    @property
    def event_dim(self) -> int: return max(self.domain_event_dim, self.codomain_event_dim)
    @property
    def length(self) -> int: return sum(self.lengths)
    @property
    def domain(self) -> Constraint:
        return _CatConstraint([_constraint_for(t, "domain", "domain_event_dim") for t in self.transforms], self.dim, self.lengths)
    @property
    def codomain(self) -> Constraint:
        return _CatConstraint([_constraint_for(t, "codomain", "codomain_event_dim") for t in self.transforms], self.dim, self.lengths)
    def _call(self, x: Tensor) -> Tensor:
        axis = _resolve_axis(self.dim, x.ndim, "CatTransform")
        if x.shape[axis] != self.length:
            raise _ffi.FireError(f"CatTransform expected size {self.length} along dim {axis}, got {x.shape[axis]}", code="SHAPE_MISMATCH")
        ys, start = [], 0
        for tr, ln in zip(self.transforms, self.lengths):
            ys.append(tr(x.narrow(axis, start, ln)))
            start += ln
        return ops.cat(ys, dim=axis)
    def _inverse(self, y: Tensor) -> Tensor:
        axis = _resolve_axis(self.dim, y.ndim, "CatTransform.inv")
        if y.shape[axis] != self.length:
            raise _ffi.FireError(f"CatTransform.inv expected size {self.length} along dim {axis}, got {y.shape[axis]}", code="SHAPE_MISMATCH")
        xs, start = [], 0
        for tr, ln in zip(self.transforms, self.lengths):
            xs.append(tr._inverse(y.narrow(axis, start, ln)))
            start += ln
        return ops.cat(xs, dim=axis)
    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        ax_x, ax_y = _resolve_axis(self.dim, x.ndim, "CatTransform.ladj"), _resolve_axis(self.dim, y.ndim, "CatTransform.ladj")
        if x.shape[ax_x] != self.length or y.shape[ax_y] != self.length:
            raise _ffi.FireError("CatTransform.log_abs_det_jacobian length mismatch", code="SHAPE_MISMATCH")
        ev, ladjs, start = self.event_dim, [], 0
        for tr, ln in zip(self.transforms, self.lengths):
            ld = tr.log_abs_det_jacobian(x.narrow(ax_x, start, ln), y.narrow(ax_y, start, ln))
            t_ev = max(int(tr.domain_event_dim), int(tr.codomain_event_dim))
            ladjs.append(_sum_rightmost(ld, ev - t_ev) if t_ev < ev else ld)
            start += ln
        ladj_dim = (ax_x - x.ndim) + ev
        if ladj_dim < 0: return ops.cat(ladjs, dim=ladj_dim)
        acc = ladjs[0]
        for term in ladjs[1:]: acc = acc + term
        return acc

class StackTransform(_PyTransform):
    """Unbinds along `dim`, applies each transform to its slice, and stacks results along `dim`."""
    def __init__(self, tseq: Sequence[Transform | _InverseTransform], dim: int = 0, cache_size: int = 0) -> None:
        super().__init__(cache_size=cache_size)
        self.transforms, self.dim = list(tseq), int(dim)
        if not self.transforms: raise _ffi.FireError("StackTransform requires a non-empty transform sequence", code="INVALID_ARGUMENT")
        dom, cod = max(int(t.domain_event_dim) for t in self.transforms), max(int(t.codomain_event_dim) for t in self.transforms)
        self.domain_event_dim = dom + (1 if self.dim + dom < 0 else 0)
        self.codomain_event_dim = cod + (1 if self.dim + cod < 0 else 0)
        self.bijective = all(bool(t.bijective) for t in self.transforms)
    @property
    def domain(self) -> Constraint:
        return _StackConstraint([_constraint_for(t, "domain", "domain_event_dim") for t in self.transforms], self.dim)
    @property
    def codomain(self) -> Constraint:
        return _StackConstraint([_constraint_for(t, "codomain", "codomain_event_dim") for t in self.transforms], self.dim)
    def _call(self, x: Tensor) -> Tensor:
        axis = _resolve_axis(self.dim, x.ndim, "StackTransform")
        if x.shape[axis] != len(self.transforms):
            raise _ffi.FireError(f"StackTransform expected size {len(self.transforms)}, got {x.shape[axis]}", code="SHAPE_MISMATCH")
        return ops.stack([tr(x.select(axis, i)) for i, tr in enumerate(self.transforms)], dim=self.dim)
    def _inverse(self, y: Tensor) -> Tensor:
        axis = _resolve_axis(self.dim, y.ndim, "StackTransform.inv")
        if y.shape[axis] != len(self.transforms):
            raise _ffi.FireError(f"StackTransform.inv expected size {len(self.transforms)}, got {y.shape[axis]}", code="SHAPE_MISMATCH")
        return ops.stack([tr._inverse(y.select(axis, i)) for i, tr in enumerate(self.transforms)], dim=self.dim)
    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        ax_x, ax_y = _resolve_axis(self.dim, x.ndim, "StackTransform.ladj"), _resolve_axis(self.dim, y.ndim, "StackTransform.ladj")
        if x.shape[ax_x] != len(self.transforms) or y.shape[ax_y] != len(self.transforms):
            raise _ffi.FireError("StackTransform.log_abs_det_jacobian length mismatch", code="SHAPE_MISMATCH")
        return ops.stack([tr.log_abs_det_jacobian(x.select(ax_x, i), y.select(ax_y, i)) for i, tr in enumerate(self.transforms)], dim=self.dim)

class CumulativeDistributionTransform(_PyTransform):
    """Probability integral transform via `distribution.cdf`, `icdf`, and `log_prob`."""
    codomain, bijective, sign = unit_interval, True, 1.0
    def __init__(self, distribution: Any, cache_size: int = 0) -> None:
        super().__init__(cache_size=cache_size)
        self.distribution = distribution
    @property
    def domain(self) -> Constraint:
        sup = getattr(self.distribution, "support", None)
        return sup if isinstance(sup, Constraint) else real
    def _call(self, x: Tensor) -> Tensor: return self.distribution.cdf(x)
    def _inverse(self, y: Tensor) -> Tensor: return self.distribution.icdf(y)
    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor: return self.distribution.log_prob(x)

class IndependentTransform(_PyTransform):
    """Reinterprets `reinterpreted_batch_ndims` trailing batch dims as event dims."""
    def __init__(self, base_transform: Transform | _InverseTransform, reinterpreted_batch_ndims: int, cache_size: int = 0) -> None:
        super().__init__(cache_size=cache_size)
        self.base_transform = base_transform
        self.reinterpreted_batch_ndims = _ffi.check_size_t(reinterpreted_batch_ndims, "reinterpreted_batch_ndims")
        self.domain_event_dim = int(base_transform.domain_event_dim) + self.reinterpreted_batch_ndims
        self.codomain_event_dim = int(base_transform.codomain_event_dim) + self.reinterpreted_batch_ndims
        self.bijective, self.sign = bool(base_transform.bijective), base_transform.sign
    @property
    def domain(self) -> Constraint:
        return _IndependentConstraint(_constraint_for(self.base_transform, "domain", "domain_event_dim"), self.reinterpreted_batch_ndims)
    @property
    def codomain(self) -> Constraint:
        return _IndependentConstraint(_constraint_for(self.base_transform, "codomain", "codomain_event_dim"), self.reinterpreted_batch_ndims)
    def _call(self, x: Tensor) -> Tensor:
        if x.ndim < self.domain_event_dim:
            raise _ffi.FireError(f"IndependentTransform expected rank >= {self.domain_event_dim}, got {x.shape}", code="SHAPE_MISMATCH")
        return self.base_transform(x)
    def _inverse(self, y: Tensor) -> Tensor:
        if y.ndim < self.codomain_event_dim:
            raise _ffi.FireError(f"IndependentTransform.inv expected rank >= {self.codomain_event_dim}, got {y.shape}", code="SHAPE_MISMATCH")
        return self.base_transform._inverse(y)
    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        return _sum_rightmost(self.base_transform.log_abs_det_jacobian(x, y), self.reinterpreted_batch_ndims)


# --- Wave 12 Extended Distributions (7 native tails + 2 re-exports = 9) ---

_MASK64: int = 0xFFFFFFFFFFFFFFFF
_SPLITMIX_INC: int = 0x9E3779B97F4A7C15


def _splitmix64_mix(state: int) -> int:
    z = state & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _extract_seed(generator: Generator | int | None) -> tuple[int, int, int | None]:
    if generator is None:
        return (0, 0, None)
    if isinstance(generator, int) and not isinstance(generator, bool):
        return (int(generator) & _MASK64, 1, None)
    if not (hasattr(generator, "get_state") and hasattr(generator, "set_state")):
        raise _ffi.FireError(f"Expected fire.Generator, int, or None, got {type(generator).__name__}", code="INVALID_ARGUMENT")
    st = int(generator.get_state()) & _MASK64
    new_state = (st + _SPLITMIX_INC) & _MASK64
    return (_splitmix64_mix(new_state), 1, new_state)

def _as_triple(a: Any, b: Any, c: Any) -> tuple[Tensor, Tensor, Tensor]:
    ref = next((x for x in (a, b, c) if isinstance(x, Tensor)), None)
    return (_as_tensor(a, ref), _as_tensor(b, ref), _as_tensor(c, ref))

class _TailDist:
    """Stateless native-backed wrapper around Wave 12 `fire_dist_*_eval` C-ABI entrypoints."""
    has_rsample: bool = True
    support: Constraint = real
    def __init__(self, ffi_name: str, prefix: tuple[Any, ...], batch_shape: tuple[int, ...], event_shape: tuple[int, ...], ref: Tensor, validate_args: bool | None = None) -> None:
        self._ffi_name, self._prefix = ffi_name, prefix
        self._batch_shape, self._event_shape, self._ref_dtype, self._ref_device = batch_shape, event_shape, ref.dtype, ref.device
        if validate_args is not False and self._ref_device != "meta":
            with memory.no_grad(): self._eval(1)
    def _eval(self, op: int, value: Tensor | float | int | None = None, sample_shape: Sequence[int] = (), generator: Generator | int | None = None) -> Tensor:
        val_t = _as_tensor(value, dtype=self._ref_dtype, device=self._ref_device) if value is not None else None
        vh = val_t.handle if val_t is not None else 0
        seed, has_seed, next_state = _extract_seed(generator) if op == 4 else (0, 0, None)
        sh_arr, sh_rank = _ffi.shape_array(sample_shape) if (op == 4 and sample_shape) else (None, 0)
        args = [a.handle if isinstance(a, Tensor) else a for a in self._prefix]
        out = Tensor._from_handle(getattr(_ffi.get_lib(), self._ffi_name)(*args, vh, op, seed, has_seed, sh_arr, sh_rank))
        if next_state is not None and generator is not None and not isinstance(generator, int):
            generator.set_state(next_state)
        return out
    @property
    def batch_shape(self) -> tuple[int, ...]: return self._batch_shape
    @property
    def event_shape(self) -> tuple[int, ...]: return self._event_shape
    @property
    def mean(self) -> Tensor: return self._eval(1)
    @property
    def variance(self) -> Tensor: return self._eval(2)
    @property
    def stddev(self) -> Tensor: return self.variance.sqrt()
    def entropy(self) -> Tensor: return self._eval(3)
    def log_prob(self, value: Tensor | float | int) -> Tensor: return self._eval(0, value=value)
    def rsample(self, sample_shape: Sequence[int] = (), *, generator: Generator | int | None = None) -> Tensor:
        return self._eval(4, sample_shape=sample_shape, generator=generator)
    def sample(self, sample_shape: Sequence[int] = (), *, generator: Generator | int | None = None) -> Tensor:
        with memory.no_grad(): return self.rsample(sample_shape, generator=generator)

class LowRankMultivariateNormal(_TailDist):
    """Multivariate Gaussian with covariance `cov_factor @ cov_factor.T + diag(cov_diag)`."""
    support = real_vector
    def __init__(self, loc: Any, cov_factor: Any, cov_diag: Any, validate_args: bool | None = None) -> None:
        self.loc, self.cov_factor, self.cov_diag = _as_triple(loc, cov_factor, cov_diag)
        batch = _bcast_shapes(self.loc.shape[:-1], self.cov_factor.shape[:-2], self.cov_diag.shape[:-1])
        super().__init__("fire_dist_low_rank_mvn_eval", (self.loc, self.cov_factor, self.cov_diag), batch, self.loc.shape[-1:] if self.loc.ndim >= 1 else (), self.loc, validate_args)

class Kumaraswamy(_TailDist):
    """Kumaraswamy distribution on `(0, 1)` with shape parameters `(concentration1, concentration0)`."""
    support = unit_interval
    def __init__(self, concentration1: Tensor | float | int, concentration0: Tensor | float | int, validate_args: bool | None = None) -> None:
        self.concentration1, self.concentration0 = _as_pair(concentration1, concentration0)
        super().__init__("fire_dist_kumaraswamy_eval", (self.concentration1, self.concentration0), _bcast_shapes(self.concentration1.shape, self.concentration0.shape), (), self.concentration1, validate_args)
    def cdf(self, value: Tensor | float | int) -> Tensor: return self._eval(5, value=value)
    def icdf(self, value: Tensor | float | int) -> Tensor: return self._eval(6, value=value)

class InverseGamma(_TailDist):
    """Inverse-Gamma distribution `InverseGamma(concentration, rate)`."""
    support = positive
    def __init__(self, concentration: Tensor | float | int, rate: Tensor | float | int, validate_args: bool | None = None) -> None:
        self.concentration, self.rate = _as_pair(concentration, rate)
        super().__init__("fire_dist_inverse_gamma_eval", (self.concentration, self.rate), _bcast_shapes(self.concentration.shape, self.rate.shape), (), self.concentration, validate_args)

class FisherSnedecor(_TailDist):
    """Fisher-Snedecor F-distribution `FisherSnedecor(df1, df2)`."""
    support = positive
    def __init__(self, df1: Tensor | float | int, df2: Tensor | float | int, validate_args: bool | None = None) -> None:
        self.df1, self.df2 = _as_pair(df1, df2)
        super().__init__("fire_dist_fisher_snedecor_eval", (self.df1, self.df2), _bcast_shapes(self.df1.shape, self.df2.shape), (), self.df1, validate_args)
    def entropy(self) -> Tensor:
        raise NotImplementedError("FisherSnedecor does not have a closed-form analytical entropy")

class GeneralizedPareto(_TailDist):
    """Generalized Pareto extreme-value distribution `GeneralizedPareto(loc, scale, concentration)`."""
    def __init__(self, loc: Tensor | float | int, scale: Tensor | float | int, concentration: Tensor | float | int, validate_args: bool | None = None) -> None:
        self.loc, self.scale, self.concentration = _as_triple(loc, scale, concentration)
        super().__init__("fire_dist_generalized_pareto_eval", (self.loc, self.scale, self.concentration), _bcast_shapes(self.loc.shape, self.scale.shape, self.concentration.shape), (), self.loc, validate_args)
    def cdf(self, value: Tensor | float | int) -> Tensor: return self._eval(5, value=value)
    def icdf(self, value: Tensor | float | int) -> Tensor: return self._eval(6, value=value)

class ContinuousBernoulli(_TailDist):
    """Continuous Bernoulli distribution on `[0, 1]` with Taylor-guarded normalization."""
    support = unit_interval
    def __init__(self, probs: Tensor | float | int | None = None, logits: Tensor | float | int | None = None, lims: tuple[float, float] = (0.499, 0.501), validate_args: bool | None = None) -> None:
        self._param, self._is_logits = _probs_or_logits("ContinuousBernoulli", probs, logits)
        self._lims = (float(lims[0]), float(lims[1]))
        super().__init__("fire_dist_continuous_bernoulli_eval", (self._param, self._is_logits, self._lims[0], self._lims[1]), self._param.shape, (), self._param, validate_args)
    @property
    def probs(self) -> Tensor: return self._param.sigmoid() if self._is_logits else self._param
    @property
    def logits(self) -> Tensor:
        if self._is_logits: return self._param
        p = self._param.clamp(1e-7, 1.0 - 1e-7)
        return p.log() - (-p).log1p()
    def cdf(self, value: Tensor | float | int) -> Tensor: return self._eval(5, value=value)
    def icdf(self, value: Tensor | float | int) -> Tensor: return self._eval(6, value=value)

class OneHotCategoricalStraightThrough(_TailDist):
    """One-hot categorical distribution with straight-through reparameterized gradients."""
    def __init__(self, probs: Tensor | None = None, logits: Tensor | None = None, validate_args: bool | None = None) -> None:
        self._param, self._is_logits = _probs_or_logits("OneHotCategoricalStraightThrough", probs, logits)
        batch, ev = (self._param.shape[:-1], self._param.shape[-1:]) if self._param.ndim >= 1 else ((), ())
        super().__init__("fire_dist_one_hot_cat_st_eval", (self._param, self._is_logits), batch, ev, self._param, validate_args)
    @property
    def probs(self) -> Tensor:
        return ops.softmax(self._param, dim=-1) if self._is_logits else self._param / self._param.sum(dim=-1, keepdim=True)
    @property
    def logits(self) -> Tensor:
        return ops.log_softmax(self._param, dim=-1) if self._is_logits else self.probs.clamp(1e-7, 1.0).log()


CONSTRAINT_TAIL_EXPORTS = ["real_vector", "corr_cholesky", "independent", "cat", "stack"]
TRANSFORM_TAIL_EXPORTS = [
    "SoftmaxTransform", "CorrCholeskyTransform", "CatTransform",
    "StackTransform", "CumulativeDistributionTransform", "IndependentTransform",
]
DIST_TAIL_EXPORTS = [
    "LowRankMultivariateNormal", "LKJCholesky", "LogisticNormal", "Kumaraswamy",
    "InverseGamma", "FisherSnedecor", "GeneralizedPareto",
    "ContinuousBernoulli", "OneHotCategoricalStraightThrough",
]
__all__ = [*TRANSFORM_TAIL_EXPORTS, *DIST_TAIL_EXPORTS, *CONSTRAINT_TAIL_EXPORTS]
