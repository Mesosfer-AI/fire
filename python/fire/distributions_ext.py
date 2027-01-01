"""Wave 11 extended probability distributions (22 PyTorch 2.14.1 distributions) via native Rust FFI."""

from __future__ import annotations

from typing import Any, Sequence

from . import _ffi, _ffi_dropin, linalg, memory, ops
from .distributions import Categorical, Normal, _as_pair, _as_tensor
from .tensor import Generator, Tensor, full_like, zeros_like

_RSAMPLE_KINDS: frozenset[str] = frozenset({
    "log_normal", "logistic_normal", "student_t", "chi2", "cauchy", "half_normal",
    "half_cauchy", "pareto", "weibull", "wishart", "relaxed_bernoulli", "relaxed_one_hot_categorical",
})
_BASE_RSAMPLE: frozenset[str] = frozenset({
    "Normal", "Uniform", "Exponential", "Laplace", "Gumbel", "Gamma", "Beta", "Dirichlet", "MultivariateNormal",
})


def _bcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    ndim = max((len(s) for s in shapes), default=0)
    out: list[int] = []
    for axis in range(ndim):
        cur = 1
        for s in shapes:
            d = s[len(s) - ndim + axis] if axis >= ndim - len(s) else 1
            if d != 1:
                if cur != 1 and cur != d:
                    raise _ffi.FireError(f"Shapes {shapes} are not broadcastable", code="SHAPE_MISMATCH")
                cur = d
        out.append(cur)
    return tuple(out)


def _dist_shapes(d: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if hasattr(d, "batch_shape") and hasattr(d, "event_shape"):
        return (tuple(d.batch_shape), tuple(d.event_shape))
    name = type(d).__name__
    if name == "Categorical":
        return (tuple(d._param.shape[:-1]), ())
    with memory.no_grad():
        sh = tuple(d.mean.shape)
    return (sh[:-1], sh[-1:]) if name in ("Dirichlet", "MultivariateNormal") else (sh, ())


def _dist_has_rsample(d: Any) -> bool:
    return bool(d.has_rsample) if hasattr(d, "has_rsample") else type(d).__name__ in _BASE_RSAMPLE


def _infer_ext_shapes(kind: str, t1: Tensor | None, t2: Tensor | None, t3: Tensor | None, extra_i64: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if kind == "logistic_normal" and t1 is not None and t2 is not None:
        sh = _bcast_shapes(t1.shape, t2.shape)
        return (sh[:-1], (sh[-1] + 1,)) if sh else ((), ())
    if kind in ("multinomial", "one_hot_categorical") and t1 is not None:
        return (t1.shape[:-1], t1.shape[-1:])
    if kind == "relaxed_one_hot_categorical" and t1 is not None and t2 is not None:
        return (_bcast_shapes(t1.shape, t2.shape[:-1]), t2.shape[-1:])
    if kind == "wishart" and t1 is not None and t2 is not None:
        return (_bcast_shapes(t1.shape, t2.shape[:-2]), t2.shape[-2:])
    if kind == "lkj_cholesky" and t1 is not None:
        return (t1.shape, (extra_i64, extra_i64))
    ts = [t.shape for t in (t1, t2, t3) if t is not None]
    return (_bcast_shapes(*ts) if ts else (), ())


def _probs_or_logits(
    name: str, probs: Tensor | float | int | None, logits: Tensor | float | int | None
) -> tuple[Tensor, int]:
    if (probs is None) == (logits is None):
        raise _ffi.FireError(f"{name} requires exactly one of 'probs' or 'logits'", code="INVALID_ARGUMENT")
    if probs is not None:
        return (_as_tensor(probs), 0)
    assert logits is not None
    return (_as_tensor(logits), 1)


def _sum_rightmost(value: Tensor, ndims: int) -> Tensor:
    if ndims <= 0:
        return value
    if ndims > value.ndim:
        raise _ffi.FireError(f"Cannot reduce {ndims} rightmost dims from shape {value.shape}", code="SHAPE_MISMATCH")
    return value.sum(dim=tuple(range(value.ndim - ndims, value.ndim)), keepdim=False)


class _ExtendedDist:
    """Stateless native-backed wrapper around `fire_extended_dist_eval`."""

    def __init__(
        self, kind: str, *, t1: Tensor | None = None, t2: Tensor | None = None, t3: Tensor | None = None,
        t1_handle: int | None = None, extra_i64: int = 0, extra_f64: float = 0.0, use_logits: int = 0,
        ref: Tensor | None = None,
    ) -> None:
        self._kind_code = _ffi_dropin.EXTENDED_DIST_CODES[kind]
        self._t1, self._t2, self._t3 = t1, t2, t3
        self._t1_handle, self._extra_i64, self._extra_f64, self._use_logits = t1_handle, int(extra_i64), float(extra_f64), int(use_logits)
        r = ref if ref is not None else (t1 if t1 is not None else t2)
        self._ref_dtype: str = r.dtype if r is not None else "f32"
        self._ref_device: str = r.device if r is not None else "cpu"
        self._batch_shape, self._event_shape = _infer_ext_shapes(kind, t1, t2, t3, self._extra_i64)
        self._has_rsample: bool = kind in _RSAMPLE_KINDS

    def _eval(self, op: str, value: Tensor | float | int | None = None, sample_shape: Sequence[int] = (), generator: Generator | None = None) -> Tensor:
        h1 = self._t1_handle if self._t1_handle is not None else (0 if self._t1 is None else self._t1.handle)
        h2, h3 = (0 if self._t2 is None else self._t2.handle), (0 if self._t3 is None else self._t3.handle)
        vh = _as_tensor(value, dtype=self._ref_dtype, device=self._ref_device).handle if value is not None else 0
        sh_arr, sh_rank = _ffi.shape_array(sample_shape) if sample_shape else (None, 0)
        gh = 0 if generator is None else generator.handle
        return Tensor._from_handle(
            _ffi.get_lib().fire_extended_dist_eval(
                self._kind_code, _ffi_dropin.DIST_EVAL_OP_CODES[op],
                h1, h2, h3, self._extra_i64, self._extra_f64, self._use_logits, vh, sh_arr, sh_rank, gh,
            )
        )

    @property
    def batch_shape(self) -> tuple[int, ...]: return self._batch_shape
    @property
    def event_shape(self) -> tuple[int, ...]: return self._event_shape
    @property
    def has_rsample(self) -> bool: return self._has_rsample
    @property
    def mean(self) -> Tensor: return self._eval("mean")
    @property
    def variance(self) -> Tensor: return self._eval("variance")
    @property
    def stddev(self) -> Tensor: return self.variance.sqrt()
    def entropy(self) -> Tensor: return self._eval("entropy")
    def log_prob(self, value: Tensor | float | int) -> Tensor: return self._eval("log_prob", value=value)
    def sample(self, sample_shape: Sequence[int] = (), *, generator: Generator | None = None) -> Tensor:
        return self._eval("sample", sample_shape=sample_shape, generator=generator)
    def rsample(self, sample_shape: Sequence[int] = (), *, generator: Generator | None = None) -> Tensor:
        return self._eval("rsample", sample_shape=sample_shape, generator=generator)


class LogNormal(_ExtendedDist):
    """Log-normal distribution `LogNormal(loc, scale)`."""
    def __init__(self, loc: Tensor | float | int, scale: Tensor | float | int) -> None:
        self.loc, self.scale = _as_pair(loc, scale)
        super().__init__("log_normal", t1=self.loc, t2=self.scale, ref=self.loc)

class LogisticNormal(_ExtendedDist):
    """Logistic-normal distribution on the simplex `LogisticNormal(loc, scale)`."""
    def __init__(self, loc: Tensor | float | int, scale: Tensor | float | int) -> None:
        self.loc, self.scale = _as_pair(loc, scale)
        super().__init__("logistic_normal", t1=self.loc, t2=self.scale, ref=self.loc)

class StudentT(_ExtendedDist):
    """Student's t-distribution `StudentT(df, loc=0.0, scale=1.0)`."""
    def __init__(self, df: Tensor | float | int, loc: Tensor | float | int = 0.0, scale: Tensor | float | int = 1.0) -> None:
        ref = next((x for x in (df, loc, scale) if isinstance(x, Tensor)), None)
        t_df = _as_tensor(df, ref)
        if isinstance(loc, (int, float)) and not isinstance(loc, bool) and isinstance(scale, (int, float)) and not isinstance(scale, bool) and float(loc) == 0.0 and float(scale) == 1.0:
            self.df, self.loc, self.scale = t_df, None, None
            super().__init__("student_t", t1=t_df, ref=t_df)
        else:
            self.df, self.loc, self.scale = t_df, _as_tensor(loc, t_df), _as_tensor(scale, t_df)
            super().__init__("student_t", t1=self.df, t2=self.loc, t3=self.scale, ref=t_df)

class Chi2(_ExtendedDist):
    """Chi-squared distribution `Chi2(df)`."""
    def __init__(self, df: Tensor | float | int) -> None:
        self.df = _as_tensor(df)
        super().__init__("chi2", t1=self.df, ref=self.df)

class Cauchy(_ExtendedDist):
    """Cauchy distribution `Cauchy(loc, scale)`."""
    def __init__(self, loc: Tensor | float | int, scale: Tensor | float | int) -> None:
        self.loc, self.scale = _as_pair(loc, scale)
        super().__init__("cauchy", t1=self.loc, t2=self.scale, ref=self.loc)
    @property
    def variance(self) -> Tensor:
        return full_like(self._eval("variance"), float("inf"))

class HalfNormal(_ExtendedDist):
    """Half-normal distribution `HalfNormal(scale)`."""
    def __init__(self, scale: Tensor | float | int) -> None:
        self.scale = _as_tensor(scale)
        super().__init__("half_normal", t1=self.scale, ref=self.scale)

class HalfCauchy(_ExtendedDist):
    """Half-Cauchy distribution `HalfCauchy(scale)`."""
    def __init__(self, scale: Tensor | float | int) -> None:
        self.scale = _as_tensor(scale)
        super().__init__("half_cauchy", t1=self.scale, ref=self.scale)

class Pareto(_ExtendedDist):
    """Pareto Type I distribution `Pareto(scale, alpha)`."""
    def __init__(self, scale: Tensor | float | int, alpha: Tensor | float | int) -> None:
        self.scale, self.alpha = _as_pair(scale, alpha)
        super().__init__("pareto", t1=self.scale, t2=self.alpha, ref=self.scale)

class Weibull(_ExtendedDist):
    """Weibull distribution `Weibull(scale, concentration)`."""
    def __init__(self, scale: Tensor | float | int, concentration: Tensor | float | int) -> None:
        self.scale, self.concentration = _as_pair(scale, concentration)
        super().__init__("weibull", t1=self.scale, t2=self.concentration, ref=self.scale)

class VonMises(_ExtendedDist):
    """Von Mises circular distribution `VonMises(loc, concentration)`."""
    def __init__(self, loc: Tensor | float | int, concentration: Tensor | float | int) -> None:
        self.loc, self.concentration = _as_pair(loc, concentration)
        super().__init__("von_mises", t1=self.loc, t2=self.concentration, ref=self.loc)

class Poisson(_ExtendedDist):
    """Poisson distribution `Poisson(rate)`."""
    def __init__(self, rate: Tensor | float | int) -> None:
        self.rate = _as_tensor(rate)
        super().__init__("poisson", t1=self.rate, ref=self.rate)

class Geometric(_ExtendedDist):
    """Geometric distribution parameterized by `probs` or `logits`."""
    def __init__(self, probs: Tensor | float | int | None = None, logits: Tensor | float | int | None = None) -> None:
        t, flag = _probs_or_logits("Geometric", probs, logits)
        self._param = t
        super().__init__("geometric", t1=t, use_logits=flag, ref=t)

class Binomial(_ExtendedDist):
    """Binomial distribution `Binomial(total_count=1, probs=None, logits=None)`."""
    def __init__(self, total_count: Tensor | int = 1, probs: Tensor | float | int | None = None, logits: Tensor | float | int | None = None) -> None:
        p, flag = _probs_or_logits("Binomial", probs, logits)
        self.total_count, self._param = _as_tensor(total_count, p), p
        super().__init__("binomial", t1=self.total_count, t2=p, use_logits=flag, ref=p)

class NegativeBinomial(_ExtendedDist):
    """Negative binomial distribution `NegativeBinomial(total_count, probs=None, logits=None)`."""
    def __init__(self, total_count: Tensor | float | int, probs: Tensor | float | int | None = None, logits: Tensor | float | int | None = None) -> None:
        p, flag = _probs_or_logits("NegativeBinomial", probs, logits)
        self.total_count, self._param = _as_tensor(total_count, p), p
        super().__init__("negative_binomial", t1=self.total_count, t2=p, use_logits=flag, ref=p)

class Multinomial(_ExtendedDist):
    """Multinomial distribution `Multinomial(total_count=1, probs=None, logits=None)`."""
    def __init__(self, total_count: int = 1, probs: Tensor | None = None, logits: Tensor | None = None) -> None:
        p, flag = _probs_or_logits("Multinomial", probs, logits)
        self.total_count, self._param = int(total_count), p
        super().__init__("multinomial", t1=p, extra_i64=self.total_count, use_logits=flag, ref=p)

class Wishart(_ExtendedDist):
    """Wishart matrix distribution `Wishart(df, covariance_matrix=None, precision_matrix=None, scale_tril=None)`."""
    def __init__(self, df: Tensor | float | int, covariance_matrix: Tensor | None = None, precision_matrix: Tensor | None = None, scale_tril: Tensor | None = None) -> None:
        if sum(x is not None for x in (covariance_matrix, precision_matrix, scale_tril)) != 1:
            raise _ffi.FireError("Wishart requires exactly one of 'covariance_matrix', 'precision_matrix', or 'scale_tril'", code="INVALID_ARGUMENT")
        if scale_tril is not None: mat, flag = scale_tril, 1
        elif covariance_matrix is not None: mat, flag = covariance_matrix, 0
        else:
            assert precision_matrix is not None
            mat, flag = linalg.inv(precision_matrix), 0
        self.df, self._mat = _as_tensor(df, mat), mat
        super().__init__("wishart", t1=self.df, t2=mat, use_logits=flag, ref=mat)

class LKJCholesky(_ExtendedDist):
    """LKJ distribution over Cholesky factors of correlation matrices `LKJCholesky(dim, concentration=1.0)`."""
    def __init__(self, dim: int, concentration: Tensor | float | int = 1.0) -> None:
        self.dim, self.concentration = int(dim), _as_tensor(concentration)
        super().__init__("lkj_cholesky", t1=self.concentration, extra_i64=self.dim, ref=self.concentration)

class OneHotCategorical(_ExtendedDist):
    """One-hot categorical distribution parameterized by `probs` or `logits`."""
    def __init__(self, probs: Tensor | None = None, logits: Tensor | None = None) -> None:
        p, flag = _probs_or_logits("OneHotCategorical", probs, logits)
        self._param = p
        super().__init__("one_hot_categorical", t1=p, use_logits=flag, ref=p)

class RelaxedBernoulli(_ExtendedDist):
    """Continuous Gumbel-Softmax relaxation of Bernoulli `RelaxedBernoulli(temperature, probs=None, logits=None)`."""
    def __init__(self, temperature: Tensor | float | int, probs: Tensor | float | int | None = None, logits: Tensor | float | int | None = None) -> None:
        p, flag = _probs_or_logits("RelaxedBernoulli", probs, logits)
        self.temperature, self._param = _as_tensor(temperature, p), p
        super().__init__("relaxed_bernoulli", t1=self.temperature, t2=p, use_logits=flag, ref=p)

class RelaxedOneHotCategorical(_ExtendedDist):
    """Continuous Concrete / Gumbel-Softmax relaxation of OneHotCategorical."""
    def __init__(self, temperature: Tensor | float | int, probs: Tensor | None = None, logits: Tensor | None = None) -> None:
        p, flag = _probs_or_logits("RelaxedOneHotCategorical", probs, logits)
        self.temperature, self._param = _as_tensor(temperature, p), p
        super().__init__("relaxed_one_hot_categorical", t1=self.temperature, t2=p, use_logits=flag, ref=p)


class Independent(_ExtendedDist):
    """Reinterprets trailing batch dimensions of `base_distribution` as event dimensions."""

    def __init__(self, base_distribution: Any, reinterpreted_batch_ndims: int) -> None:
        reinterp = _ffi.check_size_t(reinterpreted_batch_ndims, "reinterpreted_batch_ndims")
        base_batch, base_event = _dist_shapes(base_distribution)
        if reinterp > len(base_batch):
            raise _ffi.FireError(
                f"Independent reinterpreted_batch_ndims ({reinterp}) exceeds base batch_shape rank ({len(base_batch)})",
                code="INVALID_ARGUMENT",
            )
        self.base_dist, self.reinterpreted_batch_ndims = base_distribution, reinterp
        base_h = getattr(base_distribution, "_handle", 0)
        self._native = bool(base_h)
        super().__init__("independent", t1_handle=base_h if base_h else None, extra_i64=reinterp)
        split = len(base_batch) - reinterp
        self._batch_shape, self._event_shape = base_batch[:split], base_batch[split:] + base_event
        self._has_rsample = _dist_has_rsample(base_distribution)
        self._ref_dtype = getattr(base_distribution, "_ref_dtype", "f32")
        self._ref_device = getattr(base_distribution, "_ref_device", "cpu")

    @property
    def mean(self) -> Tensor: return self._eval("mean") if self._native else self.base_dist.mean
    @property
    def variance(self) -> Tensor: return self._eval("variance") if self._native else self.base_dist.variance
    def entropy(self) -> Tensor:
        return self._eval("entropy") if self._native else _sum_rightmost(self.base_dist.entropy(), self.reinterpreted_batch_ndims)
    def log_prob(self, value: Tensor | float | int) -> Tensor:
        return self._eval("log_prob", value=value) if self._native else _sum_rightmost(self.base_dist.log_prob(value), self.reinterpreted_batch_ndims)
    def sample(self, sample_shape: Sequence[int] = (), *, generator: Generator | None = None) -> Tensor:
        return self._eval("sample", sample_shape=sample_shape, generator=generator) if self._native else self.base_dist.sample(sample_shape, generator=generator)
    def rsample(self, sample_shape: Sequence[int] = (), *, generator: Generator | None = None) -> Tensor:
        return self._eval("rsample", sample_shape=sample_shape, generator=generator) if self._native else self.base_dist.rsample(sample_shape, generator=generator)


class MixtureSameFamily(_ExtendedDist):
    """Finite mixture distribution `MixtureSameFamily(mixture_distribution, component_distribution)`."""

    def __init__(self, mixture_distribution: Categorical, component_distribution: Any) -> None:
        if not isinstance(mixture_distribution, Categorical):
            raise _ffi.FireError("MixtureSameFamily requires a Categorical mixture_distribution", code="INVALID_ARGUMENT")
        self.mixture_distribution, self.component_distribution = mixture_distribution, component_distribution
        mix_param, mix_logits = getattr(mixture_distribution, "_param", None), getattr(mixture_distribution, "_use_logits", 0)
        if mix_param is not None and isinstance(component_distribution, Normal):
            self._native = True
            super().__init__(
                "mixture_same_family", t1=mix_param, t2=component_distribution.loc,
                t3=component_distribution.scale, use_logits=mix_logits, ref=component_distribution.loc,
            )
        else:
            self._native = False
            super().__init__("mixture_same_family")
            self._ref_dtype = getattr(component_distribution, "_ref_dtype", "f32")
            self._ref_device = getattr(component_distribution, "_ref_device", "cpu")
        mix_batch, _ = _dist_shapes(mixture_distribution)
        _, comp_event = _dist_shapes(component_distribution)
        self._batch_shape, self._event_shape, self._has_rsample = mix_batch, comp_event, False

    def _mix_probs(self) -> Tensor:
        p = self.mixture_distribution._param
        return p.softmax(dim=-1) if self.mixture_distribution._use_logits else p / p.sum(dim=-1, keepdim=True)

    @property
    def mean(self) -> Tensor:
        if self._native: return self._eval("mean")
        cm, w = self.component_distribution.mean, self._mix_probs()
        dim = w.ndim - 1
        while w.ndim < cm.ndim: w = w.unsqueeze(-1)
        return (w * cm).sum(dim=dim)

    @property
    def variance(self) -> Tensor:
        if self._native: return self._eval("variance")
        cm, cv, w = self.component_distribution.mean, self.component_distribution.variance, self._mix_probs()
        dim = w.ndim - 1
        while w.ndim < cm.ndim: w = w.unsqueeze(-1)
        m = (w * cm).sum(dim=dim, keepdim=True)
        return (w * (cv + (cm - m) ** 2)).sum(dim=dim)

    def log_prob(self, value: Tensor | float | int) -> Tensor:
        if self._native: return self._eval("log_prob", value=value)
        v = _as_tensor(value, dtype=self._ref_dtype, device=self._ref_device)
        ev_ndim = len(self._event_shape)
        comp_lp = self.component_distribution.log_prob(v.unsqueeze(-ev_ndim - 1))
        p = self.mixture_distribution._param
        log_w = ops.log_softmax(p, dim=-1) if self.mixture_distribution._use_logits else (p / p.sum(dim=-1, keepdim=True)).log()
        tot = comp_lp + log_w
        m = tot.max(dim=-1, keepdim=True)[0]
        m_fin = m.isfinite()
        m_safe = ops.where(m_fin, m, zeros_like(m))
        out = m_safe.squeeze(-1) + (tot - m_safe).exp().sum(dim=-1).log()
        return ops.where(m_fin.squeeze(-1), out, m.squeeze(-1))

    def sample(self, sample_shape: Sequence[int] = (), *, generator: Generator | None = None) -> Tensor:
        if self._native: return self._eval("sample", sample_shape=sample_shape, generator=generator)
        idx = self.mixture_distribution.sample(sample_shape, generator=generator)
        comp = self.component_distribution.sample(sample_shape, generator=generator)
        mix_dim = len(sample_shape) + len(self._batch_shape)
        ev = self._event_shape
        idx_exp = idx.reshape((*sample_shape, *self._batch_shape, 1, *(1,) * len(ev))).expand((*sample_shape, *self._batch_shape, 1, *ev))
        return comp.gather(mix_dim, idx_exp).squeeze(mix_dim)

    def rsample(self, sample_shape: Sequence[int] = (), *, generator: Generator | None = None) -> Tensor:
        if self._native: return self._eval("rsample", sample_shape=sample_shape, generator=generator)
        raise _ffi.FireError("MixtureSameFamily does not support rsample", code="INVALID_ARGUMENT")


__all__ = [
    "LogNormal", "LogisticNormal", "StudentT", "Chi2", "Cauchy", "HalfNormal", "HalfCauchy",
    "Pareto", "Weibull", "VonMises", "Poisson", "Geometric", "Binomial", "NegativeBinomial",
    "Multinomial", "Wishart", "LKJCholesky", "Independent", "MixtureSameFamily",
    "OneHotCategorical", "RelaxedBernoulli", "RelaxedOneHotCategorical",
]
