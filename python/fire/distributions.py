"""PyTorch-compatible probability distributions (`fire.distributions`) backed by native Rust FFI."""

from __future__ import annotations

from typing import Sequence

from . import _ffi, _ffi_med
from .tensor import Generator, Tensor, tensor


def _as_tensor(
    val: Tensor | float | int,
    ref: Tensor | None = None,
    *,
    dtype: str = "f32",
    device: str = "cpu",
) -> Tensor:
    if isinstance(val, Tensor):
        return val
    dt = ref.dtype if ref is not None else dtype
    dev = ref.device if ref is not None else device
    if isinstance(val, (list, tuple)):
        return tensor(val, dtype=dt, device=dev)
    return tensor(float(val), dtype=dt, device=dev)


def _as_pair(a: Tensor | float | int, b: Tensor | float | int) -> tuple[Tensor, Tensor]:
    ref = a if isinstance(a, Tensor) else (b if isinstance(b, Tensor) else None)
    return (_as_tensor(a, ref), _as_tensor(b, ref))


class Distribution:
    """Base probability distribution backed by a native `fire-distributions` Rust handle."""

    __slots__ = ("_handle", "_ref_dtype", "_ref_device")

    def __init__(self, handle: int, *, ref: Tensor | None = None) -> None:
        self._handle = _ffi.check_handle(handle)
        self._ref_dtype: str = ref.dtype if ref is not None else "f32"
        self._ref_device: str = ref.device if ref is not None else "cpu"

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_dist_free(h)
            except Exception:
                pass

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def mean(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_dist_mean(self._handle))

    @property
    def variance(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_dist_variance(self._handle))

    @property
    def stddev(self) -> Tensor:
        return self.variance.sqrt()

    def entropy(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_dist_entropy(self._handle))

    def _coerce_value(self, value: Tensor | float | int) -> Tensor:
        return _as_tensor(value, dtype=self._ref_dtype, device=self._ref_device)

    def log_prob(self, value: Tensor | float | int) -> Tensor:
        v = self._coerce_value(value)
        return Tensor._from_handle(_ffi.get_lib().fire_dist_log_prob(self._handle, v.handle))

    def cdf(self, value: Tensor | float | int) -> Tensor:
        v = self._coerce_value(value)
        return Tensor._from_handle(_ffi.get_lib().fire_dist_cdf(self._handle, v.handle))

    def icdf(self, value: Tensor | float | int) -> Tensor:
        v = self._coerce_value(value)
        return Tensor._from_handle(_ffi.get_lib().fire_dist_icdf(self._handle, v.handle))

    def _draw(self, sample_shape: Sequence[int], generator: Generator | None, rsample: bool) -> Tensor:
        arr, rank = _ffi.shape_array(sample_shape)
        gh = 0 if generator is None else generator.handle
        return Tensor._from_handle(
            _ffi.get_lib().fire_dist_sample(self._handle, arr, rank, gh, int(rsample))
        )

    def sample(self, sample_shape: Sequence[int] = (), *, generator: Generator | None = None) -> Tensor:
        return self._draw(sample_shape, generator, False)

    def rsample(self, sample_shape: Sequence[int] = (), *, generator: Generator | None = None) -> Tensor:
        return self._draw(sample_shape, generator, True)


class Normal(Distribution):
    """Gaussian distribution `Normal(loc, scale)` matching `torch.distributions.Normal`."""

    __slots__ = ("loc", "scale")

    def __init__(self, loc: Tensor | float | int, scale: Tensor | float | int) -> None:
        t_loc, t_scale = _as_pair(loc, scale)
        self.loc, self.scale = t_loc, t_scale
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["normal"], t_loc.handle, t_scale.handle, 0),
            ref=t_loc,
        )


class Uniform(Distribution):
    """Continuous uniform distribution `Uniform(low, high)` matching `torch.distributions.Uniform`."""

    def __init__(self, low: Tensor | float | int, high: Tensor | float | int) -> None:
        t_low, t_high = _as_pair(low, high)
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["uniform"], t_low.handle, t_high.handle, 0),
            ref=t_low,
        )


class Exponential(Distribution):
    """Exponential distribution `Exponential(rate)` matching `torch.distributions.Exponential`."""

    def __init__(self, rate: Tensor | float | int) -> None:
        t_rate = _as_tensor(rate)
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["exponential"], t_rate.handle, 0, 0),
            ref=t_rate,
        )


class Laplace(Distribution):
    """Laplace distribution `Laplace(loc, scale)` matching `torch.distributions.Laplace`."""

    def __init__(self, loc: Tensor | float | int, scale: Tensor | float | int) -> None:
        t_loc, t_scale = _as_pair(loc, scale)
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["laplace"], t_loc.handle, t_scale.handle, 0),
            ref=t_loc,
        )


class Gumbel(Distribution):
    """Gumbel extreme-value distribution `Gumbel(loc, scale)` matching `torch.distributions.Gumbel`."""

    def __init__(self, loc: Tensor | float | int, scale: Tensor | float | int) -> None:
        t_loc, t_scale = _as_pair(loc, scale)
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["gumbel"], t_loc.handle, t_scale.handle, 0),
            ref=t_loc,
        )


class Gamma(Distribution):
    """Gamma distribution `Gamma(concentration, rate)` matching `torch.distributions.Gamma`."""

    def __init__(self, concentration: Tensor | float | int, rate: Tensor | float | int) -> None:
        t_c, t_r = _as_pair(concentration, rate)
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["gamma"], t_c.handle, t_r.handle, 0),
            ref=t_c,
        )


class Beta(Distribution):
    """Beta distribution `Beta(concentration1, concentration0)` matching `torch.distributions.Beta`."""

    def __init__(self, concentration1: Tensor | float | int, concentration0: Tensor | float | int) -> None:
        t_c1, t_c0 = _as_pair(concentration1, concentration0)
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["beta"], t_c1.handle, t_c0.handle, 0),
            ref=t_c1,
        )


class Categorical(Distribution):
    """Categorical distribution parameterized by `probs` or `logits`."""

    __slots__ = ("_param", "_use_logits")

    def __init__(self, probs: Tensor | None = None, logits: Tensor | None = None) -> None:
        if (probs is None) == (logits is None):
            raise _ffi.FireError("Categorical requires exactly one of 'probs' or 'logits'", code="INVALID_ARGUMENT")
        if probs is not None:
            t, flag = _as_tensor(probs), 0
        else:
            assert logits is not None
            t, flag = _as_tensor(logits), 1
        self._param, self._use_logits = t, flag
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["categorical"], t.handle, 0, flag),
            ref=t,
        )


class Bernoulli(Distribution):
    """Bernoulli distribution parameterized by `probs` or `logits`."""

    def __init__(
        self, probs: Tensor | float | int | None = None, logits: Tensor | float | int | None = None
    ) -> None:
        if (probs is None) == (logits is None):
            raise _ffi.FireError("Bernoulli requires exactly one of 'probs' or 'logits'", code="INVALID_ARGUMENT")
        if probs is not None:
            t, flag = _as_tensor(probs), 0
        else:
            assert logits is not None
            t, flag = _as_tensor(logits), 1
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["bernoulli"], t.handle, 0, flag),
            ref=t,
        )


class Dirichlet(Distribution):
    """Dirichlet distribution `Dirichlet(concentration)` matching `torch.distributions.Dirichlet`."""

    def __init__(self, concentration: Tensor) -> None:
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["dirichlet"], concentration.handle, 0, 0),
            ref=concentration,
        )


class MultivariateNormal(Distribution):
    """Multivariate Gaussian distribution parameterized by `covariance_matrix` or `scale_tril`."""

    def __init__(
        self,
        loc: Tensor,
        covariance_matrix: Tensor | None = None,
        scale_tril: Tensor | None = None,
    ) -> None:
        if (covariance_matrix is None) == (scale_tril is None):
            raise _ffi.FireError(
                "MultivariateNormal requires exactly one of 'covariance_matrix' or 'scale_tril'",
                code="INVALID_ARGUMENT",
            )
        mat, flag = (covariance_matrix, 0) if covariance_matrix is not None else (scale_tril, 1)
        assert mat is not None
        super().__init__(
            _ffi.get_lib().fire_dist_new(_ffi_med.DIST_CODES["multivariate_normal"], loc.handle, mat.handle, flag),
            ref=loc,
        )


def kl_divergence(p: Distribution, q: Distribution) -> Tensor:
    """Computes exact analytical Kullback-Leibler divergence `KL(p || q)`."""
    return Tensor._from_handle(_ffi.get_lib().fire_dist_kl_divergence(p.handle, q.handle))


def gumbel_softmax(
    logits: Tensor,
    tau: float = 1.0,
    hard: bool = False,
    dim: int = -1,
    *,
    gumbels: Tensor | None = None,
    generator: Generator | None = None,
) -> Tensor:
    """Differentiable Gumbel-Softmax sampling (with optional straight-through estimator)."""
    g_h = 0 if gumbels is None else gumbels.handle
    gen_h = 0 if generator is None else generator.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_gumbel_softmax(logits.handle, float(tau), int(bool(hard)), int(dim), g_h, gen_h)
    )


from .distributions_ext import (
    Binomial, Cauchy, Chi2, Geometric, HalfCauchy, HalfNormal, Independent, LKJCholesky,
    LogNormal, LogisticNormal, MixtureSameFamily, Multinomial, NegativeBinomial,
    OneHotCategorical, Pareto, Poisson, RelaxedBernoulli, RelaxedOneHotCategorical,
    StudentT, VonMises, Weibull, Wishart,
)
from .distributions_transforms import (
    AbsTransform, AffineTransform, ComposeTransform, Constraint, ExpTransform,
    IdentityTransform, LowerCholeskyTransform, PositiveDefiniteTransform, PowerTransform,
    ReshapeTransform, SigmoidTransform, SoftplusTransform, StickBreakingTransform,
    TanhTransform, Transform, TransformedDistribution, biject_to, transform_to,
)
from .distributions_tails import (
    CatTransform, ContinuousBernoulli, CorrCholeskyTransform, CumulativeDistributionTransform,
    FisherSnedecor, GeneralizedPareto, IndependentTransform, InverseGamma, Kumaraswamy,
    LowRankMultivariateNormal, OneHotCategoricalStraightThrough, SoftmaxTransform, StackTransform,
)

__all__ = [
    "Distribution", "Normal", "Uniform", "Exponential", "Laplace", "Gumbel",
    "Gamma", "Beta", "Categorical", "Bernoulli", "Dirichlet", "MultivariateNormal",
    "kl_divergence", "gumbel_softmax",
    "Constraint", "Transform", "IdentityTransform", "AffineTransform", "ExpTransform",
    "PowerTransform", "SigmoidTransform", "TanhTransform", "SoftplusTransform",
    "AbsTransform", "ReshapeTransform", "StickBreakingTransform", "LowerCholeskyTransform",
    "PositiveDefiniteTransform", "ComposeTransform", "biject_to", "transform_to", "TransformedDistribution",
    "SoftmaxTransform", "CorrCholeskyTransform", "CatTransform", "StackTransform",
    "CumulativeDistributionTransform", "IndependentTransform",
    "LogNormal", "LogisticNormal", "StudentT", "Chi2", "Cauchy", "HalfNormal", "HalfCauchy",
    "Pareto", "Weibull", "VonMises", "Poisson", "Geometric", "Binomial", "NegativeBinomial",
    "Multinomial", "Wishart", "LKJCholesky", "Independent", "MixtureSameFamily",
    "OneHotCategorical", "RelaxedBernoulli", "RelaxedOneHotCategorical",
    "LowRankMultivariateNormal", "Kumaraswamy", "InverseGamma", "FisherSnedecor",
    "GeneralizedPareto", "ContinuousBernoulli", "OneHotCategoricalStraightThrough",
]
