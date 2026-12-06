"""Normalization, padding, `EmbeddingBag`, `WeightNormLinear`, and `SpectralNormLinear` layers."""

from __future__ import annotations

from typing import Sequence

from . import _ffi, functional as F, functional_spatial as FS, memory
from .nn import Linear, Module
from .tensor import Generator, Tensor, ones, randn, zeros


def _pad1d(p: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(p, int) and not isinstance(p, bool):
        return (int(p), int(p))
    if len(p) == 2:
        return (int(p[0]), int(p[1]))
    raise _ffi.FireError("1D padding must be an int or 2-tuple", code="INVALID_ARGUMENT")


def _pad2d(p: int | Sequence[int]) -> tuple[int, int, int, int]:
    if isinstance(p, int) and not isinstance(p, bool):
        v = int(p)
        return (v, v, v, v)
    if len(p) == 4:
        return (int(p[0]), int(p[1]), int(p[2]), int(p[3]))
    raise _ffi.FireError("2D padding must be an int or 4-tuple", code="INVALID_ARGUMENT")


class BatchNorm1d(Module):
    """1D Batch Normalization over `[N, C]` or `[N, C, L]` matching `torch.nn.BatchNorm1d`."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        *,
        device: str = "cpu",
    ) -> None:
        self.num_features, self.eps, self.momentum = int(num_features), float(eps), float(momentum)
        self.affine, self.track_running_stats = bool(affine), bool(track_running_stats)
        self.weight: Tensor | None = ones([self.num_features], device=device, requires_grad=True) if affine else None
        self.bias: Tensor | None = zeros([self.num_features], device=device, requires_grad=True) if affine else None
        if track_running_stats:
            self.register_buffer("running_mean", zeros([self.num_features], device=device))
            self.register_buffer("running_var", ones([self.num_features], device=device))
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)

    def forward(self, x: Tensor) -> Tensor:
        return FS.batch_norm1d(
            x, self.running_mean, self.running_var, self.weight, self.bias,
            training=self.training or not self.track_running_stats, momentum=self.momentum, eps=self.eps,
        )


class _InstanceNormBase(Module):
    """Shared base for `InstanceNorm1d` and `InstanceNorm2d`."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = False,
        track_running_stats: bool = False,
        *,
        device: str = "cpu",
    ) -> None:
        self.num_features, self.eps, self.momentum = int(num_features), float(eps), float(momentum)
        self.affine, self.track_running_stats = bool(affine), bool(track_running_stats)
        self.weight: Tensor | None = ones([self.num_features], device=device, requires_grad=True) if affine else None
        self.bias: Tensor | None = zeros([self.num_features], device=device, requires_grad=True) if affine else None
        if track_running_stats:
            self.register_buffer("running_mean", zeros([self.num_features], device=device))
            self.register_buffer("running_var", ones([self.num_features], device=device))
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)

    def forward(self, x: Tensor) -> Tensor:
        return FS.instance_norm(
            x, self.running_mean, self.running_var, self.weight, self.bias,
            use_input_stats=self.training or not self.track_running_stats, momentum=self.momentum, eps=self.eps,
        )


class InstanceNorm1d(_InstanceNormBase):
    """1D Instance Normalization matching `torch.nn.InstanceNorm1d`."""


class InstanceNorm2d(_InstanceNormBase):
    """2D Instance Normalization matching `torch.nn.InstanceNorm2d`."""


class _PadLayer(Module):
    _mode: str = "constant"

    def __init__(self, padding: tuple[int, ...]) -> None:
        self.padding = padding

    def forward(self, x: Tensor) -> Tensor:
        return F.pad(x, self.padding, mode=self._mode)


class ReflectionPad1d(_PadLayer):
    """1D reflection padding matching `torch.nn.ReflectionPad1d`."""
    _mode = "reflect"
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(_pad1d(padding))


class ReflectionPad2d(_PadLayer):
    """2D reflection padding matching `torch.nn.ReflectionPad2d`."""
    _mode = "reflect"
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(_pad2d(padding))


class ReplicationPad1d(_PadLayer):
    """1D replication padding matching `torch.nn.ReplicationPad1d`."""
    _mode = "replicate"
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(_pad1d(padding))


class ReplicationPad2d(_PadLayer):
    """2D replication padding matching `torch.nn.ReplicationPad2d`."""
    _mode = "replicate"
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(_pad2d(padding))


class CircularPad1d(_PadLayer):
    """1D circular padding matching `torch.nn.CircularPad1d`."""
    _mode = "circular"
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(_pad1d(padding))


class CircularPad2d(_PadLayer):
    """2D circular padding matching `torch.nn.CircularPad2d`."""
    _mode = "circular"
    def __init__(self, padding: int | Sequence[int]) -> None: super().__init__(_pad2d(padding))


class EmbeddingBag(Module):
    """Bagged embedding lookup (`sum`, `mean`, `max`) matching `torch.nn.EmbeddingBag`."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        mode: str = "mean",
        padding_idx: int | None = None,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        self.num_embeddings, self.embedding_dim = int(num_embeddings), int(embedding_dim)
        self.mode = mode.strip().lower()
        self.padding_idx = None if padding_idx is None else int(padding_idx)
        self.weight = randn([self.num_embeddings, self.embedding_dim], seed=seed, device=device, requires_grad=True)

    @classmethod
    def from_pretrained(
        cls, embeddings: Tensor, freeze: bool = True, mode: str = "mean", padding_idx: int | None = None
    ) -> EmbeddingBag:
        obj = cls.__new__(cls)
        obj.num_embeddings, obj.embedding_dim = embeddings.shape[0], embeddings.shape[1]
        obj.mode = mode.strip().lower()
        obj.padding_idx = None if padding_idx is None else int(padding_idx)
        obj.register_parameter("weight", embeddings.detach().clone().requires_grad_(not freeze))
        return obj

    def forward(
        self,
        input: Tensor,
        offsets: Tensor | None = None,
        per_sample_weights: Tensor | None = None,
    ) -> Tensor:
        return FS.embedding_bag(
            input, self.weight, offsets=offsets, mode=self.mode,
            per_sample_weights=per_sample_weights, padding_idx=self.padding_idx,
        )


class WeightNormLinear(Module):
    """Weight-normalized `Linear` wrapper (`w = weight_g * weight_v / ||weight_v||_dim`)."""

    def __init__(self, linear: Linear, dim: int = 0) -> None:
        w = linear.weight
        resolved = int(dim) + w.ndim if int(dim) < 0 else int(dim)
        if resolved not in (0, 1):
            raise _ffi.FireError(f"WeightNormLinear dim must be 0 or 1, got {dim}", code="INVALID_ARGUMENT")
        self.dim = resolved
        reduce_dim = 1 if resolved == 0 else 0
        with memory.no_grad():
            v = w.detach().clone()
            g = v.vector_norm(2.0, dim=[reduce_dim], keepdim=True).detach().clone()
            b = linear.bias.detach().clone().requires_grad_(linear.bias.requires_grad) if linear.bias is not None else None
        self.weight_g = g.requires_grad_(w.requires_grad)
        self.weight_v = v.requires_grad_(w.requires_grad)
        self.bias: Tensor | None = b

    def effective_weight(self) -> Tensor:
        reduce_dim = 1 if self.dim == 0 else 0
        norm = self.weight_v.vector_norm(2.0, dim=[reduce_dim], keepdim=True)
        return self.weight_v * (self.weight_g / norm)

    def remove_weight_norm(self) -> Linear:
        with memory.no_grad():
            eff = self.effective_weight().detach().clone()
            req = self.weight_g.requires_grad or self.weight_v.requires_grad
            b = self.bias.detach().clone().requires_grad_(self.bias.requires_grad) if self.bias is not None else None
        return Linear.from_tensors(eff.requires_grad_(req), b)

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.effective_weight().transpose(0, 1)
        return out if self.bias is None else (out + self.bias)


def weight_norm(module: Linear, name: str = "weight", dim: int = 0) -> WeightNormLinear:
    """Applies weight normalization to a `Linear` layer matching `torch.nn.utils.weight_norm`."""
    _ = name
    return WeightNormLinear(module, dim=dim)


def _normalize_l2_1d(v: Tensor, eps: float) -> Tensor:
    denom = v.vector_norm(2.0, dim=[0], keepdim=False).clamp(min=eps)
    return v / denom


class SpectralNormLinear(Module):
    """Spectral-normalized `Linear` wrapper (`w_bar = weight_orig / (u^T W v)`)."""

    def __init__(self, linear: Linear, n_power_iterations: int = 1, eps: float = 1e-12) -> None:
        if eps <= 0.0:
            raise _ffi.FireError(f"SpectralNormLinear eps must be > 0, got {eps}", code="INVALID_ARGUMENT")
        self.n_power_iterations = int(n_power_iterations)
        self.eps = float(eps)
        w = linear.weight
        out_f, in_f = w.shape[0], w.shape[1]
        with memory.no_grad():
            self.weight_orig = w.detach().clone().requires_grad_(w.requires_grad)
            self.bias: Tensor | None = (
                linear.bias.detach().clone().requires_grad_(linear.bias.requires_grad)
                if linear.bias is not None else None
            )
            if w.device == "meta":
                u = zeros([out_f], dtype=w.dtype, device="meta")
                v = zeros([in_f], dtype=w.dtype, device="meta")
            else:
                u0 = randn([out_f], generator=Generator(42), device=w.device).to(dtype=w.dtype)
                u = _normalize_l2_1d(u0, self.eps)
                wt = self.weight_orig.detach().t()
                wd = self.weight_orig.detach()
                v = _normalize_l2_1d(wt @ u, self.eps)
                for _ in range(max(1, self.n_power_iterations)):
                    v = _normalize_l2_1d(wt @ u, self.eps)
                    u = _normalize_l2_1d(wd @ v, self.eps)
        self.register_buffer("weight_u", u)
        self.register_buffer("weight_v", v)

    def set_u_v(self, u: Tensor, v: Tensor) -> None:
        self.register_buffer("weight_u", u.detach().clone())
        self.register_buffer("weight_v", v.detach().clone())

    def sigma(self) -> Tensor:
        return (self.weight_u.detach().clone() * (self.weight_orig @ self.weight_v.detach().clone())).sum()

    def effective_weight(self) -> Tensor:
        return self.weight_orig / self.sigma()

    def forward(self, x: Tensor) -> Tensor:
        if self.training and self.n_power_iterations > 0 and self.weight_orig.device != "meta":
            with memory.no_grad():
                wd = self.weight_orig.detach()
                wt = wd.t()
                cur_u, cur_v = self.weight_u.detach().clone(), self.weight_v.detach().clone()
                for _ in range(self.n_power_iterations):
                    cur_v = _normalize_l2_1d(wt @ cur_u, self.eps)
                    cur_u = _normalize_l2_1d(wd @ cur_v, self.eps)
                self.weight_u.copy_(cur_u)
                self.weight_v.copy_(cur_v)
        out = x @ self.effective_weight().transpose(0, 1)
        return out if self.bias is None else (out + self.bias)


def spectral_norm(
    module: Linear, name: str = "weight", n_power_iterations: int = 1, eps: float = 1e-12
) -> SpectralNormLinear:
    """Applies spectral normalization to a `Linear` layer matching `torch.nn.utils.spectral_norm`."""
    _ = name
    return SpectralNormLinear(module, n_power_iterations=n_power_iterations, eps=eps)


__all__ = [
    "BatchNorm1d", "InstanceNorm1d", "InstanceNorm2d",
    "ReflectionPad1d", "ReflectionPad2d", "ReplicationPad1d", "ReplicationPad2d",
    "CircularPad1d", "CircularPad2d", "EmbeddingBag",
    "WeightNormLinear", "weight_norm", "SpectralNormLinear", "spectral_norm",
]
