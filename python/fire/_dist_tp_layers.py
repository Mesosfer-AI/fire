"""Megatron-LM Tensor Parallel (`Colwise`/`Rowwise`) and Sequence Parallel (`RMSNorm`/`LayerNorm`) modules."""

from __future__ import annotations

import math

from . import _ffi, distributed as dist, ops
from .nn import Module
from .tensor import Tensor, empty, ones, randn, zeros


def resolve_tp_axis(rank: int, dim: int, op: str) -> int:
    r = int(dim) + rank if int(dim) < 0 else int(dim)
    if r < 0 or r >= rank:
        raise _ffi.FireError(f"{op}: dim {dim} out of range for rank {rank}", code="INVALID_ARGUMENT")
    return r


def local_slice(t: Tensor, dim: int, pg: dist.ProcessGroup) -> Tensor:
    ax = resolve_tp_axis(t.ndim, dim, "DTensor")
    size = t.shape[ax]
    if size % pg.world_size != 0:
        raise _ffi.FireError(f"Dimension {ax} ({size}) not divisible by mesh size {pg.world_size}", code="INVALID_ARGUMENT")
    chunk = size // pg.world_size
    return t.narrow(ax, pg.rank * chunk, chunk).contiguous()


def all_gather_dim(t: Tensor, dim: int, pg: dist.ProcessGroup) -> Tensor:
    if pg.world_size == 1:
        return t.clone()
    ax = resolve_tp_axis(t.ndim, dim, "DTensor")
    outs = [empty(t.shape, dtype=t.dtype, device=t.device) for _ in range(pg.world_size)]
    dist.all_gather(outs, t.contiguous(), group=pg)
    return ops.cat(outs, dim=ax)


def copy_to_tp_region(x: Tensor, group: dist.ProcessGroup | None = None) -> Tensor:
    """Megatron `f`: forward = identity, backward = `all_reduce(SUM)`."""
    return Tensor._from_handle(_ffi.get_lib().fire_dist_copy_to_tp_region(dist._require_group(group).handle, x.handle))


def reduce_from_tp_region(x: Tensor, group: dist.ProcessGroup | None = None) -> Tensor:
    """Megatron `g`: forward = `all_reduce(SUM)`, backward = identity."""
    return Tensor._from_handle(_ffi.get_lib().fire_dist_reduce_from_tp_region(dist._require_group(group).handle, x.handle))


def gather_from_tp_region(x: Tensor, dim: int = -1, group: dist.ProcessGroup | None = None) -> Tensor:
    """Forward = `all_gather` along `dim`, backward = local shard slice."""
    pg = dist._require_group(group)
    return Tensor._from_handle(_ffi.get_lib().fire_dist_gather_from_tp_region(pg.handle, x.handle, resolve_tp_axis(x.ndim, dim, "gather_from_tp_region")))


def scatter_to_tp_region(x: Tensor, dim: int = -1, group: dist.ProcessGroup | None = None) -> Tensor:
    """Forward = local shard slice along `dim`, backward = `all_gather`."""
    pg = dist._require_group(group)
    return Tensor._from_handle(_ffi.get_lib().fire_dist_scatter_to_tp_region(pg.handle, x.handle, resolve_tp_axis(x.ndim, dim, "scatter_to_tp_region")))


def reduce_scatter_tp_region(x: Tensor, dim: int = 0, group: dist.ProcessGroup | None = None) -> Tensor:
    """Forward = `reduce_scatter(SUM)` along `dim`, backward = `all_gather`."""
    pg = dist._require_group(group)
    return Tensor._from_handle(_ffi.get_lib().fire_dist_reduce_scatter_tp_region(pg.handle, x.handle, resolve_tp_axis(x.ndim, dim, "reduce_scatter_tp_region")))


def all_gather_tp_region(x: Tensor, dim: int = 0, group: dist.ProcessGroup | None = None) -> Tensor:
    """Forward = `all_gather` along `dim`, backward = `reduce_scatter(SUM)`."""
    pg = dist._require_group(group)
    return Tensor._from_handle(_ffi.get_lib().fire_dist_all_gather_tp_region(pg.handle, x.handle, resolve_tp_axis(x.ndim, dim, "all_gather_tp_region")))


class ColwiseParallelLinear(Module):
    """Column-parallel `Linear` sharding `out_features` across a tensor-parallel group."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        gather_output: bool = False,
        group: dist.ProcessGroup | None = None,
        sequence_parallel: bool = False,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        pg = dist._require_group(group)
        if int(out_features) % pg.world_size != 0:
            raise _ffi.FireError(f"ColwiseParallelLinear out_features ({out_features}) not divisible by {pg.world_size}", code="INVALID_ARGUMENT")
        self.group, self.in_features, self.out_features = pg, int(in_features), int(out_features)
        self.local_out_features = self.out_features // pg.world_size
        self.gather_output, self.sequence_parallel = bool(gather_output), bool(sequence_parallel)
        scale = 1.0 / math.sqrt(max(1, self.in_features))
        w_full = randn([self.out_features, self.in_features], seed=seed, device=device) * scale
        self.weight = local_slice(w_full.detach(), 0, pg).detach().requires_grad_(True)
        self.bias: Tensor | None = zeros([self.local_out_features], device=device, requires_grad=True) if bias else None

    @classmethod
    def from_full_tensors(
        cls,
        weight: Tensor,
        bias: Tensor | None = None,
        *,
        gather_output: bool = False,
        group: dist.ProcessGroup | None = None,
        sequence_parallel: bool = False,
    ) -> ColwiseParallelLinear:
        pg = dist._require_group(group)
        if weight.ndim != 2:
            raise _ffi.FireError(f"ColwiseParallelLinear weight must be 2D [out, in], got {weight.shape}", code="SHAPE_MISMATCH")
        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != out_f):
            raise _ffi.FireError(f"ColwiseParallelLinear bias must have shape ({out_f},), got {bias.shape}", code="SHAPE_MISMATCH")
        if out_f % pg.world_size != 0:
            raise _ffi.FireError(f"ColwiseParallelLinear out_features ({out_f}) not divisible by {pg.world_size}", code="INVALID_ARGUMENT")
        obj = cls.__new__(cls)
        obj.group, obj.in_features, obj.out_features = pg, in_f, out_f
        obj.local_out_features = out_f // pg.world_size
        obj.gather_output, obj.sequence_parallel = bool(gather_output), bool(sequence_parallel)
        obj.register_parameter("weight", local_slice(weight.detach(), 0, pg).detach().requires_grad_(True))
        obj.register_parameter("bias", None if bias is None else local_slice(bias.detach(), 0, pg).detach().requires_grad_(True))
        return obj

    def full_weight(self) -> Tensor: return all_gather_dim(self.weight.detach(), 0, self.group)
    def full_grad_weight(self) -> Tensor | None: return None if self.weight.grad is None else all_gather_dim(self.weight.grad.detach(), 0, self.group)
    def full_grad_bias(self) -> Tensor | None: return None if (self.bias is None or self.bias.grad is None) else all_gather_dim(self.bias.grad.detach(), 0, self.group)

    def forward(self, x: Tensor) -> Tensor:
        x_in = all_gather_tp_region(x, dim=1, group=self.group) if self.sequence_parallel else copy_to_tp_region(x, group=self.group)
        y = x_in @ self.weight.transpose(0, 1)
        if self.bias is not None:
            y = y + self.bias
        return gather_from_tp_region(y, dim=-1, group=self.group) if self.gather_output else y


class RowwiseParallelLinear(Module):
    """Row-parallel `Linear` sharding `in_features` across a tensor-parallel group."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        input_is_parallel: bool = True,
        group: dist.ProcessGroup | None = None,
        sequence_parallel: bool = False,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        pg = dist._require_group(group)
        if int(in_features) % pg.world_size != 0:
            raise _ffi.FireError(f"RowwiseParallelLinear in_features ({in_features}) not divisible by {pg.world_size}", code="INVALID_ARGUMENT")
        self.group, self.in_features, self.out_features = pg, int(in_features), int(out_features)
        self.local_in_features = self.in_features // pg.world_size
        self.input_is_parallel, self.sequence_parallel = bool(input_is_parallel), bool(sequence_parallel)
        scale = 1.0 / math.sqrt(max(1, self.in_features))
        w_full = randn([self.out_features, self.in_features], seed=seed, device=device) * scale
        self.weight = local_slice(w_full.detach(), 1, pg).detach().requires_grad_(True)
        self.bias: Tensor | None = zeros([self.out_features], device=device, requires_grad=True) if bias else None

    @classmethod
    def from_full_tensors(
        cls,
        weight: Tensor,
        bias: Tensor | None = None,
        *,
        input_is_parallel: bool = True,
        group: dist.ProcessGroup | None = None,
        sequence_parallel: bool = False,
    ) -> RowwiseParallelLinear:
        pg = dist._require_group(group)
        if weight.ndim != 2:
            raise _ffi.FireError(f"RowwiseParallelLinear weight must be 2D [out, in], got {weight.shape}", code="SHAPE_MISMATCH")
        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != out_f):
            raise _ffi.FireError(f"RowwiseParallelLinear bias must have shape ({out_f},), got {bias.shape}", code="SHAPE_MISMATCH")
        if in_f % pg.world_size != 0:
            raise _ffi.FireError(f"RowwiseParallelLinear in_features ({in_f}) not divisible by {pg.world_size}", code="INVALID_ARGUMENT")
        obj = cls.__new__(cls)
        obj.group, obj.in_features, obj.out_features = pg, in_f, out_f
        obj.local_in_features = in_f // pg.world_size
        obj.input_is_parallel, obj.sequence_parallel = bool(input_is_parallel), bool(sequence_parallel)
        obj.register_parameter("weight", local_slice(weight.detach(), 1, pg).detach().requires_grad_(True))
        obj.register_parameter("bias", None if bias is None else bias.detach().clone().requires_grad_(True))
        return obj

    def full_weight(self) -> Tensor: return all_gather_dim(self.weight.detach(), 1, self.group)
    def full_grad_weight(self) -> Tensor | None: return None if self.weight.grad is None else all_gather_dim(self.weight.grad.detach(), 1, self.group)

    def forward(self, x: Tensor) -> Tensor:
        x_in = x if self.input_is_parallel else scatter_to_tp_region(x, dim=-1, group=self.group)
        y_partial = x_in @ self.weight.transpose(0, 1)
        y = reduce_scatter_tp_region(y_partial, dim=1, group=self.group) if self.sequence_parallel else reduce_from_tp_region(y_partial, group=self.group)
        if self.bias is not None:
            b = copy_to_tp_region(self.bias, group=self.group) if self.sequence_parallel else self.bias
            y = y + b
        return y


class SequenceParallelRMSNorm(Module):
    """Sequence-parallel RMSNorm over sharded `[B, T/W, D]` syncing weight grads via `copy_to_tp_region`."""

    def __init__(self, dim: int, eps: float = 1e-5, *, group: dist.ProcessGroup | None = None, device: str = "cpu") -> None:
        self.group, self.dim, self.eps = dist._require_group(group), int(dim), float(eps)
        self.weight = ones([self.dim], device=device, requires_grad=True)

    @classmethod
    def from_weight(cls, weight: Tensor, eps: float = 1e-5, *, group: dist.ProcessGroup | None = None) -> SequenceParallelRMSNorm:
        if weight.ndim != 1:
            raise _ffi.FireError(f"SequenceParallelRMSNorm weight must be 1D, got {weight.shape}", code="SHAPE_MISMATCH")
        obj = cls.__new__(cls)
        obj.group, obj.dim, obj.eps = dist._require_group(group), int(weight.shape[0]), float(eps)
        obj.register_parameter("weight", weight)
        return obj

    def forward(self, x_shard: Tensor) -> Tensor:
        return ops.rms_norm(x_shard, copy_to_tp_region(self.weight, group=self.group), eps=self.eps)


class SequenceParallelLayerNorm(Module):
    """Sequence-parallel LayerNorm over sharded `[B, T/W, D]` syncing weight/bias grads via `copy_to_tp_region`."""

    def __init__(self, dim: int, eps: float = 1e-5, *, group: dist.ProcessGroup | None = None, device: str = "cpu") -> None:
        self.group, self.dim, self.eps = dist._require_group(group), int(dim), float(eps)
        self.weight = ones([self.dim], device=device, requires_grad=True)
        self.bias = zeros([self.dim], device=device, requires_grad=True)

    @classmethod
    def from_tensors(cls, weight: Tensor, bias: Tensor, eps: float = 1e-5, *, group: dist.ProcessGroup | None = None) -> SequenceParallelLayerNorm:
        if weight.ndim != 1 or bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
            raise _ffi.FireError(f"SequenceParallelLayerNorm expects 1D matching weight/bias, got {weight.shape} and {bias.shape}", code="SHAPE_MISMATCH")
        obj = cls.__new__(cls)
        obj.group, obj.dim, obj.eps = dist._require_group(group), int(weight.shape[0]), float(eps)
        obj.register_parameter("weight", weight)
        obj.register_parameter("bias", bias)
        return obj

    def forward(self, x_shard: Tensor) -> Tensor:
        return ops.layer_norm(
            x_shard, copy_to_tp_region(self.weight, group=self.group), copy_to_tp_region(self.bias, group=self.group), eps=self.eps
        )


__all__ = [
    "copy_to_tp_region", "reduce_from_tp_region", "gather_from_tp_region",
    "scatter_to_tp_region", "reduce_scatter_tp_region", "all_gather_tp_region",
    "ColwiseParallelLinear", "RowwiseParallelLinear",
    "SequenceParallelRMSNorm", "SequenceParallelLayerNorm",
]
