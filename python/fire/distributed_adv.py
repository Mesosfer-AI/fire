"""Wave 9 distributed subsystems: `DeviceMesh`, `DTensor`, TP/SP, FSDP, Pipeline, SyncBN, and Sharded Checkpoints."""

from __future__ import annotations

from ctypes import c_uint64
from dataclasses import dataclass
from typing import Sequence

from . import _ffi, distributed as dist, memory
from ._dist_fsdp import FullyShardedDataParallel, ShardingStrategy
from ._dist_fsdp_pipe import (
    PipelineStage,
    PipelineStepOutput,
    Schedule1F1B,
    ScheduleGPipe,
    SyncBatchNorm,
    consolidate_sharded_checkpoint,
    load_sharded_checkpoint,
    save_sharded_checkpoint,
)
from ._dist_tp_layers import (
    ColwiseParallelLinear,
    RowwiseParallelLinear,
    SequenceParallelLayerNorm,
    SequenceParallelRMSNorm,
    all_gather_dim,
    all_gather_tp_region,
    copy_to_tp_region,
    gather_from_tp_region,
    local_slice,
    reduce_from_tp_region,
    reduce_scatter_tp_region,
    resolve_tp_axis,
    scatter_to_tp_region,
)
from .tensor import Tensor, empty, ones, zeros


class Placement:
    """Base class describing how a `DTensor` is distributed along one `DeviceMesh` dimension."""


@dataclass(frozen=True)
class Shard(Placement):
    """Evenly partitions a tensor along `dim` across a mesh dimension."""
    dim: int = 0


@dataclass(frozen=True)
class Replicate(Placement):
    """Replicates a tensor identically across all ranks of a mesh dimension."""


@dataclass(frozen=True)
class Partial(Placement):
    """Represents a pending cross-rank reduction (`ReduceOp.SUM` by default)."""
    reduce_op: dist.ReduceOp = dist.ReduceOp.SUM


class DeviceMesh:
    """1D or 2D logical topology of orthogonal `ProcessGroup`s (`[ws]` or `[dp, tp]`)."""

    def __init__(
        self, groups: Sequence[dist.ProcessGroup], *, mesh_dim_names: Sequence[str] | None = None
    ) -> None:
        pgs = list(groups)
        if not pgs:
            raise _ffi.FireError("DeviceMesh requires at least one ProcessGroup", code="INVALID_ARGUMENT")
        self._groups: tuple[dist.ProcessGroup, ...] = tuple(pgs)
        self.shape: tuple[int, ...] = tuple(g.world_size for g in pgs)
        self._coordinate: tuple[int, ...] = tuple(g.rank for g in pgs)
        self.mesh_dim_names: tuple[str, ...] = (
            tuple(str(n) for n in mesh_dim_names)
            if mesh_dim_names is not None
            else tuple(f"dim_{i}" for i in range(len(pgs)))
        )
        if len(self.mesh_dim_names) != len(pgs):
            raise _ffi.FireError("mesh_dim_names length must match mesh ndim", code="INVALID_ARGUMENT")
        g_rank = 0
        for coord, dim_sz in zip(self._coordinate, self.shape):
            g_rank = g_rank * dim_sz + coord
        self._global_rank: int = g_rank

    @classmethod
    def from_1d(cls, group: dist.ProcessGroup, name: str = "dim_0") -> DeviceMesh:
        return cls([group], mesh_dim_names=(name,))

    @classmethod
    def from_2d(
        cls,
        dp_group: dist.ProcessGroup,
        tp_group: dist.ProcessGroup,
        mesh_dim_names: tuple[str, str] = ("dp", "tp"),
    ) -> DeviceMesh:
        return cls([dp_group, tp_group], mesh_dim_names=mesh_dim_names)

    @classmethod
    def init_inproc_2d(
        cls, dp: int, tp: int, *, mesh_dim_names: Sequence[str] = ("dp", "tp")
    ) -> list[DeviceMesh]:
        d, t = int(dp), int(tp)
        if d < 1 or t < 1:
            raise _ffi.FireError(f"init_inproc_2d requires dp >= 1 and tp >= 1, got ({d}, {t})", code="INVALID_ARGUMENT")
        dim_names = tuple(str(n) for n in mesh_dim_names)
        if len(dim_names) != 2:
            raise _ffi.FireError(f"init_inproc_2d requires 2 mesh_dim_names, got {len(dim_names)}", code="INVALID_ARGUMENT")
        total = d * t
        dp_arr, tp_arr = (c_uint64 * total)(), (c_uint64 * total)()
        _ffi.check_status(_ffi.get_lib().fire_dist_mesh_init_inproc_2d(d, t, dp_arr, tp_arr))
        return [
            cls.from_2d(dist.ProcessGroup(int(dp_arr[i])), dist.ProcessGroup(int(tp_arr[i])), (dim_names[0], dim_names[1]))
            for i in range(total)
        ]

    @property
    def ndim(self) -> int: return len(self._groups)

    @property
    def world_size(self) -> int:
        total = 1
        for s in self.shape:
            total *= s
        return total

    def get_coordinate(self) -> tuple[int, ...]: return self._coordinate
    def get_rank(self) -> int: return self._global_rank

    def _resolve_dim(self, mesh_dim: int | str) -> int:
        if isinstance(mesh_dim, str):
            if mesh_dim not in self.mesh_dim_names:
                raise _ffi.FireError(f"Unknown mesh dim '{mesh_dim}'", code="INVALID_ARGUMENT")
            return self.mesh_dim_names.index(mesh_dim)
        idx = int(mesh_dim) + self.ndim if int(mesh_dim) < 0 else int(mesh_dim)
        if idx < 0 or idx >= self.ndim:
            raise _ffi.FireError(f"mesh_dim {mesh_dim} out of range for ndim {self.ndim}", code="INVALID_ARGUMENT")
        return idx

    def get_group(self, mesh_dim: int | str = 0) -> dist.ProcessGroup:
        return self._groups[self._resolve_dim(mesh_dim)]

    def __getitem__(self, mesh_dim: int | str) -> DeviceMesh:
        idx = self._resolve_dim(mesh_dim)
        return DeviceMesh([self._groups[idx]], mesh_dim_names=(self.mesh_dim_names[idx],))


def _normalize_placements(placements: Placement | Sequence[Placement], ndim: int) -> tuple[Placement, ...]:
    ps = (placements,) if isinstance(placements, Placement) else tuple(placements)
    if len(ps) != ndim:
        raise _ffi.FireError(f"Expected {ndim} placements, got {len(ps)}", code="INVALID_ARGUMENT")
    return ps


def _reduce_scatter_dim(t: Tensor, dim: int, op: dist.ReduceOp, pg: dist.ProcessGroup) -> Tensor:
    if pg.world_size == 1:
        return t.clone()
    ax = resolve_tp_axis(t.ndim, dim, "DTensor")
    size = t.shape[ax]
    if size % pg.world_size != 0:
        raise _ffi.FireError(f"Dimension {ax} ({size}) not divisible by mesh size {pg.world_size}", code="INVALID_ARGUMENT")
    moved = t.movedim(ax, 0).contiguous() if ax != 0 else t.contiguous()
    out = empty((size // pg.world_size, *moved.shape[1:]), dtype=t.dtype, device=t.device)
    dist.reduce_scatter_tensor(out, moved, op=op, group=pg)
    return out.movedim(0, ax).contiguous() if ax != 0 else out


def _replicate_to_partial(t: Tensor, op: dist.ReduceOp, pg: dist.ProcessGroup) -> Tensor:
    if pg.world_size == 1 or op in (dist.ReduceOp.AVG, dist.ReduceOp.MIN, dist.ReduceOp.MAX):
        return t.clone()
    if op == dist.ReduceOp.SUM:
        return t.clone() if pg.rank == 0 else zeros(t.shape, dtype=t.dtype, device=t.device)
    if op == dist.ReduceOp.PRODUCT:
        return t.clone() if pg.rank == 0 else ones(t.shape, dtype=t.dtype, device=t.device)
    raise _ffi.FireError(f"Unsupported Partial reduce_op '{op}'", code="INVALID_ARGUMENT")


class DTensor:
    """Distributed tensor pairing a local `Tensor` shard with a `DeviceMesh` and `Placement`s."""

    def __init__(self, local_tensor: Tensor, device_mesh: DeviceMesh, placements: Sequence[Placement]) -> None:
        self._local: Tensor = local_tensor
        self.device_mesh: DeviceMesh = device_mesh
        self.placements: tuple[Placement, ...] = _normalize_placements(placements, device_mesh.ndim)
        g_shape = list(local_tensor.shape)
        for m_dim, pl in enumerate(self.placements):
            if isinstance(pl, Shard):
                ax = resolve_tp_axis(local_tensor.ndim, pl.dim, "DTensor")
                g_shape[ax] *= device_mesh.shape[m_dim]
        self.shape: tuple[int, ...] = tuple(g_shape)

    @property
    def dtype(self) -> str: return self._local.dtype
    @property
    def device(self) -> str: return self._local.device
    def to_local(self) -> Tensor: return self._local

    @classmethod
    def from_local(cls, local_tensor: Tensor, device_mesh: DeviceMesh, placements: Placement | Sequence[Placement]) -> DTensor:
        return cls(local_tensor, device_mesh, _normalize_placements(placements, device_mesh.ndim))

    @classmethod
    def distribute_tensor(cls, full: Tensor, device_mesh: DeviceMesh, placements: Placement | Sequence[Placement]) -> DTensor:
        ps = _normalize_placements(placements, device_mesh.ndim)
        cur = full
        with memory.no_grad():
            for m_dim, pl in enumerate(ps):
                pg = device_mesh.get_group(m_dim)
                if isinstance(pl, Shard):
                    cur = local_slice(cur, pl.dim, pg)
                elif isinstance(pl, Replicate) and pg.world_size > 1:
                    cur = cur.clone()
                    dist.broadcast(cur, src=0, group=pg)
                elif isinstance(pl, Partial) and pg.world_size > 1:
                    cur = _replicate_to_partial(cur, pl.reduce_op, pg)
        return cls(cur, device_mesh, ps)

    def redistribute(
        self, device_mesh: DeviceMesh | None = None, placements: Placement | Sequence[Placement] | None = None
    ) -> DTensor:
        mesh = self.device_mesh if device_mesh is None else device_mesh
        if mesh.ndim != self.device_mesh.ndim:
            raise _ffi.FireError(
                f"DTensor.redistribute mesh ndim ({mesh.ndim}) must match current mesh ndim ({self.device_mesh.ndim})",
                code="INVALID_ARGUMENT",
            )
        target = self.placements if placements is None else _normalize_placements(placements, mesh.ndim)
        cur = self._local
        cur_p = list(self.placements)
        with memory.no_grad():
            # Pass 1: Unshard/reduce Shard or Partial dimensions transitioning away from current placement.
            for m_dim, dst_p in enumerate(target):
                src_p = cur_p[m_dim]
                if src_p == dst_p:
                    continue
                pg = mesh.get_group(m_dim)
                if isinstance(src_p, Shard):
                    cur = all_gather_dim(cur, src_p.dim, pg)
                    cur_p[m_dim] = Replicate()
                elif isinstance(src_p, Partial) and not isinstance(dst_p, Shard):
                    cur = cur.clone()
                    dist.all_reduce(cur, op=src_p.reduce_op, group=pg)
                    cur_p[m_dim] = Replicate()
            # Pass 2: Apply remaining sharding and Partial conversions (including Partial(op1) -> Partial(op2)).
            for m_dim, dst_p in enumerate(target):
                src_p = cur_p[m_dim]
                if src_p == dst_p:
                    continue
                pg = mesh.get_group(m_dim)
                if isinstance(src_p, Replicate) and isinstance(dst_p, Shard):
                    cur = local_slice(cur, dst_p.dim, pg)
                elif isinstance(src_p, Partial) and isinstance(dst_p, Shard):
                    cur = _reduce_scatter_dim(cur, dst_p.dim, src_p.reduce_op, pg)
                elif isinstance(src_p, Replicate) and isinstance(dst_p, Partial):
                    cur = _replicate_to_partial(cur, dst_p.reduce_op, pg)
                cur_p[m_dim] = dst_p
        return DTensor(cur, mesh, target)

    def full_tensor(self) -> Tensor:
        return self.redistribute(self.device_mesh, (Replicate(),) * self.device_mesh.ndim).to_local()


def distribute_tensor(full: Tensor, device_mesh: DeviceMesh, placements: Placement | Sequence[Placement]) -> DTensor:
    """Distributes a replicated `Tensor` onto `device_mesh` according to `placements`."""
    return DTensor.distribute_tensor(full, device_mesh, placements)


__all__ = [
    "ShardingStrategy", "FullyShardedDataParallel",
    "DeviceMesh", "Placement", "Shard", "Replicate", "Partial", "DTensor", "distribute_tensor",
    "copy_to_tp_region", "reduce_from_tp_region", "gather_from_tp_region",
    "scatter_to_tp_region", "reduce_scatter_tp_region", "all_gather_tp_region",
    "ColwiseParallelLinear", "RowwiseParallelLinear",
    "SequenceParallelRMSNorm", "SequenceParallelLayerNorm",
    "PipelineStage", "PipelineStepOutput", "ScheduleGPipe", "Schedule1F1B",
    "SyncBatchNorm",
    "save_sharded_checkpoint", "load_sharded_checkpoint", "consolidate_sharded_checkpoint",
]
