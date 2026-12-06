"""Fully Sharded Data Parallel (`ShardingStrategy`, `FullyShardedDataParallel` ZeRO-3 / ZeRO-2)."""

from __future__ import annotations

from contextlib import contextmanager
from enum import Enum
import math
from typing import Any, Iterator
import weakref

from . import _ffi, autograd_fn, distributed as dist, memory, ops
from .nn import Module, ModuleDict, _IndexedContainer
from .tensor import Tensor, empty, tensor, zeros


def _resolve_owner(module: Module, dotted: str) -> tuple[Module, str]:
    parts = dotted.split(".")
    cur: Any = module
    for seg in parts[:-1]:
        if isinstance(cur, _IndexedContainer):
            cur = cur[int(seg)]
        elif isinstance(cur, ModuleDict):
            cur = cur[seg]
        else:
            cur = getattr(cur, seg)
    return (cur, parts[-1])


class ShardingStrategy(str, Enum):
    """FSDP parameter/gradient sharding strategy matching `torch.distributed.fsdp.ShardingStrategy`."""

    FULL_SHARD = "full_shard"
    SHARD_GRAD_OP = "shard_grad_op"

    @classmethod
    def parse(cls, value: ShardingStrategy | str) -> ShardingStrategy:
        if isinstance(value, cls):
            return value
        k = str(value).strip().lower()
        if k in ("full_shard", "fullshard", "zero3", "zero_3"):
            return cls.FULL_SHARD
        if k in ("shard_grad_op", "shardgradop", "zero2", "zero_2"):
            return cls.SHARD_GRAD_OP
        raise _ffi.FireError(f"Unknown ShardingStrategy '{value}'", code="INVALID_ARGUMENT")


class FullyShardedDataParallel(Module):
    """ZeRO-3 (`FULL_SHARD`) and ZeRO-2 (`SHARD_GRAD_OP`) FSDP wrapper over any `fire.nn.Module`."""

    def __init__(
        self,
        module: Module,
        *,
        process_group: dist.ProcessGroup | None = None,
        sharding_strategy: ShardingStrategy | str = ShardingStrategy.FULL_SHARD,
        sync_module_states: bool = True,
    ) -> None:
        self._module: Module = module
        self.process_group: dist.ProcessGroup = dist._require_group(process_group)
        self.sharding_strategy: ShardingStrategy = ShardingStrategy.parse(sharding_strategy)
        self._rank: int = self.process_group.rank
        self._world_size: int = self.process_group.world_size
        self._require_backward_grad_sync: bool = True
        self._meta: list[tuple[str, tuple[int, ...], int, int, str, str]] = []
        self._param_shards: list[Tensor] = []
        self._unsharded: list[Tensor | None] = []
        self._is_unsharded: bool = False

        named = list(module.named_parameters())
        with memory.no_grad():
            if sync_module_states and self._world_size > 1:
                for _, p in named:
                    dist.broadcast(p, src=0, group=self.process_group)
                for b in module.buffers():
                    dist.broadcast(b, src=0, group=self.process_group)
            for name, p in named:
                numel = p.numel
                shard_len = max(1, math.ceil(numel / self._world_size))
                padded_len = shard_len * self._world_size
                flat = p.detach().contiguous().reshape([numel])
                if padded_len > numel:
                    flat = ops.cat([flat, zeros([padded_len - numel], dtype=p.dtype, device=p.device)], dim=0)
                shard = flat.narrow(0, self._rank * shard_len, shard_len).clone().detach().requires_grad_(True)
                self._meta.append((name, p.shape, numel, shard_len, p.dtype, p.device))
                self._param_shards.append(shard)
                self._unsharded.append(None)
                if self.sharding_strategy == ShardingStrategy.FULL_SHARD:
                    owner, attr = _resolve_owner(self._module, name)
                    object.__setattr__(owner, attr, shard)

    @property
    def module(self) -> Module: return self._module

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        return [(f"{prefix}.{m[0]}" if prefix else m[0], s) for m, s in zip(self._meta, self._param_shards)]

    def parameters(self) -> list[Tensor]: return list(self._param_shards)

    def zero_grad(self) -> None:
        for s in self._param_shards:
            s.zero_grad()
        for u in self._unsharded:
            if u is not None:
                u.zero_grad()

    @property
    def full_param_bytes(self) -> int:
        return sum(0 if m[5] == "meta" else m[2] * _ffi.DTYPE_BYTE_SIZE.get(m[4], 4) for m in self._meta)

    @property
    def sharded_param_bytes(self) -> int:
        if self.sharding_strategy == ShardingStrategy.SHARD_GRAD_OP:
            return self.full_param_bytes
        return sum(0 if s.device == "meta" else s.numel * _ffi.DTYPE_BYTE_SIZE.get(s.dtype, 4) for s in self._param_shards)

    @contextmanager
    def no_sync(self) -> Iterator[None]:
        prev = self._require_backward_grad_sync
        self._require_backward_grad_sync = False
        try:
            yield
        finally:
            self._require_backward_grad_sync = prev

    def _gather_param(self, idx: int) -> Tensor:
        _, shape, numel, shard_len, dtype, device = self._meta[idx]
        shard = self._param_shards[idx]
        with memory.no_grad():
            if self._world_size == 1:
                full_flat = shard.detach().narrow(0, 0, numel).clone()
            else:
                gathered = empty([shard_len * self._world_size], dtype=dtype, device=device)
                dist.all_gather_into_tensor(gathered, shard.detach().contiguous(), group=self.process_group)
                full_flat = gathered.narrow(0, 0, numel).clone()
            return full_flat.reshape(shape)

    def _unshard_params(self) -> None:
        for i, m in enumerate(self._meta):
            full_t = self._gather_param(i).detach().requires_grad_(True)
            self._unsharded[i] = full_t
            owner, attr = _resolve_owner(self._module, m[0])
            object.__setattr__(owner, attr, full_t)
        self._is_unsharded = True

    def _reshard_params(self) -> None:
        self._is_unsharded = False
        for i, m in enumerate(self._meta):
            full_p = self._unsharded[i]
            if full_p is not None:
                full_p.zero_grad()
            self._unsharded[i] = None
            if self.sharding_strategy == ShardingStrategy.FULL_SHARD:
                owner, attr = _resolve_owner(self._module, m[0])
                object.__setattr__(owner, attr, self._param_shards[i])

    def post_backward_and_reshard(self) -> None:
        if not self._is_unsharded:
            return
        try:
            with memory.no_grad():
                n_params = len(self._meta)
                if n_params > 0:
                    local_flags = [
                        1 if (self._unsharded[i] is not None and self._unsharded[i].grad is not None) else 0
                        for i in range(n_params)
                    ]
                    if self._world_size > 1:
                        mask_t = tensor(local_flags, dtype="i32", device="cpu")
                        dist.all_reduce(mask_t, op=dist.ReduceOp.MAX, group=self.process_group)
                        global_mask = [int(v) for v in mask_t.tolist()]
                    else:
                        global_mask = local_flags
                    for i, m in enumerate(self._meta):
                        if global_mask[i] == 0:
                            continue
                        _, shape, numel, shard_len, dtype, device = m
                        full_p = self._unsharded[i]
                        shard = self._param_shards[i]
                        g = None if full_p is None else full_p.grad
                        if g is None:
                            g = zeros(shape, dtype=dtype, device=device)
                        if numel == 0:
                            g_shard = zeros([shard_len], dtype=dtype, device=device)
                        else:
                            padded_len = shard_len * self._world_size
                            g_flat = g.detach().contiguous().reshape([numel])
                            if padded_len > numel:
                                g_flat = ops.cat(
                                    [g_flat, zeros([padded_len - numel], dtype=dtype, device=device)], dim=0
                                )
                            if self._world_size == 1:
                                g_shard = g_flat
                            else:
                                g_shard = empty([shard_len], dtype=dtype, device=device)
                                dist.reduce_scatter_tensor(
                                    g_shard, g_flat, op=dist.ReduceOp.AVG, group=self.process_group
                                )
                        shard.grad = g_shard if shard.grad is None else (shard.grad + g_shard)
        finally:
            self._reshard_params()

    def full_state_dict(self) -> dict[str, Tensor]:
        state = {m[0]: self._gather_param(i) for i, m in enumerate(self._meta)}
        for bname, buf in self._module.named_buffers():
            state[bname] = buf.detach().clone()
        return state

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        freshly_unsharded = not self._is_unsharded
        if freshly_unsharded:
            self._unshard_params()
        try:
            out = self._module(*args, **kwargs)
        except Exception:
            if self.sharding_strategy == ShardingStrategy.FULL_SHARD and freshly_unsharded:
                self._reshard_params()
            raise
        if self._require_backward_grad_sync and memory.is_grad_enabled():
            ref = weakref.ref(self)

            def _on_bwd(_g: Tensor) -> None:
                fsdp = ref()
                if fsdp is not None:
                    autograd_fn.queue_post_backward_callback(fsdp.post_backward_and_reshard)

            if isinstance(out, Tensor) and out.requires_grad:
                out.register_hook(_on_bwd)
            elif isinstance(out, (tuple, list)):
                for item in out:
                    if isinstance(item, Tensor) and item.requires_grad:
                        item.register_hook(_on_bwd)
        elif not memory.is_grad_enabled() and freshly_unsharded:
            self._reshard_params()
        return out


__all__ = ["ShardingStrategy", "FullyShardedDataParallel"]
