"""PyTorch-compatible distributed training: process groups, collectives, DDP, and ZeRO-2 MuonAdamW."""

from __future__ import annotations

from contextlib import contextmanager
from ctypes import c_uint64
from enum import IntEnum
import os
import threading
from typing import Any, Iterable, Iterator, Sequence
import weakref

from . import _ffi, _ffi_hp, autograd_fn, memory
from .nn import Module
from .optim import AdamW, Muon
from .tensor import Tensor, zeros_like


class ReduceOp(IntEnum):
    """Collective reduction operation matching `torch.distributed.ReduceOp`."""
    SUM, AVG, MIN, MAX, PRODUCT = 0, 1, 2, 3, 4

def _parse_reduce_op(op: ReduceOp | int | str) -> int:
    if isinstance(op, ReduceOp):
        return int(op.value)
    if isinstance(op, int) and not isinstance(op, bool):
        if 0 <= op <= 4:
            return int(op)
        raise _ffi.FireError(f"Unknown ReduceOp code {op}", code="INVALID_ARGUMENT")
    key = str(op).strip().lower()
    if key not in _ffi_hp.DIST_REDUCE_OP_CODES:
        raise _ffi.FireError(f"Unknown ReduceOp '{op}'", code="INVALID_ARGUMENT")
    return _ffi_hp.DIST_REDUCE_OP_CODES[key]

class _WorkFuture:
    """Future adapter matching `Work.get_future()`."""
    __slots__ = ("_work",)
    def __init__(self, work: Work) -> None: self._work = work
    def wait(self) -> None: self._work.wait()

class Work:
    """Asynchronous collective handle backed by a native Rust `WorkHandle`."""
    __slots__ = ("_handle", "_keepalive")

    def __init__(self, handle: int = 0, keepalive: tuple[Any, ...] = ()) -> None:
        self._handle, self._keepalive = int(handle), keepalive

    def wait(self) -> bool:
        if self._handle:
            _ffi.check_status(_ffi.get_lib().fire_dist_work_wait(self._handle))
        return True

    def is_completed(self) -> bool:
        if not self._handle:
            return True
        return bool(_ffi.check_nonneg(_ffi.get_lib().fire_dist_work_is_completed(self._handle)))

    def get_future(self) -> _WorkFuture: return _WorkFuture(self)

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try: _ffi.get_lib().fire_dist_work_free(h)
            except Exception: pass


class ProcessGroup:
    """Opaque handle to a native Fire `inproc` or `tcp`/`gloo` distributed process group."""

    __slots__ = ("_handle", "_rank", "_world_size")

    def __init__(self, handle: int) -> None:
        self._handle = _ffi.check_handle(handle)
        lib = _ffi.get_lib()
        self._rank = _ffi.check_nonneg(lib.fire_dist_group_rank(self._handle))
        self._world_size = _ffi.check_nonneg(lib.fire_dist_group_world_size(self._handle))

    @property
    def handle(self) -> int: return self._handle
    @property
    def rank(self) -> int: return self._rank
    @property
    def world_size(self) -> int: return self._world_size

    def destroy(self) -> None:
        h = self._handle
        if h:
            self._handle = 0
            _ffi.check_status(_ffi.get_lib().fire_dist_group_free(h))

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try: _ffi.get_lib().fire_dist_group_free(h)
            except Exception: pass


_GLOBAL_LOCK = threading.Lock()
_GLOBAL_GROUP: ProcessGroup | None = None
_THREAD_STATE = threading.local()


def _current_group() -> ProcessGroup | None:
    tg: ProcessGroup | None = getattr(_THREAD_STATE, "group", None)
    return tg if tg is not None else _GLOBAL_GROUP


def _require_group(group: ProcessGroup | None) -> ProcessGroup:
    pg = group if group is not None else _current_group()
    if pg is None:
        raise _ffi.FireError("Default process group not initialized; call init_process_group() or pass group=", code="INVALID_ARGUMENT")
    return pg


def is_available() -> bool: return True
def is_initialized() -> bool: return _current_group() is not None
def get_rank(group: ProcessGroup | None = None) -> int: return _require_group(group).rank
def get_world_size(group: ProcessGroup | None = None) -> int: return _require_group(group).world_size


def set_default_group(group: ProcessGroup | None) -> None:
    """Sets the thread-local default process group (useful for multi-threaded `inproc` workers)."""
    _THREAD_STATE.group = group


@contextmanager
def use_group(group: ProcessGroup) -> Iterator[ProcessGroup]:
    """Context manager temporarily binding `group` as the current thread's default process group."""
    prev = getattr(_THREAD_STATE, "group", None)
    _THREAD_STATE.group = group
    try:
        yield group
    finally:
        _THREAD_STATE.group = prev


def _init_group_cluster(world_size: int, fn_name: str) -> list[ProcessGroup]:
    ws = int(world_size)
    if ws < 1:
        raise _ffi.FireError(f"world_size must be >= 1, got {ws}", code="INVALID_ARGUMENT")
    out_arr = (c_uint64 * ws)()
    _ffi.check_status(getattr(_ffi.get_lib(), fn_name)(ws, out_arr))
    return [ProcessGroup(int(out_arr[i])) for i in range(ws)]

def init_inproc_groups(world_size: int) -> list[ProcessGroup]:
    """Creates a `world_size`-rank in-process distributed group cluster for multi-threaded execution."""
    return _init_group_cluster(world_size, "fire_dist_init_inproc")

def init_tcp_ephemeral_groups(world_size: int) -> list[ProcessGroup]:
    """Creates a `world_size`-rank local ephemeral TCP (`127.0.0.1:0`) distributed group cluster."""
    return _init_group_cluster(world_size, "fire_dist_init_tcp_ephemeral")


def init_process_group(
    backend: str = "gloo", init_method: str | None = None, *,
    world_size: int | None = None, rank: int | None = None,
    master_addr: str | None = None, master_port: int | None = None,
) -> ProcessGroup:
    """Initializes the default distributed process group (`gloo`/`tcp` via `env://` or single-rank `inproc`)."""
    global _GLOBAL_GROUP
    _ = init_method
    b = backend.strip().lower()
    r = int(os.environ.get("RANK", "0")) if rank is None else int(rank)
    ws = int(os.environ.get("WORLD_SIZE", "1")) if world_size is None else int(world_size)
    if ws < 1:
        raise _ffi.FireError(f"world_size must be >= 1, got {ws}", code="INVALID_ARGUMENT")
    if r < 0 or r >= ws:
        raise _ffi.FireError(f"rank must be in [0, {ws}), got {r}", code="INVALID_ARGUMENT")
    if b in ("gloo", "tcp"):
        addr = (master_addr or os.environ.get("MASTER_ADDR", "127.0.0.1")).encode("utf-8")
        port = int(os.environ.get("MASTER_PORT", "29500")) if master_port is None else int(master_port)
        if port < 0 or port > 65535:
            raise _ffi.FireError(f"master_port must be in [0, 65535], got {port}", code="INVALID_ARGUMENT")
        pg = ProcessGroup(_ffi.check_handle(_ffi.get_lib().fire_dist_init_tcp(r, ws, addr, len(addr), port)))
    elif b == "inproc":
        if ws != 1:
            raise _ffi.FireError("Use init_inproc_groups(world_size) for multi-rank inproc clusters", code="INVALID_ARGUMENT")
        pg = init_inproc_groups(1)[0]
    else:
        raise _ffi.FireError(f"Unsupported distributed backend '{backend}'", code="INVALID_ARGUMENT")
    with _GLOBAL_LOCK:
        _GLOBAL_GROUP = pg
    return pg


def destroy_process_group(group: ProcessGroup | None = None) -> None:
    """Destroys `group` (or the active default process group)."""
    global _GLOBAL_GROUP
    if group is not None:
        group.destroy()
        return
    tg: ProcessGroup | None = getattr(_THREAD_STATE, "group", None)
    if tg is not None:
        _THREAD_STATE.group = None
        tg.destroy()
        return
    with _GLOBAL_LOCK:
        pg = _GLOBAL_GROUP
        _GLOBAL_GROUP = None
    if pg is not None:
        pg.destroy()


def all_reduce(tensor: Tensor, op: ReduceOp | int | str = ReduceOp.SUM, group: ProcessGroup | None = None, async_op: bool = False) -> Work | None:
    pg, op_code = _require_group(group), _parse_reduce_op(op)
    if async_op:
        wh = _ffi.check_handle(_ffi.get_lib().fire_dist_all_reduce_async(pg.handle, tensor.handle, op_code))
        return Work(wh, (pg, tensor))
    _ffi.check_status(_ffi.get_lib().fire_dist_all_reduce(pg.handle, tensor.handle, op_code))
    return None


def broadcast(tensor: Tensor, src: int = 0, group: ProcessGroup | None = None, async_op: bool = False) -> Work | None:
    pg = _require_group(group)
    if async_op:
        wh = _ffi.check_handle(_ffi.get_lib().fire_dist_broadcast_async(pg.handle, tensor.handle, int(src)))
        return Work(wh, (pg, tensor))
    _ffi.check_status(_ffi.get_lib().fire_dist_broadcast(pg.handle, tensor.handle, int(src)))
    return None


def all_gather(tensor_list: Sequence[Tensor], tensor: Tensor, group: ProcessGroup | None = None, async_op: bool = False) -> Work | None:
    pg = _require_group(group)
    outs = tuple(tensor_list)
    arr, n = _ffi.handle_array([t.handle for t in outs])
    if async_op:
        wh = _ffi.check_handle(_ffi.get_lib().fire_dist_all_gather_async(pg.handle, arr, n, tensor.handle))
        return Work(wh, (pg, tensor, outs))
    _ffi.check_status(_ffi.get_lib().fire_dist_all_gather(pg.handle, arr, n, tensor.handle))
    return None


def all_gather_into_tensor(output_tensor: Tensor, input_tensor: Tensor, group: ProcessGroup | None = None, async_op: bool = False) -> Work | None:
    pg = _require_group(group)
    if async_op:
        wh = _ffi.check_handle(_ffi.get_lib().fire_dist_all_gather_into_tensor_async(pg.handle, output_tensor.handle, input_tensor.handle))
        return Work(wh, (pg, output_tensor, input_tensor))
    _ffi.check_status(_ffi.get_lib().fire_dist_all_gather_into_tensor(pg.handle, output_tensor.handle, input_tensor.handle))
    return None


def reduce_scatter_tensor(output: Tensor, input: Tensor, op: ReduceOp | int | str = ReduceOp.SUM, group: ProcessGroup | None = None, async_op: bool = False) -> Work | None:
    pg, op_code = _require_group(group), _parse_reduce_op(op)
    if async_op:
        wh = _ffi.check_handle(_ffi.get_lib().fire_dist_reduce_scatter_tensor_async(pg.handle, output.handle, input.handle, op_code))
        return Work(wh, (pg, output, input))
    _ffi.check_status(_ffi.get_lib().fire_dist_reduce_scatter_tensor(pg.handle, output.handle, input.handle, op_code))
    return None


def send(tensor: Tensor, dst: int, group: ProcessGroup | None = None) -> None:
    _ffi.check_status(_ffi.get_lib().fire_dist_send(_require_group(group).handle, tensor.handle, int(dst)))

def recv(tensor: Tensor, src: int, group: ProcessGroup | None = None) -> int:
    _ffi.check_status(_ffi.get_lib().fire_dist_recv(_require_group(group).handle, tensor.handle, int(src)))
    return int(src)

def barrier(group: ProcessGroup | None = None, async_op: bool = False) -> Work | None:
    pg = _require_group(group)
    if async_op:
        return Work(_ffi.check_handle(_ffi.get_lib().fire_dist_barrier_async(pg.handle)), (pg,))
    _ffi.check_status(_ffi.get_lib().fire_dist_barrier(pg.handle))
    return None


def _sync_param_grads(params: Sequence[Tensor], pg: ProcessGroup, *, clone_grad: bool = False) -> list[int]:
    """Coordinates gradient presence across ranks so partial `None` grads never deadlock."""
    if not params:
        return []
    local_mask = bytes(1 if p.grad is not None else 0 for p in params)
    mask_t = Tensor.from_bytes(local_mask, [len(params)], dtype="u8", device="cpu")
    all_reduce(mask_t, op=ReduceOp.MAX, group=pg)
    global_mask = list(mask_t.to_bytes())
    for p, any_has_grad in zip(params, global_mask):
        if not any_has_grad:
            continue
        g = p.grad
        if g is None:
            zg = zeros_like(p)
            all_reduce(zg, op=ReduceOp.AVG, group=pg)
            p.grad = zg
        elif clone_grad:
            cg = g.clone()
            all_reduce(cg, op=ReduceOp.AVG, group=pg)
            p.grad = cg
        else:
            all_reduce(g, op=ReduceOp.AVG, group=pg)
    return global_mask


def _attach_ddp_sync_hook(ddp_ref: weakref.ReferenceType[DistributedDataParallel], out: Any) -> None:
    def _on_bwd(_grad: Tensor) -> None:
        ddp = ddp_ref()
        if ddp is not None and ddp._require_backward_grad_sync:
            autograd_fn.queue_post_backward_callback(ddp.sync_gradients)

    if isinstance(out, Tensor):
        if out.requires_grad:
            out.register_hook(_on_bwd)
    elif isinstance(out, (tuple, list)):
        for item in out:
            if isinstance(item, Tensor) and item.requires_grad:
                item.register_hook(_on_bwd)


class DistributedDataParallel(Module):
    """Data-parallel module wrapper averaging gradients across ranks after backward."""

    def __init__(self, module: Module, *, process_group: ProcessGroup | None = None, broadcast_buffers: bool = True) -> None:
        self.module = module
        self.process_group = _require_group(process_group)
        self._require_backward_grad_sync = True
        with memory.no_grad():
            for p in self.module.parameters():
                broadcast(p, src=0, group=self.process_group)
            if broadcast_buffers:
                for b in self.module.buffers():
                    broadcast(b, src=0, group=self.process_group)

    def close(self) -> None:
        self._require_backward_grad_sync = False

    @contextmanager
    def no_sync(self) -> Iterator[None]:
        prev = self._require_backward_grad_sync
        self._require_backward_grad_sync = False
        try:
            yield
        finally:
            self._require_backward_grad_sync = prev

    def sync_gradients(self) -> None:
        if self.process_group.world_size <= 1:
            return
        with memory.no_grad():
            _sync_param_grads(self.module.parameters(), self.process_group)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.module(*args, **kwargs)
        if self._require_backward_grad_sync and self.process_group.world_size > 1 and memory.is_grad_enabled():
            _attach_ddp_sync_hook(weakref.ref(self), out)
        return out


class DistributedMuonAdamW:
    """ZeRO-2 owner-sharded combined PyTorch 2.14.1 `Muon` + `AdamW` distributed optimizer."""

    def __init__(
        self,
        muon_params: Iterable[Tensor] | Sequence[dict[str, Any]] = (),
        adam_params: Iterable[Tensor] = (),
        *,
        group: ProcessGroup | None = None,
        muon_lr: float = 0.02, adam_lr: float = 0.01,
        muon_weight_decay: float = 0.01, adam_weight_decay: float = 0.01,
        momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5, muon_eps: float = 1e-7,
        betas: tuple[float, float] = (0.9, 0.999), adam_eps: float = 1e-8, adjust_lr_fn: str = "original",
    ) -> None:
        raw_first = list(muon_params)
        if raw_first and isinstance(raw_first[0], dict):
            m_list: list[Tensor] = []
            a_list: list[Tensor] = []
            for g in raw_first:
                if str(g.get("kind", "adamw")).strip().lower() == "muon":
                    m_list.extend(g["params"])
                    muon_lr = float(g.get("lr", muon_lr))
                    muon_weight_decay = float(g.get("weight_decay", muon_weight_decay))
                    momentum = float(g.get("momentum", momentum))
                    ns_steps = int(g.get("ns_steps", ns_steps))
                else:
                    a_list.extend(g["params"])
                    adam_lr = float(g.get("lr", adam_lr))
                    adam_weight_decay = float(g.get("weight_decay", adam_weight_decay))
                    betas = tuple(g.get("betas", betas))  # type: ignore[assignment]
                    adam_eps = float(g.get("eps", adam_eps))
            self.muon_params, self.adam_params = m_list, a_list
        else:
            self.muon_params, self.adam_params = raw_first, list(adam_params)  # type: ignore[assignment]

        self.group: ProcessGroup | None = group if group is not None else _current_group()
        self.rank = 0 if self.group is None else self.group.rank
        self.world_size = 1 if self.group is None else self.group.world_size
        owned_muon = [p for i, p in enumerate(self.muon_params) if i % self.world_size == self.rank]
        owned_adam = [p for i, p in enumerate(self.adam_params) if i % self.world_size == self.rank]
        self._muon_opt = Muon(owned_muon, lr=muon_lr, weight_decay=muon_weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, eps=muon_eps, adjust_lr_fn=adjust_lr_fn) if owned_muon else None
        self._adam_opt = AdamW(owned_adam, lr=adam_lr, betas=betas, eps=adam_eps, weight_decay=adam_weight_decay) if owned_adam else None

    def zero_grad(self) -> None:
        for p in (*self.muon_params, *self.adam_params):
            p.zero_grad()

    def step(self) -> None:
        ws = self.world_size
        all_params = [*self.muon_params, *self.adam_params]
        with memory.no_grad():
            global_mask: list[int] | None = None
            if ws > 1 and self.group is not None and all_params:
                global_mask = _sync_param_grads(all_params, self.group, clone_grad=True)
            if self._muon_opt is not None:
                self._muon_opt.step()
            if self._adam_opt is not None:
                self._adam_opt.step()
            if ws > 1 and self.group is not None and global_mask is not None:
                n_m = len(self.muon_params)
                for i, p in enumerate(self.muon_params):
                    if global_mask[i]:
                        broadcast(p, src=i % ws, group=self.group)
                for i, p in enumerate(self.adam_params):
                    if global_mask[n_m + i]:
                        broadcast(p, src=i % ws, group=self.group)

    @property
    def state_bytes(self) -> int:
        m_bytes = 0 if self._muon_opt is None else self._muon_opt.state_bytes
        a_bytes = 0 if self._adam_opt is None else self._adam_opt.state_bytes
        return m_bytes + a_bytes


from .distributed_moe import P2POp, all_to_all, all_to_all_single, batch_isend_irecv, gather, get_process_group_ranks, init_device_mesh, irecv, isend, new_group, scatter  # noqa: E402

__all__ = [
    "ReduceOp", "Work", "ProcessGroup", "P2POp",
    "is_available", "is_initialized", "set_default_group", "use_group",
    "init_inproc_groups", "init_tcp_ephemeral_groups", "init_process_group", "destroy_process_group",
    "new_group", "get_process_group_ranks", "get_rank", "get_world_size", "init_device_mesh",
    "all_reduce", "broadcast", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor",
    "all_to_all", "all_to_all_single", "gather", "scatter",
    "send", "recv", "isend", "irecv", "batch_isend_irecv", "barrier",
    "DistributedDataParallel", "DistributedMuonAdamW",
]
