"""Wave 13 MoE collectives, subgroup creation, batched P2P, and `init_device_mesh` (`fire.distributed`)."""

from __future__ import annotations

from ctypes import byref, c_int32, c_size_t, c_uint32, c_uint64
from itertools import product
import math
from typing import Any, Callable, Sequence

from . import _ffi, _ffi_longtail_sys as _sys_ffi
from .distributed import ProcessGroup, Work, _require_group, recv, send
from .tensor import Tensor


def _lib() -> Any:
    return _sys_ffi.get_lib()


def _check_tensor(t: Any, name: str, op: str) -> Tensor:
    if not isinstance(t, Tensor):
        raise _ffi.FireError(f"{op}: '{name}' must be a Tensor, got {type(t).__name__}", code="INVALID_ARGUMENT")
    return t


# ============================================================================
# MoE Collectives: all_to_all, all_to_all_single, gather, scatter
# ============================================================================

def all_to_all(
    output_tensor_list: Sequence[Tensor],
    input_tensor_list: Sequence[Tensor],
    group: ProcessGroup | None = None,
    async_op: bool = False,
) -> Work | None:
    """Scatters `input_tensor_list` to all ranks and gathers received chunks into `output_tensor_list`."""
    pg = _require_group(group)
    outs = tuple(_check_tensor(t, "output_tensor_list", "all_to_all") for t in output_tensor_list)
    ins = tuple(_check_tensor(t, "input_tensor_list", "all_to_all") for t in input_tensor_list)
    out_arr, n_out = _ffi.handle_array([t.handle for t in outs])
    in_arr, n_in = _ffi.handle_array([t.handle for t in ins])
    if async_op:
        wh = c_uint64(0)
        _ffi.check_status(_lib().fire_dist_all_to_all(pg.handle, out_arr, n_out, in_arr, n_in, 1, byref(wh)))
        return Work(_ffi.check_handle(int(wh.value)), (pg, outs, ins))
    _ffi.check_status(_lib().fire_dist_all_to_all(pg.handle, out_arr, n_out, in_arr, n_in, 0, None))
    return None


def all_to_all_single(
    output: Tensor,
    input: Tensor,
    output_split_sizes: Sequence[int] | None = None,
    input_split_sizes: Sequence[int] | None = None,
    group: ProcessGroup | None = None,
    async_op: bool = False,
) -> Work | None:
    """Splits `input` along dim 0, exchanges chunks across all ranks, and writes into `output`."""
    pg = _require_group(group)
    out_t = _check_tensor(output, "output", "all_to_all_single")
    in_t = _check_tensor(input, "input", "all_to_all_single")
    out_sp, out_sp_n = (None, 0) if output_split_sizes is None else _ffi.shape_array(output_split_sizes)
    in_sp, in_sp_n = (None, 0) if input_split_sizes is None else _ffi.shape_array(input_split_sizes)
    if async_op:
        wh = c_uint64(0)
        _ffi.check_status(
            _lib().fire_dist_all_to_all_single(pg.handle, out_t.handle, in_t.handle, out_sp, out_sp_n, in_sp, in_sp_n, 1, byref(wh))
        )
        return Work(_ffi.check_handle(int(wh.value)), (pg, out_t, in_t))
    _ffi.check_status(
        _lib().fire_dist_all_to_all_single(pg.handle, out_t.handle, in_t.handle, out_sp, out_sp_n, in_sp, in_sp_n, 0, None)
    )
    return None


def gather(
    tensor: Tensor,
    gather_list: Sequence[Tensor] | None = None,
    dst: int = 0,
    group: ProcessGroup | None = None,
    async_op: bool = False,
) -> Work | None:
    """Gathers `tensor` from all ranks into `gather_list` on destination rank `dst`."""
    pg = _require_group(group)
    t = _check_tensor(tensor, "tensor", "gather")
    dst_r = _ffi.check_size_t(dst, "dst")
    if gather_list is None:
        g_keep: tuple[Tensor, ...] = ()
        g_arr, g_len = None, 0
    else:
        g_keep = tuple(_check_tensor(x, "gather_list", "gather") for x in gather_list)
        g_arr, g_len = _ffi.handle_array([x.handle for x in g_keep])
    if async_op:
        wh = c_uint64(0)
        _ffi.check_status(_lib().fire_dist_gather(pg.handle, t.handle, g_arr, g_len, dst_r, 1, byref(wh)))
        return Work(_ffi.check_handle(int(wh.value)), (pg, t, g_keep))
    _ffi.check_status(_lib().fire_dist_gather(pg.handle, t.handle, g_arr, g_len, dst_r, 0, None))
    return None


def scatter(
    tensor: Tensor,
    scatter_list: Sequence[Tensor] | None = None,
    src: int = 0,
    group: ProcessGroup | None = None,
    async_op: bool = False,
) -> Work | None:
    """Scatters `scatter_list` from source rank `src` into each rank's `tensor`."""
    pg = _require_group(group)
    t = _check_tensor(tensor, "tensor", "scatter")
    src_r = _ffi.check_size_t(src, "src")
    if scatter_list is None:
        s_keep: tuple[Tensor, ...] = ()
        s_arr, s_len = None, 0
    else:
        s_keep = tuple(_check_tensor(x, "scatter_list", "scatter") for x in scatter_list)
        s_arr, s_len = _ffi.handle_array([x.handle for x in s_keep])
    if async_op:
        wh = c_uint64(0)
        _ffi.check_status(_lib().fire_dist_scatter(pg.handle, t.handle, s_arr, s_len, src_r, 1, byref(wh)))
        return Work(_ffi.check_handle(int(wh.value)), (pg, t, s_keep))
    _ffi.check_status(_lib().fire_dist_scatter(pg.handle, t.handle, s_arr, s_len, src_r, 0, None))
    return None


# ============================================================================
# Subgroups: new_group & get_process_group_ranks
# ============================================================================

def new_group(
    ranks: Sequence[int] | None = None,
    timeout: Any = None,
    backend: str | None = None,
    pg_options: Any = None,
    *,
    group: ProcessGroup | None = None,
) -> ProcessGroup | None:
    """Creates an isolated subgroup over `ranks`, returning `ProcessGroup` for members and `None` for non-members."""
    _ = (timeout, backend, pg_options)
    pg = _require_group(group)
    rank_list = list(range(pg.world_size)) if ranks is None else [_ffi.check_size_t(r, "ranks") for r in ranks]
    r_arr, r_len = _ffi.shape_array(rank_list)
    out_member = c_int32(-1)
    handle = _lib().fire_dist_new_group(pg.handle, r_arr, r_len, byref(out_member))
    member = int(out_member.value)
    if member < 0:
        _ffi.raise_last_error("fire_dist_new_group failed")
    if member == 0:
        return None
    return ProcessGroup(_ffi.check_handle(handle))


def get_process_group_ranks(group: ProcessGroup | None = None) -> list[int]:
    """Returns the global rank IDs participating in `group`."""
    pg = _require_group(group)
    ws = pg.world_size
    if ws == 0:
        return []
    buf = (c_size_t * ws)()
    got = _ffi.check_nonneg(_lib().fire_dist_global_ranks(pg.handle, buf, ws))
    return [int(buf[i]) for i in range(got)]


# ============================================================================
# Batched Point-to-Point: isend, irecv, P2POp, batch_isend_irecv
# ============================================================================

def _resolve_p2p_kind(op: Any) -> int:
    if op in (isend, send):
        return 0
    if op in (irecv, recv):
        return 1
    if isinstance(op, int) and not isinstance(op, bool) and op in (0, 1):
        return int(op)
    if isinstance(op, str):
        key = op.strip().lower()
        if key in ("send", "isend"):
            return 0
        if key in ("recv", "irecv"):
            return 1
    if callable(op):
        nm = getattr(op, "__name__", "")
        if nm in ("send", "isend"):
            return 0
        if nm in ("recv", "irecv"):
            return 1
    raise _ffi.FireError(f"P2POp expects isend/irecv (or send/recv), got {op!r}", code="INVALID_ARGUMENT")


class P2POp:
    """Descriptor for a batched point-to-point send/recv op (`torch.distributed.P2POp`)."""

    __slots__ = ("op", "tensor", "peer", "group", "tag", "_kind")

    def __init__(
        self,
        op: Callable[..., Any] | str | int,
        tensor: Tensor,
        peer: int,
        group: ProcessGroup | None = None,
        tag: int = 0,
    ) -> None:
        self._kind = _resolve_p2p_kind(op)
        self.op = op
        self.tensor = _check_tensor(tensor, "tensor", "P2POp")
        self.peer = _ffi.check_size_t(peer, "peer")
        self.group = group
        if isinstance(tag, bool) or not isinstance(tag, int) or tag < 0 or tag > 0xFFFFFFFF:
            raise _ffi.FireError(f"P2POp tag must be an int in [0, 2^32-1], got {tag!r}", code="INVALID_ARGUMENT")
        self.tag = int(tag)


def batch_isend_irecv(p2p_op_list: Sequence[P2POp]) -> list[Work]:
    """Executes a batch of point-to-point `P2POp`s deadlock-free and returns their `Work` handles."""
    ops_list = list(p2p_op_list)
    if not ops_list:
        return []
    for item in ops_list:
        if not isinstance(item, P2POp):
            raise _ffi.FireError(f"batch_isend_irecv expects P2POp items, got {type(item).__name__}", code="INVALID_ARGUMENT")
    pg = _require_group(ops_list[0].group)
    for item in ops_list[1:]:
        item_pg = _require_group(item.group)
        if item_pg.handle != pg.handle:
            raise _ffi.FireError("All P2POp entries in batch_isend_irecv must share the same ProcessGroup", code="INVALID_ARGUMENT")

    n = len(ops_list)
    kinds = (c_int32 * n)(*(op._kind for op in ops_list))
    handles = (c_uint64 * n)(*(op.tensor.handle for op in ops_list))
    peers = (c_size_t * n)(*(op.peer for op in ops_list))
    tags = (c_uint32 * n)(*(op.tag for op in ops_list))
    out_works = (c_uint64 * n)()
    got = _ffi.check_nonneg(_lib().fire_dist_batch_isend_irecv(pg.handle, kinds, handles, peers, tags, n, out_works, n))

    keep = (pg, tuple(op.tensor for op in ops_list))
    works: list[Work] = []
    try:
        for i in range(got):
            works.append(Work(_ffi.check_handle(int(out_works[i])), keep))
        return works
    except BaseException:
        raw_lib = _ffi.get_lib()
        for j in range(len(works), got):
            h = int(out_works[j])
            if h:
                try:
                    raw_lib.fire_dist_work_free(h)
                except Exception:
                    pass
        raise


def isend(tensor: Tensor, dst: int, group: ProcessGroup | None = None, tag: int = 0) -> Work:
    """Non-blocking point-to-point send matching `torch.distributed.isend`."""
    return batch_isend_irecv([P2POp(isend, tensor, dst, group=group, tag=tag)])[0]


def irecv(tensor: Tensor, src: int, group: ProcessGroup | None = None, tag: int = 0) -> Work:
    """Non-blocking point-to-point receive matching `torch.distributed.irecv`."""
    return batch_isend_irecv([P2POp(irecv, tensor, src, group=group, tag=tag)])[0]


# ============================================================================
# N-D DeviceMesh Factory: init_device_mesh
# ============================================================================

def init_device_mesh(
    device_type: str,
    mesh_shape: int | Sequence[int],
    *,
    mesh_dim_names: Sequence[str] | None = None,
    group: ProcessGroup | None = None,
) -> Any:
    """Constructs an N-D `DeviceMesh` over the active `ProcessGroup` (`torch.distributed.device_mesh.init_device_mesh`)."""
    from .distributed_adv import DeviceMesh

    dev_type = str(device_type).strip().lower()
    if not dev_type:
        raise _ffi.FireError("init_device_mesh requires a non-empty device_type", code="INVALID_ARGUMENT")
    shape = (int(mesh_shape),) if isinstance(mesh_shape, int) and not isinstance(mesh_shape, bool) else tuple(int(d) for d in mesh_shape)
    if not shape or any(d < 1 for d in shape):
        raise _ffi.FireError(f"init_device_mesh mesh_shape must contain positive ints, got {mesh_shape!r}", code="INVALID_ARGUMENT")
    names = tuple(f"dim_{i}" for i in range(len(shape))) if mesh_dim_names is None else tuple(str(n) for n in mesh_dim_names)
    if len(names) != len(shape) or len(set(names)) != len(names):
        raise _ffi.FireError(f"init_device_mesh mesh_dim_names must have {len(shape)} unique names, got {names}", code="INVALID_ARGUMENT")

    pg = _require_group(group)
    total = math.prod(shape)
    if pg.world_size != total:
        raise _ffi.FireError(
            f"init_device_mesh: mesh_shape {shape} (product {total}) does not match world_size {pg.world_size}",
            code="INVALID_ARGUMENT",
        )
    if len(shape) == 1:
        mesh = DeviceMesh([pg], mesh_dim_names=names)
        mesh.device_type = dev_type  # type: ignore[attr-defined]
        return mesh

    strides: list[int] = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]

    my_groups: list[ProcessGroup] = []
    for dim in range(len(shape)):
        other_ranges = [range(s) for i, s in enumerate(shape) if i != dim]
        other_strides = [st for i, st in enumerate(strides) if i != dim]
        found: ProcessGroup | None = None
        for coords in product(*other_ranges):
            base = sum(c * st for c, st in zip(coords, other_strides))
            dim_ranks = [base + k * strides[dim] for k in range(shape[dim])]
            sub = new_group(dim_ranks, group=pg)
            if sub is not None:
                found = sub
        if found is None:
            raise _ffi.FireError(f"init_device_mesh failed to create subgroup for mesh dim {dim}", code="BACKEND_ERROR")
        my_groups.append(found)

    mesh = DeviceMesh(my_groups, mesh_dim_names=names)
    mesh.device_type = dev_type  # type: ignore[attr-defined]
    return mesh


__all__ = [
    "all_to_all", "all_to_all_single", "gather", "scatter",
    "new_group", "get_process_group_ranks",
    "P2POp", "batch_isend_irecv", "isend", "irecv", "init_device_mesh",
]
