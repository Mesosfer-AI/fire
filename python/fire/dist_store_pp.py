"""Wave 14 distributed stores, extended/object collectives, interleaved/ZB pipelines, FSDP2 & DTensor."""
from __future__ import annotations

import base64, ctypes, json, math, sys, weakref
from ctypes import byref, c_int32, c_uint16, c_uint64
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Sequence

from . import _ffi, autograd_fn, distributed as dist, distributed_adv as dadv, memory, ops
from ._dist_fsdp import _resolve_owner
from ._dist_fsdp_pipe import PipelineStage, PipelineStepOutput, _split_microbatches
from .nn import Module
from .tensor import Tensor, empty, ones, tensor as make_tensor, zeros

_I64_MIN: int = -(1 << 63)
_OBJ_TAGS: frozenset[str] = frozenset({"__b__", "__f__", "__tu__", "__d__", "__t__"})

def _timeout_ms(timeout: timedelta | float | int | None, default_ms: int = 300_000) -> int:
    if timeout is None: return default_ms
    sec = timeout.total_seconds() if isinstance(timeout, timedelta) else float(timeout)
    if not math.isfinite(sec) or sec < 0: raise _ffi.FireError(f"timeout must be finite and >= 0, got {timeout!r}", code="INVALID_ARGUMENT")
    return max(1, int(round(sec * 1000.0))) if sec > 0 else 0

def _read_blob(blob_handle: int) -> bytes:
    h, lib = _ffi.check_handle(blob_handle), _ffi.get_lib()
    try:
        n = _ffi.check_nonneg(lib.fire_blob_len(h))
        if n == 0: return b""
        buf = ctypes.create_string_buffer(n)
        _ffi.check_status(lib.fire_blob_copy(h, buf, n))
        return buf.raw
    finally:
        lib.fire_blob_free(h)

def _wrap_opt_handles(handles: Sequence[int]) -> list[Tensor | None]:
    raw, out = [int(h) for h in handles], []
    try:
        for h in raw: out.append(None if h == 0 else Tensor._from_handle(h))
        return out
    except BaseException:
        lib = _ffi.get_lib()
        for rem in raw[len(out):]:
            if rem:
                try: lib.fire_tensor_free(rem)
                except Exception: pass
        raise

def _free_handle(obj: Any, fn_name: str, _ffi_mod: Any = _ffi, _is_fin: Callable[[], bool] = sys.is_finalizing) -> None:
    if _is_fin(): return
    try: h = object.__getattribute__(obj, "_handle")
    except AttributeError: return
    if h:
        object.__setattr__(obj, "_handle", 0)
        try: getattr(_ffi_mod.get_lib(), fn_name)(h)
        except Exception: pass
# --- 1. Native Coordination Stores ---
class Store:
    """Base key-value coordination store backed by native `fire_w14_store_*` FFI."""
    __slots__ = ("_handle",)
    def __init__(self, handle: int) -> None: self._handle = _ffi.check_handle(handle)
    def __del__(self, _free: Callable[[Any, str], None] = _free_handle) -> None: _free(self, "fire_w14_store_free")
    @property
    def handle(self) -> int: return self._handle
    def set(self, key: str, value: bytes | bytearray | memoryview | str) -> None:
        vb = value.encode("utf-8") if isinstance(value, str) else bytes(value)
        _ffi.check_status(_ffi.get_lib().fire_w14_store_set(self._handle, str(key).encode("utf-8"), vb or None, len(vb)))
    def get(self, key: str) -> bytes: return _read_blob(_ffi.get_lib().fire_w14_store_get(self._handle, str(key).encode("utf-8")))
    def try_get(self, key: str) -> bytes | None:
        found = c_int32(-1)
        bh = int(_ffi.get_lib().fire_w14_store_try_get(self._handle, str(key).encode("utf-8"), byref(found)))
        if found.value < 0: _ffi.raise_last_error("fire_w14_store_try_get failed")
        return None if found.value == 0 else _read_blob(bh)
    def add(self, key: str, amount: int) -> int:
        res = int(_ffi.get_lib().fire_w14_store_add(self._handle, str(key).encode("utf-8"), int(amount)))
        if res == _I64_MIN and _ffi.last_error()[1]: _ffi.raise_last_error()
        return res
    def check(self, keys: Sequence[str]) -> bool: return bool(_ffi.check_nonneg(_ffi.get_lib().fire_w14_store_check(self._handle, json.dumps([str(k) for k in keys]).encode("utf-8"))))
    def wait(self, keys: Sequence[str], timeout: timedelta | float | int | None = None) -> None: _ffi.check_status(_ffi.get_lib().fire_w14_store_wait(self._handle, json.dumps([str(k) for k in keys]).encode("utf-8"), _timeout_ms(timeout)))
    def delete_key(self, key: str) -> bool: return bool(_ffi.check_nonneg(_ffi.get_lib().fire_w14_store_delete_key(self._handle, str(key).encode("utf-8"))))
    def num_keys(self) -> int: return _ffi.check_nonneg(_ffi.get_lib().fire_w14_store_num_keys(self._handle))
class InMemoryStore(Store):
    def __init__(self, timeout: timedelta | float | int | None = None) -> None:
        lib = _ffi.get_lib()
        super().__init__(lib.fire_w14_store_in_memory_new() if timeout is None else lib.fire_w14_store_in_memory_with_timeout_new(_timeout_ms(timeout)))
class FileStore(Store):
    def __init__(self, file_name: str | Path, world_size: int = -1) -> None:
        self.file_name, self.world_size = str(file_name), int(world_size)
        super().__init__(_ffi.get_lib().fire_w14_store_file_new(str(Path(file_name)).encode("utf-8"), self.world_size))
class TCPStore(Store):
    def __init__(self, host_name: str, port: int, world_size: int | None = None, is_master: bool = False, timeout: timedelta | float | int | None = None, wait_for_workers: bool = False) -> None:
        p = int(port)
        if p < 0 or p > 65535: raise _ffi.FireError(f"TCPStore port must be in [0, 65535], got {p}", code="INVALID_ARGUMENT")
        out_port, ms = c_uint16(0), (0 if timeout is None else _timeout_ms(timeout))
        super().__init__(_ffi.get_lib().fire_w14_store_tcp_new(str(host_name).encode("utf-8"), p, int(bool(is_master)), ms, byref(out_port)))
        self.host, self.port, self.world_size, self.is_master = str(host_name), int(out_port.value), world_size, bool(is_master)
        if wait_for_workers and world_size is not None and int(world_size) > 1:
            if self.add("__fire_tcp_workers__", 1) >= int(world_size): self.set("__fire_tcp_ready__", b"1")
            self.wait(["__fire_tcp_ready__"], timeout=timeout)
class PrefixStore(Store):
    def __init__(self, prefix: str, store: Store) -> None:
        if not isinstance(store, Store): raise _ffi.FireError(f"PrefixStore expects a Store, got {type(store).__name__}", code="INVALID_ARGUMENT")
        self.prefix, self._underlying = str(prefix), store
        super().__init__(_ffi.get_lib().fire_w14_store_prefix_new(self.prefix.encode("utf-8"), store.handle))

# --- 2. Extended Collectives & Pickle-FREE Object Collectives ---
def reduce(tensor: Tensor, dst: int, op: dist.ReduceOp | int | str = dist.ReduceOp.SUM, group: dist.ProcessGroup | None = None, async_op: bool = False) -> dist.Work | None:
    pg, op_code, d = dist._require_group(group), dist._parse_reduce_op(op), _ffi.check_size_t(dst, "dst")
    res = Tensor._from_handle(_ffi.get_lib().fire_w14_dist_reduce(pg.handle, tensor.handle, d, op_code))
    if pg.rank == d:
        with memory.no_grad(): tensor.copy_(res)
    return dist.Work() if async_op else None
def all_reduce_coalesced(tensors: Sequence[Tensor], op: dist.ReduceOp | int | str = dist.ReduceOp.SUM, group: dist.ProcessGroup | None = None, async_op: bool = False) -> dist.Work | None:
    pg, op_code, ts = dist._require_group(group), dist._parse_reduce_op(op), list(tensors)
    if ts:
        in_arr, n = _ffi.handle_array([t.handle for t in ts])
        out_arr = (c_uint64 * n)()
        _ffi.check_status(_ffi.get_lib().fire_w14_dist_all_reduce_coalesced(pg.handle, in_arr, n, op_code, out_arr))
        outs = _ffi.wrap_handles_safe([int(out_arr[i]) for i in range(n)], Tensor._from_handle)
        with memory.no_grad():
            for dst_t, src_t in zip(ts, outs): dst_t.copy_(src_t)
    return dist.Work() if async_op else None
def _ag_coalesced_raw(pg: dist.ProcessGroup, inputs: list[Tensor]) -> list[list[Tensor]]:
    n, ws = len(inputs), pg.world_size
    if n == 0: return [[] for _ in range(ws)]
    in_arr, _ = _ffi.handle_array([t.handle for t in inputs])
    out_arr = (c_uint64 * (ws * n))()
    _ffi.check_status(_ffi.get_lib().fire_w14_dist_all_gather_coalesced(pg.handle, in_arr, n, out_arr))
    flat = _ffi.wrap_handles_safe([int(out_arr[i]) for i in range(ws * n)], Tensor._from_handle)
    return [flat[r * n : (r + 1) * n] for r in range(ws)]
def all_gather_coalesced(tensors: Sequence[Any], input_tensors: Sequence[Tensor] | None = None, group: dist.ProcessGroup | None = None, async_op: bool = False) -> Any:
    pg = dist._require_group(group)
    if input_tensors is None: return _ag_coalesced_raw(pg, list(tensors))
    gathered = _ag_coalesced_raw(pg, list(input_tensors))
    with memory.no_grad():
        for r_out, r_src in zip(tensors, gathered):
            for d_t, s_t in zip(r_out, r_src): d_t.copy_(s_t)
    return dist.Work() if async_op else None
def all_gather_into_tensor_coalesced(output_tensors: Sequence[Tensor], input_tensors: Sequence[Tensor], group: dist.ProcessGroup | None = None, async_op: bool = False) -> dist.Work | None:
    pg, outs, ins = dist._require_group(group), list(output_tensors), list(input_tensors)
    if len(outs) != len(ins): raise _ffi.FireError(f"all_gather_into_tensor_coalesced: len mismatch ({len(outs)} vs {len(ins)})", code="SHAPE_MISMATCH")
    gathered, ws = _ag_coalesced_raw(pg, ins), pg.world_size
    with memory.no_grad():
        for i, (out_t, in_t) in enumerate(zip(outs, ins)):
            parts = [gathered[r][i] for r in range(ws)]
            out_t.copy_(ops.stack(parts, dim=0) if out_t.shape == (ws, *in_t.shape) else ops.cat([p.reshape([p.numel]) for p in parts], dim=0).reshape(out_t.shape))
    return dist.Work() if async_op else None
def reduce_scatter(output: Tensor, input_list: Sequence[Tensor], op: dist.ReduceOp | int | str = dist.ReduceOp.SUM, group: dist.ProcessGroup | None = None, async_op: bool = False) -> dist.Work | None:
    pg, op_code = dist._require_group(group), dist._parse_reduce_op(op)
    arr, n = _ffi.handle_array([t.handle for t in input_list])
    res = Tensor._from_handle(_ffi.get_lib().fire_w14_dist_reduce_scatter_list(pg.handle, arr, n, op_code))
    with memory.no_grad(): output.copy_(res)
    return dist.Work() if async_op else None
def reduce_scatter_tensor_coalesced(outputs: Sequence[Tensor], inputs: Sequence[Tensor], op: dist.ReduceOp | int | str = dist.ReduceOp.SUM, group: dist.ProcessGroup | None = None, async_op: bool = False) -> dist.Work | None:
    pg, outs, ins = dist._require_group(group), list(outputs), list(inputs)
    if len(outs) != len(ins): raise _ffi.FireError(f"reduce_scatter_tensor_coalesced: len mismatch ({len(outs)} vs {len(ins)})", code="SHAPE_MISMATCH")
    ws = pg.world_size
    for out_t, in_t in zip(outs, ins):
        if in_t.numel != ws * out_t.numel: raise _ffi.FireError(f"reduce_scatter_tensor_coalesced: numel {in_t.numel} != {ws} * {out_t.numel}", code="SHAPE_MISMATCH")
        stacked = in_t.detach().contiguous().reshape([ws, *out_t.shape])
        reduce_scatter(out_t, [stacked.select(0, r).contiguous() for r in range(ws)], op=op, group=pg)
    return dist.Work() if async_op else None
def monitored_barrier(group: dist.ProcessGroup | None = None, timeout: timedelta | float | int | None = None, wait_all_ranks: bool = False) -> None:
    pg, ms = dist._require_group(group), _timeout_ms(timeout, 30_000)
    _ffi.check_status(_ffi.get_lib().fire_w14_dist_monitored_barrier(pg.handle, ms))
    if wait_all_ranks: _ffi.check_status(_ffi.get_lib().fire_w14_dist_monitored_barrier(pg.handle, ms))
def split_group(color: int | None = None, key: int = 0, group: dist.ProcessGroup | None = None) -> dist.ProcessGroup | None:
    pg, in_group = dist._require_group(group), c_int32(-1)
    h = int(_ffi.get_lib().fire_w14_dist_split_group(pg.handle, 0 if color is None else 1, 0 if color is None else int(color), int(key), byref(in_group)))
    if in_group.value < 0: _ffi.raise_last_error("fire_w14_dist_split_group failed")
    return None if in_group.value == 0 else dist.ProcessGroup(_ffi.check_handle(h))
def new_subgroups(group_size: int | None = None, group: dist.ProcessGroup | None = None) -> dist.ProcessGroup:
    pg = dist._require_group(group)
    return dist.ProcessGroup(_ffi.check_handle(_ffi.get_lib().fire_w14_dist_new_subgroups(pg.handle, pg.world_size if group_size is None else _ffi.check_size_t(group_size, "group_size"))))

def _enc_obj(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)): return obj
    if isinstance(obj, float): return {"__f__": "nan"} if math.isnan(obj) else ({"__f__": "inf" if obj > 0 else "-inf"} if math.isinf(obj) else obj)
    if isinstance(obj, (bytes, bytearray)): return {"__b__": base64.b64encode(bytes(obj)).decode("ascii")}
    if isinstance(obj, Tensor): return {"__t__": {"s": list(obj.shape), "dt": obj.dtype, "dev": obj.device, "d": None if obj.device == "meta" else base64.b64encode(obj.to_bytes()).decode("ascii")}}
    if isinstance(obj, tuple): return {"__tu__": [_enc_obj(v) for v in obj]}
    if isinstance(obj, list): return [_enc_obj(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _enc_obj(v) for k, v in obj.items()} if all(isinstance(k, str) and k not in _OBJ_TAGS for k in obj) else {"__d__": [[_enc_obj(k), _enc_obj(v)] for k, v in obj.items()]}
    raise _ffi.FireError(f"Unsupported object type '{type(obj).__name__}' (pickle disabled for security)", code="INVALID_ARGUMENT")
def _dec_obj(node: Any) -> Any:
    if node is None or isinstance(node, (bool, int, float, str)): return node
    if isinstance(node, list): return [_dec_obj(v) for v in node]
    if isinstance(node, dict) and len(node) == 1:
        if "__f__" in node: return float(node["__f__"])
        if "__b__" in node: return base64.b64decode(node["__b__"])
        if "__tu__" in node: return tuple(_dec_obj(v) for v in node["__tu__"])
        if "__d__" in node: return {_dec_obj(k): _dec_obj(v) for k, v in node["__d__"]}
        if "__t__" in node:
            info = node["__t__"]
            if info["d"] is None: return empty(info["s"], dtype=info["dt"], device="meta")
            t = Tensor.from_bytes(base64.b64decode(info["d"]), info["s"], dtype=info["dt"], device="cpu")
            return t if info["dev"] == "cpu" else t.to(info["dev"])
    return {k: _dec_obj(v) for k, v in node.items()} if isinstance(node, dict) else node
def _dumps_obj(obj: Any) -> bytes: return json.dumps(_enc_obj(obj), separators=(",", ":")).encode("utf-8")
def _loads_b64(b64_str: str) -> Any: return _dec_obj(json.loads(base64.b64decode(b64_str).decode("utf-8")))
def broadcast_object_list(object_list: list[Any], src: int = 0, group: dist.ProcessGroup | None = None, device: str | None = None) -> None:
    _ = device; pg, s = dist._require_group(group), _ffi.check_size_t(src, "src")
    p = _dumps_obj(list(object_list)) if pg.rank == s else b""
    object_list[:] = _loads_b64(_ffi.take_json_string(_ffi.get_lib().fire_w14_dist_broadcast_bytes_json(pg.handle, p or None, len(p), s))["bytes_b64"])
def all_gather_object(object_list: list[Any], obj: Any, group: dist.ProcessGroup | None = None) -> None:
    pg, p = dist._require_group(group), _dumps_obj(obj)
    object_list[:] = [_loads_b64(s) for s in _ffi.take_json_string(_ffi.get_lib().fire_w14_dist_all_gather_bytes_json(pg.handle, p or None, len(p)))["items_b64"]]
def gather_object(obj: Any, object_gather_list: list[Any] | None = None, dst: int = 0, group: dist.ProcessGroup | None = None) -> None:
    pg, d, p = dist._require_group(group), _ffi.check_size_t(dst, "dst"), _dumps_obj(obj)
    items = _ffi.take_json_string(_ffi.get_lib().fire_w14_dist_gather_bytes_json(pg.handle, p or None, len(p), d))["items_b64"]
    if items is not None and object_gather_list is not None: object_gather_list[:] = [_loads_b64(s) for s in items]
def scatter_object_list(scatter_object_output_list: list[Any], scatter_object_input_list: Sequence[Any] | None = None, src: int = 0, group: dist.ProcessGroup | None = None) -> None:
    pg, s, items_json = dist._require_group(group), _ffi.check_size_t(src, "src"), None
    if pg.rank == s:
        if scatter_object_input_list is None: raise _ffi.FireError("scatter_object_list requires input_list on src", code="INVALID_ARGUMENT")
        items_json = json.dumps([base64.b64encode(_dumps_obj(x)).decode("ascii") for x in scatter_object_input_list]).encode("utf-8")
    val = _loads_b64(_ffi.take_json_string(_ffi.get_lib().fire_w14_dist_scatter_bytes_json(pg.handle, items_json, s))["bytes_b64"])
    if scatter_object_output_list: scatter_object_output_list[0] = val
    else: scatter_object_output_list.append(val)
def send_object_list(object_list: Sequence[Any], dst: int, group: dist.ProcessGroup | None = None, device: str | None = None, tag: int = 0) -> None:
    _ = device; pg, p = dist._require_group(group), _dumps_obj(list(object_list))
    _ffi.check_status(_ffi.get_lib().fire_w14_dist_send_bytes(pg.handle, p or None, len(p), _ffi.check_size_t(dst, "dst"), int(tag)))
def recv_object_list(object_list: list[Any], src: int, group: dist.ProcessGroup | None = None, device: str | None = None, tag: int = 0) -> int:
    _ = device; pg, s = dist._require_group(group), _ffi.check_size_t(src, "src")
    object_list[:] = _loads_b64(_ffi.take_json_string(_ffi.get_lib().fire_w14_dist_recv_bytes_json(pg.handle, s, int(tag)))["bytes_b64"])
    return s

# --- 3. Interleaved 1F1B & Zero-Bubble Pipeline Schedules ---
class _InterleavedScheduleBase:
    _kind: int = 0
    def __init__(self, stages: Any, n_microbatches: int | None = None, loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None, *, group: dist.ProcessGroup | None = None) -> None:
        if isinstance(stages, int) and not isinstance(stages, bool):
            self._modules, self._pg, self.n_microbatches = [], group, int(stages)
        else:
            raw = [stages] if isinstance(stages, (PipelineStage, Module)) else list(stages)
            if not raw: raise _ffi.FireError(f"{type(self).__name__} requires >= 1 stage", code="INVALID_ARGUMENT")
            self._modules = [s.module if isinstance(s, PipelineStage) else s for s in raw]
            self._pg = group if group is not None else (raw[0].group if isinstance(raw[0], PipelineStage) else dist._current_group())
            if n_microbatches is None or int(n_microbatches) < 1: raise _ffi.FireError("n_microbatches must be >= 1", code="INVALID_ARGUMENT")
            self.n_microbatches = int(n_microbatches)
        self._loss_fn, self.last_events = loss_fn, []

    def plan(self, num_ranks: int | None = None, stages_per_rank: int | None = None, num_microbatches: int | None = None) -> dict[str, Any]:
        nr = (1 if self._pg is None else self._pg.world_size) if num_ranks is None else int(num_ranks)
        spr = max(1, len(self._modules)) if stages_per_rank is None else int(stages_per_rank)
        return _ffi.take_json_string(_ffi.get_lib().fire_w14_pp_schedule_plan_json(self._kind, nr, spr, self.n_microbatches if num_microbatches is None else int(num_microbatches)))

    def step(self, *args: Any, target: Tensor | None = None, losses: list[Any] | None = None, loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None) -> PipelineStepOutput:
        if not self._modules: raise _ffi.FireError(f"{type(self).__name__}.step requires >= 1 stage", code="INVALID_ARGUMENT")
        pg = self._pg
        rank, ws = (0, 1) if pg is None else (pg.rank, pg.world_size)
        v_cnt, n_mb, total_stages, lfn = len(self._modules), self.n_microbatches, ws * len(self._modules), loss_fn or self._loss_fn
        stage_to_v = {rank + v * ws: v for v in range(v_cnt)}
        has_first, has_last, x_in = 0 in stage_to_v, (total_stages - 1) in stage_to_v, (args[0] if args else None)
        dev = x_in.device if isinstance(x_in, Tensor) else next((p.device for m in self._modules for p in m.parameters()), "cpu")
        xs = _split_microbatches(x_in, n_mb, type(self).__name__, "input") if has_first and isinstance(x_in, Tensor) else None
        if has_first and xs is None: raise _ffi.FireError(f"{type(self).__name__}.step: first stage requires input", code="INVALID_ARGUMENT")
        ts = _split_microbatches(target, n_mb, type(self).__name__, "target") if has_last and target is not None else None
        if has_last and (ts is None or lfn is None): raise _ffi.FireError(f"{type(self).__name__}.step: last stage requires target and loss_fn", code="INVALID_ARGUMENT")
        events = self.plan(ws, v_cnt, n_mb)["ranks"][rank]["events"]
        self.last_events, local_wire, pending_sends, saved, pending_w, mb_outs, total_loss = events, {}, [], {}, {}, [None] * n_mb, 0.0
        _tag = lambda b, s, m, d: ((((1 if b else 0) << 22) | ((s & 0x3FF) << 12) | (m & 0xFFF)) << 1) | int(d)

        def _send(is_bwd: bool, sid: int, mb: int, dst_r: int, t: Tensor) -> None:
            if dst_r == rank or pg is None: local_wire[(is_bwd, sid, mb)] = t.detach(); return
            sh = list(t.shape)
            meta = make_tensor([len(sh), _ffi.parse_dtype(t.dtype), *sh, *([0] * (6 - len(sh)))], dtype="i64", device="cpu")
            pending_sends.extend((dist.isend(meta, dst_r, group=pg, tag=_tag(is_bwd, sid, mb, False)), dist.isend(t.detach().contiguous(), dst_r, group=pg, tag=_tag(is_bwd, sid, mb, True))))

        def _recv(is_bwd: bool, sid: int, mb: int, src_r: int) -> Tensor:
            if src_r == rank or pg is None: return local_wire.pop((is_bwd, sid, mb))
            mbuf = empty([8], dtype="i64", device="cpu")
            dist.irecv(mbuf, src_r, group=pg, tag=_tag(is_bwd, sid, mb, False)).wait()
            m = mbuf.tolist()
            buf = empty([int(m[2 + i]) for i in range(int(m[0]))], dtype=_ffi.CODE_TO_DTYPE[int(m[1])], device=dev)
            dist.irecv(buf, src_r, group=pg, tag=_tag(is_bwd, sid, mb, True)).wait()
            return buf

        for ev in events:
            op, mb, st = ev["op"], int(ev["mb"]), int(ev["stage"])
            v = stage_to_v[st]
            if op == "F":
                inp = xs[mb] if st == 0 else _recv(False, st - 1, mb, (st - 1) % ws).detach().requires_grad_(True)  # type: ignore[index]
                out = self._modules[v](inp)
                if st + 1 < total_stages: _send(False, st, mb, (st + 1) % ws, out)
                else: mb_outs[mb] = out.detach()
                saved[(mb, st)] = (inp, out)
            elif op == "B":
                inp, out = saved.pop((mb, st))
                if st + 1 == total_stages:
                    raw_l = lfn(out, ts[mb])  # type: ignore[misc,index]
                    if losses is not None: losses.append(raw_l.detach())
                    out_w, grad_w = raw_l / float(n_mb), None
                    total_loss += float(out_w.item())
                else: out_w, grad_w = out, _recv(True, st + 1, mb, (st + 1) % ws)
                if self._kind == 0:
                    if out_w.requires_grad: (out_w.backward() if grad_w is None else out_w.backward(grad_w))
                    if st > 0: _send(True, st, mb, (st - 1) % ws, inp.grad if inp.grad is not None else zeros(inp.shape, dtype=inp.dtype, device=inp.device))
                else:
                    seed = grad_w if grad_w is not None else ones(out_w.shape, dtype=out_w.dtype, device=out_w.device)
                    dx = autograd_fn.grad(out_w, inp, seed, retain_graph=True, allow_unused=True)[0] if (out_w.requires_grad and inp.requires_grad) else None
                    if st > 0: _send(True, st, mb, (st - 1) % ws, dx if dx is not None else zeros(inp.shape, dtype=inp.dtype, device=inp.device))
                    elif dx is not None:
                        with memory.no_grad(): inp.grad = dx.detach() if inp.grad is None else (inp.grad + dx.detach())
                    pending_w[(mb, st)] = (v, out_w, seed)
            elif op == "W":
                v_w, out_w, seed = pending_w.pop((mb, st))
                seen: set[int] = set()
                params = [p for p in self._modules[v_w].parameters() if p.requires_grad and not (p.handle in seen or seen.add(p.handle))]
                if params and out_w.requires_grad:
                    gws = autograd_fn.grad(out_w, params, seed, retain_graph=False, allow_unused=True)
                    with memory.no_grad():
                        for p, g in zip(params, gws):
                            if g is not None: p.grad = g.detach() if p.grad is None else (p.grad + g.detach())
        for w in pending_sends: w.wait()
        return PipelineStepOutput(loss=total_loss if has_last else None, outputs=[o for o in mb_outs if o is not None])

class ScheduleInterleaved1F1B(_InterleavedScheduleBase): _kind = 0
class ScheduleInterleavedZeroBubble(_InterleavedScheduleBase): _kind = 1
# --- 4. FSDP2 (`OffloadPolicy`, `CPUOffloadPolicy`, `fully_shard`) & DTensor ---
@dataclass
class OffloadPolicy: pass
@dataclass
class CPUOffloadPolicy(OffloadPolicy): pin_memory: bool = True
@dataclass
class MixedPrecisionPolicy: param_dtype: str | None = None; reduce_dtype: str | None = None
def _parse_mp_dtype(mp_policy: Any) -> int:
    if mp_policy is None: return -1
    pdt = mp_policy if isinstance(mp_policy, str) else getattr(mp_policy, "param_dtype", None)
    return -1 if pdt is None else _ffi.parse_dtype(str(pdt))
class Fsdp2Module(Module):
    """Per-parameter sharded FSDP2 wrapper backed by native `fire_w14_fsdp2_*` FFI."""
    def __init__(self, module: Module, *, mesh: Any = None, pg: dist.ProcessGroup | None = None, offload_policy: OffloadPolicy | None = None, mp_policy: Any = None) -> None:
        self._handle, self._module, self.offload_policy, self.mp_policy = 0, module, offload_policy, mp_policy
        self.process_group = pg if pg is not None else (mesh.get_group(0) if hasattr(mesh, "get_group") else dist._require_group(mesh))
        self._named, self._unsharded = list(module.named_parameters()), []
        p_arr, count = _ffi.handle_array([p.handle for _, p in self._named])
        offload = isinstance(offload_policy, CPUOffloadPolicy)
        self._handle = _ffi.check_handle(_ffi.get_lib().fire_w14_fsdp2_new(self.process_group.handle, p_arr, count, int(offload), int(bool(offload_policy.pin_memory) if offload else False), _parse_mp_dtype(mp_policy)))
    def __del__(self, _free: Callable[[Any, str], None] = _free_handle) -> None: _free(self, "fire_w14_fsdp2_free")
    @property
    def module(self) -> Module: return self._module
    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or "_module" not in self.__dict__: raise AttributeError(name)
        return getattr(self._module, name)
    def _fetch(self, fn_name: str) -> list[Tensor]:
        n = len(self._named)
        if n == 0: return []
        out_arr = (c_uint64 * n)()
        got = _ffi.check_nonneg(getattr(_ffi.get_lib(), fn_name)(self._handle, out_arr, n))
        return _ffi.wrap_handles_safe([int(out_arr[i]) for i in range(got)], Tensor._from_handle)
    def local_shards(self) -> list[Tensor]: return self._fetch("fire_w14_fsdp2_local_shards")
    def unshard(self) -> list[Tensor]:
        fulls = self._fetch("fire_w14_fsdp2_unshard_all")
        self._unsharded = fulls
        for (name, _), t in zip(self._named, fulls):
            owner, attr = _resolve_owner(self._module, name); object.__setattr__(owner, attr, t)
        return fulls
    def reshard(self) -> None: self._unsharded = []; _ffi.check_status(_ffi.get_lib().fire_w14_fsdp2_reshard_all(self._handle))
    def reduce_scatter_grads(self, grads: Sequence[Tensor | None] | None = None) -> list[Tensor | None]:
        n = len(self._named)
        if n == 0: return []
        src = [p.grad for p in (self._unsharded or [p for _, p in self._named])] if grads is None else list(grads)
        g_arr, g_n = _ffi.handle_array([0 if g is None else g.handle for g in src])
        out_arr = (c_uint64 * n)()
        _ffi.check_status(_ffi.get_lib().fire_w14_fsdp2_reduce_scatter_grads(self._handle, g_arr, g_n, out_arr))
        self._unsharded = []
        res = _wrap_opt_handles([int(out_arr[i]) for i in range(n)])
        for sh, g in zip(self.local_shards(), res):
            if g is not None: sh.grad = g
        return res
    def parameters(self) -> list[Tensor]: return self.local_shards()
    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]: return [(f"{prefix}.{n}" if prefix else n, s) for (n, _), s in zip(self._named, self.local_shards())]
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        self.unshard()
        try: out = self._module(*args, **kwargs)
        except Exception: self.reshard(); raise
        hooked = False
        if memory.is_grad_enabled():
            ref = weakref.ref(self)
            def _on_bwd(_g: Tensor) -> None:
                m = ref()
                if m is not None: autograd_fn.queue_post_backward_callback(m.reduce_scatter_grads)
            for item in (out if isinstance(out, (tuple, list)) else (out,)):
                if isinstance(item, Tensor) and item.requires_grad: item.register_hook(_on_bwd); hooked = True
        if not hooked: self.reshard()
        return out
def fully_shard(module: Module, *, mesh: Any = None, pg: dist.ProcessGroup | None = None, offload_policy: OffloadPolicy | None = None, mp_policy: Any = None) -> Fsdp2Module:
    return Fsdp2Module(module, mesh=mesh, pg=pg, offload_policy=offload_policy, mp_policy=mp_policy)
def _resolve_mesh(device_mesh: Any, pg: dist.ProcessGroup | None = None) -> dadv.DeviceMesh:
    return dadv.DeviceMesh.from_1d(dist._require_group(pg)) if device_mesh is None else (dadv.DeviceMesh.from_1d(device_mesh) if isinstance(device_mesh, dist.ProcessGroup) else device_mesh)
def distribute_tensor(tensor: Tensor, device_mesh: Any = None, placements: dadv.Placement | Sequence[dadv.Placement] | None = None, *, pg: dist.ProcessGroup | None = None) -> dadv.DTensor:
    mesh = _resolve_mesh(device_mesh, pg)
    ps = (dadv.Replicate(),) * mesh.ndim if placements is None else dadv._normalize_placements(placements, mesh.ndim)
    cur = tensor
    with memory.no_grad():
        for m_dim, pl in enumerate(ps):
            dim_pg = mesh.get_group(m_dim)
            if isinstance(pl, dadv.Replicate): cur = Tensor._from_handle(_ffi.get_lib().fire_w14_distribute_tensor(dim_pg.handle, cur.handle, 0, 0))
            elif isinstance(pl, dadv.Shard):
                ax = pl.dim + cur.ndim if pl.dim < 0 else pl.dim
                if ax < 0 or ax >= cur.ndim: raise _ffi.FireError(f"Shard dim {pl.dim} out of range for ndim {cur.ndim}", code="OUT_OF_BOUNDS")
                cur = Tensor._from_handle(_ffi.get_lib().fire_w14_distribute_tensor(dim_pg.handle, cur.handle, 1, ax))
            elif isinstance(pl, dadv.Partial): cur = dadv._replicate_to_partial(cur, pl.reduce_op, dim_pg)
            else: raise _ffi.FireError(f"Unsupported placement {pl!r}", code="INVALID_ARGUMENT")
    return dadv.DTensor(cur, mesh, ps)
def _iter_named_modules(module: Module, prefix: str = "") -> list[tuple[str, Module]]:
    out = [(prefix, module)]
    for name, child in module._iter_children(): out.extend(_iter_named_modules(child, f"{prefix}.{name}" if prefix else name))
    return out
def distribute_module(module: Module, device_mesh: Any = None, partition_fn: Callable[..., Any] | None = None, input_fn: Callable[..., Any] | None = None, output_fn: Callable[..., Any] | None = None) -> Module:
    mesh = _resolve_mesh(device_mesh)
    if partition_fn is not None:
        for name, sub in _iter_named_modules(module): partition_fn(name, sub, mesh)
    else:
        with memory.no_grad():
            for _, p in module.named_parameters(): p.copy_(distribute_tensor(p, mesh, (dadv.Replicate(),) * mesh.ndim).to_local())
    if input_fn is not None: module.register_forward_pre_hook(lambda m, inp: input_fn(m, inp, mesh))
    if output_fn is not None: module.register_forward_hook(lambda m, _inp, out: output_fn(m, out, mesh))
    return module

def attach_dist_wave14(fire_mod: Any) -> None:
    """Attaches Wave 14 stores, collectives, interleaved/ZB schedules, FSDP2, and DTensor APIs."""
    dist_mod = getattr(fire_mod, "distributed", dist)
    if not hasattr(dist_mod, "__path__"): dist_mod.__path__ = []
    for k in __all__:
        if k == "attach_dist_wave14": continue
        setattr(dist_mod, k, globals()[k])
        if hasattr(dist_mod, "__all__") and k not in dist_mod.__all__: dist_mod.__all__.append(k)
    for sub_name, names in (("pipelining", ("ScheduleInterleaved1F1B", "ScheduleInterleavedZeroBubble")), ("fsdp", ("OffloadPolicy", "CPUOffloadPolicy", "MixedPrecisionPolicy", "Fsdp2Module", "fully_shard")), ("tensor", ("distribute_tensor", "distribute_module"))):
        full_name = f"fire.distributed.{sub_name}"
        sub_mod = getattr(dist_mod, sub_name, None) or sys.modules.get(full_name) or ModuleType(full_name)
        for k in names: setattr(sub_mod, k, globals()[k])
        setattr(dist_mod, sub_name, sub_mod); sys.modules[full_name] = sub_mod

__all__ = [
    "Store", "InMemoryStore", "FileStore", "TCPStore", "PrefixStore", "reduce", "all_reduce_coalesced",
    "all_gather_coalesced", "all_gather_into_tensor_coalesced", "reduce_scatter", "reduce_scatter_tensor_coalesced",
    "monitored_barrier", "split_group", "new_subgroups", "broadcast_object_list", "all_gather_object", "gather_object",
    "scatter_object_list", "send_object_list", "recv_object_list", "ScheduleInterleaved1F1B", "ScheduleInterleavedZeroBubble",
    "OffloadPolicy", "CPUOffloadPolicy", "MixedPrecisionPolicy", "Fsdp2Module", "fully_shard",
    "distribute_tensor", "distribute_module", "attach_dist_wave14",
]
