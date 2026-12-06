"""Pipeline Parallelism (`PipelineStage`, `ScheduleGPipe`, `Schedule1F1B`), `SyncBatchNorm`, and Sharded Checkpoints."""

from __future__ import annotations

from collections import deque
from ctypes import c_char_p
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable, Mapping

from . import _ffi, distributed as dist
from .nn import Module
from .tensor import Tensor, empty, ones, tensor, zeros


def _send_tensor_with_meta(t: Tensor, dst: int, pg: dist.ProcessGroup) -> None:
    sh = list(t.shape)
    if len(sh) > 6:
        raise _ffi.FireError(f"Pipeline activation rank {len(sh)} > 6 unsupported", code="INVALID_ARGUMENT")
    meta = [len(sh), _ffi.parse_dtype(t.dtype), *sh, *([0] * (6 - len(sh)))]
    dist.send(tensor(meta, dtype="i64", device="cpu"), dst, group=pg)
    dist.send(t.detach().contiguous(), dst, group=pg)


def _recv_tensor_with_meta(src: int, pg: dist.ProcessGroup, device: str) -> Tensor:
    meta_t = empty([8], dtype="i64", device="cpu")
    dist.recv(meta_t, src, group=pg)
    meta = meta_t.tolist()
    ndim, dt_code = int(meta[0]), int(meta[1])
    shape = [int(meta[2 + i]) for i in range(ndim)]
    buf = empty(shape, dtype=_ffi.CODE_TO_DTYPE[dt_code], device=device)
    dist.recv(buf, src, group=pg)
    return buf


class PipelineStage:
    """Single stage in a `num_stages` pipeline partition bound to a `ProcessGroup`."""

    def __init__(
        self, stage_index: int, num_stages: int, module: Module, group: dist.ProcessGroup | None = None
    ) -> None:
        pg = dist._require_group(group)
        if int(num_stages) < 1 or int(stage_index) < 0 or int(stage_index) >= int(num_stages):
            raise _ffi.FireError(f"Invalid PipelineStage({stage_index}/{num_stages})", code="INVALID_ARGUMENT")
        if pg.world_size != int(num_stages) or pg.rank != int(stage_index):
            raise _ffi.FireError(
                f"PipelineStage pg (rank={pg.rank}, ws={pg.world_size}) != ({stage_index}/{num_stages})",
                code="INVALID_ARGUMENT",
            )
        self.stage_index: int = int(stage_index)
        self.num_stages: int = int(num_stages)
        self.module: Module = module
        self.group: dist.ProcessGroup = pg

    @property
    def is_first(self) -> bool: return self.stage_index == 0
    @property
    def is_last(self) -> bool: return self.stage_index + 1 == self.num_stages


@dataclass
class PipelineStepOutput:
    """Summary returned by `ScheduleGPipe.step` and `Schedule1F1B.step`."""

    loss: float | None
    outputs: list[Tensor]


def _split_microbatches(t: Tensor, m: int, op: str, role: str) -> list[Tensor]:
    if t.ndim == 0 or t.shape[0] < m:
        bsz = 0 if t.ndim == 0 else t.shape[0]
        raise _ffi.FireError(f"{op}: {role} batch_size ({bsz}) must be >= n_microbatches ({m})", code="INVALID_ARGUMENT")
    base, rem = divmod(t.shape[0], m)
    return list(t.split([base + (1 if i < rem else 0) for i in range(m)], dim=0))


def _validate_and_split(
    stage: PipelineStage,
    x_in: Tensor | None,
    tgt: Tensor | None,
    lfn: Callable[[Tensor, Tensor], Tensor] | None,
    m: int,
    op: str,
) -> tuple[list[Tensor | None], list[Tensor | None]]:
    if stage.is_first:
        if x_in is None:
            raise _ffi.FireError(f"{op}: first stage requires input tensor x", code="INVALID_ARGUMENT")
        xs: list[Tensor | None] = list(_split_microbatches(x_in, m, op, "input"))
    else:
        xs = [None] * m
    if stage.is_last:
        if tgt is None:
            raise _ffi.FireError(f"{op}: last stage requires target tensor", code="INVALID_ARGUMENT")
        if lfn is None:
            raise _ffi.FireError(f"{op}: last stage requires loss_fn", code="INVALID_ARGUMENT")
        ts: list[Tensor | None] = list(_split_microbatches(tgt, m, op, "target"))
    else:
        ts = [None] * m
    return (xs, ts)


def _extract_grad_in(inp: Tensor) -> Tensor:
    return inp.grad if inp.grad is not None else zeros(inp.shape, dtype=inp.dtype, device=inp.device)


def _send_fwd_recv_bwd(stage: PipelineStage, out_fwd: Tensor, out_bwd_ref: Tensor) -> Tensor:
    nxt = stage.stage_index + 1
    g_out = empty(out_bwd_ref.shape, dtype=out_bwd_ref.dtype, device=out_bwd_ref.device)
    if stage.stage_index % 2 == 0:
        _send_tensor_with_meta(out_fwd, nxt, stage.group)
        dist.recv(g_out, nxt, group=stage.group)
    else:
        dist.recv(g_out, nxt, group=stage.group)
        _send_tensor_with_meta(out_fwd, nxt, stage.group)
    return g_out


def _send_bwd_recv_fwd(stage: PipelineStage, grad_bwd: Tensor, device: str) -> Tensor:
    prev = stage.stage_index - 1
    if stage.stage_index % 2 == 0:
        dist.send(grad_bwd.detach().contiguous(), prev, group=stage.group)
        return _recv_tensor_with_meta(prev, stage.group, device).detach().requires_grad_(True)
    nxt_in = _recv_tensor_with_meta(prev, stage.group, device).detach().requires_grad_(True)
    dist.send(grad_bwd.detach().contiguous(), prev, group=stage.group)
    return nxt_in


def _stage_fwd(
    stage: PipelineStage,
    mb_in: Tensor | None,
    mb_tgt: Tensor | None,
    loss_fn: Callable[[Tensor, Tensor], Tensor] | None,
    n_mb: int,
    device: str,
) -> tuple[Tensor, Tensor, Tensor | None]:
    if stage.is_first:
        assert mb_in is not None
        inp = mb_in.detach().requires_grad_(mb_in.requires_grad)
    else:
        inp = _recv_tensor_with_meta(stage.stage_index - 1, stage.group, device).detach().requires_grad_(True)
    out = stage.module(inp)
    if stage.is_last:
        assert loss_fn is not None and mb_tgt is not None
        return (inp, out, loss_fn(out, mb_tgt) / float(n_mb))
    _send_tensor_with_meta(out, stage.stage_index + 1, stage.group)
    return (inp, out, None)


def _stage_bwd(stage: PipelineStage, inp: Tensor, out: Tensor, loss: Tensor | None) -> None:
    if stage.is_last:
        assert loss is not None
        loss.backward()
    else:
        g_out = empty(out.shape, dtype=out.dtype, device=out.device)
        dist.recv(g_out, stage.stage_index + 1, group=stage.group)
        out.backward(g_out)
    if not stage.is_first:
        dist.send(_extract_grad_in(inp).detach().contiguous(), stage.stage_index - 1, group=stage.group)


def _infer_stage_device(stage: PipelineStage, x: Tensor | None) -> str:
    if x is not None:
        return x.device
    ps = stage.module.parameters()
    return ps[0].device if ps else "cpu"


class _PipelineScheduleBase:
    def __init__(
        self,
        stage_or_n: PipelineStage | int,
        n_microbatches: int | None = None,
        loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> None:
        if isinstance(stage_or_n, PipelineStage):
            if n_microbatches is None or int(n_microbatches) < 1:
                raise _ffi.FireError("n_microbatches must be >= 1", code="INVALID_ARGUMENT")
            self._stage: PipelineStage | None = stage_or_n
            self.n_microbatches: int = int(n_microbatches)
        else:
            if int(stage_or_n) < 1:
                raise _ffi.FireError("n_microbatches must be >= 1", code="INVALID_ARGUMENT")
            self._stage = None
            self.n_microbatches = int(stage_or_n)
        self._loss_fn = loss_fn

    def _unpack_step_args(
        self, first: Any, target: Tensor | None, loss_fn: Callable[[Tensor, Tensor], Tensor] | None, extra_x: Tensor | None
    ) -> tuple[PipelineStage, Tensor | None, Tensor | None, Callable[[Tensor, Tensor], Tensor] | None]:
        if isinstance(first, PipelineStage):
            return (first, extra_x, target, loss_fn or self._loss_fn)
        if self._stage is None:
            raise _ffi.FireError("Schedule requires a PipelineStage", code="INVALID_ARGUMENT")
        return (self._stage, first, target, loss_fn or self._loss_fn)


class ScheduleGPipe(_PipelineScheduleBase):
    """GPipe pipeline schedule: all microbatch forwards then all backwards."""

    def step(
        self,
        x_or_stage: Any = None,
        x: Tensor | None = None,
        *,
        target: Tensor | None = None,
        loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> PipelineStepOutput:
        stage, x_in, tgt, lfn = self._unpack_step_args(x_or_stage, target, loss_fn, x)
        m, dev = self.n_microbatches, _infer_stage_device(stage, x_in)
        xs, ts = _validate_and_split(stage, x_in, tgt, lfn, m, "ScheduleGPipe.step")
        saved, outs, total_loss = [], [], 0.0
        for i in range(m):
            inp, out, l_t = _stage_fwd(stage, xs[i], ts[i], lfn, m, dev)
            saved.append((inp, out, l_t))
            outs.append(out.detach())
            if l_t is not None:
                total_loss += float(l_t.item())
        for inp, out, l_t in reversed(saved):
            _stage_bwd(stage, inp, out, l_t)
        return PipelineStepOutput(loss=total_loss if stage.is_last else None, outputs=outs)


class Schedule1F1B(_PipelineScheduleBase):
    """Memory-bounded 1F1B (One-Forward-One-Backward) pipeline schedule with even/odd parity pairing."""

    def step(
        self,
        x_or_stage: Any = None,
        x: Tensor | None = None,
        *,
        target: Tensor | None = None,
        loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> PipelineStepOutput:
        stage, x_in, tgt, lfn = self._unpack_step_args(x_or_stage, target, loss_fn, x)
        m, dev = self.n_microbatches, _infer_stage_device(stage, x_in)
        xs, ts = _validate_and_split(stage, x_in, tgt, lfn, m, "Schedule1F1B.step")
        s, pg = stage.stage_index, stage.group
        num_warmup = min(stage.num_stages - 1 - s, m)
        num_remaining = m - num_warmup
        act_queue: deque[tuple[int, Tensor, Tensor]] = deque()
        outs: list[Tensor] = []
        total_loss = 0.0

        # Phase 1: Warmup forwards.
        for mb in range(num_warmup):
            if stage.is_first:
                mb_in = xs[mb]
                assert mb_in is not None
                inp = mb_in.detach().requires_grad_(mb_in.requires_grad)
            else:
                inp = _recv_tensor_with_meta(s - 1, pg, dev).detach().requires_grad_(True)
            out = stage.module(inp)
            if not stage.is_last:
                _send_tensor_with_meta(out, s + 1, pg)
            outs.append(out.detach())
            act_queue.append((mb, inp, out))

        pending_inp: Tensor | None = (
            _recv_tensor_with_meta(s - 1, pg, dev).detach().requires_grad_(True)
            if (num_remaining > 0 and not stage.is_first)
            else None
        )

        # Phase 2: 1F1B steady state using even/odd stage parity send/recv pairing.
        for i in range(num_remaining):
            mb_fwd = num_warmup + i
            is_last_steady = i + 1 == num_remaining
            if stage.is_first:
                mb_in = xs[mb_fwd]
                assert mb_in is not None
                inp_fwd = mb_in.detach().requires_grad_(mb_in.requires_grad)
            else:
                assert pending_inp is not None
                inp_fwd, pending_inp = pending_inp, None
            out_fwd = stage.module(inp_fwd)
            outs.append(out_fwd.detach())

            if stage.is_last:
                mb_tgt = ts[mb_fwd]
                assert lfn is not None and mb_tgt is not None
                loss_t = lfn(out_fwd, mb_tgt) / float(m)
                total_loss += float(loss_t.item())
                loss_t.backward()
                grad_in = None if stage.is_first else _extract_grad_in(inp_fwd)
            else:
                act_queue.append((mb_fwd, inp_fwd, out_fwd))
                _, inp_bwd, out_bwd = act_queue.popleft()
                g_out = _send_fwd_recv_bwd(stage, out_fwd, out_bwd)
                out_bwd.backward(g_out)
                grad_in = None if stage.is_first else _extract_grad_in(inp_bwd)

            if grad_in is not None:
                if is_last_steady:
                    dist.send(grad_in.detach().contiguous(), s - 1, group=pg)
                else:
                    pending_inp = _send_bwd_recv_fwd(stage, grad_in, dev)

        # Phase 3: Cooldown backwards draining remaining queued activations.
        while act_queue:
            mb_bwd, inp_bwd, out_bwd = act_queue.popleft()
            if stage.is_last:
                mb_tgt = ts[mb_bwd]
                assert lfn is not None and mb_tgt is not None
                loss_t = lfn(out_bwd, mb_tgt) / float(m)
                total_loss += float(loss_t.item())
                loss_t.backward()
            else:
                g_out = empty(out_bwd.shape, dtype=out_bwd.dtype, device=out_bwd.device)
                dist.recv(g_out, s + 1, group=pg)
                out_bwd.backward(g_out)
            if not stage.is_first:
                dist.send(_extract_grad_in(inp_bwd).detach().contiguous(), s - 1, group=pg)
        return PipelineStepOutput(loss=total_loss if stage.is_last else None, outputs=outs)


class SyncBatchNorm(Module):
    """Cross-rank synchronized BatchNorm backed by `fire_dist_sync_batch_norm_forward`."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        process_group: dist.ProcessGroup | None = None,
        *,
        device: str = "cpu",
    ) -> None:
        self.num_features, self.eps, self.momentum = int(num_features), float(eps), float(momentum)
        self.affine, self.track_running_stats = bool(affine), bool(track_running_stats)
        self.process_group: dist.ProcessGroup | None = process_group
        self.weight: Tensor | None = ones([self.num_features], device=device, requires_grad=True) if affine else None
        self.bias: Tensor | None = zeros([self.num_features], device=device, requires_grad=True) if affine else None
        self.register_buffer("running_mean", zeros([self.num_features], device=device) if track_running_stats else None)
        self.register_buffer("running_var", ones([self.num_features], device=device) if track_running_stats else None)

    @classmethod
    def from_tensors(
        cls,
        weight: Tensor | None,
        bias: Tensor | None,
        running_mean: Tensor | None = None,
        running_var: Tensor | None = None,
        *,
        eps: float = 1e-5,
        momentum: float = 0.1,
        process_group: dist.ProcessGroup | None = None,
    ) -> SyncBatchNorm:
        ref = next((t for t in (weight, bias, running_mean, running_var) if t is not None), None)
        obj = cls.__new__(cls)
        super(SyncBatchNorm, obj).__init__()
        obj.num_features = int(ref.shape[0]) if ref is not None else 0
        obj.eps, obj.momentum = float(eps), float(momentum)
        obj.affine = weight is not None or bias is not None
        obj.track_running_stats = running_mean is not None and running_var is not None
        obj.process_group = process_group
        obj.register_parameter("weight", weight)
        obj.register_parameter("bias", bias)
        obj.register_buffer("running_mean", running_mean)
        obj.register_buffer("running_var", running_var)
        return obj

    def forward(self, x: Tensor) -> Tensor:
        pg = dist._require_group(self.process_group)
        return Tensor._from_handle(
            _ffi.get_lib().fire_dist_sync_batch_norm_forward(
                pg.handle, x.handle,
                0 if self.weight is None else self.weight.handle,
                0 if self.bias is None else self.bias.handle,
                0 if self.running_mean is None else self.running_mean.handle,
                0 if self.running_var is None else self.running_var.handle,
                int(bool(self.training or not self.track_running_stats)), float(self.momentum), float(self.eps),
            )
        )


def save_sharded_checkpoint(
    dir_path: str | Path, state_dict: Mapping[str, Tensor], group: dist.ProcessGroup | None = None
) -> None:
    """Saves rank-local Safetensors shard and `metadata.json` across `group`."""
    pg = dist._require_group(group)
    items = list(state_dict.items())
    count = len(items)
    enc_names = [str(k).encode("utf-8") for k, _ in items]
    name_arr = (c_char_p * count)(*enc_names) if count > 0 else None
    h_arr, _ = _ffi.handle_array([t.handle for _, t in items])
    _ffi.check_status(
        _ffi.get_lib().fire_dist_save_sharded_checkpoint(pg.handle, os.fsencode(str(dir_path)), name_arr, h_arr, count)
    )


def load_sharded_checkpoint(
    dir_path: str | Path, group: dist.ProcessGroup | None = None, *, device: str = "cpu"
) -> dict[str, Tensor]:
    """Loads this rank's Safetensors shard from `dir_path` onto `device`."""
    pg = dist._require_group(group)
    raw = _ffi.take_json_string(
        _ffi.get_lib().fire_dist_load_sharded_checkpoint(pg.handle, os.fsencode(str(dir_path)), _ffi.parse_device(device))
    )
    return {str(k): Tensor(int(v)) for k, v in raw.items()}


def consolidate_sharded_checkpoint(
    dir_path: str | Path, output_file: str | Path, *, device: str = "cpu"
) -> dict[str, Tensor]:
    """Merges all rank shards in `dir_path` into one Safetensors file at `output_file`."""
    raw = _ffi.take_json_string(
        _ffi.get_lib().fire_dist_consolidate_sharded_checkpoint(
            os.fsencode(str(dir_path)), os.fsencode(str(output_file)), _ffi.parse_device(device)
        )
    )
    return {str(k): Tensor(int(v)) for k, v in raw.items()}


__all__ = [
    "PipelineStage", "PipelineStepOutput", "ScheduleGPipe", "Schedule1F1B",
    "SyncBatchNorm",
    "save_sharded_checkpoint", "load_sharded_checkpoint", "consolidate_sharded_checkpoint",
]
