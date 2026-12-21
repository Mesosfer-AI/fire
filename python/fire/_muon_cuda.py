"""Native CUDA FP32/Tensor-Core Muon dispatch hooks and workspace planning."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping, Sequence
from ctypes import c_float, c_uint64
import functools
import math
import os
from typing import Any

from . import _ffi

POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)

def _is_int(val: Any) -> bool: return isinstance(val, int) and not isinstance(val, bool)
def _is_f32(t: Any, f32_dt: Any) -> bool: return t.dtype == f32_dt or str(t.dtype) in ("f32", "float32", "torch.float32")
def _is_cuda(t: Any) -> bool: dev = str(t.device); return dev == "cuda" or dev.startswith("cuda:")

def _resolve_ops(fire_mod: Any) -> tuple[Any, Any, Any, Any]:
    if fire_mod is not None:
        return (fire_mod.no_grad, fire_mod.stack, fire_mod.zeros, fire_mod.empty)
    from . import autograd_ext, ops, tensor
    return (autograd_ext.no_grad, ops.stack, tensor.zeros, tensor.empty)

def _resolve_tc_level(tc_level: int | None) -> int:
    if tc_level is None:
        raw = os.environ.get("FIRE_MUON_TC", "").strip()
        if not raw: return 2
        if raw not in ("0", "1", "2"): raise ValueError(f"FIRE_MUON_TC must be 0, 1, or 2, got {raw!r}")
        return int(raw)
    if not _is_int(tc_level) or tc_level not in (0, 1, 2):
        raise ValueError(f"tc_level must be 0, 1, or 2, got {tc_level!r}")
    return int(tc_level)

def muon_workspace_plan(
    batch: int, rows: int, cols: int, chunk: int, *, compact: bool = False, tc_level: int = 0,
) -> tuple[int, int]:
    """Returns `(tile_batch, capacity_f32_elems)` for native CUDA Muon workspace."""
    if not _is_int(batch) or batch <= 0: raise ValueError(f"Muon batch must be > 0, got {batch!r}")
    if not (_is_int(rows) and _is_int(cols) and rows >= 32 and cols >= 32 and rows % 32 == 0 and cols % 32 == 0):
        raise ValueError(f"Muon rows/cols must be multiples of 32 >= 32, got ({rows!r}, {cols!r})")
    if not _is_int(chunk) or chunk < 1: raise ValueError(f"Muon chunk must be >= 1, got {chunk!r}")
    if not _is_int(tc_level) or tc_level not in (0, 1, 2): raise ValueError(f"tc_level must be 0, 1, or 2, got {tc_level!r}")
    d, l = min(rows, cols), max(rows, cols)
    if compact and chunk > 1 and l < 3 * d:
        raise ValueError("Compact chunked Muon requires max(rows, cols) >= 3 * min(rows, cols)")
    ext_mult = 1 if compact else (4 if chunk > 1 else 2)
    stride = 2 * rows * cols + ext_mult * d * d + l + 1
    budget = (82 if compact else 56) * 1024 * 1024
    if tc_level > 0:
        fp16_f32_per_mat = (rows * cols + (2 if tc_level == 2 and chunk > 1 else 1) * d * d) // 2
        tile = min(batch, max(1, budget // (4 * (stride + fp16_f32_per_mat))))
        tc_cap = lambda t: t * (stride - 1 + fp16_f32_per_mat) + ((t + 7) // 8) * 8
        cap = tc_cap(tile)
        if tile > 1 and 4 * cap > budget:
            tile -= 1
            cap = tc_cap(tile)
        return (tile, cap)
    tile = min(batch, max(1, budget // (4 * stride)))
    return (tile, tile * stride)

def _is_eligible_group(group: Any, f32_dt: Any) -> bool:
    if not isinstance(group, MutableMapping) or group.get("kind") != "muon": return False
    params = group.get("params") or ()
    b = len(params)
    if not (0 < b <= 64): return False
    p0 = params[0]
    shape = tuple(getattr(p0, "shape", ()))
    if len(shape) != 2: return False
    r, c = int(shape[0]), int(shape[1])
    if not (r >= 32 and c >= 32 and r % 32 == 0 and c % 32 == 0 and b * r * c < 2**31 and _is_cuda(p0)):
        return False
    dev = str(p0.device)
    return all(tuple(getattr(p, "shape", ())) == (r, c) and _is_f32(p, f32_dt) and str(p.device) == dev for p in params)


class _MuonCudaEngine:
    """Manages persistent stacked Muon weights/moments and native CUDA kernel dispatch."""

    def __init__(
        self, fire_mod: Any, ffi: Any, native: Any, opt: Any, groups: list[dict[str, Any]],
        f32_dt: Any, mode: str, tc_level: int, coeffs: Sequence[Sequence[float]],
        grad_scale_getter: Callable[[], float] | None, orig_reduce: Callable[..., Any],
    ) -> None:
        self.grad_scale, self.grad_scale_getter = 1.0, grad_scale_getter
        self.tc_level, self.mode = tc_level, mode
        self._ffi, self._native, self._f32_dt, self._orig_reduce = ffi, native, f32_dt, orig_reduce
        self._no_grad, self._stack, self._zeros, self._empty = _resolve_ops(fire_mod)
        self._coeff_rows = tuple(tuple(float(v) for v in row) for row in coeffs)
        if not self._coeff_rows or any(len(row) != 3 for row in self._coeff_rows):
            raise ValueError("Muon polynomial coeffs must be a non-empty sequence of 3-float tuples")
        self._coeff_buf = (c_float * (3 * len(self._coeff_rows)))(*(v for row in self._coeff_rows for v in row))
        self._groups: dict[int, dict[str, Any]] = {}
        self._work_caps: dict[str, int] = {}
        self._workspaces: dict[str, Any] = {}
        self._persist_work = os.environ.get("FIRE_MUON_PERSIST_WORK", "").strip() == "1"

        from . import nn_utils_ext

        param_ids: set[int] = set()
        layouts: list[list[int]] = []
        opt_state = getattr(opt, "state", None)
        has_state = isinstance(opt_state, MutableMapping)
        compact_allowed = os.environ.get("FIRE_MUON_COMPACT") != "0"

        with self._no_grad():
            for group in groups:
                params = list(group["params"])
                p0 = params[0]
                r, c = int(p0.shape[0]), int(p0.shape[1])
                d, l, b, dev = min(r, c), max(r, c), len(params), str(p0.device)
                chunk = 3 if (mode == "gram" and l >= 2 * d) else 1
                compact = (chunk == 1 or l >= 3 * d) and compact_allowed
                tile, needed = muon_workspace_plan(b, r, c, chunk, compact=compact, tc_level=tc_level)
                self._work_caps[dev] = max(self._work_caps.get(dev, 0), needed)

                weights = self._stack(params)
                for i, p in enumerate(params):
                    nn_utils_ext._swap_data(p, weights.select(0, i), p.requires_grad, "Muon")
                mom = self._zeros((b, r, c), device=dev, dtype=f32_dt)
                var = self._zeros((b, r, 1) if r >= c else (b, 1, c), device=dev, dtype=f32_dt)
                if has_state:
                    st = opt_state[p0] if p0 in opt_state else opt_state.setdefault(p0, {})
                    if isinstance(st, MutableMapping):
                        self._sync_buffer(st, "momentum_buffer", mom, dev)
                        self._sync_buffer(st, "second_momentum_buffer", var, dev)

                self._groups[id(p0)] = {
                    "p0": p0, "params": params, "weights": weights, "mom": mom, "var": var,
                    "shape": (r, c), "dev": dev, "chunk": chunk, "tile": tile, "compact": compact,
                }
                param_ids.update(id(p) for p in params)
                layouts.append([b, r, c, chunk, tile])

        self.stats: dict[str, Any] = {
            "enabled": True, "param_ids": param_ids, "mode": mode, "tc": tc_level > 0, "tc_level": tc_level,
            "compact": any(e["compact"] for e in self._groups.values()), "calls": 0, "gram_calls": 0,
            "fallbacks": 0, "layouts": layouts, "workspace_bytes": sum(cap * 4 for cap in self._work_caps.values()),
        }

    def release_workspace(self) -> None:
        """Releases any lazily cached persistent per-device Muon workspaces."""
        self._workspaces.clear()

    def _sync_buffer(self, state: MutableMapping[str, Any], key: str, buf: Any, dev: str, *, zero_missing: bool = False) -> None:
        existing = state.get(key)
        if existing is not None and existing is not buf and tuple(existing.shape) == tuple(buf.shape):
            src = existing.detach() if hasattr(existing, "detach") else existing
            if str(src.device) != dev or not _is_f32(src, self._f32_dt):
                src = src.to(device=dev, dtype=self._f32_dt)
            buf.copy_(src)
        elif existing is None and zero_missing and hasattr(buf, "zero_"):
            buf.zero_()
        state[key] = buf

    def sync_state_from_optimizer(self, opt: Any) -> None:
        """Copies restored optimizer momentum buffers into persistent GPU buffers after load_state_dict."""
        opt_state = getattr(opt, "state", None)
        if not isinstance(opt_state, MutableMapping): return
        with self._no_grad():
            for entry in self._groups.values():
                p0 = entry["p0"]
                st = opt_state[p0] if p0 in opt_state else opt_state.setdefault(p0, {})
                if isinstance(st, MutableMapping):
                    self._sync_buffer(st, "momentum_buffer", entry["mom"], entry["dev"], zero_missing=True)
                    self._sync_buffer(st, "second_momentum_buffer", entry["var"], entry["dev"], zero_missing=True)

    def _current_grad_scale(self) -> float:
        gs = float(self.grad_scale_getter()) if self.grad_scale_getter is not None else float(self.grad_scale)
        if not math.isfinite(gs):
            raise _ffi.FireError(f"Muon grad_scale must be finite, got {gs!r}", code="INVALID_ARGUMENT")
        return gs

    def _run_with_scaled_deferred_grads(self, params: Sequence[Any], gs: float, fn: Callable[[], Any]) -> Any:
        if gs == 1.0: return fn()
        deferred_ids = self.stats["param_ids"]
        saved: list[tuple[Any, Any]] = []
        try:
            with self._no_grad():
                for p in params:
                    g = p.grad
                    if id(p) in deferred_ids and g is not None and _is_f32(g, self._f32_dt) and _is_cuda(g):
                        saved.append((p, g))
                        p.grad = g * gs
            return fn()
        finally:
            for p, g in saved: p.grad = g

    def reduce(self, group: dict[str, Any], world_size: int, orig_reduce: Callable[..., Any]) -> Any:
        params = group.get("params") or ()
        entry = self._groups.get(id(params[0])) if params else None
        if world_size == 1 and entry is not None and len(params) == len(entry["params"]):
            r, c = entry["shape"]
            dev = entry["dev"]
            if all(
                p is ep and p.grad is not None and tuple(p.grad.shape) == (r, c)
                and _is_f32(p.grad, self._f32_dt) and str(p.grad.device) == dev
                for p, ep in zip(params, entry["params"])
            ):
                return {"_fire_muon_fast": True, "grads": [g if g.is_contiguous() else g.contiguous() for g in (p.grad for p in params)]}
        if entry is not None:
            self.stats["fallbacks"] += 1
            return self._run_with_scaled_deferred_grads(params, self._current_grad_scale(), lambda: orig_reduce(group, world_size))
        return orig_reduce(group, world_size)

    def _fallback_compute(
        self, group: dict[str, Any], params: list[Any], gather_list: Any, rank: int,
        gs: float, orig_reduce: Callable[..., Any], orig_compute: Callable[..., Any],
    ) -> Any:
        self.stats["fallbacks"] += 1
        return self._run_with_scaled_deferred_grads(
            params, gs, lambda: orig_compute(group, orig_reduce(group, 1), gather_list, rank),
        )

    def compute(
        self, group: dict[str, Any], info: Any, gather_list: Any, rank: int,
        orig_compute: Callable[..., Any], orig_reduce: Callable[..., Any] | None = None,
    ) -> Any:
        if not (isinstance(info, dict) and info.get("_fire_muon_fast")):
            return orig_compute(group, info, gather_list, rank)
        params = list(group["params"])
        gs = self._current_grad_scale()
        if rank != 0:
            return self._fallback_compute(group, params, gather_list, rank, gs, orig_reduce or self._orig_reduce, orig_compute)
        entry = self._groups[id(params[0])]
        r, c = entry["shape"]
        b, grads = len(params), info["grads"]
        steps = int(group.get("ns_steps", len(self._coeff_rows)))
        if not (1 <= steps <= len(self._coeff_rows)):
            raise ValueError(f"Muon ns_steps must be in 1..={len(self._coeff_rows)}, got {steps}")

        eff_lr = float(group["lr"]) * (max(1.0, r / c) ** 0.5)
        mode_flags = (int(entry["compact"]) << 2) | int(self.tc_level)
        eff_chunk, tile = min(entry["chunk"], steps), entry["tile"]
        weights, mom, var, dev = entry["weights"], entry["mom"], entry["var"], entry["dev"]
        raw_p = os.environ.get("FIRE_MUON_PERSIST_WORK")
        persist = self._persist_work if raw_p is None else raw_p.strip() == "1"
        work = self._workspaces.get(dev) if persist else (self._workspaces.pop(dev, None), None)[1]
        if work is None:
            with self._no_grad():
                work = self._empty((self._work_caps[dev],), device=dev, dtype=self._f32_dt)
            if persist: self._workspaces[dev] = work
        momentum, beta2, weight_decay = float(group["momentum"]), float(group["beta2"]), float(group["weight_decay"])

        for start in range(0, b, tile):
            part = grads[start : start + tile]
            grad_arr = (c_uint64 * len(part))(*(g._handle for g in part))
            status = self._ffi.check_nonneg(self._native(
                weights._handle, mom._handle, var._handle, work._handle, grad_arr,
                len(part), start, r, c, momentum, beta2, eff_lr, weight_decay,
                self._coeff_buf, steps, eff_chunk, mode_flags, gs,
            ))
            if status == 0:
                if start > 0:
                    raise _ffi.FireError("Partial native Muon tile fallback is unsupported", code="BACKEND_ERROR")
                return self._fallback_compute(group, params, gather_list, rank, gs, orig_reduce or self._orig_reduce, orig_compute)
            if status != 1:
                raise _ffi.FireError(f"Unexpected native Muon status {status}", code="BACKEND_ERROR")

        self.stats["calls"] += 1
        self.stats["gram_calls"] += int(eff_chunk > 1)
        return None


def install_multi_muon(
    opt_or_fire: Any = None, opt: Any = None, mode: str = "gram", *,
    tc_level: int | None = None, coeffs: Sequence[Sequence[float]] | None = None,
    grad_scale_getter: Callable[[], float] | None = None, return_engine: bool = False,
) -> Any:
    """Installs native CUDA FP32/TC Muon hooks onto an optimizer exposing `_reduce_muon`/`_compute_muon`."""
    if isinstance(opt, str): fire_mod, target_opt, mode = None, opt_or_fire, opt
    elif opt is not None: fire_mod, target_opt = opt_or_fire, opt
    elif opt_or_fire is not None: fire_mod, target_opt = None, opt_or_fire
    else: raise _ffi.FireError("install_multi_muon requires an optimizer instance", code="INVALID_ARGUMENT")
    if mode not in ("gram", "native"): raise ValueError(f"Muon mode must be 'gram' or 'native', got {mode!r}")
    resolved_tc = _resolve_tc_level(tc_level)
    ffi = fire_mod._ffi if fire_mod is not None else _ffi
    f32_dt = getattr(fire_mod, "float32", "f32") if fire_mod is not None else "f32"
    empty_stats: dict[str, Any] = {
        "enabled": False, "param_ids": set(), "mode": mode, "tc": False, "tc_level": 0,
        "compact": False, "calls": 0, "gram_calls": 0, "fallbacks": 0, "layouts": [], "workspace_bytes": 0,
    }
    native = getattr(ffi.get_lib(), "fire_muon_f32_cuda_step", None)
    orig_reduce = getattr(target_opt, "_reduce_muon", None)
    orig_compute = getattr(target_opt, "_compute_muon", None)
    eligible_groups = [g for g in getattr(target_opt, "param_groups", ()) if _is_eligible_group(g, f32_dt)]
    if native is None or not callable(orig_reduce) or not callable(orig_compute) or not eligible_groups:
        return None if return_engine else empty_stats

    engine = _MuonCudaEngine(
        fire_mod, ffi, native, target_opt, eligible_groups, f32_dt, mode, resolved_tc,
        POLAR_EXPRESS_COEFFS if coeffs is None else coeffs, grad_scale_getter, orig_reduce,
    )
    if grad_scale_getter is not None:
        reg = getattr(target_opt, "_fire_deferred_param_ids", None)
        target_opt._fire_deferred_param_ids = (set(reg) if reg is not None else set()) | set(engine.stats["param_ids"])
    target_opt._reduce_muon = lambda group, world_size: engine.reduce(group, world_size, orig_reduce)
    target_opt._compute_muon = lambda group, info, gather_list, rank: engine.compute(group, info, gather_list, rank, orig_compute, orig_reduce)
    orig_load = getattr(target_opt, "load_state_dict", None)
    if callable(orig_load):
        @functools.wraps(orig_load)
        def wrapped_load_state_dict(*args: Any, **kwargs: Any) -> Any:
            res = orig_load(*args, **kwargs)
            engine.sync_state_from_optimizer(target_opt)
            return res
        target_opt.load_state_dict = wrapped_load_state_dict
    return engine if return_engine else engine.stats


__all__ = ["POLAR_EXPRESS_COEFFS", "muon_workspace_plan", "install_multi_muon"]
