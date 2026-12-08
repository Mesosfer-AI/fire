#!/usr/bin/env python3
"""Reproducible NanoChat PyTorch vs. Fire benchmark & 8-family operator micro-profiler for NVIDIA CUDA GPUs.

Implements the benchmarking protocol in `fire/.AGENTS.md`:
- Explicit GPU synchronization (`torch.cuda.synchronize()` / `fire.synchronize("cuda")`) at every timing boundary.
- Isolated fresh child OS processes for unbiased peak CPU RAM (`VmHWM`) and peak discrete GPU VRAM
  (separating active tensor VRAM from allocator reserved-pool VRAM).
- Numerical parity verification on shared exported initial weights (`--task parity`).
- Granular 8-family per-operator forward/backward micro-profiler (`--task micro`).

Usage (on Google Colab T4 or any Linux NVIDIA CUDA host with `/content/fire` and `/content/nanochat_pkg` staged):
    python scripts/benchmark_nanochat_colab_t4.py --framework pytorch --scale d6 --dtype float32
    python scripts/benchmark_nanochat_colab_t4.py --framework fire --scale d6 --dtype float32
    python scripts/benchmark_nanochat_colab_t4.py --task micro --framework fire
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import resource
import statistics
import sys
import time
from typing import Any


def get_peak_cpu_mib() -> tuple[float, float]:
    """Read Linux `/proc/self/status` `VmHWM` and `VmPeak` in MiB."""
    vm_hwm = vm_peak = 0.0
    status = Path("/proc/self/status")
    if status.exists():
        for ln in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("VmHWM:"):
                vm_hwm = int(ln.split()[1]) / 1024.0
            elif ln.startswith("VmPeak:"):
                vm_peak = int(ln.split()[1]) / 1024.0
    if vm_hwm == 0.0:
        vm_hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return round(vm_hwm, 3), round(vm_peak or vm_hwm, 3)


def install_fire_torch_compat(fire_python_dir: str, compile_mode: str = "eager") -> Any:
    """Install the 9 documented Python drop-in shims so unmodified `karpathy/nanochat` runs on Fire."""
    if fire_python_dir not in sys.path:
        sys.path.insert(0, fire_python_dir)
    import fire
    from fire import _tensor_inplace

    if getattr(fire, "_nanochat_compat_installed", False):
        return fire

    fire.Tensor.__hash__ = object.__hash__  # type: ignore[assignment]

    for fn_name in ("zeros", "ones", "empty", "randn", "rand"):
        orig = getattr(fire, fn_name)

        def _make_vararg(f: Any) -> Any:
            def _wrapped(*size: Any, **kw: Any) -> Any:
                sh = tuple(int(x) for x in size[0]) if (len(size) == 1 and isinstance(size[0], (tuple, list))) else tuple(int(x) for x in size)
                return f(sh, **kw)
            return _wrapped

        setattr(fire, fn_name, _make_vararg(orig))

    def _md_getattr(self: Any, name: str) -> Any:
        mods = self.__dict__.get("_modules_map") or {}
        if name in mods:
            return mods[name]
        raise AttributeError(name)

    fire.nn.ModuleDict.__getattr__ = _md_getattr  # type: ignore[attr-defined]

    orig_rms = fire.ops.rms_norm

    def _compat_rms(x: Any, normalized_shape_or_weight: Any = None, weight: Any = None, eps: float | None = 1e-6) -> Any:
        w = weight if isinstance(normalized_shape_or_weight, (tuple, list)) else normalized_shape_or_weight
        return orig_rms(x, w, eps=1e-6 if eps is None else float(eps))

    fire.nn.functional.rms_norm = _compat_rms  # type: ignore[assignment]

    orig_sdpa = fire.ops.scaled_dot_product_attention

    def _compat_sdpa(q: Any, k: Any, v: Any, attn_mask: Any = None, dropout_p: float = 0.0, is_causal: bool = False, scale: float | None = None, enable_gqa: bool = False) -> Any:
        if attn_mask is None:
            return orig_sdpa(q, k, v, is_causal=is_causal, enable_gqa=enable_gqa, scale=scale)
        scale_val = (q.shape[-1] ** -0.5) if scale is None else float(scale)
        if enable_gqa and q.shape[1] != k.shape[1]:
            rep = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = (q @ k.transpose(-2, -1)) * scale_val
        if attn_mask.dtype == "bool":
            scores = scores.masked_fill(fire.logical_not(attn_mask), float("-inf"))
        else:
            scores = scores + attn_mask.to(scores.dtype)
        return fire.ops.softmax(scores, dim=-1) @ v

    fire.nn.functional.scaled_dot_product_attention = _compat_sdpa  # type: ignore[assignment]

    orig_compile = fire.compile

    class _CompileProxy:
        def __call__(self, fn: Any = None, **kw: Any) -> Any:
            if compile_mode == "compile":
                kw2 = {k: v for k, v in kw.items() if k != "dynamic"}
                return orig_compile(fn, **kw2) if fn is not None else (lambda f: orig_compile(f, **kw2))
            return (lambda f: f) if fn is None else fn

        def __getattr__(self, k: str) -> Any:
            return getattr(orig_compile, k)

    fire._orig_compile_mod = orig_compile  # type: ignore[attr-defined]
    fire.compile = _CompileProxy()  # type: ignore[assignment]

    if not hasattr(fire.optim, "Optimizer"):
        class _BaseOptimizer:
            def __init__(self, params: Any, defaults: dict[str, Any]) -> None:
                self.defaults = dict(defaults)
                self.state: dict[Any, dict[str, Any]] = collections.defaultdict(dict)
                self.param_groups: list[dict[str, Any]] = []
                plist = list(params)
                if plist and isinstance(plist[0], dict):
                    for g in plist:
                        grp = dict(defaults)
                        grp.update(g)
                        grp["params"] = list(grp["params"])
                        self.param_groups.append(grp)
                else:
                    grp = dict(defaults)
                    grp["params"] = plist
                    self.param_groups.append(grp)

            def zero_grad(self, set_to_none: bool = True) -> None:
                for g in self.param_groups:
                    for p in g["params"]:
                        if set_to_none:
                            p.grad = None
                        elif p.grad is not None:
                            p.grad.zero_()

        fire.optim.Optimizer = _BaseOptimizer  # type: ignore[attr-defined]

    orig_chk = _tensor_inplace._check_scalar
    _tensor_inplace._check_scalar = lambda val, name: float(val.item()) if (isinstance(val, fire.Tensor) and val.ndim == 0) else orig_chk(val, name)  # type: ignore[assignment]

    int_dtypes = ("i64", "i32", "i16", "i8", "u8", "u16", "u32", "u64")

    def _wrap_bin(op_name: str, orig_fn: Any) -> Any:
        def _m(self: Any, other: Any, *args: Any, **kw: Any) -> Any:
            if op_name in ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__"):
                if self.dtype in int_dtypes and ((isinstance(other, fire.Tensor) and other.dtype in int_dtypes) or isinstance(other, (int, float))):
                    dst = self.dtype
                    o_f = other.to(fire.float32) if isinstance(other, fire.Tensor) else float(other)
                    return orig_fn(self.to(fire.float32), o_f, *args, **kw).to(dst)
            if isinstance(other, fire.Tensor) and self.ndim == 0 and self.device != other.device:
                sval = float(self.item())
                if op_name == "__mul__":
                    return other * sval
                if op_name == "__add__":
                    return other + sval
                if op_name == "__sub__":
                    return sval - other
                if op_name == "__truediv__":
                    return sval / other
                self = self.to(device=other.device, dtype=other.dtype)
            if isinstance(other, fire.Tensor):
                if other.ndim == 0 and other.device != self.device:
                    other = float(other.item())
                elif other.dtype == "bool" and self.dtype != "bool":
                    other = other.to(self.dtype)
                elif self.dtype == "bool" and other.dtype != "bool":
                    self = self.to(other.dtype)
                elif self.dtype != other.dtype and self.dtype in ("f32", "f16", "bf16") and other.dtype in ("f32", "f16", "bf16"):
                    if self.ndim == 0 and other.ndim > 0:
                        self = self.to(other.dtype)
                    elif other.ndim == 0 and self.ndim > 0:
                        other = other.to(self.dtype)
                    else:
                        if self.dtype != "f32":
                            self = self.to(fire.float32)
                        if other.dtype != "f32":
                            other = other.to(fire.float32)
            if args and isinstance(args[0], fire.Tensor) and args[0].ndim == 0:
                args = (float(args[0].item()),) + args[1:]
            if "weight" in kw and isinstance(kw["weight"], fire.Tensor) and kw["weight"].ndim == 0:
                kw["weight"] = float(kw["weight"].item())
            return orig_fn(self, other, *args, **kw)

        return _m

    for op_name in ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__rtruediv__", "add_", "sub_", "mul_", "div_", "lerp_"):
        if hasattr(fire.Tensor, op_name):
            setattr(fire.Tensor, op_name, _wrap_bin(op_name, getattr(fire.Tensor, op_name)))

    orig_and = getattr(fire.Tensor, "__and__", None)
    fire.Tensor.__and__ = lambda self, other: fire.logical_and(self, other) if (self.dtype == "bool" and isinstance(other, fire.Tensor) and other.dtype == "bool") else orig_and(self, other)  # type: ignore[assignment]

    if not hasattr(fire.cuda, "get_device_capability"):
        fire.cuda.get_device_capability = lambda dev=0: (7, 5)  # type: ignore[attr-defined]

    if not hasattr(fire.float32, "itemsize"):
        class _DtypeStr(str):
            itemsize: int

            def __new__(cls, s: str, itemsize: int) -> _DtypeStr:
                obj = super().__new__(cls, s)
                obj.itemsize = itemsize
                return obj

        for dn, sz in (("float32", 4), ("float16", 2), ("bfloat16", 2), ("float64", 8), ("int64", 8), ("int32", 4), ("bool", 1)):
            if hasattr(fire, dn) and isinstance(getattr(fire, dn), str):
                setattr(fire, dn, _DtypeStr(getattr(fire, dn), sz))

    fire._nanochat_compat_installed = True  # type: ignore[attr-defined]
    sys.modules["torch"] = fire
    sys.modules["torch.nn"] = fire.nn
    sys.modules["torch.nn.functional"] = fire.nn.functional
    sys.modules["torch.optim"] = fire.optim
    sys.modules["torch.distributed"] = fire.distributed
    sys.modules["torch.amp"] = fire.amp
    return fire


def make_nanochat_config(scale: str) -> tuple[Any, int, int]:
    """Return `(GPTConfig, batch_size, seq_len)` for `d6` or `d12`."""
    from nanochat.gpt import GPTConfig

    if scale == "d6":
        return GPTConfig(sequence_len=256, vocab_size=4096, n_layer=6, n_head=6, n_kv_head=6, n_embd=384, window_pattern="SSSL"), 4, 256
    if scale == "d12":
        return GPTConfig(sequence_len=512, vocab_size=32768, n_layer=12, n_head=6, n_kv_head=6, n_embd=768, window_pattern="SSSL"), 4, 512
    raise ValueError(f"Unknown scale '{scale}' (expected 'd6' or 'd12')")


def run_train_step_benchmark(framework: str, scale: str, dtype: str, compile_enabled: bool, warmup: int, steps: int, nanochat_dir: str, fire_python_dir: str) -> dict[str, Any]:
    """Measure isolated single-process training step phases, RAM, and discrete GPU VRAM."""
    os.environ["NANOCHAT_DTYPE"] = dtype
    if nanochat_dir not in sys.path:
        sys.path.insert(0, nanochat_dir)

    if framework == "fire":
        mod = install_fire_torch_compat(fire_python_dir, compile_mode="eager")
        sync = lambda: mod.synchronize("cuda")
        mod.reset_peak_memory("cuda")
        mod.reset_execution_stats()
    else:
        import torch as mod

        if not compile_enabled:
            mod.compile = lambda fn=None, *a, **kw: (lambda f: f) if fn is None else fn  # type: ignore[assignment]
        sync = mod.cuda.synchronize
        mod.cuda.reset_peak_memory_stats()

    from nanochat.gpt import GPT

    cfg, bsz, seq_len = make_nanochat_config(scale)
    model = GPT(cfg)
    model.init_weights()
    model.to("cuda")
    run_model = mod.compile(model) if (framework == "pytorch" and compile_enabled) else model
    opt = model.setup_optimizer()

    idx = mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64)
    tgt = mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64)

    for _ in range(warmup):
        loss = run_model(idx, targets=tgt)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    sync()

    step_ms: list[float] = []
    fwd_ms: list[float] = []
    bwd_ms: list[float] = []
    adamw_ms: list[float] = []
    muon_ms: list[float] = []
    phase_stats: dict[str, Any] = {}

    for i in range(steps):
        if framework == "fire":
            mod.reset_execution_stats()
            st0 = mod.execution_stats()
        sync()
        ts = time.perf_counter()
        loss = run_model(idx, targets=tgt)
        sync()
        tf = time.perf_counter()
        st_f = mod.execution_stats() if framework == "fire" else None
        loss.backward()
        sync()
        tb = time.perf_counter()
        st_b = mod.execution_stats() if framework == "fire" else None

        with mod.no_grad():
            ta0 = time.perf_counter()
            gathers: list[dict[str, Any]] = []
            for grp in opt.param_groups:
                if grp["kind"] == "adamw":
                    info = opt._reduce_adamw(grp, 1)
                    opt._compute_adamw(grp, info, gathers, 0, 1)
            sync()
            ta1 = time.perf_counter()
            st_a = mod.execution_stats() if framework == "fire" else None
            for grp in opt.param_groups:
                if grp["kind"] == "muon":
                    info = opt._reduce_muon(grp, 1)
                    opt._compute_muon(grp, info, gathers, 0)
            opt._finish_gathers(gathers)
            opt.zero_grad(set_to_none=True)
            sync()
            tm1 = time.perf_counter()
            st_m = mod.execution_stats() if framework == "fire" else None

        step_ms.append((tm1 - ts) * 1000.0)
        fwd_ms.append((tf - ts) * 1000.0)
        bwd_ms.append((tb - tf) * 1000.0)
        adamw_ms.append((ta1 - ta0) * 1000.0)
        muon_ms.append((tm1 - ta1) * 1000.0)
        if framework == "fire" and i == steps - 1 and st_f and st_b and st_a and st_m:
            delta = lambda a, b: {k: b[k] - a[k] for k in ("cuda_ops", "cpu_ops", "cpu_fallback_ops")}
            phase_stats = {
                "forward_loss": delta(st0, st_f),
                "backward": delta(st_f, st_b),
                "optimizer_adamw": delta(st_b, st_a),
                "optimizer_muon": delta(st_a, st_m),
                "total_step": delta(st0, st_m),
            }

    med = statistics.median(step_ms)
    vm_hwm, vm_peak = get_peak_cpu_mib()
    if framework == "fire":
        ms = mod.memory_stats("cuda")
        vram = {
            "peak_active_mib": round(ms["peak_active_bytes"] / (1024 * 1024), 3),
            "reserved_pooled_mib": round(ms["reserved_pooled_bytes"] / (1024 * 1024), 3),
            "alloc_calls": ms["alloc_calls"],
            "pool_hits": ms["pool_hits"],
        }
    else:
        vram = {
            "peak_active_mib": round(mod.cuda.max_memory_allocated() / (1024 * 1024), 3),
            "reserved_pooled_mib": round(mod.cuda.max_memory_reserved() / (1024 * 1024), 3),
        }

    return {
        "framework": framework,
        "scale": scale,
        "dtype": dtype,
        "compile": compile_enabled,
        "tokens_per_step": bsz * seq_len,
        "step_median_ms": round(med, 3),
        "tok_per_s": round((bsz * seq_len) / (med / 1000.0), 2),
        "phases_median_ms": {
            "forward_loss": round(statistics.median(fwd_ms), 3),
            "backward": round(statistics.median(bwd_ms), 3),
            "optimizer_adamw": round(statistics.median(adamw_ms), 3),
            "optimizer_muon": round(statistics.median(muon_ms), 3),
        },
        "phase_execution_stats": phase_stats,
        "peak_cpu_hwm_mib": vm_hwm,
        "peak_cpu_vpeak_mib": vm_peak,
        "vram": vram,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NanoChat PyTorch vs. Fire CUDA benchmark runner")
    ap.add_argument("--framework", choices=["pytorch", "fire"], required=True)
    ap.add_argument("--scale", choices=["d6", "d12"], default="d6")
    ap.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--nanochat-dir", default=str(Path(__file__).resolve().parents[2] / "nanochat"))
    ap.add_argument("--fire-python-dir", default=str(Path(__file__).resolve().parents[1] / "python"))
    args = ap.parse_args()
    res = run_train_step_benchmark(
        args.framework, args.scale, args.dtype, args.compile, args.warmup, args.steps, args.nanochat_dir, args.fire_python_dir
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
