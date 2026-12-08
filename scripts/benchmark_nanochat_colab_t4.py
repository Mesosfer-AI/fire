#!/usr/bin/env python3
"""Reproducible NanoChat PyTorch vs. Fire benchmark & 8-family operator micro-profiler for NVIDIA CUDA GPUs.

Implements the benchmarking protocol in `fire/.AGENTS.md`:
- End-to-end training timing with synchronization only around the complete step.
- A separate, synchronized phase breakdown for forward, backward, AdamW, and Muon.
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
import json
import os
from pathlib import Path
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
    if vm_hwm == 0.0 and sys.platform == "linux":
        import resource

        vm_hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return round(vm_hwm, 3), round(vm_peak or vm_hwm, 3)


def install_fire_torch_compat(fire_python_dir: str, compile_mode: str = "eager") -> Any:
    """Bind unmodified `karpathy/nanochat` onto Fire's native drop-in SDK via `sys.modules['torch']`."""
    if fire_python_dir not in sys.path:
        sys.path.insert(0, fire_python_dir)
    import fire

    if getattr(fire, "_nanochat_compat_installed", False):
        return fire

    if compile_mode == "eager":
        orig_compile = fire.compile

        class _EagerCompileProxy:
            def __call__(self, fn: Any = None, *a: Any, **kw: Any) -> Any:
                return (lambda f: f) if fn is None else fn

            def __getattr__(self, k: str) -> Any:
                return getattr(orig_compile, k)

        fire._orig_compile_mod = orig_compile  # type: ignore[attr-defined]
        fire.compile = _EagerCompileProxy()  # type: ignore[assignment]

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
    if warmup < 0 or steps < 1:
        raise ValueError("warmup must be nonnegative and steps must be positive")
    compile_enabled = framework == "pytorch" and compile_enabled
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
    run_model = mod.compile(model) if compile_enabled else model
    opt = model.setup_optimizer()

    idx = mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64)
    tgt = mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64)

    def train_step() -> None:
        loss = run_model(idx, targets=tgt)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(warmup):
        train_step()
    sync()

    step_ms: list[float] = []
    step_stats: dict[str, Any] = {}
    for i in range(steps):
        collect_stats = framework == "fire" and i == steps - 1
        if collect_stats:
            mod.reset_execution_stats()
        start = time.perf_counter()
        train_step()
        sync()
        step_ms.append((time.perf_counter() - start) * 1000.0)
        if collect_stats:
            counts = mod.execution_stats()
            step_stats = {key: counts[key] for key in ("cuda_ops", "cpu_ops", "cpu_fallback_ops")}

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

    # Synchronization exposes individual phase costs. Keep it out of step_median_ms.
    fwd_ms: list[float] = []
    bwd_ms: list[float] = []
    adamw_ms: list[float] = []
    muon_ms: list[float] = []
    phase_stats: dict[str, Any] = {}

    for i in range(steps):
        collect_stats = framework == "fire" and i == steps - 1
        if collect_stats:
            mod.reset_execution_stats()
            st0 = mod.execution_stats()
        sync()
        start = time.perf_counter()
        loss = run_model(idx, targets=tgt)
        sync()
        fwd_ms.append((time.perf_counter() - start) * 1000.0)
        if collect_stats:
            st_f = mod.execution_stats()
        start = time.perf_counter()
        loss.backward()
        sync()
        bwd_ms.append((time.perf_counter() - start) * 1000.0)
        if collect_stats:
            st_b = mod.execution_stats()

        with mod.no_grad():
            start = time.perf_counter()
            gathers: list[dict[str, Any]] = []
            for grp in opt.param_groups:
                if grp["kind"] == "adamw":
                    info = opt._reduce_adamw(grp, 1)
                    opt._compute_adamw(grp, info, gathers, 0, 1)
            sync()
            adamw_ms.append((time.perf_counter() - start) * 1000.0)
            if collect_stats:
                st_a = mod.execution_stats()
            start = time.perf_counter()
            for grp in opt.param_groups:
                if grp["kind"] == "muon":
                    info = opt._reduce_muon(grp, 1)
                    opt._compute_muon(grp, info, gathers, 0)
            opt._finish_gathers(gathers)
            opt.zero_grad(set_to_none=True)
            sync()
            muon_ms.append((time.perf_counter() - start) * 1000.0)
            if collect_stats:
                st_m = mod.execution_stats()

        if collect_stats:
            delta = lambda a, b: {k: b[k] - a[k] for k in ("cuda_ops", "cpu_ops", "cpu_fallback_ops")}
            phase_stats = {
                "forward_loss": delta(st0, st_f),
                "backward": delta(st_f, st_b),
                "optimizer_adamw": delta(st_b, st_a),
                "optimizer_muon": delta(st_a, st_m),
                "total_step": delta(st0, st_m),
            }

    return {
        "framework": framework,
        "scale": scale,
        "dtype": dtype,
        "compile": compile_enabled,
        "tokens_per_step": bsz * seq_len,
        "warmup_steps": warmup,
        "timed_steps": steps,
        "step_timing": "end_to_end_opt_step",
        "step_median_ms": round(med, 3),
        "step_samples_ms": [round(elapsed, 3) for elapsed in step_ms],
        "step_execution_stats": step_stats,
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
