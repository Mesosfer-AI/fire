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
from collections.abc import Callable
from contextlib import ExitStack
import ctypes
import functools
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any


EXECUTION_COUNT_KEYS = ("cuda_ops", "cpu_ops", "cpu_fallback_ops")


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


def _adamw_fp32_coeffs_from_values(
    step_v: float, lr_v: float, beta1_v: float, beta2_v: float, eps_v: float, wd_v: float,
) -> tuple[float, float, float, float, float, float]:
    import numpy as np

    one = np.float32(1.0)
    step = np.float32(step_v)
    lr = np.float32(lr_v)
    beta1 = np.float32(beta1_v)
    beta2 = np.float32(beta2_v)
    eps = np.float32(eps_v)
    wd = np.float32(wd_v)
    decay = np.float32(one - np.float32(lr * wd))
    weight1 = np.float32(one - beta1)
    weight2 = np.float32(one - beta2)
    bias1 = np.float32(one - np.float32(beta1 ** step))
    bias2 = np.float32(one - np.float32(beta2 ** step))
    neg_step = np.float32(-np.float32(lr / bias1))
    return (
        float(decay), float(weight1), float(weight2),
        float(bias2), float(eps), float(neg_step),
    )


def _adamw_fp32_coeffs(
    step_t: Any, lr_t: Any, beta1_t: Any, beta2_t: Any, eps_t: Any, wd_t: Any,
    *, scalar_vals: tuple[float, ...] | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Compute the 6 FP32 AdamW scalar coefficients without Fire temporary tensor allocations."""
    if type(step_t).__module__.startswith("fire"):
        vals = scalar_vals if scalar_vals is not None else tuple(
            float(t.item()) for t in (step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t)
        )
        return _adamw_fp32_coeffs_from_values(*vals)
    # Retain NanoChat's original FP32 scalar intermediates and evaluation order.
    decay = 1 - lr_t * wd_t
    weight1, weight2 = 1 - beta1_t, 1 - beta2_t
    bias1, bias2 = 1 - beta1_t ** step_t, 1 - beta2_t ** step_t
    neg_step = -(lr_t / bias1)
    return tuple(float(t.item()) for t in (decay, weight1, weight2, bias2, eps_t, neg_step))


def install_fused_adamw(
    fire: Any, *, parity_observer: Callable[..., Callable[[], None] | None] | None = None,
) -> dict[str, int]:
    """Enable the experimental CUDA update for NanoChat's packed FP32 AdamW tensors."""
    from nanochat import optim

    ffi = fire._ffi
    native = getattr(ffi.get_lib(), "fire_adamw_f32_cuda_step", None)
    if native is None:
        raise RuntimeError("fused AdamW requires rebuilding and loading the updated fire-ffi library")
    eager = optim.adamw_step_fused
    counts = {"applied": 0, "skipped": 0, "d12_matrix_updates": 0, "gradient_packs": 0}

    @functools.wraps(eager)
    def step(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
        tensors = (p, grad, exp_avg, exp_avg_sq)
        scalars = (step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t)
        device = p.device
        if (
            (device == "cuda" or device.startswith("cuda:"))
            and p.dtype == fire.float32
            and all(t.dtype == fire.float32 and t.device == device for t in (grad, exp_avg, exp_avg_sq))
            and all(t.dtype == fire.float32 and t.ndim == 0 and str(t.device) == "cpu" for t in scalars)
        ):
            pack_grad = not grad.is_contiguous() and grad.shape == p.shape
            if (pack_grad or parity_observer is not None) and len({t.storage_id for t in tensors}) != len(tensors):
                counts["skipped"] += 1
                return eager(*tensors, *scalars)
            coeffs = _adamw_fp32_coeffs(*scalars)
            native_grad = grad
            if pack_grad:
                # A transposed linear weight gradient needs a packed read buffer.
                native_grad = grad.contiguous()
                counts["gradient_packs"] += 1
            compare = parity_observer(eager, tensors, scalars) if parity_observer is not None else None
            status = ffi.check_nonneg(native(
                p._handle, native_grad._handle, exp_avg._handle, exp_avg_sq._handle,
                *coeffs,
            ))
            if status == 1:
                counts["applied"] += 1
                if tuple(p.shape) == (32768, 768):
                    counts["d12_matrix_updates"] += 1
                if compare is not None:
                    compare()
                return
            if status != 0:
                raise RuntimeError(f"Unexpected fused AdamW status {status}")
        counts["skipped"] += 1
        eager(*tensors, *scalars)

    optim.adamw_step_fused = step
    return counts


def install_multi_adamw(
    fire: Any, opt: Any, *, grad_scale_getter: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Batch eligible CUDA FP32 AdamW updates across NanoChat param groups into one FFI call."""
    ffi = fire._ffi
    multi = getattr(ffi.get_lib(), "fire_adamw_f32_cuda_multi_step", None)
    if multi is None:
        return {"enabled": False, "param_ids": set(), "batches": 0, "applied": 0, "fallbacks": 0}
    adamw_groups = [g for g in opt.param_groups if g.get("kind") == "adamw"]
    param_ids = {
        id(p)
        for g in adamw_groups
        for p in g["params"]
        if p.dtype == fire.float32 and str(p.device).startswith("cuda")
    }
    eligible_groups = [
        g for g in adamw_groups if any(id(p) in param_ids for p in g["params"])
    ]
    if not eligible_groups:
        return {"enabled": False, "param_ids": set(), "batches": 0, "applied": 0, "fallbacks": 0}

    from nanochat import optim

    prev_step = optim.adamw_step_fused
    orig_compute = opt._compute_adamw
    last_group = eligible_groups[-1]
    stats: dict[str, Any] = {
        "enabled": True,
        "param_ids": param_ids,
        "batches": 0,
        "applied": 0,
        "fallbacks": 0,
    }
    pending: list[tuple[Any, Any, Any, Any, tuple[Any, ...], tuple[float, ...], Any, tuple[float, ...], float]] = []
    in_compute = 0

    def _clone_scalar(t: Any, v: float) -> Any:
        if hasattr(t, "clone") and hasattr(t, "fill_"):
            cloned = t.clone()
            cloned.fill_(v)
            return cloned
        return t

    def flush() -> None:
        if not pending:
            return
        batch = pending[:]
        pending.clear()
        n = len(batch)
        handles = (ctypes.c_uint64 * (4 * n))()
        coeffs = (ctypes.c_float * (7 * n))()
        for idx, (p, _grad, exp_avg, exp_avg_sq, _scalars, _scalar_vals, native_grad, item_coeffs, _scale) in enumerate(batch):
            h_base = idx * 4
            handles[h_base] = p._handle
            handles[h_base + 1] = native_grad._handle
            handles[h_base + 2] = exp_avg._handle
            handles[h_base + 3] = exp_avg_sq._handle
            c_base = idx * 7
            for j in range(7):
                coeffs[c_base + j] = item_coeffs[j]
        status = ffi.check_nonneg(multi(handles, coeffs, n))
        if status == 1:
            stats["batches"] += 1
            stats["applied"] += n
            return
        if status != 0:
            raise RuntimeError(f"Unexpected multi-AdamW status {status}")
        for p, grad, exp_avg, exp_avg_sq, scalars, scalar_vals, _native_grad, _item_coeffs, grad_scale in batch:
            stats["fallbacks"] += 1
            fb_grad = grad * grad_scale if (grad_scale != 1.0 and grad.dtype == fire.float32) else grad
            fb_scalars = tuple(_clone_scalar(t, v) for t, v in zip(scalars, scalar_vals))
            prev_step(p, fb_grad, exp_avg, exp_avg_sq, *fb_scalars)

    @functools.wraps(prev_step)
    def step(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
        tensors = (p, grad, exp_avg, exp_avg_sq)
        scalars = (step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t)
        device = str(p.device)
        if (
            in_compute > 0
            and id(p) in param_ids
            and (device == "cuda" or device.startswith("cuda:"))
            and p.dtype == fire.float32
            and all(t.dtype == fire.float32 and str(t.device) == device for t in (grad, exp_avg, exp_avg_sq))
            and all(t.dtype == fire.float32 and t.ndim == 0 and str(t.device) == "cpu" for t in scalars)
        ):
            pack_grad = not grad.is_contiguous() and grad.shape == p.shape
            if not (pack_grad and len({t.storage_id for t in tensors}) != len(tensors)):
                native_grad = grad.contiguous() if pack_grad else grad
                scalar_vals = tuple(float(t.item()) for t in scalars)
                coeffs6 = _adamw_fp32_coeffs(*scalars, scalar_vals=scalar_vals)
                grad_scale = float(grad_scale_getter()) if grad_scale_getter is not None else 1.0
                pending.append((
                    p, grad, exp_avg, exp_avg_sq, scalars, scalar_vals,
                    native_grad, (*coeffs6, grad_scale), grad_scale,
                ))
                return
        if in_compute > 0 and id(p) in param_ids:
            stats["fallbacks"] += 1
            if grad.dtype == fire.float32:
                grad_scale = float(grad_scale_getter()) if grad_scale_getter is not None else 1.0
                if grad_scale != 1.0:
                    grad = grad * grad_scale
        prev_step(p, grad, exp_avg, exp_avg_sq, *scalars)

    def compute_adamw(*args: Any, **kwargs: Any) -> Any:
        nonlocal in_compute
        group = args[0] if args else kwargs.get("group")
        in_compute += 1
        failed = False
        try:
            return orig_compute(*args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            in_compute -= 1
            if failed:
                pending.clear()
            elif in_compute == 0 and (
                group is last_group or group is None
                or all(group is not g for g in eligible_groups)
            ):
                flush()

    optim.adamw_step_fused = step
    opt._compute_adamw = compute_adamw
    if callable(getattr(opt, "step", None)):
        orig_step = opt.step

        @functools.wraps(orig_step)
        def wrapped_step(*args: Any, **kwargs: Any) -> Any:
            try:
                result = orig_step(*args, **kwargs)
            except BaseException:
                pending.clear()
                raise
            if pending:
                flush()
            return result

        opt.step = wrapped_step
    return stats


def install_scaled_mlp(model: Any, mod: Any, *, fused: bool = False, restore_fp32: bool = False) -> None:
    """Keep the pinned NanoChat FP16 squared ReLU finite for peaks up to 511."""
    if fused and restore_fp32 and os.environ.get("FIRE_NANOCHAT_FP32_PROJ", "1") == "1":
        def project(weight, x):
            flat = x.reshape(-1, x.shape[-1])
            y = flat.matmul_fp32_out(weight.to(x.dtype).transpose(0, 1))
            return y.reshape(*x.shape[:-1], weight.shape[0])

        for block in model.transformer.h:
            proj = block.mlp.c_proj
            proj.forward = functools.partial(project, proj.weight)

    def forward(fc, proj, x, *, residual=None):
        hidden = fc(x)
        squared = hidden.scaled_relu2() if fused else (mod.nn.functional.relu(hidden) * 0.5).square()
        projected = proj(squared)
        if residual is not None:
            return residual.mlp_residual4(projected)
        return (projected.float() if restore_fp32 else projected) * 4.0

    for block in model.transformer.h:
        mlp = block.mlp
        if getattr(mlp.c_proj, "bias", None) is not None:
            raise ValueError("Restoring the scale after projection requires a bias-free MLP")
        mlp.forward = functools.partial(forward, mlp.c_fc, mlp.c_proj)


def install_fp32_weight_grad(model):
    """Retain FP16 forward operands and write linear weight gradients to FP32."""
    def project(weight, x, *, fp32_out):
        y = x.reshape(-1, x.shape[-1]).linear_fp32_grad(weight, fp32_out)
        return y.reshape(*x.shape[:-1], weight.shape[0])

    projections = {id(block.mlp.c_proj) for block in model.transformer.h}
    from nanochat.gpt import Linear
    stack = [model]
    count = 0
    while stack:
        layer = stack.pop()
        stack.extend(child for _, child in layer._iter_children())
        if isinstance(layer, Linear):
            if layer.bias is not None:
                raise ValueError("FP32 dW expects bias-free projections")
            layer.forward = functools.partial(project, layer.weight, fp32_out=id(layer) in projections)
            count += 1
    if count < 6 * len(projections):
        raise RuntimeError("Missing D12 linear layers")
    print("FP32 weight gradients enabled for", count, "linear layers", flush=True)


def fp32_residual_block(block, norm, x, ve, cos_sin, window_size, kv_cache):
    """Normalize in FP32 and round only the input to each FP16 branch."""
    attn = block.attn(norm(x).half(), ve, cos_sin, window_size, kv_cache)
    x = x + attn.float()
    return x + block.mlp(norm(x).half()).float()


def fused_residual_block(block, x, ve, cos_sin, window_size, kv_cache, *, skip, mix=False):
    if mix:
        x, attn_in = x.mix_rms768(*skip)
    else:
        x, attn_in = x.residual_rms768(skip)
    attn = block.attn(attn_in, ve, cos_sin, window_size, kv_cache)
    x, mlp_in = x.residual_rms768(attn)
    if mix:
        return block.mlp(mlp_in, residual=x)
    return x + block.mlp(mlp_in).float()


def install_fp32_backout(model: Any, *, full_stream: bool = False, fused_norm: bool = False,
                         fused_softcap: bool = False, mix: bool = False) -> None:
    """Use FP32 for the final residual, optionally starting before block zero."""
    import inspect
    import textwrap

    # The subtraction is inline in GPT.forward, with no module boundary for a hook.
    # Patch this instance only, and fail closed if the pinned source changes.
    original = model.forward.__func__
    source = textwrap.dedent(inspect.getsource(original))
    old = "x = x - self.backout_lambda.to(x.dtype) * x_backout\n    x = norm(x)"
    new = ("x = x.float() - self.backout_lambda.float() * x_backout.float()\n"
           "    x = norm(x).to(x0.dtype)")
    if source.count(old) != 1:
        raise RuntimeError("Unexpected NanoChat GPT.forward backout expression")
    if full_stream:
        replacements = [
            ("x0 = x  # save initial normalized embedding", "x = x.float()\n    x0 = x  # save initial normalized embedding"),
            ("self.value_embeds[str(i)](idx).to(x.dtype)", "self.value_embeds[str(i)](idx).half()"),
            (old, old + ".half()"),
        ]
        if fused_softcap:
            replacements.extend([
                ("logits = logits.float() # switch to fp32 for logit softcap and loss computation",
                 "logits = logits.softcap15()"),
                ("logits = softcap * torch.tanh(logits / softcap)", ""),
            ])
        if fused_norm:
            # Keep both learned coefficients on the GPU, including their gradients.
            replacements.extend([
                ("x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0",
                 "skip = (x0, self.resid_lambdas[i], self.x0_lambdas[i])" if mix else
                 "x, skip = self.resid_lambdas[i] * x, self.x0_lambdas[i] * x0"),
                ("block(x, ve, cos_sin, self.window_sizes[i], kv_cache)",
                 "block(x, ve, cos_sin, self.window_sizes[i], kv_cache, skip=skip)"),
            ])
        for pattern, replacement in replacements:
            if source.count(pattern) != 1:
                raise RuntimeError("Unexpected NanoChat GPT.forward residual expression")
            source = source.replace(pattern, replacement)
        norm = original.__globals__["norm"]
        for block in model.transformer.h:
            block.forward = (functools.partial(fused_residual_block, block, mix=mix) if fused_norm
                             else functools.partial(fp32_residual_block, block, norm))
    else:
        source = source.replace(old, new)
    scope = {}
    exec(compile(source, "<nanochat-fp32-backout>", "exec"),
         original.__globals__, scope)
    model.forward = scope["forward"].__get__(model)


def residual_mix_enabled(scaled_mlp: bool) -> bool:
    return (scaled_mlp and os.environ.get("FIRE_NANOCHAT_SCALE_MLP") == "fused"
            and os.environ.get("FIRE_NANOCHAT_FP32_RESIDUAL") == "1"
            and os.environ.get("FIRE_NANOCHAT_FP32_RESTORE", "1") == "1"
            and os.environ.get("FIRE_NANOCHAT_FUSED_RMS") == "1"
            and os.environ.get("FIRE_NANOCHAT_RESIDUAL_MIX", "1") == "1")


def configure_fp16_mlp(model: Any, mod: Any, framework: str, dtype: str, scale: str) -> bool:
    mode = os.environ.get("FIRE_NANOCHAT_SCALE_MLP", "0")
    enabled = (framework == "fire" and dtype == "float16" and scale == "d12"
               and mode in ("1", "fused"))
    if enabled:
        full_stream = os.environ.get("FIRE_NANOCHAT_FP32_RESIDUAL") == "1"
        restore = full_stream and os.environ.get("FIRE_NANOCHAT_FP32_RESTORE", "1") == "1"
        install_scaled_mlp(model, mod, fused=mode == "fused", restore_fp32=restore)
        if full_stream or os.environ.get("FIRE_NANOCHAT_FP32_BACKOUT") == "1":
            install_fp32_backout(model, full_stream=full_stream,
                                 mix=residual_mix_enabled(enabled),
                                 fused_norm=os.environ.get("FIRE_NANOCHAT_FUSED_RMS") == "1",
                                 fused_softcap=os.environ.get("FIRE_NANOCHAT_SOFTCAP", "1") == "1")
    return enabled


def make_nanochat_config(scale: str) -> tuple[Any, int, int]:
    """Return `(GPTConfig, batch_size, seq_len)` for `d6` or `d12`."""
    from nanochat.gpt import GPTConfig

    if scale == "d6":
        return GPTConfig(sequence_len=256, vocab_size=4096, n_layer=6, n_head=6, n_kv_head=6, n_embd=384, window_pattern="SSSL"), 4, 256
    if scale == "d12":
        return GPTConfig(sequence_len=512, vocab_size=32768, n_layer=12, n_head=6, n_kv_head=6, n_embd=768, window_pattern="SSSL"), 4, 512
    raise ValueError(f"Unknown scale '{scale}' (expected 'd6' or 'd12')")


def measure_optimizer_phases(
    optimizer: Any, sync: Callable[[], None], read_stats: Callable[[], dict[str, Any]] | None,
) -> tuple[dict[str, float], dict[str, dict[str, int]]]:
    """Time AdamW and Muon regions in the real optimizer step with synchronized boundaries."""
    elapsed = {"optimizer_adamw": 0.0, "optimizer_muon": 0.0}
    keys = EXECUTION_COUNT_KEYS
    stats = {phase: dict.fromkeys(keys, 0) for phase in elapsed} if read_stats is not None else {}
    previous = read_stats() if read_stats is not None else {}
    active: str | None = None
    start = 0.0

    def finish_region() -> None:
        nonlocal previous
        if active is None:
            return
        sync()
        elapsed[active] += (time.perf_counter() - start) * 1000.0
        if read_stats is not None:
            current = read_stats()
            for key in keys:
                stats[active][key] += current[key] - previous[key]
            previous = current

    def timed(method: Callable[..., Any], phase: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            nonlocal active, start
            if active != phase:
                finish_region()
                active = phase
                start = time.perf_counter()
            return method(*args, **kwargs)
        return call

    with ExitStack() as restore:
        for method, phase in (
            ("_reduce_adamw", "optimizer_adamw"), ("_compute_adamw", "optimizer_adamw"),
            ("_reduce_muon", "optimizer_muon"), ("_compute_muon", "optimizer_muon"),
            ("_finish_gathers", "optimizer_muon"),
        ):
            original = getattr(optimizer, method)
            if method in vars(optimizer):
                restore.callback(setattr, optimizer, method, original)
            else:
                restore.callback(delattr, optimizer, method)
            setattr(optimizer, method, timed(original, phase))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        finish_region()
    return elapsed, stats


def run_train_step_benchmark(
    framework: str, scale: str, dtype: str, compile_enabled: bool, warmup: int,
    steps: int, nanochat_dir: str, fire_python_dir: str, *,
    fused_adamw: bool = False, seed: int | None = None, muon_mode: str = "legacy",
) -> dict[str, Any]:
    """Measure isolated single-process training step phases, RAM, and discrete GPU VRAM."""
    if warmup < 0 or steps < 1:
        raise ValueError("warmup must be nonnegative and steps must be positive")
    if fused_adamw and framework != "fire":
        raise ValueError("fused AdamW is available only with --framework fire")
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

    trial_counts = install_fused_adamw(mod) if fused_adamw else None
    if seed is not None:
        mod.manual_seed(seed)
        mod.cuda.manual_seed_all(seed)
    cfg, bsz, seq_len = make_nanochat_config(scale)
    model = GPT(cfg)
    model.init_weights()
    model.to("cuda")
    scaled_mlp = configure_fp16_mlp(model, mod, framework, dtype, scale)
    run_model = mod.compile(model) if compile_enabled else model
    opt = model.setup_optimizer()
    native_stats = None
    if muon_mode != "legacy":
        if framework != "fire" or muon_mode not in ("native", "gram"):
            raise ValueError(muon_mode)
        import native_muon
        native_stats = native_muon.install(mod, opt, muon_mode)

    idx = mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64)
    tgt = mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64)

    def train_step() -> None:
        loss = run_model(idx, targets=tgt)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    planned = framework == "fire" and os.getenv("FIRE_STATIC_STEP") == "1"
    def plan(action):
        return mod._ffi.take_json_string(mod._ffi.get_lib().fire_cuda_training_plan_json(action))

    if planned and warmup < 3:
        raise ValueError("Static steps need at least three warmups")
    for j in range(warmup):
        if planned and j == warmup-2:
            plan(1)
        if planned and j == warmup-1:
            plan(3)
        train_step()
        if planned and j == warmup-2:
            sync()
            plan(2)
        if planned and j == warmup-1:
            plan(4)
    sync()
    warmup_counts = trial_counts.copy() if trial_counts is not None else {}

    step_ms: list[float] = []
    timed_step_stats: list[dict[str, int]] = []
    collect_step_stats = framework == "fire"
    for _ in range(steps):
        if collect_step_stats:
            mod.reset_execution_stats()
        start = time.perf_counter()
        if planned:
            plan(3)
        train_step()
        if planned:
            plan(4)
        sync()
        step_ms.append((time.perf_counter() - start) * 1000.0)
        if collect_step_stats:
            counts = mod.execution_stats()
            timed_step_stats.append({key: counts[key] for key in EXECUTION_COUNT_KEYS})
    timed_stats = {
        key: sum(sample[key] for sample in timed_step_stats) for key in EXECUTION_COUNT_KEYS
    } if collect_step_stats else {}
    timed_counts = (
        {key: count - warmup_counts[key] for key, count in trial_counts.items()}
        if trial_counts is not None else None
    )
    if timed_counts is not None and timed_counts["applied"] == 0:
        raise RuntimeError("fused AdamW was requested but timed steps used no fused updates")
    if timed_counts is not None and scale == "d12" and timed_counts["d12_matrix_updates"] == 0:
        raise RuntimeError("fused AdamW never handled a d12 [32768, 768] parameter in timed steps")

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

    plan_stats = plan(5) if planned else None
    if planned and (not plan_stats["hits"] or plan_stats["steps"] != steps+1):
        raise RuntimeError(f"Plan replay failed: {plan_stats}")
    validation_loss = None
    if seed is not None:
        with mod.no_grad():
            validation_loss = float(run_model(idx, targets=tgt).item())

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
        if planned:
            plan(3)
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

        opt_ms, opt_stats = measure_optimizer_phases(opt, sync, mod.execution_stats if collect_stats else None)
        if planned:
            del loss
            plan(4)
        adamw_ms.append(opt_ms["optimizer_adamw"])
        muon_ms.append(opt_ms["optimizer_muon"])

        if collect_stats:
            st_end = mod.execution_stats()
            delta = lambda a, b: {k: b[k] - a[k] for k in EXECUTION_COUNT_KEYS}
            phase_stats = {
                "forward_loss": delta(st0, st_f),
                "backward": delta(st_f, st_b),
                **opt_stats,
                "total_step": delta(st0, st_end),
            }

    if planned:
        plan(0)
    return {
        "static_plan": plan_stats,
        "native_muon": native_stats,
        "framework": framework,
        "scale": scale,
        "dtype": dtype,
        "compile": compile_enabled,
        **({"seed": seed, "validation_loss": validation_loss} if seed is not None else {}),
        **({"fused_adamw_timed": timed_counts, "fused_adamw_fallback_ops": timed_stats["cpu_fallback_ops"]}
           if timed_counts is not None else {}),
        "tokens_per_step": bsz * seq_len,
        "warmup_steps": warmup,
        "timed_steps": steps,
        "step_timing": "end_to_end_opt_step",
        "phase_timing": "synchronized_opt_step_regions",
        "step_median_ms": round(med, 3),
        "scaled_fp16_mlp": scaled_mlp,
        "fp32_mlp_projection": (scaled_mlp and os.environ.get("FIRE_NANOCHAT_SCALE_MLP") == "fused"
                                and os.environ.get("FIRE_NANOCHAT_FP32_RESIDUAL") == "1"
                                and os.environ.get("FIRE_NANOCHAT_FP32_RESTORE", "1") == "1"
                                and os.environ.get("FIRE_NANOCHAT_FP32_PROJ", "1") == "1"),
        "residual_mix": residual_mix_enabled(scaled_mlp),
        "fused_fp16_mlp": scaled_mlp and os.environ.get("FIRE_NANOCHAT_SCALE_MLP") == "fused",
        "fp32_backout": scaled_mlp and (os.environ.get("FIRE_NANOCHAT_FP32_BACKOUT") == "1"
                                       or os.environ.get("FIRE_NANOCHAT_FP32_RESIDUAL") == "1"),
        "fp32_residual": scaled_mlp and os.environ.get("FIRE_NANOCHAT_FP32_RESIDUAL") == "1",
        "fp32_restore": (scaled_mlp and os.environ.get("FIRE_NANOCHAT_FP32_RESIDUAL") == "1"
                         and os.environ.get("FIRE_NANOCHAT_FP32_RESTORE", "1") == "1"),
        "fused_residual_rms": (scaled_mlp and os.environ.get("FIRE_NANOCHAT_FP32_RESIDUAL") == "1"
                               and os.environ.get("FIRE_NANOCHAT_FUSED_RMS") == "1"),
        "step_samples_ms": [round(elapsed, 3) for elapsed in step_ms],
        "step_execution_stats": timed_step_stats[-1] if timed_step_stats else {},
        "timed_execution_stats": timed_stats,
        "timed_step_execution_stats": timed_step_stats,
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
    ap.add_argument("--seed", type=int, help="share the initialization and input seed across trial runs")
    ap.add_argument("--fused-adamw", action="store_true", help="trial Fire's fused CUDA AdamW update")
    ap.add_argument("--nanochat-dir", default=str(Path(__file__).resolve().parents[2] / "nanochat"))
    ap.add_argument("--fire-python-dir", default=str(Path(__file__).resolve().parents[1] / "python"))
    args = ap.parse_args()
    res = run_train_step_benchmark(
        args.framework, args.scale, args.dtype, args.compile, args.warmup, args.steps, args.nanochat_dir, args.fire_python_dir,
        fused_adamw=args.fused_adamw, seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
