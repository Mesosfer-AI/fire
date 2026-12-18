"""Paired D12 training on fixed ClimbMix token streams in fresh processes."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

import worker
from real_data import ROOT
from run import worker_env


def install_torch_projection(model, torch):
    """Match Fire's output and gradient dtypes for paired ClimbMix runs."""
    class Project(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            # The out_dtype variant has no native derivative on Colab.
            return torch.mm(x, w.t(), out_dtype=torch.float32)

        @staticmethod
        def backward(ctx, grad):
            x, w = ctx.saved_tensors
            g = grad.half()
            return g @ w, g.t() @ x

    for block in model.transformer.h:
        proj = block.mlp.c_proj

        def forward(x, layer=proj):
            y = Project.apply(x.flatten(0, -2), layer.weight.to(x.dtype))
            return y.view(*x.shape[:-1], -1)

        proj.forward = forward


def train(framework, seed, steps, snapshot, *, recovery=None, probe=None):
    import benchmark_nanochat_colab_t4 as bench_mod
    from benchmark_nanochat_colab_t4 import (
        configure_fp16_mlp, get_peak_cpu_mib, install_fp32_backout,
        install_fused_adamw, install_scaled_mlp, make_nanochat_config,
    )
    m, sync = worker.suite._load_mod(framework, "float16")
    from nanochat.gpt import GPT
    fire = framework == "fire"
    m.manual_seed(seed)
    m.cuda.manual_seed_all(seed)
    cfg, b, t = make_nanochat_config("d12")
    model = GPT(cfg)
    model.init_weights()
    model.to("cuda")
    gc.collect()
    if fire and hasattr(m, "empty_cache"):
        m.empty_cache("cpu")
    if fire or recovery is not None:
        with np.load(snapshot, allow_pickle=False) as weights, m.no_grad():
            if set(weights.files) != {k for k, _ in model.named_parameters()}:
                raise ValueError("Snapshot parameters differ from D12")
            for name, dst in model.named_parameters():
                src = np.ascontiguousarray(weights[name]).reshape(tuple(dst.shape))
                t_cpu = m.from_numpy(src)
                dst.copy_(t_cpu.to(device="cuda", dtype=dst.dtype))
                del t_cpu, src
        gc.collect()
        if fire and hasattr(m, "empty_cache"):
            m.empty_cache("cpu")
    else:
        np.savez(snapshot, **{k: v.detach().cpu().numpy() for k, v in model.named_parameters()})
    if fire:
        install_fused_adamw(m)
        configure_fp16_mlp(model, m, "fire", "float16", "d12")
        if getattr(probe, "fp32_dw", False):
            from benchmark_nanochat_colab_t4 import install_fp32_weight_grad
            install_fp32_weight_grad(model)
    else:
        # Match Fire's precision boundaries while keeping eager PyTorch operators.
        install_scaled_mlp(model, m, restore_fp32=True)
        if recovery is not None and recovery.fp32_dw:
            from torch_d12 import install_fp32_weight_grad
            install_fp32_weight_grad(model)
        elif os.getenv("FIRE_NANOCHAT_FP32_PROJ", "1") == "1":
            install_torch_projection(model, m)
        install_fp32_backout(model, full_stream=True)
    opt = model.setup_optimizer()
    engine = None
    multi_adamw = None
    if fire:
        import native_muon
        engine = native_muon.install(m, opt, "gram", return_engine=True)
        assert engine.stats["tc"]
        install_multi_adamw = getattr(bench_mod, "install_multi_adamw", None)
        if callable(install_multi_adamw):
            res = install_multi_adamw(
                m, opt,
                grad_scale_getter=lambda: getattr(getattr(probe, "scaler", None), "grad_scale", 1.0),
            )
            if isinstance(res, dict):
                multi_adamw = res
    with np.load(ROOT / "batches.npz", allow_pickle=False) as data:
        train_xy, val_xy = data["train"], data["val"]
    assert train_xy.shape[1] >= steps and train_xy.shape[2:] == (b, t)

    def batch_loss(xy, i):
        x, y = [m.from_numpy(a[i]).to(device="cuda", dtype=m.int64) for a in xy]
        return model(x, targets=y)

    def validate():
        with m.no_grad():
            values = [float(batch_loss(val_xy, j).item()) for j in range(val_xy.shape[1])]
        if not all(map(math.isfinite, values)):
            raise FloatingPointError("non-finite validation loss")
        return sum(values)/len(values)

    start = 0
    if recovery:
        start = recovery.initialize(m, model, opt, engine, seed, train_xy, val_xy)
    probe_scaler = getattr(probe, "scaler", None)
    if (
        fire
        and probe_scaler is not None
        and os.getenv("FIRE_DEFER_UNSCALE", "1") != "0"
        and isinstance(multi_adamw, dict)
        and multi_adamw.get("enabled") is True
        and engine is not None
        and hasattr(probe_scaler, "enable_deferred")
        and getattr(getattr(probe, "gradients", None), "__qualname__", "")
        in ("Recovery.gradients", "TimedProbe.gradients")
    ):
        muon_ids = {id(p) for g in opt.param_groups if id(g) in engine.groups for p in g["params"]}
        fallback_muon_ids = {
            id(p) for g in opt.param_groups
            if g.get("kind") == "muon" and id(g) not in engine.groups
            for p in g["params"]
        }
        covered = set(multi_adamw.get("param_ids", ())) | muon_ids
        param_ids = {id(p) for p in model.parameters()}
        if param_ids and covered and param_ids <= (covered | fallback_muon_ids):
            probe_scaler.enable_deferred(covered)
    losses = []
    validation = {start: validate()}
    step_ms = getattr(probe, "step_ms", None)
    if step_ms is not None:
        sync()
        if fire and hasattr(m, "reset_peak_memory"):
            m.reset_peak_memory("cuda")
        if fire and hasattr(m, "reset_execution_stats"):
            m.reset_execution_stats()
        elif not fire and hasattr(m, "cuda") and hasattr(m.cuda, "reset_peak_memory_stats"):
            m.cuda.reset_peak_memory_stats()
    for i in range(start, steps):
        if step_ms is not None:
            step_start = time.perf_counter()
        if probe is not None:
            probe.begin(i + 1)
        loss = batch_loss(train_xy, i)
        value = float(loss.item())
        if probe is not None:
            probe.loss(value)
        if not math.isfinite(value):
            raise FloatingPointError(f"non-finite train loss after {i} updates")
        losses.append(value)
        scaler = getattr(probe, "scaler", None)
        if scaler is None:
            loss.backward()
        else:
            for attempt in range(25):
                probe.loss_scale = scaler.scale
                (loss * scaler.scale).backward()
                if scaler.unscale():
                    break
                opt.zero_grad(set_to_none=True)
                probe.retry()
                loss = batch_loss(train_xy, i)
                if float(loss.item()) != value:
                    raise RuntimeError("Retry changed the forward loss")
            else:
                raise FloatingPointError(f"Persistent gradient overflow at update {i+1}")
        if probe is not None:
            probe.gradients()
        if engine is not None:
            engine.grad_scale = getattr(scaler, "grad_scale", 1.0) if scaler is not None else 1.0
        try:
            opt.step()
        finally:
            if engine is not None:
                engine.grad_scale = 1.0
            if scaler is not None and hasattr(scaler, "grad_scale"):
                scaler.grad_scale = 1.0
        if probe is not None:
            probe.updated()
        opt.zero_grad(set_to_none=True)
        sync()
        if step_ms is not None:
            step_ms.append((time.perf_counter() - step_start) * 1000)
        if recovery and i+1 == recovery.split:
            recovery.save()
        if (i+1) % 50 == 0 or i+1 == steps:
            validation[i+1] = validate()
            print(json.dumps(dict(framework=framework, seed=seed, updates=i+1,
                                  train20=float(np.mean(losses[-20:])),
                                  validation=validation[i+1])), flush=True)
    result = dict(framework=framework, seed=seed, train=losses, val=validation)
    if step_ms is not None:
        hwm_pair = get_peak_cpu_mib()
        if isinstance(hwm_pair, tuple) and len(hwm_pair) == 2 and all(isinstance(x, (int, float)) for x in hwm_pair):
            result["peak_cpu_hwm_mib"], result["peak_cpu_vm_peak_mib"] = hwm_pair
        if fire and hasattr(m, "memory_stats"):
            ms = m.memory_stats("cuda")
            if isinstance(ms, dict) and isinstance(ms.get("peak_active_bytes"), int):
                result["vram"] = {
                    "peak_active_mib": round(ms["peak_active_bytes"] / 1048576, 3),
                    "reserved_pooled_mib": round(ms["reserved_pooled_bytes"] / 1048576, 3),
                    "alloc_calls": int(ms["alloc_calls"]),
                    "pool_hits": int(ms["pool_hits"]),
                }
        if fire and hasattr(m, "execution_stats"):
            st = m.execution_stats()
            if isinstance(st, dict) and isinstance(st.get("cuda_ops"), int):
                result["execution_stats"] = {k: int(st[k]) for k in ("cuda_ops", "cpu_ops", "cpu_fallback_ops")}
        elif not fire and hasattr(m, "cuda") and hasattr(m.cuda, "max_memory_allocated"):
            active = m.cuda.max_memory_allocated()
            reserved = m.cuda.max_memory_reserved()
            if isinstance(active, int) and isinstance(reserved, int):
                result["vram"] = {
                    "peak_active_mib": round(active / 1048576, 3),
                    "reserved_pooled_mib": round(reserved / 1048576, 3),
                }
    if recovery:
        result["final_sha256"] = recovery.digest()
        return result
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", nargs="+", type=int, default=[73, 42, 123])
    parser.add_argument("--worker", choices=["fire", "pytorch"])
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    if not 1 <= args.steps <= 300:
        parser.error("Use 1 to 300 updates")
    if args.worker:
        train(args.worker, args.seeds[0], args.steps, args.snapshot)
        return
    env = worker_env(8, "scoped")
    env.update(FIRE_FFI_LIB=str(worker.ROOT / "target/release/libfire_ffi.so"),
               LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_CUDA_TILED_ATTN="0",
               FIRE_CUDA_NATIVE_FP16="1", FIRE_CUDA_TC_ATTN_BWD="1",
               FIRE_CUDA_TRAIN_CACHE_MIB="4608", FIRE_CUDA_STACK_INDEXING="1",
               FIRE_MUON_SYMMETRIC="1", FIRE_MUON_COMPACT="1", FIRE_MUON_POLAR="0",
               FIRE_MUON_TC="1", FIRE_NANOCHAT_SCALE_MLP="fused",
               FIRE_NANOCHAT_FP32_RESIDUAL="1", FIRE_NANOCHAT_FP32_RESTORE="1",
               FIRE_NANOCHAT_FUSED_RMS="1")
    failed = False
    for seed in args.seeds:
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / "weights.npz"
            for framework in ("pytorch", "fire"):
                print("Start", seed, framework, flush=True)
                result = subprocess.run([sys.executable, "-u", __file__, "--worker", framework,
                                         "--seeds", str(seed), "--steps", str(args.steps),
                                         "--snapshot", str(snapshot)], env=env)
                if result.returncode:
                    failed = True
                    if not snapshot.exists():
                        break
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
