"""Micro-benchmark Fire legacy/fused unscale vs PyTorch and synchronized D12 stable phases."""
import argparse
import ctypes as ct
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np


def _summarize(samples, total_bytes=None, *, rw_factor=2):
    ordered = sorted(samples)
    med = statistics.median(ordered)
    mean = statistics.fmean(ordered)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))]
    out = dict(median_ms=round(med, 4), mean_ms=round(mean, 4), p95_ms=round(p95, 4),
               min_ms=round(ordered[0], 4), max_ms=round(ordered[-1], 4), n=len(ordered))
    if total_bytes is not None and med > 0:
        out["bandwidth_gb_s"] = round((rw_factor * total_bytes) / (med * 1e6), 2)
    return out


def _d12_shapes():
    import worker
    from benchmark_nanochat_colab_t4 import make_nanochat_config
    m, _ = worker.suite._load_mod("pytorch", "float16")
    from nanochat.gpt import GPT
    cfg, _, _ = make_nanochat_config("d12")
    model = GPT(cfg)
    shapes = [tuple(p.shape) for p in model.parameters()]
    del model
    return shapes


def _worker_micro_fire(shapes, warmup, steps):
    import fire
    from fire import _ffi
    if Path(_ffi.get_lib()._name).resolve() != Path(fire.__file__).resolve().parent / "libfire_ffi.so":
        raise RuntimeError("Requires the installed Linux wheel")
    import dynamic_scaler

    params = [SimpleNamespace(grad=fire.full(sh, 1.0, dtype=fire.float32, device="cuda")) for sh in shapes]
    total_elems = sum(int(np.prod(sh)) for sh in shapes)
    total_bytes = total_elems * 4
    model = SimpleNamespace(parameters=lambda: params)

    os.environ["FIRE_SCALER_LEGACY"] = "1"
    legacy = dynamic_scaler.DynamicScaler(model)
    os.environ["FIRE_SCALER_LEGACY"] = "0"
    fused = dynamic_scaler.DynamicScaler(model)
    check_only = dynamic_scaler.DynamicScaler(model)
    check_only.enable_deferred(id(p) for p in params)
    assert legacy._unscale.__name__ == "unscale"
    assert fused._unscale.__name__ == "unscale_fused"
    assert check_only._unscale.__name__ == "unscale_fused"

    # Bit-exact parity and read-only non-mutation checks on mixed FP16/FP32 tensors.
    rng = np.random.default_rng(73)
    test_shapes = [(1,), (1023,), (1024,), (1025,), (768, 768)]
    for half in (False, True):
        dt = fire.float16 if half else fire.float32
        np_dt = np.float16 if half else np.float32
        raw = [(rng.standard_normal(sh) * 4.0).astype(np_dt) for sh in test_shapes]
        p_leg = [SimpleNamespace(grad=fire.from_numpy(a).to(device="cuda", dtype=dt)) for a in raw]
        p_fus = [SimpleNamespace(grad=fire.from_numpy(a).to(device="cuda", dtype=dt)) for a in raw]
        os.environ["FIRE_SCALER_LEGACY"] = "1"
        s_leg = dynamic_scaler.DynamicScaler(SimpleNamespace(parameters=lambda: p_leg))
        os.environ["FIRE_SCALER_LEGACY"] = "0"
        s_fus = dynamic_scaler.DynamicScaler(SimpleNamespace(parameters=lambda: p_fus))
        assert s_leg.unscale() and s_fus.unscale()
        for a, b in zip(p_leg, p_fus):
            np.testing.assert_array_equal(a.grad.cpu().numpy(), b.grad.cpu().numpy())
        if not half:
            p_ro = [SimpleNamespace(grad=fire.from_numpy(a).to(device="cuda", dtype=dt)) for a in raw]
            s_ro = dynamic_scaler.DynamicScaler(SimpleNamespace(parameters=lambda: p_ro))
            s_ro.enable_deferred(id(p) for p in p_ro)
            s_ro.scale = 256.0
            s_ro.good_steps = 99
            assert s_ro.unscale()
            assert s_ro.scale == 512.0 and s_ro.good_steps == 0 and s_ro.grad_scale == 1.0 / 256.0
            for orig, p in zip(raw, p_ro):
                np.testing.assert_array_equal(p.grad.cpu().numpy(), orig)

    # Inject Inf and NaN at head, middle, and tail of the D12 tensors.
    check_indices = (0, len(params) // 2, len(params) - 1)
    for scaler in (legacy, fused, check_only):
        for idx in check_indices:
            for bad_val in (float("inf"), float("nan")):
                saved = params[idx].grad
                params[idx].grad = fire.full(shapes[idx], bad_val, dtype=fire.float32, device="cuda")
                scaler.scale = 256.0
                scaler.good_steps = 5
                ok = scaler.unscale()
                params[idx].grad = saved
                if ok or scaler.scale != 128.0 or scaler.good_steps != 0 or scaler.grad_scale != 1.0:
                    raise AssertionError(f"Overflow missed by {scaler._unscale.__name__} at tensor {idx} ({bad_val})")

    # Restore clean unit gradients after in-place overflow mutations before read-only checks and timing.
    for p in params:
        p.grad.fill_(1.0)

    # Verify read-only deferred mode leaves all D12 gradients unmutated on finite unscale.
    check_only.scale = 256.0
    check_only.good_steps = 0
    assert check_only.unscale() and check_only.grad_scale == 1.0 / 256.0
    for idx in check_indices:
        np.testing.assert_array_equal(params[idx].grad.cpu().numpy(), np.ones(shapes[idx], dtype=np.float32))

    # Build raw C Grad arrays once to isolate kernel + sync latency from Python metadata overhead.
    c_grads = []
    c_grads_ro = []
    for p in params:
        g = p.grad
        ptr = dynamic_scaler._grad_ptr(g, False)
        c_grads.append(dynamic_scaler._Grad(ptr, g.numel, 0))
        c_grads_ro.append(dynamic_scaler._Grad(ptr, g.numel, 2))
    arr = (dynamic_scaler._Grad * len(c_grads))(*c_grads)
    arr_ro = (dynamic_scaler._Grad * len(c_grads_ro))(*c_grads_ro)
    flag_ptr = dynamic_scaler._grad_ptr(fused._flag, False)

    def time_mode(scaler, raw_arr):
        full_samples = []
        raw_samples = []
        fire.cuda.synchronize()
        for i in range(warmup + steps):
            scale = 2.0 if i % 2 == 0 else 0.5
            scaler.scale = scale
            scaler.good_steps = 0
            t0 = time.perf_counter()
            ok = scaler.unscale()
            dt = (time.perf_counter() - t0) * 1000.0
            if not ok:
                raise RuntimeError("Unexpected overflow during finite timing")
            if i >= warmup:
                full_samples.append(dt)
        fire.cuda.synchronize()
        for i in range(warmup + steps):
            inv = 0.5 if i % 2 == 0 else 2.0
            t0 = time.perf_counter()
            status = scaler._unscale(raw_arr, len(c_grads), inv, flag_ptr)
            dt = (time.perf_counter() - t0) * 1000.0
            if status != 0:
                raise RuntimeError(f"Unexpected status {status} during raw timing")
            if i >= warmup:
                raw_samples.append(dt)
        return full_samples, raw_samples

    # Counterbalanced ABCCBA order across legacy (A), fused (B), and check_only (C).
    leg_full, leg_raw, fus_full, fus_raw, ro_full, ro_raw = [], [], [], [], [], []
    schedule = (
        ("legacy", legacy, arr), ("fused", fused, arr), ("check_only", check_only, arr_ro),
        ("check_only", check_only, arr_ro), ("fused", fused, arr), ("legacy", legacy, arr),
    )
    for name, sc, raw_arr in schedule:
        fs, rs = time_mode(sc, raw_arr)
        if name == "legacy":
            leg_full.extend(fs)
            leg_raw.extend(rs)
        elif name == "fused":
            fus_full.extend(fs)
            fus_raw.extend(rs)
        else:
            ro_full.extend(fs)
            ro_raw.extend(rs)

    return dict(
        tensor_count=len(shapes), total_elements=total_elems, total_bytes=total_bytes,
        parity_and_overflow_checks="passed",
        fire_legacy=dict(full=_summarize(leg_full, total_bytes), kernel=_summarize(leg_raw, total_bytes)),
        fire_fused=dict(full=_summarize(fus_full, total_bytes), kernel=_summarize(fus_raw, total_bytes)),
        fire_check_only=dict(
            full=_summarize(ro_full, total_bytes, rw_factor=1),
            kernel=_summarize(ro_raw, total_bytes, rw_factor=1),
        ),
    )


def _worker_micro_pytorch(shapes, warmup, steps):
    import torch
    from torch_d12 import TorchScaler

    params = [SimpleNamespace(grad=g, device=g.device)
              for g in (torch.full(sh, 1.0, dtype=torch.float32, device="cuda") for sh in shapes)]
    total_elems = sum(int(np.prod(sh)) for sh in shapes)
    total_bytes = total_elems * 4
    scaler = TorchScaler(SimpleNamespace(parameters=lambda: params))

    for idx in (0, len(params) // 2, len(params) - 1):
        for bad_val in (float("inf"), float("nan")):
            saved = params[idx].grad
            params[idx].grad = torch.full(shapes[idx], bad_val, dtype=torch.float32, device="cuda")
            scaler.scale = 256.0
            scaler.good_steps = 5
            ok = scaler.unscale()
            params[idx].grad = saved
            if ok or scaler.scale != 128.0 or scaler.good_steps != 0:
                raise AssertionError(f"TorchScaler missed overflow at tensor {idx} ({bad_val})")

    grads = [p.grad for p in params]
    full_samples, raw_samples = [], []
    torch.cuda.synchronize()
    for i in range(warmup + steps):
        scaler.scale = 2.0 if i % 2 == 0 else 0.5
        scaler.good_steps = 0
        t0 = time.perf_counter()
        ok = scaler.unscale()
        dt = (time.perf_counter() - t0) * 1000.0
        if not ok:
            raise RuntimeError("Unexpected overflow during PyTorch timing")
        if i >= warmup:
            full_samples.append(dt)
    torch.cuda.synchronize()
    for i in range(warmup + steps):
        scaler.flag.zero_()
        scaler.inverse.fill_(0.5 if i % 2 == 0 else 2.0)
        t0 = time.perf_counter()
        torch._amp_foreach_non_finite_check_and_unscale_(grads, scaler.flag, scaler.inverse)
        bad = scaler.flag.item() != 0
        dt = (time.perf_counter() - t0) * 1000.0
        if bad:
            raise RuntimeError("Unexpected overflow during raw PyTorch timing")
        if i >= warmup:
            raw_samples.append(dt)

    return dict(
        tensor_count=len(shapes), total_elements=total_elems, total_bytes=total_bytes,
        overflow_checks="passed",
        pytorch_foreach=dict(full=_summarize(full_samples, total_bytes), kernel=_summarize(raw_samples, total_bytes)),
    )


def _worker_phase(mode, seed, warmup, steps):
    is_fire = mode != "pytorch_stable"
    if is_fire:
        import fire
        from fire import _ffi
        if Path(_ffi.get_lib()._name).resolve() != Path(fire.__file__).resolve().parent / "libfire_ffi.so":
            raise RuntimeError("Requires the installed Linux wheel")
    import worker
    import benchmark_nanochat_colab_t4 as bench_mod
    from benchmark_nanochat_colab_t4 import (
        configure_fp16_mlp, get_peak_cpu_mib, install_fp32_backout, install_fp32_weight_grad,
        install_fused_adamw, install_scaled_mlp, make_nanochat_config, measure_optimizer_phases,
    )
    from real_data import ROOT as DATA_ROOT

    fw = "fire" if is_fire else "pytorch"
    m, sync = worker.suite._load_mod(fw, "float16")
    from nanochat.gpt import GPT
    m.manual_seed(seed)
    m.cuda.manual_seed_all(seed)
    cfg, b, t = make_nanochat_config("d12")
    model = GPT(cfg)
    model.init_weights()
    model.to("cuda")
    gc.collect()
    if is_fire and hasattr(m, "empty_cache"):
        m.empty_cache("cpu")
    init = Path(f"target/p{seed}/init.npz")
    with np.load(init, allow_pickle=False) as weights, m.no_grad():
        for name, dst in model.named_parameters():
            src = np.ascontiguousarray(weights[name]).reshape(tuple(dst.shape))
            t_cpu = m.from_numpy(src)
            dst.copy_(t_cpu.to(device="cuda", dtype=dst.dtype))
            del t_cpu, src
    gc.collect()
    if is_fire and hasattr(m, "empty_cache"):
        m.empty_cache("cpu")
    if is_fire:
        install_fused_adamw(m)
        configure_fp16_mlp(model, m, "fire", "float16", "d12")
        install_fp32_weight_grad(model)
    else:
        from torch_d12 import install_fp32_weight_grad as torch_fp32_dw
        install_scaled_mlp(model, m, restore_fp32=True)
        torch_fp32_dw(model)
        install_fp32_backout(model, full_stream=True)
    opt = model.setup_optimizer()
    engine = None
    if is_fire:
        import native_muon
        engine = native_muon.install(m, opt, "gram", return_engine=True)
        assert engine.stats["tc"]
    group, = [g for g in opt.param_groups if any(p is model.x0_lambdas for p in g["params"])]
    group["lr"] = min(group["lr"], 0.05)
    from lr_schedule import Schedule
    schedule = Schedule(opt, engine, 3000, "decay")
    if is_fire:
        from dynamic_scaler import DynamicScaler
        scaler = DynamicScaler(model)
    else:
        from torch_d12 import TorchScaler
        scaler = TorchScaler(model)

    multi_adamw = None
    if is_fire and mode == "fire_full":
        install_multi_adamw = getattr(bench_mod, "install_multi_adamw", None)
        if callable(install_multi_adamw):
            res = install_multi_adamw(m, opt, grad_scale_getter=lambda: scaler.grad_scale)
            if isinstance(res, dict):
                multi_adamw = res
        if (
            os.getenv("FIRE_DEFER_UNSCALE", "1") != "0"
            and isinstance(multi_adamw, dict)
            and multi_adamw.get("enabled") is True
            and engine is not None
            and hasattr(scaler, "enable_deferred")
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
                scaler.enable_deferred(covered)

    def run_opt(fn):
        if engine is not None:
            engine.grad_scale = getattr(scaler, "grad_scale", 1.0)
        try:
            return fn()
        finally:
            if engine is not None:
                engine.grad_scale = 1.0
            if hasattr(scaler, "grad_scale"):
                scaler.grad_scale = 1.0

    with np.load(DATA_ROOT / "batches.npz", allow_pickle=False) as data:
        train_xy = data["train"]

    def get_batch(i):
        return [m.from_numpy(a[i]).to(device="cuda", dtype=m.int64) for a in train_xy]

    # Warmup steps
    step_idx = 0
    for _ in range(warmup):
        step_idx += 1
        schedule.begin(step_idx)
        x, y = get_batch(step_idx - 1)
        loss = model(x, targets=y)
        (loss * scaler.scale).backward()
        assert scaler.unscale()
        run_opt(opt.step)
        opt.zero_grad(set_to_none=True)
        sync()

    # Unsynchronized end-to-end steps
    if is_fire:
        m.reset_peak_memory("cuda")
        m.reset_execution_stats()
    else:
        m.cuda.reset_peak_memory_stats()
    e2e_ms = []
    for _ in range(steps):
        step_idx += 1
        t0 = time.perf_counter()
        schedule.begin(step_idx)
        x, y = get_batch(step_idx - 1)
        loss = model(x, targets=y)
        _ = float(loss.item())
        (loss * scaler.scale).backward()
        assert scaler.unscale()
        run_opt(opt.step)
        opt.zero_grad(set_to_none=True)
        sync()
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)

    exec_stats = {k: int(m.execution_stats()[k]) for k in ("cuda_ops", "cpu_ops", "cpu_fallback_ops")} if is_fire else {}
    if is_fire and exec_stats.get("cpu_fallback_ops", 0) != 0:
        raise RuntimeError(f"Non-zero CPU fallbacks in {mode}: {exec_stats}")
    vm_hwm, _ = get_peak_cpu_mib()
    if is_fire:
        ms = m.memory_stats("cuda")
        vram = dict(peak_active_mib=round(ms["peak_active_bytes"] / 1048576, 3),
                    reserved_pooled_mib=round(ms["reserved_pooled_bytes"] / 1048576, 3))
    else:
        vram = dict(peak_active_mib=round(m.cuda.max_memory_allocated() / 1048576, 3),
                    reserved_pooled_mib=round(m.cuda.max_memory_reserved() / 1048576, 3))

    # Synchronized phase breakdown (measure_optimizer_phases includes opt.zero_grad).
    phases = {k: [] for k in ("forward_loss", "backward", "unscale", "optimizer_adamw", "optimizer_muon")}
    for _ in range(steps):
        step_idx += 1
        schedule.begin(step_idx)
        x, y = get_batch(step_idx - 1)
        sync()
        t0 = time.perf_counter()
        loss = model(x, targets=y)
        _ = float(loss.item())
        sync()
        phases["forward_loss"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        (loss * scaler.scale).backward()
        sync()
        phases["backward"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        assert scaler.unscale()
        sync()
        phases["unscale"].append((time.perf_counter() - t0) * 1000.0)

        opt_ms, _ = run_opt(lambda: measure_optimizer_phases(opt, sync, None))
        phases["optimizer_adamw"].append(opt_ms["optimizer_adamw"])
        phases["optimizer_muon"].append(opt_ms["optimizer_muon"])

    return dict(
        mode=mode, framework=fw, seed=seed, warmup=warmup, steps=steps,
        scaler_kernel=scaler._unscale.__name__ if is_fire else "torch_amp_foreach",
        e2e_step=_summarize(e2e_ms),
        phases={k: _summarize(v) for k, v in phases.items()},
        peak_cpu_hwm_mib=vm_hwm, vram=vram, execution_stats=exec_stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--micro-warmup", type=int, default=15)
    parser.add_argument("--micro-steps", type=int, default=60)
    parser.add_argument("--phase-warmup", type=int, default=4)
    parser.add_argument("--phase-steps", type=int, default=12)
    parser.add_argument("--worker", choices=["micro_fire", "micro_pytorch", "fire_full", "fire_legacy", "pytorch_stable"],
                        help=argparse.SUPPRESS)
    parser.add_argument("--shapes-json", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        if args.worker == "micro_fire":
            shapes = [tuple(s) for s in json.loads(args.shapes_json.read_text())]
            res = _worker_micro_fire(shapes, args.micro_warmup, args.micro_steps)
        elif args.worker == "micro_pytorch":
            shapes = [tuple(s) for s in json.loads(args.shapes_json.read_text())]
            res = _worker_micro_pytorch(shapes, args.micro_warmup, args.micro_steps)
        else:
            res = _worker_phase(args.worker, args.seed, args.phase_warmup, args.phase_steps)
        args.out.write_text(json.dumps(res, indent=2, allow_nan=False))
        return

    from paired_d12 import worker_environment
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shapes = _d12_shapes()
    shapes_file = args.out.with_suffix(".shapes.json")
    shapes_file.write_text(json.dumps(shapes))

    def run_worker(name, env_key):
        tmp_out = args.out.with_suffix(f".{name}.json")
        cmd = [sys.executable, "-u", __file__, "--worker", name, "--out", str(tmp_out),
               "--seed", str(args.seed), "--micro-warmup", str(args.micro_warmup),
               "--micro-steps", str(args.micro_steps), "--phase-warmup", str(args.phase_warmup),
               "--phase-steps", str(args.phase_steps), "--shapes-json", str(shapes_file)]
        print("RUN", name, flush=True)
        subprocess.run(cmd, env=worker_environment(env_key), check=True)
        data = json.loads(tmp_out.read_text())
        tmp_out.unlink(missing_ok=True)
        return data

    try:
        micro_fire = run_worker("micro_fire", "full")
        micro_pt = run_worker("micro_pytorch", "pytorch")
        phases = {
            "fire_full": run_worker("fire_full", "full"),
            "fire_legacy": run_worker("fire_legacy", "legacy"),
            "pytorch_stable": run_worker("pytorch_stable", "pytorch"),
        }
    finally:
        shapes_file.unlink(missing_ok=True)

    summary = dict(
        micro=dict(fire=micro_fire, pytorch=micro_pt),
        phases=phases,
    )
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
