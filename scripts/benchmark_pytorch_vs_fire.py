#!/usr/bin/env python3
"""Rigorous PyTorch vs Fire benchmark suite following fire/.AGENTS.md methodology.

Measures:
1. Build time (clean and incremental Cargo workspace release builds).
2. Graph / kernel compilation latency (backend compile timer, cold empty-cache first call,
   and warm cached call, with explicit GPU `clFinish` synchronization).
3. CPU process peak RAM (fresh OS subprocess per repetition via Win32 GetProcessMemoryInfo)
   for identical Inference and full 1-step Training (forward + backward + AdamW).
4. iGPU shared-memory allocator stats (`Intel(R) UHD Graphics`, OpenCL 3.0 NEO) reported
   separately from host process RAM to avoid double-counting unified memory pages.
5. Discrete GPU memory (marked `belum terukur` when no discrete GPU is present).

Outputs:
- `report/banchmark pytorch vs fire/benchmark_report.md`
- `report/banchmark pytorch vs fire/benchmark_results.json`
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = ROOT / "python"
REPORT_DIR = ROOT / "report" / "banchmark pytorch vs fire"
REPS_MEM = 5
REPS_COMPILE = 5
REPS_INC_BUILD = 3


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_process_peak_memory_bytes() -> tuple[int, int]:
    """Return `(peak_working_set_bytes, peak_commit_or_vpeak_bytes)` on Windows or Linux."""
    if os.name == "nt":
        psapi = ctypes.WinDLL("psapi.dll")
        kernel32 = ctypes.WinDLL("kernel32.dll")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(pmc)
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        if ok:
            return int(pmc.PeakWorkingSetSize), int(pmc.PeakPagefileUsage)
    elif sys.platform.startswith("linux"):
        vm_hwm = 0
        vm_peak = 0
        status_path = Path("/proc/self/status")
        if status_path.exists():
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        vm_hwm = int(parts[1]) * 1024
                elif line.startswith("VmPeak:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        vm_peak = int(parts[1]) * 1024
        if vm_hwm == 0:
            import resource

            vm_hwm = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        return vm_hwm, vm_peak or vm_hwm
    return 0, 0


def ffi_lib_filename() -> str:
    if os.name == "nt":
        return "fire_ffi.dll"
    if sys.platform == "darwin":
        return "libfire_ffi.dylib"
    return "libfire_ffi.so"


def run_worker_case(case_name: str, extra_args: list[str] | None = None) -> dict[str, Any]:
    """Run a single benchmark measurement inside a fresh child OS process."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PYTHON_DIR)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", case_name]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker '{case_name}' failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def worker_dispatch(case_name: str) -> dict[str, Any]:
    """Executed inside an isolated fresh OS process for unbiased memory & cold-cache timing."""
    if str(PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(PYTHON_DIR))

    if case_name == "check_igpu":
        import fire

        avail = fire.igpu_is_available()
        return {
            "available": avail,
            "device_name": fire.device_name("igpu") if avail else "unavailable",
            "is_cpu_icd": os.environ.get("FIRE_OPENCL_ALLOW_CPU_ICD") == "1",
        }

    if case_name == "pytorch_cpu_inference":
        import torch
        import torch.nn.functional as F

        torch.manual_seed(42)
        b, d, h = 32, 512, 1024
        x = torch.randn(b, d, dtype=torch.float32)
        w1 = torch.randn(h, d, dtype=torch.float32) * (d ** -0.5)
        w2 = torch.randn(d, h, dtype=torch.float32) * (h ** -0.5)
        w3 = torch.randn(h, d, dtype=torch.float32) * (d ** -0.5)
        w4 = torch.randn(d, h, dtype=torch.float32) * (h ** -0.5)
        nw1 = torch.ones(d, dtype=torch.float32)
        nw2 = torch.ones(d, dtype=torch.float32)
        t0 = time.perf_counter()
        with torch.no_grad():
            y = F.silu(x @ w1.t()) @ w2.t()
            y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw1
            y = F.silu(y @ w3.t()) @ w4.t()
            y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw2
            checksum = float(y.sum().item())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_ws, peak_pf = get_process_peak_memory_bytes()
        return {
            "elapsed_ms": elapsed_ms,
            "peak_ws_mb": peak_ws / (1024 * 1024),
            "peak_commit_mb": peak_pf / (1024 * 1024),
            "checksum": checksum,
            "device": "cpu",
            "backend": f"pytorch {torch.__version__}",
        }

    if case_name == "fire_cpu_inference":
        import fire

        fire.reset_peak_memory("cpu")
        fire.reset_execution_stats()
        b, d, h = 32, 512, 1024
        x = fire.randn((b, d), seed=42, device="cpu")
        l1 = fire.nn.Linear(d, h, bias=False, seed=1, device="cpu")
        l2 = fire.nn.Linear(h, d, bias=False, seed=2, device="cpu")
        l3 = fire.nn.Linear(d, h, bias=False, seed=3, device="cpu")
        l4 = fire.nn.Linear(h, d, bias=False, seed=4, device="cpu")
        n1 = fire.nn.RMSNorm(d, eps=1e-5, device="cpu")
        n2 = fire.nn.RMSNorm(d, eps=1e-5, device="cpu")
        t0 = time.perf_counter()
        with fire.no_grad():
            y = n1(l2(fire.ops.silu(l1(x))))
            y = n2(l4(fire.ops.silu(l3(y))))
            checksum = float(fire.ops.sum(fire.ops.sum(y, 0), 0).item())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_ws, peak_pf = get_process_peak_memory_bytes()
        ms = fire.memory_stats("cpu")
        ex = fire.execution_stats()
        return {
            "elapsed_ms": elapsed_ms,
            "peak_ws_mb": peak_ws / (1024 * 1024),
            "peak_commit_mb": peak_pf / (1024 * 1024),
            "alloc_peak_active_mb": ms["peak_active_bytes"] / (1024 * 1024),
            "alloc_reserved_pooled_mb": ms["reserved_pooled_bytes"] / (1024 * 1024),
            "checksum": checksum,
            "device": "cpu",
            "execution_stats": ex,
        }

    if case_name == "fire_cpu_inference_int8":
        import fire

        fire.reset_peak_memory("cpu")
        fire.reset_execution_stats()
        b, d, h = 32, 512, 1024
        x = fire.randn((b, d), seed=42, device="cpu")
        q1 = fire.nn.Int8Linear.from_linear(fire.nn.Linear(d, h, bias=False, seed=1, device="cpu"))
        q2 = fire.nn.Int8Linear.from_linear(fire.nn.Linear(h, d, bias=False, seed=2, device="cpu"))
        q3 = fire.nn.Int8Linear.from_linear(fire.nn.Linear(d, h, bias=False, seed=3, device="cpu"))
        q4 = fire.nn.Int8Linear.from_linear(fire.nn.Linear(h, d, bias=False, seed=4, device="cpu"))
        n1 = fire.nn.RMSNorm(d, eps=1e-5, device="cpu")
        n2 = fire.nn.RMSNorm(d, eps=1e-5, device="cpu")
        fire.empty_cache("cpu")
        fire.reset_peak_memory("cpu")
        t0 = time.perf_counter()
        with fire.no_grad():
            y = n1(q2(fire.ops.silu(q1(x))))
            y = n2(q4(fire.ops.silu(q3(y))))
            checksum = float(fire.ops.sum(fire.ops.sum(y, 0), 0).item())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_ws, peak_pf = get_process_peak_memory_bytes()
        ms = fire.memory_stats("cpu")
        weight_mb = (q1.weight_bytes + q2.weight_bytes + q3.weight_bytes + q4.weight_bytes) / (1024 * 1024)
        return {
            "elapsed_ms": elapsed_ms,
            "peak_ws_mb": peak_ws / (1024 * 1024),
            "peak_commit_mb": peak_pf / (1024 * 1024),
            "alloc_peak_active_mb": ms["peak_active_bytes"] / (1024 * 1024),
            "quant_weight_mb": weight_mb,
            "checksum": checksum,
            "device": "cpu",
        }

    if case_name == "pytorch_cpu_training_step":
        import torch
        import torch.nn.functional as F

        torch.manual_seed(42)
        b, d, h, v = 32, 256, 512, 256
        x = torch.randn(b, d, dtype=torch.float32)
        targets = torch.arange(b, dtype=torch.int64) % v
        w1 = torch.nn.Parameter(torch.randn(h, d) * (d ** -0.5))
        b1 = torch.nn.Parameter(torch.zeros(h))
        nw = torch.nn.Parameter(torch.ones(h))
        w2 = torch.nn.Parameter(torch.randn(v, h) * (h ** -0.5))
        opt = torch.optim.AdamW([w1, b1, nw, w2], lr=1e-3, weight_decay=0.01)

        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        h1 = F.silu(x @ w1.t() + b1)
        h2 = h1 * torch.rsqrt(h1.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw
        logits = h2 @ w2.t()
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        opt.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_ws, peak_pf = get_process_peak_memory_bytes()
        param_count = w1.numel() + b1.numel() + nw.numel() + w2.numel()
        return {
            "elapsed_ms": elapsed_ms,
            "peak_ws_mb": peak_ws / (1024 * 1024),
            "peak_commit_mb": peak_pf / (1024 * 1024),
            "opt_state_mb": (param_count * 8) / (1024 * 1024),
            "loss": float(loss.item()),
            "device": "cpu",
        }

    if case_name in ("fire_cpu_training_step", "fire_cpu_training_step_8bit"):
        import fire

        fire.reset_peak_memory("cpu")
        fire.reset_execution_stats()
        b, d, h, v = 32, 256, 512, 256
        x = fire.randn((b, d), seed=42, device="cpu")
        targets = fire.tensor([i % v for i in range(b)], dtype="i32", device="cpu")
        l1 = fire.nn.Linear(d, h, bias=True, seed=1, device="cpu")
        norm = fire.nn.RMSNorm(h, eps=1e-5, device="cpu")
        l2 = fire.nn.Linear(h, v, bias=False, seed=2, device="cpu")
        params = l1.parameters() + norm.parameters() + l2.parameters()
        opt = (
            fire.optim.AdamW8bit(params, lr=1e-3, weight_decay=0.01)
            if case_name.endswith("8bit")
            else fire.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
        )

        t0 = time.perf_counter()
        opt.zero_grad()
        h1 = fire.ops.silu(l1(x))
        h2 = norm(h1)
        logits = l2(h2)
        loss = fire.ops.cross_entropy(logits, targets)
        loss.backward()
        opt.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_ws, peak_pf = get_process_peak_memory_bytes()
        ms = fire.memory_stats("cpu")
        ex = fire.execution_stats()
        return {
            "elapsed_ms": elapsed_ms,
            "peak_ws_mb": peak_ws / (1024 * 1024),
            "peak_commit_mb": peak_pf / (1024 * 1024),
            "alloc_peak_active_mb": ms["peak_active_bytes"] / (1024 * 1024),
            "alloc_reserved_pooled_mb": ms["reserved_pooled_bytes"] / (1024 * 1024),
            "opt_state_mb": opt.state_bytes / (1024 * 1024),
            "loss": float(loss.item()),
            "device": "cpu",
            "execution_stats": ex,
        }

    if case_name == "pytorch_cpu_compile":
        import torch
        import torch.nn.functional as F

        torch.manual_seed(42)
        x = torch.randn(64, 512, dtype=torch.float32)
        scale = torch.randn(64, 512, dtype=torch.float32)
        bias = torch.randn(64, 512, dtype=torch.float32)
        res = torch.randn(64, 512, dtype=torch.float32)
        nw = torch.ones(512, dtype=torch.float32)

        def fused_fn(a, s, b_, r, w):
            h = F.silu(a * s + b_) + r
            return h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w

        backend_used = "inductor"
        inductor_error = None
        try:
            compiled = torch.compile(fused_fn, backend="inductor")
            t0 = time.perf_counter()
            out_cold = compiled(x, scale, bias, res, nw)
            cold_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:  # noqa: BLE001
            inductor_error = str(exc).splitlines()[0][:200]
            backend_used = "aot_eager"
            compiled = torch.compile(fused_fn, backend="aot_eager")
            t0 = time.perf_counter()
            out_cold = compiled(x, scale, bias, res, nw)
            cold_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        out_warm = compiled(x, scale, bias, res, nw)
        warm_ms = (time.perf_counter() - t1) * 1000.0
        return {
            "backend_used": backend_used,
            "inductor_error": inductor_error,
            "cold_first_call_ms": cold_ms,
            "warm_cached_call_ms": warm_ms,
            "checksum": float(out_warm.sum().item()),
        }

    if case_name in ("fire_cpu_compile", "fire_igpu_compile"):
        import fire

        dev = "igpu" if case_name == "fire_igpu_compile" else "cpu"
        fire.clear_kernel_cache()
        fire.reset_peak_memory(dev)
        fire.reset_execution_stats()

        x = fire.randn((64, 512), seed=1, device=dev)
        scale = fire.randn((64, 512), seed=2, device=dev)
        bias = fire.randn((64, 512), seed=3, device=dev)
        res = fire.randn((64, 512), seed=4, device=dev)
        nw = fire.ones((512,), dtype="f32", device=dev)
        fire.synchronize(dev)

        def build_graph():
            g = fire.Graph()
            vx = g.input((64, 512), "f32")
            vs = g.input((64, 512), "f32")
            vb = g.input((64, 512), "f32")
            vr = g.input((64, 512), "f32")
            vw = g.input((512,), "f32")
            t0 = g.binary("mul", vx, vs)
            t1 = g.binary("add", t0, vb)
            t2 = g.unary("silu", t1)
            t3 = g.binary("add", t2, vr)
            out = g.rms_norm(t3, vw, 1e-5)
            return g, out

        # Cold first call (empty cache): compile + execute + sync
        t0 = time.perf_counter()
        g_cold, out_id = build_graph()
        cg_cold = g_cold.compile(out_id, device=dev)
        y_cold = cg_cold(x, scale, bias, res, nw)
        fire.synchronize(dev)
        cold_first_call_ms = (time.perf_counter() - t0) * 1000.0
        cold_report = cg_cold.report

        # Warm cached call (populated cache): compile from cache + execute + sync
        t1 = time.perf_counter()
        g_warm, out_id2 = build_graph()
        cg_warm = g_warm.compile(out_id2, device=dev)
        y_warm = cg_warm(x, scale, bias, res, nw)
        fire.synchronize(dev)
        warm_cached_call_ms = (time.perf_counter() - t1) * 1000.0
        warm_report = cg_warm.report

        # Execution-only warm call
        t2 = time.perf_counter()
        y_exec = cg_warm(x, scale, bias, res, nw)
        fire.synchronize(dev)
        warm_exec_only_ms = (time.perf_counter() - t2) * 1000.0

        ms = fire.memory_stats(dev)
        ex = fire.execution_stats()
        peak_ws, peak_pf = get_process_peak_memory_bytes()
        return {
            "device": dev,
            "device_name": fire.device_name(dev),
            "cold_compile_phase_ms": cold_report["compile_phase_ms"],
            "cold_kernel_compile_ms": cold_report["kernel_compile_ms"],
            "cold_cache_hit": cold_report["kernel_cache_hit"],
            "cold_first_call_ms": cold_first_call_ms,
            "warm_compile_phase_ms": warm_report["compile_phase_ms"],
            "warm_kernel_compile_ms": warm_report["kernel_compile_ms"],
            "warm_cache_hit": warm_report["kernel_cache_hit"],
            "warm_cached_call_ms": warm_cached_call_ms,
            "warm_exec_only_ms": warm_exec_only_ms,
            "fused_groups": cold_report["fused_groups"],
            "memory_plan": cold_report["memory_plan"],
            "alloc_peak_active_mb": ms["peak_active_bytes"] / (1024 * 1024),
            "alloc_reserved_pooled_mb": ms["reserved_pooled_bytes"] / (1024 * 1024),
            "process_peak_ws_mb": peak_ws / (1024 * 1024),
            "process_peak_commit_mb": peak_pf / (1024 * 1024),
            "execution_stats": ex,
            "checksum": float(sum(y_exec.tolist()[0])),
        }

    if case_name == "fire_igpu_inference":
        import fire

        fire.reset_peak_memory("igpu")
        fire.reset_execution_stats()
        b, d, h = 32, 512, 1024
        x = fire.randn((b, d), seed=42, device="igpu")
        l1 = fire.nn.Linear(d, h, bias=False, seed=1, device="igpu")
        l2 = fire.nn.Linear(h, d, bias=False, seed=2, device="igpu")
        n1 = fire.nn.RMSNorm(d, eps=1e-5, device="igpu")
        fire.synchronize("igpu")
        t0 = time.perf_counter()
        with fire.no_grad():
            y = n1(l2(fire.ops.silu(l1(x))))
            fire.synchronize("igpu")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_igpu = fire.memory_stats("igpu")
        ex = fire.execution_stats()
        peak_ws, peak_pf = get_process_peak_memory_bytes()
        return {
            "elapsed_ms": elapsed_ms,
            "igpu_pool_peak_active_mb": ms_igpu["peak_active_bytes"] / (1024 * 1024),
            "igpu_pool_reserved_mb": ms_igpu["reserved_pooled_bytes"] / (1024 * 1024),
            "process_peak_ws_mb": peak_ws / (1024 * 1024),
            "process_peak_commit_mb": peak_pf / (1024 * 1024),
            "device": "igpu",
            "device_name": fire.device_name("igpu"),
            "execution_stats": ex,
        }

    raise ValueError(f"Unknown worker case: {case_name}")


def measure_pytorch_cpp_builds(pytorch_src_dir: Path, jobs: int) -> dict[str, Any]:
    """Measure clean & incremental minimal CPU-only PyTorch C++ libtorch build from source."""
    build_script = pytorch_src_dir / "tools" / "build_libtorch.py"
    if not build_script.exists():
        raise FileNotFoundError(f"Expected PyTorch libtorch build script not found: {build_script}")

    pytorch_build_root = pytorch_src_dir.parent / "pytorch-libtorch-build"
    if pytorch_build_root.exists():
        shutil.rmtree(pytorch_build_root)
    pytorch_build_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "CMAKE_BUILD_TYPE": "Release",
            "CMAKE_GENERATOR": "Ninja",
            "CMAKE_POLICY_VERSION_MINIMUM": "3.5",
            "BUILD_SHARED_LIBS": "ON",
            "BUILD_PYTHON": "OFF",
            "BUILD_TEST": "0",
            "BUILD_BINARY": "0",
            "USE_CUDA": "0",
            "USE_ROCM": "0",
            "USE_XPU": "0",
            "USE_DISTRIBUTED": "0",
            "USE_MKLDNN": "0",
            "USE_NNPACK": "0",
            "USE_QNNPACK": "0",
            "USE_XNNPACK": "0",
            "USE_PYTORCH_QNNPACK": "0",
            "USE_FBGEMM": "0",
            "USE_KINETO": "0",
            "USE_ITT": "0",
            "CCACHE_DISABLE": "1",
            "SCCACHE_DISABLE": "1",
            "MAX_JOBS": str(jobs),
        }
    )
    if shutil.which("clang") and shutil.which("clang++"):
        env.setdefault("CC", "clang")
        env.setdefault("CXX", "clang++")
    if shutil.which("ld.lld"):
        env["USE_LD_LLD"] = "1"
        env["LDFLAGS"] = (env.get("LDFLAGS", "") + " -fuse-ld=lld").strip()

    build_cmd = [sys.executable, str(build_script)]
    target_cpp = pytorch_src_dir / "aten" / "src" / "ATen" / "native" / "Linear.cpp"
    if not target_cpp.exists():
        raise FileNotFoundError(f"Expected PyTorch C++ source file not found: {target_cpp}")
    original_cpp = target_cpp.read_text(encoding="utf-8")
    inc_times: list[float] = []

    try:
        print("   -> Building PyTorch C++ libtorch (clean Release)...", flush=True)
        t0 = time.perf_counter()
        clean_proc = subprocess.run(build_cmd, cwd=str(pytorch_build_root), env=env, check=False)
        clean_s = time.perf_counter() - t0
        if clean_proc.returncode != 0:
            raise RuntimeError(f"PyTorch C++ clean libtorch build failed (rc={clean_proc.returncode})")

        for i in range(REPS_INC_BUILD):
            print(f"   -> Building PyTorch C++ libtorch (incremental {i + 1}/{REPS_INC_BUILD})...", flush=True)
            target_cpp.write_text(original_cpp + f"\n// bench_touch_{i}\n", encoding="utf-8", newline="\n")
            ts = time.perf_counter()
            inc_proc = subprocess.run(build_cmd, cwd=str(pytorch_build_root), env=env, check=False)
            dt = time.perf_counter() - ts
            if inc_proc.returncode != 0:
                raise RuntimeError(
                    f"PyTorch C++ incremental libtorch build failed on rep {i + 1} (rc={inc_proc.returncode})"
                )
            inc_times.append(dt)
    finally:
        target_cpp.write_text(original_cpp, encoding="utf-8", newline="\n")
        shutil.rmtree(pytorch_build_root, ignore_errors=True)

    return {
        "scope": "PyTorch C++ libtorch CPU-only minimal (BUILD_PYTHON=OFF BUILD_TEST=0 USE_CUDA=0 USE_DISTRIBUTED=0 USE_MKLDNN=0)",
        "clean_command": "MAX_JOBS=<jobs> CCACHE_DISABLE=1 python tools/build_libtorch.py",
        "clean_reps": 1,
        "clean_median_s": round(clean_s, 3),
        "incremental_command": "python tools/build_libtorch.py (after editing aten/src/ATen/native/Linear.cpp)",
        "incremental_reps": REPS_INC_BUILD,
        "incremental_runs_s": [round(x, 3) for x in inc_times],
        "incremental_median_s": round(statistics.median(inc_times), 3),
    }


def measure_cargo_builds(
    pytorch_src_dir: Path | None = None,
    cargo_offline: bool = False,
    cargo_jobs: int | None = None,
) -> dict[str, Any]:
    """Measure clean release build and incremental release build after touching linear.rs."""
    jobs = cargo_jobs or int(os.environ.get("CARGO_BUILD_JOBS") or (os.cpu_count() or 2))
    offline = cargo_offline or (os.environ.get("CARGO_NET_OFFLINE", "").lower() == "true")
    extra_flags = ["-j", str(jobs)]
    if offline:
        extra_flags.append("--offline")

    clean_dir = ROOT / "target_clean_bench"
    if clean_dir.exists():
        shutil.rmtree(clean_dir)

    clean_cmd = ["cargo", "build", "--release", "--workspace", *extra_flags, "--target-dir", str(clean_dir)]
    t0 = time.perf_counter()
    proc = subprocess.run(clean_cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    clean_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Clean build failed:\n{proc.stderr}")
    if clean_dir.exists():
        shutil.rmtree(clean_dir)

    # Incremental build: touch crates/fire-nn/src/linear.rs (whitespace toggle) and rebuild release
    target_src = ROOT / "crates" / "fire-nn" / "src" / "linear.rs"
    original_src = target_src.read_text(encoding="utf-8")
    inc_cmd = ["cargo", "build", "--release", "--workspace", *extra_flags]
    inc_times: list[float] = []
    lib_name = ffi_lib_filename()
    try:
        for i in range(REPS_INC_BUILD):
            marker = f"\n// bench_touch_{i}\n"
            target_src.write_text(original_src + marker, encoding="utf-8", newline="\n")
            ts = time.perf_counter()
            p = subprocess.run(inc_cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
            dt = time.perf_counter() - ts
            if p.returncode != 0:
                raise RuntimeError(f"Incremental build failed:\n{p.stderr}")
            inc_times.append(dt)
    finally:
        target_src.write_text(original_src, encoding="utf-8", newline="\n")
        subprocess.run(inc_cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
        built_lib = ROOT / "target" / "release" / lib_name
        if built_lib.exists():
            shutil.copy2(built_lib, PYTHON_DIR / "fire" / lib_name)

    pytorch_build = (
        measure_pytorch_cpp_builds(pytorch_src_dir, jobs)
        if pytorch_src_dir is not None
        else None
    )

    return {
        "scope": "10-crate Cargo workspace (fire-types..fire-cli)",
        "profile": "release (opt-level=3, lto=thin, codegen-units=4)",
        "backends": "cpu + igpu_opencl (dynamic OpenCL ICD) + meta",
        "jobs": jobs,
        "cache_state": (
            "offline local Cargo registry cache, zero proc-macros"
            if offline
            else "online crates.io (Cargo registry cache), zero proc-macros"
        ),
        "clean_command": " ".join(clean_cmd),
        "clean_reps": 1,
        "clean_median_s": round(clean_s, 3),
        "incremental_command": f"{' '.join(inc_cmd)} (after editing crates/fire-nn/src/linear.rs)",
        "incremental_reps": REPS_INC_BUILD,
        "incremental_runs_s": [round(x, 3) for x in inc_times],
        "incremental_median_s": round(statistics.median(inc_times), 3),
        "pytorch_build": pytorch_build,
        "pytorch_comparable": (
            f"Diukur langsung pada runner yang sama ({pytorch_build['scope']})"
            if pytorch_build is not None
            else "belum terukur (PyTorch terpasang berupa wheel pra-kompilasi; jalankan dengan --pytorch-src-dir atau workflow benchmark.yml di GitHub Actions untuk mengukur build C++ dari source)"
        ),
    }


def collect_versions() -> dict[str, str]:
    def cmd_out(args: list[str]) -> str:
        p = subprocess.run(args, capture_output=True, text=True, check=False)
        return p.stdout.strip().splitlines()[0] if p.stdout.strip() else "unknown"

    import torch

    if str(PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(PYTHON_DIR))
    import fire

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "rustc": cmd_out(["rustc", "--version"]),
        "cargo": cmd_out(["cargo", "--version"]),
        "pytorch": torch.__version__,
        "fire": fire.__version__,
        "igpu_device": fire.device_name("igpu") if fire.igpu_is_available() else "unavailable",
    }


def median_metric(rows: list[dict[str, Any]], key: str) -> float:
    return round(float(statistics.median([r[key] for r in rows])), 3)


def pct_delta(fire_val: float, pt_val: float) -> str:
    if pt_val == 0:
        return "n/a"
    delta = ((fire_val - pt_val) / pt_val) * 100.0
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.1f}%"


def run_all(
    pytorch_src_dir: Path | None = None,
    cargo_offline: bool = False,
    cargo_jobs: int | None = None,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Measuring clean & incremental builds...")
    build_stats = measure_cargo_builds(
        pytorch_src_dir=pytorch_src_dir,
        cargo_offline=cargo_offline,
        cargo_jobs=cargo_jobs,
    )

    versions = collect_versions()
    print("Versions:", json.dumps(versions))

    igpu_probe = run_worker_case("check_igpu")
    igpu_avail = bool(igpu_probe["available"])
    is_cpu_icd = bool(igpu_probe["is_cpu_icd"])

    print(f"2/5 Measuring graph/kernel compile (N={REPS_COMPILE} fresh processes each)...")
    pt_compile_runs = [run_worker_case("pytorch_cpu_compile") for _ in range(REPS_COMPILE)]
    fire_cpu_compile_runs = [run_worker_case("fire_cpu_compile") for _ in range(REPS_COMPILE)]
    fire_igpu_compile_runs = (
        [run_worker_case("fire_igpu_compile") for _ in range(REPS_COMPILE)] if igpu_avail else None
    )

    print(f"3/5 Measuring CPU Inference memory & latency (N={REPS_MEM} fresh processes each)...")
    pt_inf_runs = [run_worker_case("pytorch_cpu_inference") for _ in range(REPS_MEM)]
    fire_inf_runs = [run_worker_case("fire_cpu_inference") for _ in range(REPS_MEM)]
    fire_inf_int8_runs = [run_worker_case("fire_cpu_inference_int8") for _ in range(REPS_MEM)]

    print(f"4/5 Measuring CPU 1-Step Training (fwd+bwd+AdamW) memory & latency (N={REPS_MEM} fresh processes each)...")
    pt_trn_runs = [run_worker_case("pytorch_cpu_training_step") for _ in range(REPS_MEM)]
    fire_trn_runs = [run_worker_case("fire_cpu_training_step") for _ in range(REPS_MEM)]
    fire_trn_8bit_runs = [run_worker_case("fire_cpu_training_step_8bit") for _ in range(REPS_MEM)]

    if igpu_avail:
        print(f"5/5 Measuring OpenCL iGPU workload (N={REPS_MEM} fresh processes)...")
        fire_igpu_inf_runs = [run_worker_case("fire_igpu_inference") for _ in range(REPS_MEM)]
    else:
        print("5/5 Skipping iGPU workload (no OpenCL device on this host).")
        fire_igpu_inf_runs = None

    cmd_str = "python scripts/benchmark_pytorch_vs_fire.py"
    if pytorch_src_dir is not None:
        cmd_str += f" --pytorch-src-dir {pytorch_src_dir}"

    summary = {
        "versions": versions,
        "command": cmd_str,
        "build": build_stats,
        "graph_compile": {
            "shape": [64, 512],
            "dtype": "float32",
            "reps": REPS_COMPILE,
            "pytorch_cpu": {
                "backend_used": pt_compile_runs[0]["backend_used"],
                "inductor_error": pt_compile_runs[0]["inductor_error"],
                "cold_first_call_ms_median": median_metric(pt_compile_runs, "cold_first_call_ms"),
                "warm_cached_call_ms_median": median_metric(pt_compile_runs, "warm_cached_call_ms"),
            },
            "fire_cpu": {
                "cold_compile_phase_ms_median": median_metric(fire_cpu_compile_runs, "cold_compile_phase_ms"),
                "cold_first_call_ms_median": median_metric(fire_cpu_compile_runs, "cold_first_call_ms"),
                "warm_cached_call_ms_median": median_metric(fire_cpu_compile_runs, "warm_cached_call_ms"),
                "warm_exec_only_ms_median": median_metric(fire_cpu_compile_runs, "warm_exec_only_ms"),
                "fused_groups": fire_cpu_compile_runs[0]["fused_groups"],
                "memory_plan": fire_cpu_compile_runs[0]["memory_plan"],
            },
            "fire_igpu": (
                {
                    "device_name": fire_igpu_compile_runs[0]["device_name"],
                    "is_cpu_icd": is_cpu_icd,
                    "cold_cache_hit": fire_igpu_compile_runs[0]["cold_cache_hit"],
                    "cold_compile_phase_ms_median": median_metric(fire_igpu_compile_runs, "cold_compile_phase_ms"),
                    "cold_kernel_compile_ms_median": median_metric(fire_igpu_compile_runs, "cold_kernel_compile_ms"),
                    "cold_first_call_ms_median": median_metric(fire_igpu_compile_runs, "cold_first_call_ms"),
                    "warm_compile_phase_ms_median": median_metric(fire_igpu_compile_runs, "warm_compile_phase_ms"),
                    "warm_kernel_compile_ms_median": median_metric(fire_igpu_compile_runs, "warm_kernel_compile_ms"),
                    "warm_cache_hit": fire_igpu_compile_runs[0]["warm_cache_hit"],
                    "warm_cached_call_ms_median": median_metric(fire_igpu_compile_runs, "warm_cached_call_ms"),
                    "warm_exec_only_ms_median": median_metric(fire_igpu_compile_runs, "warm_exec_only_ms"),
                    "alloc_peak_active_mb_median": median_metric(fire_igpu_compile_runs, "alloc_peak_active_mb"),
                    "alloc_reserved_pooled_mb_median": median_metric(fire_igpu_compile_runs, "alloc_reserved_pooled_mb"),
                    "process_peak_ws_mb_median": median_metric(fire_igpu_compile_runs, "process_peak_ws_mb"),
                    "execution_stats": fire_igpu_compile_runs[0]["execution_stats"],
                }
                if fire_igpu_compile_runs is not None
                else None
            ),
        },
        "cpu_memory_inference": {
            "shape": "4-layer MLP+RMSNorm [32, 512] -> 1024 -> 512",
            "dtype": "float32",
            "reps": REPS_MEM,
            "pytorch_cpu": {
                "peak_ws_mb_median": median_metric(pt_inf_runs, "peak_ws_mb"),
                "peak_commit_mb_median": median_metric(pt_inf_runs, "peak_commit_mb"),
                "elapsed_ms_median": median_metric(pt_inf_runs, "elapsed_ms"),
            },
            "fire_cpu_fp32": {
                "peak_ws_mb_median": median_metric(fire_inf_runs, "peak_ws_mb"),
                "peak_commit_mb_median": median_metric(fire_inf_runs, "peak_commit_mb"),
                "alloc_peak_active_mb_median": median_metric(fire_inf_runs, "alloc_peak_active_mb"),
                "alloc_reserved_pooled_mb_median": median_metric(fire_inf_runs, "alloc_reserved_pooled_mb"),
                "elapsed_ms_median": median_metric(fire_inf_runs, "elapsed_ms"),
                "execution_stats": fire_inf_runs[0]["execution_stats"],
            },
            "fire_cpu_int8_weight_only": {
                "note": "Weight-only symmetric Int8 quantization (different weight dtype from FP32 baseline)",
                "peak_ws_mb_median": median_metric(fire_inf_int8_runs, "peak_ws_mb"),
                "peak_commit_mb_median": median_metric(fire_inf_int8_runs, "peak_commit_mb"),
                "alloc_peak_active_mb_median": median_metric(fire_inf_int8_runs, "alloc_peak_active_mb"),
                "quant_weight_mb": round(fire_inf_int8_runs[0]["quant_weight_mb"], 3),
                "elapsed_ms_median": median_metric(fire_inf_int8_runs, "elapsed_ms"),
            },
        },
        "cpu_memory_training_step": {
            "shape": "2-layer MLP+RMSNorm+CrossEntropy [32, 256] -> 512 -> 256 (fwd+bwd+AdamW)",
            "dtype": "float32",
            "reps": REPS_MEM,
            "pytorch_cpu_adamw": {
                "peak_ws_mb_median": median_metric(pt_trn_runs, "peak_ws_mb"),
                "peak_commit_mb_median": median_metric(pt_trn_runs, "peak_commit_mb"),
                "opt_state_mb": round(pt_trn_runs[0]["opt_state_mb"], 3),
                "elapsed_ms_median": median_metric(pt_trn_runs, "elapsed_ms"),
            },
            "fire_cpu_adamw": {
                "peak_ws_mb_median": median_metric(fire_trn_runs, "peak_ws_mb"),
                "peak_commit_mb_median": median_metric(fire_trn_runs, "peak_commit_mb"),
                "alloc_peak_active_mb_median": median_metric(fire_trn_runs, "alloc_peak_active_mb"),
                "alloc_reserved_pooled_mb_median": median_metric(fire_trn_runs, "alloc_reserved_pooled_mb"),
                "opt_state_mb": round(fire_trn_runs[0]["opt_state_mb"], 3),
                "elapsed_ms_median": median_metric(fire_trn_runs, "elapsed_ms"),
                "execution_stats": fire_trn_runs[0]["execution_stats"],
            },
            "fire_cpu_adamw8bit": {
                "note": "Blockwise 8-bit quantized optimizer moments (different optimizer state dtype)",
                "peak_ws_mb_median": median_metric(fire_trn_8bit_runs, "peak_ws_mb"),
                "peak_commit_mb_median": median_metric(fire_trn_8bit_runs, "peak_commit_mb"),
                "alloc_peak_active_mb_median": median_metric(fire_trn_8bit_runs, "alloc_peak_active_mb"),
                "opt_state_mb": round(fire_trn_8bit_runs[0]["opt_state_mb"], 3),
                "elapsed_ms_median": median_metric(fire_trn_8bit_runs, "elapsed_ms"),
            },
        },
        "igpu_memory": {
            "shape": "2-layer MLP+RMSNorm [32, 512] -> 1024 -> 512 (no_grad, clFinish synced)",
            "dtype": "float32",
            "reps": REPS_MEM,
            "pytorch_igpu": "belum terukur (PyTorch lokal adalah build CPU tanpa backend Intel iGPU/XPU)",
            "fire_igpu": (
                {
                    "device_name": fire_igpu_inf_runs[0]["device_name"],
                    "is_cpu_icd": is_cpu_icd,
                    "host_unified_memory_note": (
                        "OpenCL dijalankan melalui CPU ICD (pocl) untuk verifikasi fungsional CI — bukan silikon iGPU fisik."
                        if is_cpu_icd
                        else "Intel UHD iGPU uses HostUnifiedMemory=1 (CL_MEM_ALLOC_HOST_PTR). OpenCL pool bytes are reported separately and NOT added on top of process PeakWorkingSetSize to prevent double-counting shared pages."
                    ),
                    "igpu_pool_peak_active_mb_median": median_metric(fire_igpu_inf_runs, "igpu_pool_peak_active_mb"),
                    "igpu_pool_reserved_mb_median": median_metric(fire_igpu_inf_runs, "igpu_pool_reserved_mb"),
                    "process_peak_ws_mb_median": median_metric(fire_igpu_inf_runs, "process_peak_ws_mb"),
                    "elapsed_ms_median": median_metric(fire_igpu_inf_runs, "elapsed_ms"),
                    "execution_stats": fire_igpu_inf_runs[0]["execution_stats"],
                }
                if fire_igpu_inf_runs is not None
                else None
            ),
        },
        "discrete_gpu_memory": {
            "status": "belum terukur",
            "reason": "Tidak ada perangkat GPU diskret (CUDA/ROCm) terpasang pada mesin pengujian lokal. API allocator Fire sudah memisahkan active_bytes dan reserved_pooled_bytes serta mengembalikan BACKEND_UNAVAILABLE secara eksplisit pada Device::Cuda / Device::Rocm.",
        },
    }

    json_path = REPORT_DIR / "benchmark_results.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    gc = summary["graph_compile"]
    inf = summary["cpu_memory_inference"]
    trn = summary["cpu_memory_training_step"]
    ig = summary["igpu_memory"]["fire_igpu"]
    mp = gc["fire_cpu"]["memory_plan"]
    pt_b = build_stats["pytorch_build"]
    pt_clean_cell = f"`{pt_b['clean_median_s']} s`" if pt_b else "belum terukur"
    pt_clean_delta = (
        f"`{pct_delta(build_stats['clean_median_s'], pt_b['clean_median_s'])}`"
        if pt_b
        else "belum terukur"
    )
    pt_inc_cell = f"`{pt_b['incremental_median_s']} s`" if pt_b else "belum terukur"
    pt_inc_delta = (
        f"`{pct_delta(build_stats['incremental_median_s'], pt_b['incremental_median_s'])}`"
        if pt_b
        else "belum terukur"
    )
    mem_method = (
        "Windows `GetProcessMemoryInfo` (`PeakWorkingSetSize` and `PeakPagefileUsage`)"
        if os.name == "nt"
        else "Linux `/proc/self/status` (`VmHWM` peak RSS and `VmPeak`)"
    )

    md_lines = [
        "# Benchmark Report: PyTorch vs Fire",
        "",
        "## Environment & Versions",
        f"- **Timestamp (UTC):** `{versions['timestamp_utc']}`",
        f"- **Command:** `{summary['command']}`",
        f"- **OS:** `{versions['os']}`",
        f"- **Rust / Cargo:** `{versions['rustc']}` | `{versions['cargo']}`",
        f"- **Python / PyTorch:** `Python {versions['python']}` | `PyTorch {versions['pytorch']}`",
        f"- **Fire Version:** `{versions['fire']}`",
        f"- **OpenCL / iGPU Adapter:** `{versions['igpu_device']}`"
        + (" (`FIRE_OPENCL_ALLOW_CPU_ICD=1`, CPU ICD `pocl`)" if is_cpu_icd else ""),
        "",
        "## 1. Build Time (`Waktu build`)",
        f"- **Scope:** {build_stats['scope']}",
        f"- **Profile & Flags:** `{build_stats['profile']}`, `jobs = {build_stats['jobs']}`, `{build_stats['backends']}`",
        f"- **Cache State:** {build_stats['cache_state']}",
        "",
        "| Metric | Command | Reps | PyTorch | Fire (Median) | Delta vs PyTorch |",
        "| --- | --- | ---: | --- | ---: | --- |",
        f"| Clean release build | `{build_stats['clean_command']}` | {build_stats['clean_reps']} | {pt_clean_cell} | `{build_stats['clean_median_s']} s` | {pt_clean_delta} |",
        f"| Incremental release build | `{build_stats['incremental_command']}` | {build_stats['incremental_reps']} | {pt_inc_cell} | `{build_stats['incremental_median_s']} s` | {pt_inc_delta} |",
        "",
        f"> Note: {build_stats['pytorch_comparable']}",
        "",
        "## 2. Graph & Kernel Compilation (`Kompilasi graph atau kernel`)",
        f"- **Workload:** Fused chain `rms_norm(silu(x * scale + bias) + residual, norm_w)` (`shape = [64, 512]`, `dtype = float32`, `N = {REPS_COMPILE}` fresh subprocesses, GPU synchronized with `clFinish`).",
        f"- **PyTorch `torch.compile` backend executed:** `{gc['pytorch_cpu']['backend_used']}`"
        + (f" (`inductor` unavailable on host: `{gc['pytorch_cpu']['inductor_error']}`)" if gc["pytorch_cpu"]["inductor_error"] else ""),
        f"- **Fire Static Liveness Memory Plan:** `{mp['num_ssa_intermediates']}` SSA intermediates -> `{mp['num_allocated_slots']}` reused buffer slots (`{mp['unplanned_bytes']}` B -> `{mp['planned_peak_bytes']}` B, `{mp['bytes_saved_pct']:.1f}%` intermediate buffer reduction; `{gc['fire_cpu']['fused_groups']}` fused group).",
        "",
        "| Target / Mode | Reps | Backend Compile Timer (ms) | Cold First Call (ms, incl. exec) | Warm Cached Call (ms, incl. exec) | Warm Exec Only (ms) | Cold Delta vs PyTorch | Warm Delta vs PyTorch |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        f"| PyTorch CPU (`torch.compile/{gc['pytorch_cpu']['backend_used']}`) | {REPS_COMPILE} | n/a | `{gc['pytorch_cpu']['cold_first_call_ms_median']}` | `{gc['pytorch_cpu']['warm_cached_call_ms_median']}` | n/a | baseline | baseline |",
        f"| Fire CPU (`fire.compile`) | {REPS_COMPILE} | `{gc['fire_cpu']['cold_compile_phase_ms_median']}` | `{gc['fire_cpu']['cold_first_call_ms_median']}` | `{gc['fire_cpu']['warm_cached_call_ms_median']}` | `{gc['fire_cpu']['warm_exec_only_ms_median']}` | `{pct_delta(gc['fire_cpu']['cold_first_call_ms_median'], gc['pytorch_cpu']['cold_first_call_ms_median'])}` | `{pct_delta(gc['fire_cpu']['warm_cached_call_ms_median'], gc['pytorch_cpu']['warm_cached_call_ms_median'])}` |",
        (
            f"| Fire OpenCL (`{gc['fire_igpu']['device_name']}`, `cold_hit={gc['fire_igpu']['cold_cache_hit']}`, `warm_hit={gc['fire_igpu']['warm_cache_hit']}`) | {REPS_COMPILE} | `{gc['fire_igpu']['cold_compile_phase_ms_median']}` (kernel `{gc['fire_igpu']['cold_kernel_compile_ms_median']}`) | `{gc['fire_igpu']['cold_first_call_ms_median']}` | `{gc['fire_igpu']['warm_cached_call_ms_median']}` | `{gc['fire_igpu']['warm_exec_only_ms_median']}` | PyTorch iGPU: belum terukur | PyTorch iGPU: belum terukur |"
            if gc["fire_igpu"] is not None
            else "| Fire iGPU | 0 | belum terukur | belum terukur | belum terukur | belum terukur | belum terukur | belum terukur |"
        ),
        "",
        "> Cache caveat: `fire.clear_kernel_cache()` empties Fire's `.fire_cache/opencl/` and RAM cache before each cold run, though OS GPU drivers (e.g., Intel NEO `%LOCALAPPDATA%\\Intel\\ShaderCache`) may retain a lower-level driver shader cache.",
        "",
        "## 3. CPU Process Peak Memory (`Memori CPU`, Fresh Process per Repetition)",
        f"- **Methodology:** {mem_method}, `N = {REPS_MEM}` brand-new OS subprocesses per configuration, identical CPU device, shape, batch, and `float32` dtype.",
        "",
        "### 3a. Inference (`no_grad`, 4-Layer MLP + RMSNorm, `[32, 512] -> 1024 -> 512`)",
        "| Implementation | Dtype | Reps | Peak Working Set / RSS (MiB) | Peak Commit / VmPeak (MiB) | Allocator Active / Pooled (MiB) | Median Latency (ms) | Peak RAM Delta | Latency Delta |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |",
        f"| PyTorch CPU | `float32` | {REPS_MEM} | `{inf['pytorch_cpu']['peak_ws_mb_median']}` | `{inf['pytorch_cpu']['peak_commit_mb_median']}` | n/a | `{inf['pytorch_cpu']['elapsed_ms_median']}` | baseline | baseline |",
        f"| Fire CPU | `float32` | {REPS_MEM} | `{inf['fire_cpu_fp32']['peak_ws_mb_median']}` | `{inf['fire_cpu_fp32']['peak_commit_mb_median']}` | `{inf['fire_cpu_fp32']['alloc_peak_active_mb_median']}` / `{inf['fire_cpu_fp32']['alloc_reserved_pooled_mb_median']}` | `{inf['fire_cpu_fp32']['elapsed_ms_median']}` | `{pct_delta(inf['fire_cpu_fp32']['peak_ws_mb_median'], inf['pytorch_cpu']['peak_ws_mb_median'])}` | `{pct_delta(inf['fire_cpu_fp32']['elapsed_ms_median'], inf['pytorch_cpu']['elapsed_ms_median'])}` |",
        f"| Fire CPU (`Int8Linear`) | `int8` weights / `f32` act | {REPS_MEM} | `{inf['fire_cpu_int8_weight_only']['peak_ws_mb_median']}` | `{inf['fire_cpu_int8_weight_only']['peak_commit_mb_median']}` | `{inf['fire_cpu_int8_weight_only']['alloc_peak_active_mb_median']}` (weights `{inf['fire_cpu_int8_weight_only']['quant_weight_mb']}` MiB) | `{inf['fire_cpu_int8_weight_only']['elapsed_ms_median']}` | `{pct_delta(inf['fire_cpu_int8_weight_only']['peak_ws_mb_median'], inf['pytorch_cpu']['peak_ws_mb_median'])}` (non-identical weight dtype) | `{pct_delta(inf['fire_cpu_int8_weight_only']['elapsed_ms_median'], inf['pytorch_cpu']['elapsed_ms_median'])}` |",
        "",
        "### 3b. Complete 1-Step Training (`forward + backward + AdamW`, `[32, 256] -> 512 -> 256`)",
        "| Implementation | Optimizer State | Reps | Peak Working Set / RSS (MiB) | Peak Commit / VmPeak (MiB) | Optimizer State (MiB) | Median Step (ms) | Peak RAM Delta | Latency Delta |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        f"| PyTorch CPU | FP32 `AdamW` | {REPS_MEM} | `{trn['pytorch_cpu_adamw']['peak_ws_mb_median']}` | `{trn['pytorch_cpu_adamw']['peak_commit_mb_median']}` | `{trn['pytorch_cpu_adamw']['opt_state_mb']}` | `{trn['pytorch_cpu_adamw']['elapsed_ms_median']}` | baseline | baseline |",
        f"| Fire CPU | FP32 `AdamW` | {REPS_MEM} | `{trn['fire_cpu_adamw']['peak_ws_mb_median']}` | `{trn['fire_cpu_adamw']['peak_commit_mb_median']}` | `{trn['fire_cpu_adamw']['opt_state_mb']}` | `{trn['fire_cpu_adamw']['elapsed_ms_median']}` | `{pct_delta(trn['fire_cpu_adamw']['peak_ws_mb_median'], trn['pytorch_cpu_adamw']['peak_ws_mb_median'])}` | `{pct_delta(trn['fire_cpu_adamw']['elapsed_ms_median'], trn['pytorch_cpu_adamw']['elapsed_ms_median'])}` |",
        f"| Fire CPU | 8-bit `AdamW8bit` | {REPS_MEM} | `{trn['fire_cpu_adamw8bit']['peak_ws_mb_median']}` | `{trn['fire_cpu_adamw8bit']['peak_commit_mb_median']}` | `{trn['fire_cpu_adamw8bit']['opt_state_mb']}` (`{pct_delta(trn['fire_cpu_adamw8bit']['opt_state_mb'], trn['pytorch_cpu_adamw']['opt_state_mb'])}`) | `{trn['fire_cpu_adamw8bit']['elapsed_ms_median']}` | `{pct_delta(trn['fire_cpu_adamw8bit']['peak_ws_mb_median'], trn['pytorch_cpu_adamw']['peak_ws_mb_median'])}` | `{pct_delta(trn['fire_cpu_adamw8bit']['elapsed_ms_median'], trn['pytorch_cpu_adamw']['elapsed_ms_median'])}` |",
        "",
        "## 4. iGPU Shared Memory (`Memori iGPU`)",
    ]

    if ig is not None and gc["fire_igpu"] is not None:
        md_lines.extend(
            [
                f"- **Device:** `{ig['device_name']}` (`N = {REPS_MEM}` fresh subprocesses, `clFinish` synced).",
                f"- **Unified Memory Accounting Note:** {ig['host_unified_memory_note']}",
                "",
                "| Implementation | Workload | Reps | OpenCL Pool Peak Active (MiB) | OpenCL Pool Reserved (MiB) | Process Peak RSS / WS (MiB) | Executed Ops (`igpu` / `cpu_fallback`) | Comparable PyTorch iGPU |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
                f"| Fire OpenCL | 2-Layer MLP+RMSNorm `[32, 512]` | {REPS_MEM} | `{ig['igpu_pool_peak_active_mb_median']}` | `{ig['igpu_pool_reserved_mb_median']}` | `{ig['process_peak_ws_mb_median']}` | `{ig['execution_stats']['igpu_ops']}` / `{ig['execution_stats']['cpu_fallback_ops']}` | belum terukur |",
                f"| Fire OpenCL | Compiled Fused Chain `[64, 512]` | {REPS_COMPILE} | `{gc['fire_igpu']['alloc_peak_active_mb_median']}` | `{gc['fire_igpu']['alloc_reserved_pooled_mb_median']}` | `{gc['fire_igpu']['process_peak_ws_mb_median']}` | `{gc['fire_igpu']['execution_stats']['igpu_ops']}` / `{gc['fire_igpu']['execution_stats']['cpu_fallback_ops']}` | belum terukur |",
            ]
        )
    else:
        md_lines.append("- **Status:** `belum terukur` (tidak ada perangkat OpenCL/iGPU pada runner ini).")

    md_lines.extend(
        [
            "",
            f"> PyTorch iGPU status: {summary['igpu_memory']['pytorch_igpu']}",
            "",
            "## 5. Discrete GPU Memory (`Memori GPU diskret`)",
            f"- **Status:** `{summary['discrete_gpu_memory']['status']}`",
            f"- **Details:** {summary['discrete_gpu_memory']['reason']}",
            "",
        ]
    )

    md_path = REPORT_DIR / "benchmark_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8", newline="\n")
    print(f"Wrote benchmark report to: {md_path}")
    print(f"Wrote raw benchmark JSON to: {json_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="PyTorch vs Fire Benchmark Suite")
    parser.add_argument("--worker", help="Internal isolated worker case name")
    parser.add_argument(
        "--pytorch-src-dir",
        type=Path,
        help="Optional path to PyTorch git source checkout for clean + incremental C++ build timing",
    )
    parser.add_argument(
        "--cargo-offline",
        action="store_true",
        help="Pass --offline to Cargo build commands (for offline environments)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        help="Override parallel build job count for both Cargo and PyTorch MAX_JOBS",
    )
    args = parser.parse_args()
    if args.worker:
        res = worker_dispatch(args.worker)
        print(json.dumps(res, separators=(",", ":")))
        return 0
    run_all(
        pytorch_src_dir=args.pytorch_src_dir,
        cargo_offline=args.cargo_offline,
        cargo_jobs=args.jobs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
