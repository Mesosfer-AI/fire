# Benchmark Report: PyTorch vs Fire

## Environment & Versions
- **Timestamp (UTC):** `2026-12-05T07:58:05.290791+00:00`
- **Command:** `python scripts/benchmark_pytorch_vs_fire.py`
- **OS:** `Windows-10-10.0.26300-SP0`
- **Rust / Cargo:** `rustc 1.98.1 (48a229cea 2026-09-01)` | `cargo 1.98.1 (797e8a9bc 2026-08-05)`
- **Python / PyTorch:** `Python 3.10.6` | `PyTorch 2.14.1+cpu`
- **Fire Version:** `0.1.0`
- **iGPU Adapter:** `Intel(R) UHD Graphics`

## 1. Build Time (`Waktu build`)
- **Scope:** 10-crate Cargo workspace (fire-types..fire-cli)
- **Profile & Flags:** `release (opt-level=3, lto=thin, codegen-units=4)`, `jobs = 2`, `cpu + igpu_opencl (dynamic OpenCL.dll) + meta`
- **Cache State:** offline local Cargo registry cache, zero proc-macros

| Metric | Command | Reps | PyTorch | Fire (Median) | Delta vs PyTorch |
| --- | --- | ---: | --- | ---: | --- |
| Clean release build | `cargo build --release --workspace --target-dir target_clean_bench` | 1 | belum terukur | `55.253 s` | belum terukur |
| Incremental release build | `cargo build --release --workspace (after editing crates/fire-nn/src/linear.rs)` | 3 | belum terukur | `34.689 s` | belum terukur |

> Note: belum terukur (PyTorch terpasang berupa wheel pra-kompilasi 2.14.1+cpu; build penuh C++ libtorch tidak dijalankan pada mesin 7.9 GB RAM)

## 2. Graph & Kernel Compilation (`Kompilasi graph atau kernel`)
- **Workload:** Fused chain `rms_norm(silu(x * scale + bias) + residual, norm_w)` (`shape = [64, 512]`, `dtype = float32`, `N = 5` fresh subprocesses, GPU synchronized with `clFinish`).
- **PyTorch `torch.compile` backend executed:** `aot_eager` (`inductor` unavailable on host: `InvalidCxxCompiler: Compiler: cl is not found.`)
- **Fire Static Liveness Memory Plan:** `2` SSA intermediates -> `2` reused buffer slots (`262144` B -> `262144` B, `0.0%` intermediate buffer reduction; `1` fused group).

| Target / Mode | Reps | Backend Compile Timer (ms) | Cold First Call (ms, incl. exec) | Warm Cached Call (ms, incl. exec) | Warm Exec Only (ms) | Cold Delta vs PyTorch | Warm Delta vs PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| PyTorch CPU (`torch.compile/aot_eager`) | 5 | n/a | `128.681` | `1.143` | n/a | baseline | baseline |
| Fire CPU (`fire.compile`) | 5 | `0.022` | `1.442` | `1.047` | `1.054` | `-98.9%` | `-8.4%` |
| Fire iGPU (`OpenCL 3.0 NEO`, `cold_hit=False`, `warm_hit=True`) | 5 | `2.073` (kernel `0.647`) | `6.464` | `1.147` | `0.904` | PyTorch iGPU: belum terukur | PyTorch iGPU: belum terukur |

> Cache caveat (Intel NEO): `fire.clear_kernel_cache()` empties Fire's `.fire_cache/opencl/` and RAM cache before each cold run, but Intel's Windows GPU driver may retain an OS-level shader cache (`%LOCALAPPDATA%\Intel\ShaderCache`).

## 3. CPU Process Peak Memory (`Memori CPU`, Fresh Process per Repetition)
- **Methodology:** Windows `GetProcessMemoryInfo` (`PeakWorkingSetSize` and `PeakPagefileUsage`), `N = 5` brand-new OS subprocesses per configuration, identical CPU device, shape, batch, and `float32` dtype.

### 3a. Inference (`no_grad`, 4-Layer MLP + RMSNorm, `[32, 512] -> 1024 -> 512`)
| Implementation | Dtype | Reps | Peak Working Set (MiB) | Peak Commit (MiB) | Allocator Active / Pooled (MiB) | Median Latency (ms) | Peak RAM Delta | Latency Delta |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| PyTorch CPU | `float32` | 5 | `200.754` | `560.18` | n/a | `2.22` | baseline | baseline |
| Fire CPU | `float32` | 5 | `29.742` | `22.117` | `10.063` / `2.377` | `14.547` | `-85.2%` | `+555.3%` |
| Fire CPU (`Int8Linear`) | `int8` weights / `f32` act | 5 | `28.047` | `20.324` | `2.391` (weights `2.012` MiB) | `664.11` | `-86.0%` (non-identical weight dtype) | `+29814.9%` |

### 3b. Complete 1-Step Training (`forward + backward + AdamW`, `[32, 256] -> 512 -> 256`)
| Implementation | Optimizer State | Reps | Peak Working Set (MiB) | Peak Commit (MiB) | Optimizer State (MiB) | Median Step (ms) | Peak RAM Delta | Latency Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| PyTorch CPU | FP32 `AdamW` | 5 | `262.484` | `686.918` | `2.008` | `10.635` | baseline | baseline |
| Fire CPU | FP32 `AdamW` | 5 | `25.895` | `17.945` | `2.008` | `14.263` | `-90.1%` | `+34.1%` |
| Fire CPU | 8-bit `AdamW8bit` | 5 | `24.441` | `16.473` | `0.533` (`-73.5%`) | `20.738` | `-90.7%` | `+95.0%` |

## 4. iGPU Shared Memory (`Memori iGPU`)
- **Device:** `Intel(R) UHD Graphics` (`OpenCL 3.0 NEO`, `HostUnifiedMemory = 1`, `N = 5` fresh subprocesses, `clFinish` synced).
- **Unified Memory Accounting Note:** Intel UHD iGPU uses HostUnifiedMemory=1 (CL_MEM_ALLOC_HOST_PTR). OpenCL pool bytes are reported separately and NOT added on top of process PeakWorkingSetSize to prevent double-counting shared pages.

| Implementation | Workload | Reps | OpenCL Pool Peak Active (MiB) | OpenCL Pool Reserved (MiB) | Process Peak Working Set (MiB, incl. unified pages) | Executed Ops (`igpu` / `cpu_fallback`) | Comparable PyTorch iGPU |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Fire iGPU | 2-Layer MLP+RMSNorm `[32, 512]` | 5 | `6.063` | `2.313` | `70.336` | `6` / `0` | belum terukur |
| Fire iGPU | Compiled Fused Chain `[64, 512]` | 5 | `1.002` | `0.125` | `64.539` | `6` / `0` | belum terukur |

> PyTorch iGPU status: belum terukur (PyTorch lokal adalah build 2.14.1+cpu tanpa backend Intel iGPU/XPU)

## 5. Discrete GPU Memory (`Memori GPU diskret`)
- **Status:** `belum terukur`
- **Details:** Tidak ada perangkat GPU diskret (CUDA/ROCm) terpasang pada mesin pengujian lokal. API allocator Fire sudah memisahkan active_bytes dan reserved_pooled_bytes serta mengembalikan BACKEND_UNAVAILABLE secara eksplisit pada Device::Cuda / Device::Rocm.
