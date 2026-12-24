<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fire-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/fire-logo-light.svg">
    <img alt="Fire" src="assets/fire-logo-light.svg" height="120">
  </picture>

  <p>
    <img alt="Status: Private Beta v0.2.0-beta.5" src="https://img.shields.io/badge/status-private%20beta%20%28v0.2.0--beta.5%29-blue">
  </p>
</div>

---

> [!NOTE]
> **Private Beta (`v0.2.0-beta.5` / Research Preview):** Fire is an active research deep learning engine in Private Beta for CUDA (`sm_75+`, verified on Tesla T4 `sm_75` and NVIDIA L4 `sm_89`), OpenCL 3.0 iGPU, and CPU testing. APIs and kernel internals may still evolve before `v1.0`. See the [Private Beta onboarding guide](docs/private-beta.md) to get started.

**Fire** is a fast-compiling, memory-efficient deep learning framework written in Rust with a PyTorch-compatible Python SDK and native CPU, CUDA 12/13, ROCm, and OpenCL 3.0 iGPU backends.

- [Private Beta (`v0.2.0-beta.5`) Onboarding Guide](docs/private-beta.md) — supported hardware matrix, prebuilt wheel install, and tester verification checklist.
- [Python Wheel & API Guide](docs/python-release.md) — wheel builds, native `AdamW` / `GradScaler` APIs, CUDA 12/13 auto-discovery, and GPU regression probes.
- [Checkpoint Recovery Guide](docs/recovery.md) — bit-exact cross-process checkpoint recovery and D12 stability tests.

## Architecture

Fire is structured as a 16-crate Cargo workspace (`846` domain-partitioned Rust source files under `crates/*/src/**`, CI-enforced at `< 1,650` lines and `< 85,000` bytes by `crates/fire/tests/workspace_module_hygiene.rs`) with strict separation between metadata, memory pools, compute backends, autograd, graph compilation, high-level ML subsystems, and language bindings:

- **`fire-types`**: 17 scalar dtypes (`F32`, `F64`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, `Complex64`, `Complex128`, `I8`, `I16`, `I32`, `I64`, `U8`, `U16`, `U32`, `U64`, `Bool`), stack-inline `Shape` / `Strides` (`SmallVec`), `Device`, `Generator`, and structured `FireError` codes.
- **`fire-alloc`**: 64-byte aligned CPU slab pool (`CpuSlabPool`) and active/peak/reserved `MemoryTracker`.
- **`fire-backend`**: 347 domain-partitioned Rust modules (enforced by `module_hygiene.rs`) across CPU, CUDA 12/13 (80 standalone NVRTC kernels + `cuBLAS` / cached CUDA 12 & 13 `cuBLASLt` FP8 + SRAM Tensor-Core FlashAttention-2 + fused dual-output `sm_89+` PTX FP8 quantize + batched multi-tensor FP32 `AdamW`, Tensor-Core `Muon`, & `GradScaler` + `CudaSlabPool` / `CudaTrainingPlan` + automatic CUDA shared-library discovery), ROCm (80 HIPRTC kernels), and OpenCL 3.0 iGPU (`libloading`, zero compile-time SDK lock-in, persistent binary/PTX caching, and explicit `BackendExecutionStats` provenance).
- **`fire-tensor`**: PyTorch-semantic `Tensor` with zero-copy `view` / `transpose` / `narrow` / `expand` (`stride=0`), `storage_offset`, shared storage aliasing, storage-free `WeakStorage` autograd edges, in-place mutation version counters, reverse-mode autograd, native differentiable `F.fp8_linear` / `F.fp8_qkv_linear` and fused transformer ops (`F.qk_rope_rms_norm`, `F.softcap15_cross_entropy`, `F.residual_rms_norm`, `F.relu2`, `F.embedding_cast`), `no_grad`, AMP (`autocast`, `GradScaler`), and activation checkpointing.
- **`fire-compile`**: Static SSA graph builder (`GraphBuilder`), pointwise fusion pass, static liveness buffer-slot planner, and `CompiledGraph` / `CompiledTrainingGraph` runtime.
- **`fire-nn`**: `Linear`, `Float8Linear`, quantized & adapter layers (`Int8Linear`, `Int4Linear`, `Nf4Linear`, `LoRALinear`, `DoRALinear`), `RMSNorm`, `LayerNorm`, `Embedding`, `CausalSelfAttention`, `GPT`, and zero-dependency Safetensors I/O.
- **`fire-optim`**: Decoupled `AdamW` (`fire.optim.install_multi_adamw` batched CUDA updates with full `state_dict` / `load_state_dict`), block-wise `AdamW8bit`, Tensor-Core `Muon` (`fire.optim.install_multi_muon`), `SGD`, LR schedulers, and gradient clipping.
- **`fire-data`**: Native Rust `Dataset`, `TensorDataset`, samplers, multi-threaded prefetch `DataLoader`, and `TokenBatchLoader`.
- **`fire-distributed`**: Pure-Rust collective communication (`inproc` + `tcp`), `DistributedDataParallel`, `FullyShardedDataParallel`, `DTensor` / `DeviceMesh`, pipeline stages, and ZeRO-2 `DistributedMuonAdamW`.
- **`fire-distributions`**: PyTorch-compatible probability distributions, reparameterized sampling, bijective transforms/constraints, and analytical KL divergences.
- **`fire-sparse`**: Sparse formats (`COO`, `CSR`, `CSC`, `BSR`, `BSC`, `2:4` semi-structured, differentiable `SpMM` / `SDDMM`) and jagged `NestedTensor` (including varlen SDPA).
- **`fire-func`**: Composable functional transforms (`jvp`, `vjp`, `grad`, `vmap`, `jacrev`, `jacfwd`, `hessian`, `functional_call`).
- **`fire-export`**: Hierarchical profiler (Chrome trace JSON), dynamic-shape `ExportedProgram`, and zero-dependency ONNX `ModelProto` exporter.
- **`fire-ffi`** & `python/fire`: Panic-safe C-ABI shared library (`cdylib`) and zero-dependency `ctypes` Python package (`fire-ml`).
- **`fire-cli`**: `#![forbid(unsafe_code)]` CLI and multi-threaded HTTP/1.1 JSON parity server (`eval` and `serve`).
- **`fire`**: Umbrella crate re-exporting all workspace layers and curated `prelude`.

## Quick Install & Private Beta Onboarding

Prebuilt wheels target **Ubuntu 22.04+ x64** (`glibc >= 2.35`) and **Windows x64** with **Python >= 3.10**. Fire automatically discovers CUDA 12/13 shared libraries (`libnvrtc` + builtins, `libcublas` + `libcublasLt`, `libcusolver`, `libcuda`) from system toolkits and pip-installed `nvidia-*` packages without manual `LD_LIBRARY_PATH` configuration.

Leave `FIRE_FFI_LIB` and `PYTHONPATH` unset when installing a wheel:

```bash
# Ubuntu 22.04+ x64
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps dist/fire_ml-0.2.0-py3-none-linux_x86_64.whl
.venv/bin/python -I scripts/release_smoke.py
.venv/bin/python -m pip install numpy
.venv/bin/python -I scripts/release_gpu.py --out gpu.json
```

```powershell
# Windows x64 (PowerShell)
python -m venv .venv
.venv\Scripts\python.exe -m pip install --no-index --no-deps dist\fire_ml-0.2.0-py3-none-win_amd64.whl
.venv\Scripts\python.exe -I scripts\release_smoke.py
.venv\Scripts\python.exe -m pip install numpy
.venv\Scripts\python.exe -I scripts\release_gpu.py --out gpu.json
```

See [docs/private-beta.md](docs/private-beta.md) for the complete onboarding checklist, expected `gpu.json` output, and known beta scope.

## Building the Workspace

```bash
# Build all 16 Rust crates, the FFI shared library, and the CLI server
cargo build --release --workspace

# Run Rust unit and integration tests
cargo test --workspace
```

The compiled FFI shared library (`target/release/fire_ffi.dll` on Windows or `target/release/libfire_ffi.so` on Linux) is discovered automatically by the Python package during local development.

## Python Usage

```python
import fire

# Automatically select CUDA, OpenCL 3.0 iGPU, or CPU
device = "cuda" if fire.cuda_is_available() else ("igpu" if fire.igpu_is_available() else "cpu")

model = fire.nn.Sequential(
    fire.nn.Linear(16, 8, seed=2, device=device),
    fire.nn.RMSNorm(8, device=device),
)
optimizer = fire.optim.AdamW(model.parameters(), lr=1e-2)
scaler = fire.amp.GradScaler(device=device, enabled=(device == "cuda"))

x = fire.randn([4, 16], seed=1).to(device=device)
targets = fire.tensor([0, 2, 1, 5], dtype="i32", device=device)

logits = model(x)
loss = fire.cross_entropy(logits, targets)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad()

# Full pickle-free checkpoint save & restore (model + optimizer + GradScaler)
fire.save(
    {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
    },
    "checkpoint.safetensors",
)
ckpt = fire.load("checkpoint.safetensors", map_location=device)
model.load_state_dict(ckpt["model"])
optimizer.load_state_dict(ckpt["optimizer"])
scaler.load_state_dict(ckpt["scaler"])
```

## Verified GPU Benchmarks (NanoChat D12, 286.3M params, Zero `FIRE_*` Env Vars)

### NVIDIA L4 (`sm_89`, 24 GB, CUDA 13.0 / cuBLAS 13.1) — `v0.2.0-beta.5` vs PyTorch `torch.compile`

Measured on Google Colab Pro NVIDIA L4 on identical real ClimbMix full training steps (`T=512`, forward + backward + Muon/AdamW optimizer), fresh child process per config, `0` required `FIRE_*` env vars, and `cpu_fallback_ops == 0`. PyTorch `2.14.1+cu130` runs `torch.compile` + Triton (`47.0 s` Inductor warmup vs `1.45 s` Fire cold warmup):

| Mode & Batch (`tokens/step`) | Fire `v0.2.0-beta.5` | PyTorch `torch.compile` | Peak Active VRAM (Fire) | Speedup vs `torch.compile` |
|---|---:|---:|---:|---|
| `FP16` `B=8` (`4,096`) | **186.19 ms** (`21,999 tok/s`) | 371.64 ms (`11,021 tok/s`) | — | **Fire 2.00x faster** |
| `FP16` `B=16` (`8,192`) | **289.76 ms** (`28,272 tok/s`) | 492.41 ms (`16,636 tok/s`) | — | **Fire 1.70x faster** |
| `BF16` `B=8` (`4,096`) | **163.47 ms** (`25,056 tok/s`) | 203.56 ms (`20,122 tok/s`) | 4,028 MiB | **Fire 1.25x faster** |
| `BF16` `B=16` (`8,192`) | **252.02 ms** (`32,506 tok/s`) | 281.98 ms (`29,051 tok/s`) | 5,901 MiB | **Fire 1.12x faster** |
| `BF16` `B=32` (`16,384`) | **432.95 ms** (`37,843 tok/s`) | unmeasured | 9,646 MiB | — |
| `FP8` `B=8` (`4,096`) | **150.79 ms** (`27,163 tok/s`) | 203.56 ms (`BF16`) | **3,695 MiB** (`-333 MiB`) | **Fire 1.35x faster** (`+8.4%` vs Fire BF16) |
| `FP8` `B=16` (`8,192`) | **233.99 ms** (`35,011 tok/s`) | 281.98 ms (`BF16`) | **5,316 MiB** (`-585 MiB`) | **Fire 1.21x faster** (`+7.7%` vs Fire BF16) |
| `FP8` `B=32` (`16,384`) | **417.92 ms** (`39,204 tok/s`) | unmeasured | **8,557 MiB** (`-1,089 MiB`) | **2.35x** vs `v0.2.0-beta.3` L4 |

- **100-step ClimbMix convergence soak (`B=16`, `819,200` tokens):** FP8 completes in `25.07 s` (`32,677 tok/s`) vs BF16 `26.91 s` (`30,446 tok/s`), with `|loss_step100_delta| = 0.0013` (`6.1949` vs `6.1962`), `0.0 MiB` VRAM drift, `0` NaN, and `0` training CPU fallbacks.

### Tesla V100-PCIE-32GB (`sm_70`, 32 GB HBM2, CUDA 12.6) — KV-Cache Decode & Sampling vs PyTorch `torch.compile`

Measured on Ubuntu 24.04.5 LTS (`CUDA 12.6`, Driver `560.35.05`, `Mesosfer-AI/fire@6803776` vs `PyTorch 2.7.1+cu126` `torch.compile(..., dynamic=False)`, fresh child OS process per config, `0` required `FIRE_*` env vars, `torch_absent=True`, `fire.topk(..., 1)` for greedy decoding at `6803776` with `cpu_fallback_ops == 0`, cross-framework logits `cos = 0.9999999` / `top1_match = 1.000`). Full dual-baseline report, component micro-profile, and reproduction commands: [`report/benchmarks/v100_32gb_kv_decode_fire_vs_pytorch.md`](report/benchmarks/v100_32gb_kv_decode_fire_vs_pytorch.md).

| Workload (`FP16`, `d12`) | Fire Decode (`tok/s`) | Best PyTorch `torch.compile` | Fire Speedup | Fire Cold Warmup | `cpu_fallback_ops` |
|---|---:|---:|---:|---:|---:|
| Suite A (`greedy`, `T=512`, `B=1`) | **482.9 tok/s** (`2.07 ms`) | 227.4 tok/s (`static_fullgraph`) | **2.12x** | **0.143 s** | **0** |
| Suite A (`greedy`, `T=512`, `B=4`) | **1,573.4 tok/s** (`2.54 ms`) | 769.8 tok/s (`static_fullgraph`) | **2.04x** | **0.159 s** | **0** |
| Suite A (`greedy`, `T=512`, `B=16`) | **4,440.6 tok/s** (`3.60 ms`) | 1,029.3 tok/s (`static_fullgraph`) | **4.31x** | **0.153 s** | **0** |
| Suite B (`greedy`, `T=2048`, `B=1`) | **423.8 tok/s** (`2.36 ms`) | 156.5 tok/s (`static_fullgraph`) | **2.71x** | **0.142 s** | **0** |
| Suite B (`greedy`, `T=2048`, `B=4`) | **994.4 tok/s** (`4.02 ms`) | 224.4 tok/s (`static_fullgraph`) | **4.43x** | **0.189 s** | **0** |
| Suite B (`greedy`, `T=2048`, `B=16`) | **1,895.1 tok/s** (`8.44 ms`) | 672.1 tok/s (`upstream_sliced`) | **2.82x** | **0.340 s** | **0** |
| Suite B (`greedy`, `T=2048`, `B=32`) | **3,678.5 tok/s** (`8.70 ms`) | 1,481.3 tok/s (`upstream_sliced`) | **2.48x** | **0.558 s** | **0** |
| Suite B (`greedy`, `T=2048`, `B=64`) | **6,161.5 tok/s** (`10.39 ms`) | 2,823.7 tok/s (`upstream_sliced`) | **2.18x** | **1.037 s** | **0** |
| Suite B (`topk50`, `T=2048`, `B=1`) | **388.2 tok/s** (`2.58 ms`) | 153.3 tok/s (`static_fullgraph`) | **2.53x** | **0.149 s** | **0** |
| Suite B (`topk50`, `T=2048`, `B=4`) | **951.2 tok/s** (`4.21 ms`) | 234.5 tok/s (`static_fullgraph`) | **4.06x** | **0.190 s** | **0** |
| Suite B (`topk50`, `T=2048`, `B=16`) | **1,886.7 tok/s** (`8.48 ms`) | 566.3 tok/s (`upstream_sliced`) | **3.33x** | **0.352 s** | **0** |
| Suite B (`topk50`, `T=2048`, `B=32`) | **3,591.8 tok/s** (`8.91 ms`) | 1,177.8 tok/s (`upstream_sliced`) | **3.05x** | **0.582 s** | **0** |
| Suite B (`topk50`, `T=2048`, `B=64`) | **6,009.4 tok/s** (`10.65 ms`) | 1,965.0 tok/s (`upstream_sliced`) | **3.06x** | **1.045 s** | **0** |

- **Volta `sm_70` prefill/VRAM tradeoffs (`6803776`) & post-benchmark fixes:** At `6803776`, warm prefill was `1.17x–6.32x` slower than PyTorch (`1.17x–3.00x` in Suite A, `1.75x–6.32x` in Suite B) because Volta (`sm_70`) skipped `sm_75+` Tensor-Core FlashAttention into scalar `fire_cuda_kv_prefill_fwd`, and projecting all `T=512` prompt tokens through `lm_head` alongside FP32 master weights pushed `B=64` active VRAM to `16,595.4 MiB` (vs `6,547.4 MiB` on `upstream_sliced` PyTorch). Follow-up remediation landed afterward (`fire.cuda.cuda_graph` alias, 1-pass native CUDA `argmax`/`argmin`, `t_q <= t_max` + Volta `P3` Tensor-Core prefill cascade, `GPT.forward(..., last_logits_only=True)`, and live-GPU test fixes); updated post-remediation V100 prefill/VRAM numbers are `unmeasured` pending a live rerun.

### Tesla T4 (`sm_75`, 16 GB, CUDA 13.0) — Pretrain Soak (`v0.2.0-beta.3+`) & End-to-End Comparison (`v0.2.0-beta.2`)

- **`v0.2.0-beta.3+` VRAM & throughput update (4,186-step ClimbMix pretrain soak, `17.15M` tokens, `FP16 B=8`, `0` NaN):** Storage-free `WeakStorage` autograd edges, fused `F.rope_rms_norm`, and transient slab-pooled Muon workspace cut peak step VRAM by **`-2,376 MiB`** (`7,685 -> 5,309 MiB`, matching `torch.compile`'s `5,289 MiB`) while sustaining **`9,265 tok/s`** (`1.72x` faster than `torch.compile`, `val_bpb 3.2017 -> 1.3603`).
- **`v0.2.0-beta.2` full 6-stage Pretrain + SFT + Eval comparison vs `PyTorch 2.14.1+cu130 torch.compile`** (full report with timeline and chat samples: [`fire-v0.2.0-beta.2-vs-pytorch-t4-benchmark.pdf`](https://github.com/Mesosfer-AI/fire/releases/download/v0.2.0-beta.2/fire-v0.2.0-beta.2-vs-pytorch-t4-benchmark.pdf)):

| Stage (`v0.2.0-beta.2` baseline on T4) | Fire `v0.2.0-beta.2` | PyTorch `torch.compile` | Result |
|---|---:|---:|---|
| Pretrain, 1,200 steps (4.9M tokens) | **7,386 tok/s** · 12m 36s | 5,380 tok/s · 17m 04s | **Fire 1.35x faster** |
| SFT, 1,500 steps (6.1M tokens, 3-dataset mix) | **7,324 tok/s** · 15m 13s | 5,436 tok/s · 19m 37s | **Fire 1.29x faster** |
| Final SFT `val_bpb` (lower is better) | **1.0135** | 1.0243 | Fire better |
| Inference decode, `B=1 / 4 / 16` | 42 / 133 / 400 tok/s | **66 / 265 / 993 tok/s** | PyTorch 1.56–2.48x faster |
| Startup (no compile warmup) | **< 1.5 s** | 47–83 s Inductor compile | Fire |

> [!NOTE]
> The inference decode row above reflects the historical `v0.2.0-beta.2` baseline before the KV-cache decode fast path. See the verified Tesla V100-PCIE-32GB (`sm_70`) KV-cache decode & sampling benchmark above (**`2.04x–4.43x`** faster than `PyTorch + torch.compile`, `0.14–1.05 s` warmup, `cpu_fallback_ops == 0`) powered at `6803776` by native CUDA `F.flash_attn_with_kvcache` (Split-K Flash-Decoding), device-cursor `F.qk_rope_rms_norm(..., cache_seqlens=...)`, automatic low-precision inference weight caching, `CUDAGraph` capture-pool replay, and native CUDA `topk` / `multinomial` (with 1-pass native CUDA `argmax` / `argmin` and `t_q <= t_max` + Volta `P3` prefill added in the follow-up remediation). Updated T4/L4 decode throughput numbers remain `unmeasured` pending a live T4/L4 GPU rerun.

### Training-Step Micro-Benchmark vs PyTorch Eager (`v0.2.0-beta.1`)

Isolated training-step throughput against an **eager** (non-compiled) PyTorch baseline. These numbers are not end-to-end; see the table above for the `torch.compile` comparison. 2-seed counterbalanced averages (Seeds 73 & 42, 1,000 updates each, `[4, 512]` = `2,048` tokens/step) from the [v2 Tesla T4 benchmark & audit report](report/banchmark%20pytorch%20vs%20fire/d12_stable_colab_t4_report.md):

| Variant | Step Median | Throughput | Speedup vs. PyTorch eager | `val@1000` | Reserved Pool VRAM | CPU Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| **Fire `full_tc2`** (`TC=2` + P1–P4 deferred unscale) | **342.62 ms/step** | **5,977.5 tok/s** | **2.40x** | **5.91771** | **3,605.6 MiB** (`-43.84%`) | **0** / 3,598,720 |
| **Fire `full`** (`TC=1` + P1–P4 deferred unscale) | **384.41 ms/step** | **5,327.6 tok/s** | **2.14x** | **5.93005** | **3,605.6 MiB** (`-43.84%`) | **0** / 3,598,720 |
| **PyTorch `2.14.1+cu130`** eager stable | 822.86 ms/step | 2,488.9 tok/s | 1.00x | 5.93022 | 6,420.0 MiB | N/A |

- Fire `full` (`TC=1`) also passes bit-exact 1,000-step cross-process checkpoint recovery and repeatability with `FIRE_CUDA_DETERMINISTIC_EMBED_BWD=1` (`0.0` max train diff past step 729).
- Additional build-time, compile-latency, CPU RAM, and iGPU unified-memory reports live under `report/banchmark pytorch vs fire/`.

## PyTorch Parity Testing

Run the ported PyTorch raw-float parity suite through the Python FFI bindings (checks CPU at `1e-5` and OpenCL iGPU at `5e-5` plus `igpu_ops > 0` and `cpu_fallback_ops == 0`):

```bash
python -m unittest python/tests/test_pytorch_parity.py -v
```

Run the HTTP differential parity test against the PyTorch golden oracle:

```bash
# Terminal 1: PyTorch golden oracle
python scripts/pytorch_oracle_driver.py serve --port 18000

# Terminal 2: Fire CLI HTTP server
./target/release/fire-cli serve --addr 127.0.0.1:18080

# Terminal 3: Compare recorded baseline or live traffic
python scripts/traffic_diff.py live-compare \
  --cases .migration/foundation/real-traffic-cases.jsonl \
  --original-url http://127.0.0.1:18000 \
  --rust-url http://127.0.0.1:18080 \
  --ignore-fields timestamp,request_id,backend_meta \
  --concurrency 4
```

## GitHub Actions CI & Wheel Workflows

- **`.github/workflows/ci.yml`** (manual `workflow_dispatch`): verifies `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test --workspace`, Python parity tests, and frozen SHA-256 `traffic_diff.py` verify + concurrent `live-compare` suites on Ubuntu (including OpenCL ICD via `pocl`) and Windows MSVC.
- **`.github/workflows/wheel.yml`** (pushes to `main` and manual `workflow_dispatch`): builds and tests isolated `fire-ml` wheels on `ubuntu-22.04` and `windows-2022` (`release_smoke.py` and 5,000-step `release_recovery.py`), plus an optional self-hosted CUDA 12/13 GPU matrix (`T4`, `L4`, `A100`) running `release_gpu.py` and CUDA `release_recovery.py`.
- **`.github/workflows/benchmark.yml`** (manual `workflow_dispatch`): runs on a 16 GB RAM `ubuntu-latest` runner with `g++`/`lld`/`ninja` to measure `torch.compile(backend="inductor")` vs `fire.compile`, Linux OS peak RSS (`VmHWM`), and optional clean + 3x incremental PyTorch C++ source build vs Fire Cargo release build, publishing the report to GitHub Step Summary and uploading `report/banchmark pytorch vs fire/` as an artifact.

## Contributing

Fire follows a strict, minimal, zero-bloat engineering philosophy inspired by [nanochat](https://github.com/karpathy/nanochat): no giant configuration objects, no unnecessary abstractions, zero new external Cargo dependencies, `#![forbid(unsafe_code)]` outside sanctioned low-level crates, and mandatory PyTorch parity verification.

- Direct pushes to `main` are blocked; all changes require a Pull Request reviewed and merged by `@PabloRaka`.
- **AI / LLM Disclosure Policy:** When opening a PR, declare any parts with substantial LLM assistance and confirm you have personally read, understood, and verified every line. Unverified AI-generated submissions will be closed.
- Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md) before submitting an Issue or Pull Request.

## License

Dual-licensed under either of:

- **MIT License** ([`LICENSE`](LICENSE))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
