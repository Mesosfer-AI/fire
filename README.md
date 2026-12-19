# Fire

![Status: Private Beta v0.2.0-beta.2](https://img.shields.io/badge/status-private%20beta%20%28v0.2.0--beta.2%29-blue)

> [!NOTE]
> **Private Beta (`v0.2.0-beta.2` / Research Preview):** Fire is an active research deep learning engine entering Private Beta for early CUDA (`sm_75+`), OpenCL 3.0 iGPU, and CPU testing. APIs and kernel internals may still evolve before `v1.0`. See the [Private Beta onboarding guide](docs/private-beta.md) to get started.

**Fire** is a fast-compiling, memory-efficient deep learning framework written in Rust with a PyTorch-compatible Python SDK and native CPU, CUDA 12/13, ROCm, and OpenCL 3.0 iGPU backends.

- [Private Beta (`v0.2.0-beta.2`) Onboarding Guide](docs/private-beta.md) — supported hardware matrix, prebuilt wheel install, and tester verification checklist.
- [Python Wheel & API Guide](docs/python-release.md) — wheel builds, native `AdamW` / `GradScaler` APIs, CUDA 12/13 auto-discovery, and GPU regression probes.
- [Checkpoint Recovery Guide](docs/recovery.md) — bit-exact cross-process checkpoint recovery and D12 stability tests.

## Architecture

Fire is structured as a 16-crate Cargo workspace with strict separation between metadata, memory pools, compute backends, autograd, graph compilation, high-level ML subsystems, and language bindings:

- **`fire-types`**: 17 scalar dtypes (`F32`, `F64`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, `Complex64`, `Complex128`, `I8`, `I16`, `I32`, `I64`, `U8`, `U16`, `U32`, `U64`, `Bool`), stack-inline `Shape` / `Strides` (`SmallVec`), `Device`, `Generator`, and structured `FireError` codes.
- **`fire-alloc`**: 64-byte aligned CPU slab pool (`CpuSlabPool`) and active/peak/reserved `MemoryTracker`.
- **`fire-backend`**: 205 domain-partitioned Rust modules across CPU, CUDA 12/13 (80 standalone NVRTC kernels + cuBLAS + dynamic-SM Tensor Core FlashAttention/SDPA + batched multi-tensor FP32 `AdamW` & `GradScaler` + automatic CUDA shared-library discovery), ROCm (80 HIPRTC kernels), and OpenCL 3.0 iGPU (`libloading`, zero compile-time SDK lock-in, persistent binary/PTX caching, and explicit `BackendExecutionStats` provenance).
- **`fire-tensor`**: PyTorch-semantic `Tensor` with zero-copy `view` / `transpose` / `narrow` / `expand` (`stride=0`), `storage_offset`, shared storage aliasing, in-place mutation version counters, reverse-mode autograd, `no_grad`, AMP (`autocast`, `GradScaler`), and activation checkpointing.
- **`fire-compile`**: Static SSA graph builder (`GraphBuilder`), pointwise fusion pass, static liveness buffer-slot planner, and `CompiledGraph` / `CompiledTrainingGraph` runtime.
- **`fire-nn`**: `Linear`, quantized & adapter layers (`Int8Linear`, `Int4Linear`, `Nf4Linear`, `LoRALinear`, `DoRALinear`), `RMSNorm`, `LayerNorm`, `Embedding`, `CausalSelfAttention`, `GPT`, and zero-dependency Safetensors I/O.
- **`fire-optim`**: Decoupled `AdamW` (with batched multi-tensor CUDA FP32 updates and full `state_dict` / `load_state_dict`), block-wise `AdamW8bit`, `Muon`, `SGD`, LR schedulers, and gradient clipping.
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

## Verified GPU Benchmarks (Google Colab Tesla T4 `sm_75`, CUDA 13.0 — NanoChat D12, 286.26M params)

### End-to-End NanoChat D12 vs PyTorch `torch.compile` (`v0.2.0-beta.2`)

Same live Colab T4 session, `float16`, zero `FIRE_CUDA_*` env vars. PyTorch `2.14.1+cu130` runs `torch.compile` + Triton with fused AdamW/Muon. Full report with per-stage timeline and chat samples: [`fire-v0.2.0-beta.2-vs-pytorch-t4-benchmark.pdf`](https://github.com/Mesosfer-AI/fire/releases/download/v0.2.0-beta.2/fire-v0.2.0-beta.2-vs-pytorch-t4-benchmark.pdf).

| Stage | Fire `v0.2.0-beta.2` | PyTorch `torch.compile` | Result |
|---|---:|---:|---|
| Pretrain, 1,200 steps (4.9M tokens) | **7,386 tok/s** · 12m 36s | 5,380 tok/s · 17m 04s | **Fire 1.35x faster** |
| SFT, 1,500 steps (6.1M tokens, 3-dataset mix) | **7,324 tok/s** · 15m 13s | 5,436 tok/s · 19m 37s | **Fire 1.29x faster** |
| Final SFT `val_bpb` (lower is better) | **1.0135** | 1.0243 | Fire better |
| Peak allocated VRAM (training) | 7,685 MiB | **5,277 MiB** | PyTorch lower |
| Inference decode, `B=1 / 4 / 16` | 42 / 133 / 400 tok/s | **66 / 265 / 993 tok/s** | PyTorch 1.56–2.48x faster |
| Startup (no compile warmup) | **< 1 s** | 52–83 s Inductor compile | Fire |

> [!WARNING]
> **Known gap:** KV-cache inference decode and prefill are still slower than PyTorch, and training peak VRAM is higher. Both are the main targets for `v0.2.0-beta.3`.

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
- **`.github/workflows/wheel.yml`** (PRs, pushes to `main`/`master`, and manual `workflow_dispatch`): builds and tests isolated `fire-ml` wheels on `ubuntu-22.04` and `windows-2022` (`release_smoke.py` and 5,000-step `release_recovery.py`), plus an optional self-hosted CUDA 12/13 GPU matrix (`T4`, `L4`, `A100`) running `release_gpu.py` and CUDA `release_recovery.py`.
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
