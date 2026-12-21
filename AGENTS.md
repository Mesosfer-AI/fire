# AGENTS.md — Fire Engineering & Agent Guidelines

Fire (`Mesosfer-AI/fire`) is a standalone, fast-compiling, memory-efficient deep learning engine built as a 16-crate Rust Cargo workspace (`Cargo.toml`) with a zero-dependency `ctypes` Python SDK (`fire-ml`). It implements PyTorch-compatible tensor, autograd, `nn`, `optim`, AMP, distributed, and compiler semantics.

Runtime backends load dynamically via `libloading` with zero compile-time toolkit lock-in: CUDA 12/13 (dynamic `sm_XX` NVRTC kernels + cuBLAS/cublasLt), ROCm (HIPRTC), OpenCL 3.0 iGPU, and CPU.

## North-Star Goals

1. **Out-of-the-Box Speed & VRAM Efficiency**: Beat `PyTorch + torch.compile` in end-to-end training step latency, cold/warm startup time, and peak device VRAM with zero required `FIRE_*` tuning environment variables and `cpu_fallback_ops == 0` on GPU workloads.
2. **100% Numerical Stability & Determinism**: Preserve FP32 master weights and optimizer moments, intact `GradScaler` overflow detection and recovery, and bit-exact cross-process `safetensors` checkpoint replay.
3. **Zero-Dependency Portability**: Ship self-contained `cdylib` wheels (`fire-ml`) with automatic runtime toolkit and shared-library discovery across supported Linux and Windows targets.

## Pre-Implementation Alignment Gate (`/grill-me` Rule)

1. **Explore the codebase first**: Inspect source files, tests, and workspace manifests directly; resolve every code-answerable question from the repository rather than asking the user.
2. **Align before contract changes**: Before changing public Rust or Python SDK contracts, checkpoint/`state_dict` schemas, numerical/precision semantics, or introducing any new `FIRE_*` environment variable, interview the user one decision at a time—leading with a recommended default—until every design branch is settled.

**Done when**: Every contract-affecting branch has an explicit user decision before implementation starts.

## Orchestrator & Fresh-Memory Review Workflow

1. **Disjoint parallel execution**: For multi-file work, act as an orchestrator and assign strictly disjoint file ownership across parallel builder subagents. Builders edit only their assigned files and never run concurrent workspace `cargo` or `git` commands, leaving workspace builds and Git operations to the orchestrator.
2. **Sequential integration & verification**: After all builders finish, run integration edits and deterministic local verification sequentially.
3. **Fresh-memory audit**: Before merge or release, dispatch fresh-memory read-only reviewer subagents on `git diff` to audit correctness, FFI safety, numerical stability, and codebase invariants. Resolve every `CRITICAL` and `MEDIUM` finding, then re-verify.

**Done when**: Local checks exit `0`, every `CRITICAL` and `MEDIUM` reviewer finding is closed, and re-verification passes on the final diff.

## Hard Codebase & Kernel Invariants

- **Rust backend hygiene (CI-enforced)** ([`crates/fire-backend/tests/module_hygiene.rs`](crates/fire-backend/tests/module_hygiene.rs) — read when adding, splitting, or renaming backend modules or kernels):
  - Keep every `.rs` under `crates/fire-backend/src/**` strictly `< 95,000` bytes.
  - Name modules by domain role; paths containing `"wave"` (case-insensitive) or ending in `"_p2.rs"` fail CI.
  - Keep CUDA and ROCm kernel catalog counts synchronized with `module_hygiene.rs`.
- **CUDA NVRTC kernels** ([`crates/fire-backend/src/cuda/mod.rs`](crates/fire-backend/src/cuda/mod.rs) — read when authoring or registering CUDA kernels):
  - Write self-contained raw CUDA C++ strings with zero `#include` directives.
  - Name `__global__` entrypoints by operation without `"fused"` so O(1) `fast_modules` cache lookup stays intact.
  - Compile dynamically for the detected GPU `sm_XX` architecture.
- **Python SDK line caps (CI-enforced)** (split cohesive helpers before crossing limits):
  - Keep every `.py` under `python/fire/**` strictly `< 450` lines.
  - Honor tighter module caps: `_tensor_dropin.py < 160`, `_optim_cuda.py < 240`, `_dropin_nanochat.py < 300`, `_fused_transformer.py < 300`, `functional_longtail.py < 300`, `_muon_cuda.py < 320`, `device_backends.py < 420`, `gpu_async.py < 440`.
- **FFI parity & handle safety**:
  - Maintain 1-to-1 symbol and signature parity between Rust C-ABI exports (`crates/fire-ffi/src/*.rs`) and Python `ctypes` bindings (`python/fire/_ffi*.py`).
  - Guard every FFI boundary with `catch_unwind` and wrap multi-handle returns via `wrap_handles_safe` so partial errors release prior handles cleanly.
- **Code & fix discipline**:
  - Write all code, comments, docs, and commits in English; keep comments concise and intent-only (omitting decorative banner dividers).
  - Trace all callers of a shared function and apply minimal root-cause fixes once rather than per-caller patches.

## Verification & Benchmarking Protocol

### Local Gate

Run sequentially from the repository root; every command must exit `0`:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p fire-backend --lib
cargo test -p fire-tensor --lib
cargo test -p fire-backend --test module_hygiene
cargo build -p fire-ffi
```

Run matching Python SDK parity tests under `python/tests/` (and the full suite when touching FFI, tensor, autograd, or optimizer paths).

### Release & GPU Stability Gate

Consult these guides when packaging wheels, verifying runtime CUDA discovery, or certifying GPU releases:

- **Supported matrix & beta onboarding**: [`docs/private-beta.md`](docs/private-beta.md)
- **Wheel build, multi-CUDA pinning & Python API contract**: [`docs/python-release.md`](docs/python-release.md)
- **Cross-process checkpoint recovery contract**: [`docs/recovery.md`](docs/recovery.md)

Run the release probes in a clean virtual environment with `FIRE_FFI_LIB` and `PYTHONPATH` unset:

```bash
python -I scripts/release_smoke.py
python -I scripts/release_gpu.py --out gpu.json
python -I scripts/release_recovery.py --device cuda --steps 5000
```

**Pass bar**: `cpu_fallback_ops == 0`, `0` NaN/Inf events, bit-exact checkpoint replay, and numerical parity `cos >= 0.9995`.

### PyTorch vs. Fire Benchmarking

Compare Fire against `PyTorch + torch.compile` on identical device, shape, dtype, batch size, and complete training step (forward + backward + optimizer update). Existing runners: [`scripts/benchmark_nanochat_colab_t4.py`](scripts/benchmark_nanochat_colab_t4.py) (CUDA NanoChat training & parity benchmark) and [`scripts/benchmark_pytorch_vs_fire.py`](scripts/benchmark_pytorch_vs_fire.py) (build, compile, CPU/iGPU).

| Metric | Measurement Protocol |
| --- | --- |
| **Step & compile latency** | Synchronize GPU timers at measurement boundaries; record cold empty-cache compile + first call, warm cached call, and full training step separately from per-phase breakdowns. |
| **Build time** | Record clean and incremental Cargo build durations with component scope, profile, backend features, job count, and cache state. |
| **Host RAM** | Measure peak process RAM in a fresh child OS process per repetition so prior allocations cannot skew peaks. |
| **Discrete GPU VRAM** | Measure peak device VRAM in fresh child processes, separating active tensor VRAM from reserved slab-pool VRAM. |
| **iGPU shared memory** | Report shared-memory allocator peaks separately from host RAM to avoid double-counting unified memory pages. |

Save commands, versions, repetition counts, medians, and deltas vs. PyTorch under `report/benchmarks/` (preserving existing historical reports under `report/`). Mark any metric without a comparable measurement as `unmeasured`.
