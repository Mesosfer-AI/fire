# Phase 1 — System Map: PyTorch Foundation -> `fire` (Rust + Python)

## 1. Source Inventory (`pytorch/` -> `fire/`)

| PyTorch Layer & Source Files | Target `fire` Crate / Module | Key Architectural Upgrades |
| --- | --- | --- |
| **Layer 0: Allocator & Runtime** (`c10/core/Allocator.h`, `CPUAllocator.cpp`, `c10/cuda/CUDACachingAllocator.cpp`) | `crates/fire-alloc` (`aligned.rs`, `slab_pool.rs`, `stats.rs`) + `crates/fire-backend/src/igpu/pool.rs` | Deterministic RAII `Drop` into power-of-2 CPU/iGPU slab pools; 64-byte SIMD/OpenCL alignment; live memory telemetry without GC delay. |
| **Layer 1: Types, Device & Shapes** (`c10/core/ScalarType.h`, `Device.h`, `SymInt.h`) | `crates/fire-types` (`dtype.rs`, `device.rs`, `shape.rs`, `stride.rs`, `error.rs`, `rng.rs`) | Compact `DType` enum (`F32`, `F16`, `BF16`, `I32`, `I8`, `U8`, `Bool`); native `I32` indexing (50% less index memory than `int64`); inline `SmallVec<[usize; 6]>`. |
| **Layer 2: Storage & Strided Views** (`c10/core/StorageImpl.h`, `TensorImpl.h`) | `crates/fire-tensor` (`storage.rs`, `tensor.rs`) | Zero-copy `view`, `reshape`, `transpose`, `permute`, `narrow`, `expand` (`stride=0` broadcast); atomic `version` counter for aliasing safety; optional `AutogradMeta`. |
| **Layer 3-4: Dispatcher & Kernels** (`aten/src/ATen/TensorIterator.h`, `native_functions.yaml`, `cpu/vec/vec.h`) | `crates/fire-backend` (`meta.rs`, `cpu/*`, `igpu/*`) | ~25 core primitives instead of 3,000 C++ codegen ops; `0-byte` `Device::Meta`; cache-tiled CPU GEMM; **OpenCL 3.0 NEO** dynamic backend for local `Intel(R) UHD Graphics` (`48 CUs`, `HostUnifiedMemory=1`) with disk binary cache. |
| **Layer 5: Autograd & Checkpointing** (`torch/csrc/autograd/engine.cpp`, `function.h`, `saved_variable.h`) | `crates/fire-tensor` (`autograd.rs`, `ops.rs`, `checkpoint.rs`) | Reverse-mode topological DAG, `no_grad` guard, eager intermediate gradient drop, and first-class selective activation `checkpoint` rematerialization. |
| **Layer 6: Graph Compiler & Fusion** (`torch/_dynamo`, `torch/fx`, `torch/_functorch/aot_autograd.py`, `torch/_inductor`) | `crates/fire-compile` (`ir.rs`, `fusion.rs`, `liveness.rs`, `executor.rs`) | Sub-ms SSA tracing, automatic pointwise fusion (CPU fused loops + dynamic OpenCL C kernel JIT + disk binary cache), and **Linear-Scan Static Liveness Memory Planner** packing intermediates into minimal reusable slots. |
| **Layer 7-8: NN Modules, Quant & IO** (`torch/nn/modules/module.py`, `torch/serialization.py`) | `crates/fire-nn` (`module.rs`, `linear.rs`, `quant.rs`, `norm.rs`, `embedding.rs`, `attention.rs`, `safetensors.rs`) | `Linear` (supports `Meta` init), `Int8Linear` (4x smaller weight-only symmetric int8), `RMSNorm`, `LayerNorm`, `Embedding` (`i32`), `CausalSelfAttention` (tiled Flash-style SDPA), and zero-pickle `Safetensors` IO. |
| **Layer 9: Optimizers & Schedulers** (`torch/optim/optimizer.py`) | `crates/fire-optim` (`sgd.rs`, `adamw.rs`, `adamw_8bit.rs`, `scheduler.rs`) | Fused single-pass `SGD`, `AdamW`, `zero_grad` dropping `.grad` to `None`, and blockwise **`AdamW8bit`** (~72% smaller optimizer states). |
| **Language Facades & Parity Harness** | `crates/fire` (Rust SDK), `crates/fire-ffi` (`cdylib`), `python/fire/` (Python SDK), `crates/fire-cli` (CLI/HTTP driver) | Idiomatic Rust crate + zero-`maturin` C-ABI Python package (`import fire`) + deterministic parity server/CLI. |

## 2. Coexistence & Verification Strategy

- **Strategy**: Side-by-side framework with dual-language access (Pure Rust workspace + Python `ctypes` C-ABI package `import fire` with zero-copy `torch.Tensor`/`numpy` interop) and an HTTP/CLI JSON parity harness (`scripts/pytorch_oracle_driver.py` on `:18000` vs `fire-cli serve` on `:18080`).
- **Target Unit**: `foundation` — full vertical slice from `Layer 0` through `Layer 9` covering both CPU and local `Intel(R) UHD Graphics` (`OpenCL 3.0 NEO`) execution.
- **External Dependencies & Boundaries**:
  - Rust workspace uses strictly minimal zero-proc-macro crates (`smallvec`, `libloading`, `serde_json` without `serde_derive`) plus pure-Rust IEEE-754 `f16`/`bf16` conversions and dynamic `OpenCL.dll`/`libOpenCL.so.1`.
  - No external DB, network service, or external C++ compiler subprocess required at runtime.
