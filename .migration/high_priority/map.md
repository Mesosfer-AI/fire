# Phase 1 — High-Priority Migration Map (`high_priority`, Wave 7)

## Scope
Full PyTorch 2.14.1 + `nanochat` High-Priority migration (Groups 1–6) expanding the Fire workspace from 11 to 12 crates (`fire-distributed` added as `#![forbid(unsafe_code)]`, zero new external dependencies) while preserving all 22 existing `foundation` + `wave1` + `full` contract ops and frozen SHA-256 baselines untouched.

## Reference Tree Mapping (`../pytorch/` & `../nanochat/` -> `fire/`)

| Group | Subsystem | Reference Source | Fire Target Files |
| --- | --- | --- | --- |
| **G1** | Scans, Transforms, Views & General `einsum` | `aten/src/ATen/native/{ReduceOps.cpp, TensorTransformations.cpp, TensorShape.cpp, Linear.cpp}`, `torch/csrc/autograd/FunctionsManual.cpp` | `crates/fire-backend/src/cpu/scan_transform.rs`, `crates/fire-backend/src/igpu/kernels_hp.rs`, `crates/fire-tensor/src/ops/scan_einsum.rs` |
| **G1** | Extended Math (`asin`..`sign`, `atan2`, `fmod`, `remainder`, `lerp`, `nan_to_num`) & Set Ops (`one_hot`, `nonzero`, `unique`, `bincount`) | `aten/src/ATen/native/{UnaryOps.cpp, BinaryOps.cpp, Lerp.cpp, OneHot.cpp, Unique.cpp, SummaryOps.cpp}`, `tools/autograd/derivatives.yaml` | `crates/fire-backend/src/cpu/{elementwise.rs, scan_transform.rs}`, `crates/fire-backend/src/igpu/{kernels.rs, kernels_hp.rs}`, `crates/fire-tensor/src/ops/{unary.rs, binary.rs, scan_einsum.rs}`, `crates/fire-tensor/src/tensor/inplace.rs` |
| **G1** | Scatter, `take_along_dim`, `index_add`/`copy`/`fill`, Multi-Tensor Advanced Indexing (`x[i, j]`) | `aten/src/ATen/native/{TensorAdvancedIndexing.cpp, ScatterGatherChecks.h}` | `crates/fire-backend/src/igpu/kernels_hp.rs`, `crates/fire-tensor/src/ops/{indexing.rs, adv_indexing.rs}`, `crates/fire-tensor/src/tensor/inplace.rs`, `python/fire/_indexing.py` |
| **G2** | Higher-Order Autograd (`create_graph=True`), Tensor Hooks (`register_hook`), Module Hooks & Python `fire.autograd.Function` | `torch/csrc/autograd/{engine.cpp, variable.cpp, python_function.cpp}`, `torch/nn/modules/module.py` | `crates/fire-tensor/src/{autograd.rs, hooks.rs, custom_fn.rs}`, `crates/fire-tensor/src/ops/{unary.rs, binary.rs, linalg.rs, reduce.rs}`, `crates/fire-nn/src/{module.rs, containers.rs}`, `crates/fire-ffi/src/high_priority_api.rs`, `python/fire/autograd_fn.py` |
| **G3** | Bit-Exact FP8 (`F8E4M3Fn`, `F8E5M2`), `scaled_mm`, `Float8Linear`, `finfo`/`iinfo`, `empty_like`, Zero-Copy `DLPack` (v0.8 & v1.0+) & Zero-Copy NumPy | `torch/headeronly/util/{Float8_e4m3fn.h, Float8_e5m2.h}`, `aten/src/ATen/dlpack.h`, `aten/src/ATen/DLConvertor.cpp`, `../nanochat/nanochat/fp8.py` | `crates/fire-types/src/{dtype.rs, finfo.rs}`, `crates/fire-alloc/src/{external.rs, slab_pool.rs}`, `crates/fire-backend/src/cpu/fp8_gemm.rs`, `crates/fire-backend/src/igpu/kernels_hp.rs`, `crates/fire-tensor/src/ops/fp8_ops.rs`, `crates/fire-nn/src/{fp8_linear.rs, safetensors.rs}`, `crates/fire-ffi/src/dlpack_api.rs`, `python/fire/{dlpack.py, fp8.py}` |
| **G4** | Runtime-Loaded `CUDA` (Driver API + NVRTC + Disk PTX Cache + optional cuBLAS + `CudaSlabPool`) & `ROCm` (`amdhip64`) Discovery | `c10/cuda/CUDACachingAllocator.cpp`, `aten/src/ATen/cuda/` | `crates/fire-backend/src/cuda/{mod.rs, driver.rs, nvrtc.rs, pool.rs, kernels.rs}`, `crates/fire-backend/src/rocm.rs`, `crates/fire-backend/src/dispatch_hp.rs` |
| **G5** | Distributed Training (`fire-distributed`): `inproc` + `tcp`/`gloo` (`env://`), `WorkHandle`, Collectives, `DDP`, ZeRO-2 `DistributedMuonAdamW` | `torch/distributed/distributed_c10d.py`, `torch/nn/parallel/distributed.py`, `../nanochat/nanochat/optim.py` | `crates/fire-distributed/src/{lib.rs, group.rs, tcp_ring.rs, inproc.rs, collectives.rs, ddp.rs, sharded_optim.rs}`, `crates/fire-ffi/src/dist_api.rs`, `python/fire/distributed.py` |
| **G6** | Foreach Multi-Tensor Ops (`_foreach_*` / `_foreach_*_`, `foreach_norm`) | `aten/src/ATen/native/ForeachOpsKernels.cpp` | `crates/fire-tensor/src/ops/foreach.rs`, `crates/fire-ffi/src/high_priority_api.rs`, `python/fire/foreach.py` |

## Invariants
- Preserve all 22 existing `foundation` + `wave1` + `full` contract ops and frozen SHA-256 baselines verbatim.
- Zero new external Cargo crates; zero proc-macros workspace-wide; `#![forbid(unsafe_code)]` enforced on `fire-types`, `fire-tensor`, `fire-nn`, `fire-optim`, `fire-compile`, `fire-data`, `fire-distributed`, `fire`, `fire-cli`.
- Every `python/fire/*.py` module remains strictly `< 450` lines.
- Zero iGPU host fallbacks (`cpu_fallback_ops == 0`) on `Device::Igpu` for native math, scans, transforms, `one_hot`, scatter/index ops, `scaled_mm`, and `foreach_*`.
- Leave `.github/workflows/benchmark.yml` and `scripts/benchmark_pytorch_vs_fire.py` untouched until optimization phase.
