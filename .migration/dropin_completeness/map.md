# Wave 11 Migration Map — `dropin_completeness` (Groups 23–26)

## Scope
Completes PyTorch drop-in parity across four remaining capability groups while explicitly keeping `.github/workflows/benchmark.yml`, `scripts/benchmark_pytorch_vs_fire.py`, deprecated Category C features (`torch.jit`, `torch.legacy`, `torch.package`, `torch.rpc`, `mps`/`mtia`/`xpu`), and all six frozen Wave 1–10 baselines untouched.

| Group | Capability Area | Layer 1–3 (`fire-types`, `fire-backend`) | Layer 4 (`fire-tensor`) | Layer 5 (`fire-nn`, `fire-optim`, `fire-distributions`, `fire-sparse`) | Layer 6–7 (`fire-ffi`, `fire-cli`, `python/fire`) |
| --- | --- | --- | --- | --- | --- |
| **Group 23** | Everyday `torch.*` Ergonomics, Serialization, Global State, Factories & Predicates | `fire-types/src/runtime_state.rs`; `fire-backend/src/{cpu/dropin_ops.rs, igpu/dropin_*, dispatch_dropin.rs}` | `fire-tensor/src/ops/dropin_factories_pred.rs` | `fire-nn/src/checkpoint_io.rs` | `fire-ffi/src/dropin_tensor_api.rs`, `python/fire/serialization_state.py`, `python/fire/_tensor_dropin.py` |
| **Group 24** | Order Statistics, `NaN`-Safe Reductions, Scatter/Segment Reductions, Math & BLAS Aliases | `fire-backend/src/{cpu/dropin_ops.rs, igpu/dropin_*, dispatch_dropin.rs}` | `fire-tensor/src/ops/{dropin_stats_math.rs, dropin_scatter_blas.rs}` | — | `fire-ffi/src/dropin_tensor_api.rs`, `python/fire/ops_stats_scatter.py`, `python/fire/_tensor_dropin.py` |
| **Group 25** | End-to-End `Device::Cuda` & `Device::Rocm` Dispatcher Wiring | `fire-backend/src/{lib.rs, dispatch_cuda_rocm.rs, rocm/ops_dispatch.rs, cuda/ops_dispatch.rs, dispatch_*.rs}` | All `Tensor` ops transparently execute on `Device::Cuda(ord)` / `Device::Rocm(ord)` | All `nn`/`optim`/`sparse` ops transparently execute on discrete GPU | `fire-ffi/src/handles.rs` multi-ordinal `cuda:k`/`rocm:k`, `execution_stats` `cuda_ops`/`rocm_ops` |
| **Group 26** | Submodule Completeness (`nn`, `F`, `linalg`, `optim`, `lr_scheduler`, `distributions`, `sparse`, `special`, `fft`, `windows`, `masked`) | `fire-backend/src/{cpu/dropin_ops.rs, igpu/dropin_*, dispatch_dropin.rs}` | `fire-tensor/src/ops/{linalg_dropin.rs, special_fft_masked_dropin.rs}` | `fire-nn/src/dropin_layers.rs`, `fire-optim/src/{optim_dropin.rs, schedulers_dropin.rs}`, `fire-distributions/src/{transforms.rs, extended.rs}`, `fire-sparse/src/csc_ops.rs` | `fire-ffi/src/dropin_subsystems_api.rs`, `python/fire/{linalg_dropin,nn_dropin,nn_lazy_pad,optim_dropin,schedulers_dropin,distributions_transforms,distributions_ext}.py`, `fire-cli/src/eval_dropin.rs` |

## Dependency DAG & Parallel File-Disjoint Ownership

```text
Stage 1 (Coordinator Scaffold):
  Shared crate root exports (`lib.rs`, `ops.rs`, `handles.rs`, `indexing_api.rs`, `eval.rs`) + compiling stubs

Stage 2A (8 Parallel Core Rust Subagents, 1 Owner Per File):
  DC-01: fire-backend CPU + OpenCL iGPU Wave 11 kernels & dispatch_dropin.rs
  DC-02: fire-backend ROCm ops_dispatch.rs + CUDA/ROCm end-to-end wiring across dispatch_*.rs
  DC-03: fire-types runtime_state.rs + fire-tensor dropin_factories_pred.rs + fire-nn checkpoint_io.rs
  DC-04: fire-tensor dropin_stats_math.rs (order stats, NaN reductions, elem math, split/view/as_strided)
  DC-05: fire-tensor dropin_scatter_blas.rs (scatter_reduce, segment_reduce, *_scatter, BLAS aliases)
  DC-06: fire-tensor linalg_dropin.rs + special_fft_masked_dropin.rs
  DC-07: fire-nn dropin_layers.rs + fire-optim optim_dropin.rs & schedulers_dropin.rs
  DC-08: fire-distributions transforms.rs & extended.rs + fire-sparse csc_ops.rs

Stage 2B (4 Parallel FFI / Python / CLI / Test Subagents):
  DC-09: fire-ffi dropin_tensor_api.rs + dropin_subsystems_api.rs
  DC-10: python/fire/* Wave 11 modules (< 450 lines every file, 1-to-1 FFI symbol parity)
  DC-11: fire-cli eval_dropin.rs + crates/fire/tests/dropin_completeness_pytorch_parity.rs
  DC-12: python/tests/test_dropin_completeness_parity.py
```

## Non-Negotiable Architecture Constraints
- `#![forbid(unsafe_code)]` everywhere except `fire-alloc`, `fire-backend::{igpu,cuda,rocm}`, and `fire-ffi`.
- Zero `.unwrap()`, `.expect()`, `panic!()`, or `unreachable!()` in production code.
- Zero new external Cargo crates and zero proc-macros.
- Live OpenCL iGPU zero-fallback (`cpu_fallback_ops == 0`) on all Wave 11 native float/int/bool kernels.
- Every `python/fire/*.py` file strictly `< 450` lines (`len(read_text().splitlines()) < 450`).
- Exact 1-to-1 bidirectional parity between all `fire_*` C-ABI symbols exported in `crates/fire-ffi/src/*.rs` and bound in `python/fire/_ffi*.py`.
