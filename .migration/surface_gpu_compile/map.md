# Wave 12 Migration Map — `surface_gpu_compile` (Items 1–4 / Groups 27–30)

## Scope
Completes PyTorch drop-in surface parity, in-place mutation semantics with autograd version tracking, probability distribution/transform tails, discrete CUDA/ROCm native kernel catalog expansion, and `fire-compile` IR + AOT backward graph coverage while preserving all frozen Wave 1–11 baselines, `.github/workflows/benchmark.yml`, and `scripts/benchmark_pytorch_vs_fire.py` untouched.

| Group | Capability Area | Layer 1–3 (`fire-types`, `fire-backend`, `fire-compile`, `fire-export`) | Layer 4 (`fire-tensor`) | Layer 5 (`fire-nn`, `fire-distributions`) | Layer 6–7 (`fire-ffi`, `fire-cli`, `python/fire`) |
| --- | --- | --- | --- | --- | --- |
| **Group 27** | Dtype Metadata, `nn.init`, Inverse Hyperbolics, Reductions & Linear Algebra | `fire-types/src/dtype.rs`, `fire-backend/src/{dispatch_surface.rs, cpu/surface_ops.rs, igpu/{surface_kernels.rs, surface_ops.rs}}` | `fire-tensor/src/ops/{surface_math_reduce.rs, surface_algebra.rs}` (`acosh`/`asinh`/`atanh` real+c64, `logsumexp`, `amax`/`amin`/`aminmax`, zero-safe `prod`, `count_nonzero`, `argwhere`, `fliplr`/`flipud`, `broadcast_*`, `addcmul`/`addcdiv`/`addmv`/`addbmm`, `cross` real+c64, `combinations`, `gradient`, `histogramdd`, `cholesky_inverse`, `lu_unpack`, `linalg_polar`) | `fire-nn/src/init_ext.rs` (`eye_`, `dirac_`, `constant_`, `orthogonal_`, `trunc_normal_`, `uniform_`, `normal_`, `xavier_*`, `kaiming_*`, `sparse_`, fan/gain) | `fire-ffi/src/{surface_tensor_api.rs, surface_subsystems_api.rs}`, `python/fire/{_ffi_surface.py, types_surface.py, device_backends.py, nn_init.py, ops_math_surface.py, ops_algebra_surface.py, _tensor_surface.py, utils_data.py}`, `fire-cli/src/eval_surface.rs` |
| **Group 28** | In-Place Tensor Mutation, Autograd Version Counters, NN Fusion & Functional Autograd | `fire-backend/src/{dispatch_surface.rs, cpu/surface_ops.rs, igpu/{surface_kernels.rs, surface_ops.rs}}` | `fire-tensor/src/tensor/inplace_surface.rs` (`add_`/`sub_`/`mul_`/`div_`/`pow_`, `clamp_*_`, unary `*_`, `addcmul_`/`addcdiv_`, `fill_diagonal_`, `index_put_`, stochastic `*_`), `fire-tensor/src/{autograd.rs, tensor.rs, ops/gradgradcheck.rs}` (version counters, `detect_anomaly`, `gradgradcheck`) | `fire-nn/src/utils_and_lazy_ext.rs` (`parameters_to_vector`, `vector_to_parameters`, `fuse_conv_bn_weights`, `fuse_linear_bn_weights`, `remove_weight_norm`, `remove_spectral_norm`, `skip_init`, `LazyConvTranspose1d..3d`, `LazyInstanceNorm1d..3d`) | `fire-ffi/src/{surface_tensor_api.rs, surface_subsystems_api.rs}`, `python/fire/{_ffi_surface.py, _tensor_inplace.py, _tensor_surface.py, nn_utils_ext.py, _nn_lazy_ext.py, autograd_ext.py}`, `fire-cli/src/eval_surface.rs` |
| **Group 29** | Distribution Transforms & Extended Probability Tails | — | — | `fire-distributions/src/{transforms_tails.rs, extended_tails.rs}` (`SoftmaxTransform`, `CorrCholeskyTransform`, `CatTransform`, `StackTransform`, `CumulativeDistributionTransform`, `IndependentTransform`; `LowRankMultivariateNormal`, `LKJCholesky`, `LogisticNormal`, `Kumaraswamy`, `InverseGamma`, `FisherSnedecor`, `GeneralizedPareto`, `ContinuousBernoulli`, `OneHotCategoricalStraightThrough`) | `fire-ffi/src/surface_subsystems_api.rs`, `python/fire/{_ffi_surface.py, distributions_tails.py}`, `fire-cli/src/eval_surface.rs` |
| **Group 30** | Discrete GPU Kernel Catalog & `fire-compile` IR / AOT Autograd Expansion | `fire-backend/src/{dispatch_cuda_rocm_wave12.rs, cuda/{kernels_wave12.rs, ops_dispatch_wave12.rs}, rocm/{kernels_wave12.rs, ops_dispatch_wave12.rs}}` (56 native kernels each), `fire-compile/src/{ir.rs, executor.rs, aot_autograd.rs, trace.rs, fusion.rs}` (15 new `IrOp`s -> 52 `IrOp`s, 44 AOT backward ops), `fire-export/src/{export_prog.rs, onnx.rs}` | Lowered graph execution and joint forward+backward tape parity (`fire-tensor/src/ops/{surface_math_reduce.rs, surface_algebra.rs}`) | Compiled `conv3d`, `interpolate`, `grid_sample`, `log_softmax`, `logsumexp`, `amax`/`amin`, `addcmul` blocks | `fire-ffi/src/compile_wave12_api.rs`, `python/fire/{_ffi_surface.py, compile.py, compile_ext.py}`, `fire-cli/src/eval_surface.rs` |

## Oracle & Baseline Artifacts
- PyTorch 2.14.1+cpu golden oracle handlers: `scripts/pytorch_oracle_surface_ops.py` (wired into `scripts/pytorch_oracle_driver.py`).
- Seven canonical Wave 12 evaluation ops:
  1. `surf_types_init_ops`
  2. `surf_math_reduce_ops`
  3. `surf_algebra_ops`
  4. `surf_inplace_ops`
  5. `surf_nn_autograd_ops`
  6. `surf_dist_tails_ops`
  7. `surf_compile_ops`
- Verification suites:
  - `.migration/surface_gpu_compile/synthetic-cases.jsonl` (191 deterministic `POST /eval` cases: 174 HTTP 200 cases + 17 HTTP 400 `surf_err_*` cases).
  - `.migration/surface_gpu_compile/real-traffic-cases.jsonl` (18 deterministic `GET /eval?case=...` cases covering all 7 ops).
  - Frozen SHA-256 baseline recorded by coordinator from PyTorch 2.14.1+cpu (`baseline.jsonl` + `baseline.jsonl.sha256`).

## Non-Negotiable Architecture Constraints
- `#![forbid(unsafe_code)]` everywhere except `fire-alloc`, `fire-backend::{igpu,cuda,rocm}`, and `fire-ffi`.
- Zero `.unwrap()`, `.expect()`, `panic!()`, or `unreachable!()` in production code.
- Zero new external Cargo crates and zero proc-macros.
- Live OpenCL iGPU zero-fallback (`cpu_fallback_ops == 0`) preserved across all native float/int/bool kernels.
- Every `python/fire/*.py` file strictly `< 450` lines.
- Exact 1-to-1 bidirectional parity between all `fire_*` C-ABI symbols exported in `crates/fire-ffi/src/*.rs` and bound in `python/fire/_ffi*.py`.
