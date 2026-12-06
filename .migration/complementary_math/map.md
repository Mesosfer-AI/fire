# Wave 10 Migration Map — Complementary Math, `fire.special`, Tensor/Scan/Bitwise/Search/Grid Ops, Complex Linalg & `eig`, `fire.masked`, and Full Discrete GPU (`CUDA` / `ROCm`) Runtime

## Target Scope (Groups 19–22)
- **Coexistence Strategy:** Side-by-side HTTP Golden Oracle (`scripts/pytorch_oracle_driver.py` + `scripts/pytorch_oracle_comp_ops.py` on live PyTorch 2.14.1+cpu) vs `fire-cli serve` (`crates/fire-cli/src/eval_comp.rs`), backed by `fire-ffi` C-ABI and `python/fire/` Python SDK parity tests.
- **Workspace Crates Touched (16 crates, zero new external Cargo dependencies, `#![forbid(unsafe_code)]` outside `fire-alloc`, `fire-backend::{igpu,cuda,rocm}`, `fire-ffi`):**
  - `crates/fire-backend`: CPU & OpenCL iGPU zero-fallback kernels for Group 19 (`special_ops.rs`, `kernels_special.rs`, `dispatch_comp_special.rs`) and Group 20 (`comp_tensor_ops.rs`, `kernels_comp_tensor.rs`, `dispatch_comp_tensor.rs`); pure-Rust `#![forbid(unsafe_code)]` complex linalg & non-symmetric `eig`/`eigvals` (`cpu/linalg_complex.rs`); expanded standalone NVRTC CUDA C++ 30+ kernel catalog (`cuda/{kernels_wave10.rs, ops_dispatch.rs}`); modular dynamic ROCm HIP Runtime + HIPRTC + `RocmSlabPool` + 30+ HIP C++ kernel catalog (`rocm/{mod.rs, driver.rs, hiprtc.rs, pool.rs, kernels.rs}`); `StorageBuffer::Rocm` & lazy `Device::Cuda`/`Device::Rocm` wiring in `lib.rs`.
  - `crates/fire-tensor`: Differentiable `ops/special_windows.rs`, `ops/comp_search_grid.rs`, greedy optimal `einsum` contraction path optimizer in `ops/scan_einsum.rs`, `ops/comp_scan_bitwise.rs`, `ops/linalg_complex.rs` + complex `linalg_full.rs` & `linalg.rs` (`matmul`), and `masked.rs` (`MaskedTensor` + 16 masked reductions/normalizations).
  - `crates/fire`: Public re-exports (`fire::special`, `fire::signal::windows`, `fire::masked`, `fire::linalg::eig`/`eigvals`, complementary tensor ops) + integration test suite `tests/complementary_math_pytorch_parity.rs` (including `comp_igpu_zero_fallback_gate`).
  - `crates/fire-ffi`: Panic-guarded C-ABI modules `comp_special_api.rs` and `comp_tensor_linalg_api.rs` (+ `handles.rs`).
  - `crates/fire-cli`: HTTP parity evaluator `eval_comp.rs` implementing all 7 `comp_*` contract operations.
  - `python/fire`: Modular `< 450`-line Python SDK modules (`_ffi_comp.py`, `special.py`, `signal_windows.py`, `ops_comp.py`, `_tensor_comp.py`, `masked.py`, updates to `linalg.py`, `fft.py`, `__init__.py`) + `python/tests/test_complementary_math_parity.py`.

## Excluded (YAGNI / Deprecated — Category C)
- `torch.jit` / TorchScript, `torch.legacy`, `torch.package`, `torch.rpc`, and non-target hardware backends (`mps`, `mtia`, `xpu`).
- Untouched boundaries: `.github/workflows/benchmark.yml`, `scripts/benchmark_pytorch_vs_fire.py`, and all 5 frozen baselines (`foundation`, `full`, `high_priority`, `medium_subsystems`, `advanced_research`).

## Contract Operation Inventory
1. `comp_special_ops`: All 29 `torch.special.*` functions (unary, binary, Bessel, orthogonal polynomials, incomplete gamma, polygamma, multigammaln, sinc, zeta) + analytical backward verification.
2. `comp_windows_ops`: `kaiser`, `gaussian`, `cosine`, `exponential` windows (`sym=True/False`) + `kaiser_window` (`periodic=True/False`).
3. `comp_distance_search_grid_ops`: `cdist`, `tensordot`, multi-operand optimized `einsum`, `searchsorted`, `bucketize`, `histc`, `histogram`, `isin`, `meshgrid`, `cartesian_prod`, `block_diag`, `vander`.
4. `comp_scan_calc_ops`: `cummax`, `cummin`, `logcumsumexp`, `diff`, `trapezoid`, `cumulative_trapezoid`, `hypot`, `copysign`, `nextafter`, `heaviside`, `frexp`, `ldexp`.
5. `comp_bitwise_layout_ops`: `gcd`, `lcm`, `bitwise_and/or/xor/not/left_shift/right_shift`, `hstack`, `vstack`, `dstack`, `column_stack`, `tensor_split`, `rot90`, `broadcast_tensors`.
6. `comp_complex_linalg_ops`: Real & complex `eig`/`eigvals` + complex `matmul`, `cholesky`, `qr`, `svd`/`svdvals`, `eigh`/`eigvalsh`, `lu`, `solve`, `solve_triangular`, `inv`, `pinv`, `det`, `slogdet`, `matrix_norm`, `cond`, `lstsq`.
7. `comp_masked_ops`: `MaskedTensor` + masked `sum`, `prod`, `mean`, `var`, `std`, `amax`, `amin`, `argmax`, `argmin`, `norm`, `logsumexp`, `softmax`, `log_softmax`, `softmin`, `normalize`, `cumsum`, `cumprod` + masked `NaN` gradient isolation.
