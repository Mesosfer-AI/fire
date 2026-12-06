# Wave 11 Behavioral Contracts — `dropin_completeness` (Groups 23–26)

Reference oracle: **PyTorch 2.14.1+cpu** (`scripts/pytorch_oracle_dropin_ops.py`).
Canonical JSON float rounding: IEEE round-half-to-even to 3 decimal places (`canon_f32`), with raw unrounded tolerances (`<= 1e-4` / `1e-5` f32, `<= 1e-6` f64) enforced in Rust and Python unit/integration tests.

## Error Code Mapping
- `INVALID_ARGUMENT`: out-of-range `dim`, `q` outside `[0, 1]`, `k < 1` or `k > dim_size`, invalid `reduce` / `interpolation` / `mode` string, non-positive `steps` / `n`, `m < 0`, invalid `as_strided` bounds exceeding storage capacity, invalid distribution domain parameters, singular `spsolve` / `tensorinv` / `tensorsolve`, invalid checkpoint payload.
- `SHAPE_MISMATCH`: incompatible shapes for `bmm` (must be 3D `[B, M, K]` and `[B, K, N]`), `mm` (must be 2D), `mv` (2D and 1D), `dot`/`vdot` (must be 1D of equal length), `addr`, `scatter_reduce`, `segment_reduce`, `select_scatter`/`slice_scatter`/`diagonal_scatter`, `masked_scatter`, `tensorsolve`, `multi_dot`, `ldl_solve`, `cholesky_solve`.
- `DTYPE_MISMATCH`: non-float input to float-only ops (`quantile`, `linalg`, `special`), non-integer indices for `scatter_reduce`/`segment_reduce`/`take`/`put`, dtype mismatch across binary inputs without promotion.
- `OUT_OF_BOUNDS`: scatter/gather/take/put/segment indices outside valid axis bounds.
- `BACKEND_UNAVAILABLE`: requesting `Device::Cuda(ord)` or `Device::Rocm(ord)` when the driver or ordinal is absent on the host.

---

## Group 23 — Ergonomics, Serialization, Global State, Factories & Predicates
1. **Checkpoint I/O (`save` / `load`):**
   - Pure safe Rust Safetensors-backed bundle format (`__metadata__.__fire_bundle_v1__` JSON tree + raw tensor payloads `"t0"`, `"t1"`, ...). Zero `pickle` arbitrary-code-execution hazard.
   - Supports arbitrary nested trees of `Tensor` (all dtypes + `ComplexTensor` + `MaskedTensor`), `dict`, `list`, `tuple`, `int`, `float`, `bool`, `str`, `None`, and `OptimizerStateDict`.
   - `load(path, map_location=None, weights_only=True)`: remaps tensors to `map_location` (device string or callable); loading a plain `.safetensors` file returns `dict[str, Tensor]`.
2. **Unified Global RNG & Runtime Config:**
   - Single thread-safe `DEFAULT_GENERATOR` in `fire-types::runtime_state` shared by Rust and FFI (`gen_handle == 0`): `manual_seed(seed)`, `seed() -> u64`, `initial_seed() -> u64`, `get_rng_state() -> Tensor[16, u8]`, `set_rng_state(state: Tensor[16, u8])`.
   - `set_default_dtype` / `get_default_dtype` (floating-point only: `f32`, `f64`, `f16`, `bf16`), `set_default_device` / `get_default_device`, `set_num_threads` / `get_num_threads` (`>= 1`), `set_float32_matmul_precision` / `get_float32_matmul_precision` (`"highest"` | `"high"` | `"medium"`).
3. **Factories & Matrix Helpers:**
   - `eye(n, m=None)`, `randperm(n, generator=None)`, `rand_like`, `randn_like`, `randint_like`, `logspace(start, end, steps, base=10.0)`, `tril_indices(row, col, offset=0) -> [2, K] i64`, `triu_indices(row, col, offset=0) -> [2, K] i64`, `diag_embed(input, offset=0, dim1=-2, dim2=-1)`, `diagflat(input, offset=0)`, `unravel_index(indices, shape) -> tuple[Tensor, ...]`.
4. **Predicates & Comparisons:**
   - `isclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False) -> bool Tensor` (`|a - b| <= atol + rtol * |b|`), `allclose(...) -> bool`, `equal(a, b) -> bool` (checks shape, dtype, exact bitwise/value equality; `NaN != NaN`).
   - `isfinite`, `isposinf`, `isneginf`, `signbit` (detects `-0.0` sign bit!), `sgn` (equals `sign` for real, `z / |z|` with `0` at `0` for complex), `logical_xor`.
   - Native OpenCL iGPU execution with `cpu_fallback_ops == 0`.

---

## Group 24 — Order Statistics, `NaN` Reductions, Scatter/Segment & BLAS
1. **Order Statistics & `NaN`-Safe Reductions (Analytical Autograd + OpenCL iGPU Zero-Fallback):**
   - `median(x)`: flattens `x`, returns lower-middle element at `(N - 1) // 2`; propagates `NaN` if any element is `NaN`; backward routes `grad_out` to the selected element.
   - `median(x, dim, keepdim=False) -> (values, indices)`: sorts stably along `dim`, selects index `(L - 1) // 2` (`last` occurrence of ties at that slot matching PyTorch 2.14.1), routes 100% of `grad_out` to `indices`.
   - `quantile(x, q, dim=None, keepdim=False, interpolation="linear")`: `q in [0, 1]`, modes `linear`, `lower`, `higher`, `midpoint`, `nearest`; exact analytical backward (`1 - frac` / `frac` for `linear`, `0.5`/`0.5` for `midpoint`, `1.0` at chosen index for `lower`/`higher`/`nearest`).
   - `mode(x, dim=-1, keepdim=False) -> (values, indices)`: most frequent value along `dim`; ties pick the **smallest** value, and `indices` records its **last** occurrence along `dim`; backward routes `grad_out` to `indices`.
   - `kthvalue(x, k, dim=-1, keepdim=False) -> (values, indices)`: `k` is **1-indexed** (`1 <= k <= L`); backward routes `grad_out` to `indices`.
   - `nansum`, `nanmean`, `nanmedian`, `nanquantile`: ignore `NaN`s (`nansum` of all-NaN -> `0.0`; `nanmean`/`nanmedian`/`nanquantile` of all-NaN -> `NaN`); analytical backward zeros gradients at `NaN` positions.
   - `cov(input, correction=1, fweights=None, aweights=None)`, `corrcoef(input)`, `std_mean(input, dim=None, correction=1, keepdim=False)`, `var_mean(input, dim=None, correction=1, keepdim=False)`.
2. **Elementary Math & View/Split Helpers:**
   - `log2`, `log10`, `logaddexp`, `logaddexp2`, `deg2rad`, `rad2deg`, `frac` (`x - trunc(x)`), `fmax`, `fmin` (prefer non-NaN over NaN!), `float_power` (promotes to `f64`, differentiable).
   - `hsplit`, `vsplit`, `dsplit`, `atleast_1d`, `atleast_2d`, `atleast_3d`, `ravel`, `as_strided(input, size, stride, storage_offset=None)` (bounds-checked against `storage_numel`, scatter-add backward for overlapping strides).
3. **Scatter/Segment Reductions & Functional `*_scatter`:**
   - `scatter_reduce(input, dim, index, src, reduce, include_self=True)`: `reduce in {"sum", "prod", "mean", "amax", "amin"}`. Analytical backward matches PyTorch 2.14.1 including even tie-splitting `grad_out / tie_count` for `amax`/`amin` (counting `input` when `include_self=True` and `input == out`).
   - `index_reduce(input, dim, index, source, reduce, include_self=True)`: axis-indexed slice reduction (`prod`, `mean`, `amax`, `amin`).
   - `segment_reduce(data, reduce, lengths=None, offsets=None, axis=0, unsafe=False, initial=None)`: `reduce in {"sum", "prod", "mean", "max", "min"}`; empty segments without `initial` yield `0`/`1`/`NaN`/`-inf`/`+inf`; even tie-splitting on `max`/`min` backward.
   - `take(input, index)`, `put(input, index, source, accumulate=False)` (+ in-place `put_`), `masked_scatter(input, mask, source)` (+ backward), `unique_consecutive(input, return_inverse=False, return_counts=False, dim=None)`.
   - Functional `select_scatter(input, src, dim, index)`, `slice_scatter(input, src, dim=0, start=None, end=None, step=1)`, `diagonal_scatter(input, src, offset=0, dim1=0, dim2=1)` with exact analytical autograd backwards.
4. **BLAS & Contraction Ops:**
   - `bmm(a, b)` (3D), `baddbmm(input, batch1, batch2, beta=1, alpha=1)`, `mm(a, b)` (2D), `mv(mat, vec)` (2D x 1D -> 1D), `dot(a, b)` (1D, no conjugation), `vdot(a, b)` (1D, conjugates `a` on complex), `inner(a, b)` (contracts last dims), `addr(input, vec1, vec2, beta=1, alpha=1)`, `pdist(input, p=2.0)` (2D `[N, D]` -> 1D `[N*(N-1)/2]` + backward).

---

## Group 25 — End-to-End `Device::Cuda` & `Device::Rocm` Dispatcher Wiring
- Every `fire-backend` `run_*` dispatcher handles `Device::Cuda(ordinal)` and `Device::Rocm(ordinal)`:
  - Resolves `cuda_context_for_ordinal(ordinal)?` / `rocm_context_for_ordinal(ordinal)?`, returning `Err(FireError::BackendUnavailable(_))` cleanly on GPU-less hosts.
  - Launches native PTX/HSACO/cuBLAS/hipBLAS kernels for covered dense ops and increments `cuda_ops` / `rocm_ops`.
  - For ops lacking a native discrete kernel or non-dense strided views, explicitly calls `record_fallback_op()`, executes CPU reference, and uploads the result back to the device VRAM slab pool.
  - Never perturbs `Device::Igpu` zero-fallback guarantees (`cpu_fallback_ops == 0`).

---

## Group 26 — Submodule Completeness
1. **`fire.nn` & `fire.nn.functional`:** Module wrappers (`ReLU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`, `Softmax`, `Softmax2d`, `LogSoftmax`, `Softmin`, `ReLU6`, `RReLU`, `Hardshrink`, `Softshrink`, `Tanhshrink`, `Threshold`, `AvgPool2d`, `MaxPool2d`, `CrossEntropyLoss`), `ParameterList`, `ParameterDict`, `LazyLinear`/`LazyConv1d..3d`/`LazyBatchNorm1d..3d`, `ZeroPad1d..3d`/`ConstantPad1d..3d`/`ReflectionPad3d`/`ReplicationPad3d`/`CircularPad3d`, `LPPool1d..3d`, `FractionalMaxPool2d/3d`, `MaxUnpool1d/3d`, `MultiMarginLoss`/`MultiLabelMarginLoss`/`MultiLabelSoftMarginLoss`/`SoftMarginLoss`/`TripletMarginWithDistanceLoss`, plus `F.linear`, `F.dropout`, `F.dropout1d..3d`, `F.alpha_dropout`, `F.batch_norm`, `F.normalize`, `F.relu6`, `F.rrelu`, `F.hardshrink`, `F.softshrink`, `F.tanhshrink`, `F.threshold`, `F.softmin`, `F.lp_pool1d..3d`, `F.max_unpool1d/3d`.
2. **`fire.linalg`:** `LinAlgError`, `matrix_exp` (Padé scaling-and-squaring + backward), `matrix_power`, `matrix_rank`, `multi_dot`, `vecdot`, `linalg.norm`, `linalg.diagonal`, `linalg.matmul`, `linalg.vander`, `geqrf` + `householder_product` (`orgqr`) + `ormqr`, `ldl_factor`/`ldl_factor_ex`/`ldl_solve` (1-indexed Bunch-Kaufman pivots), `cholesky_ex`/`cholesky_solve`, `lu_factor_ex`, `solve_ex`, `tensorsolve`, `tensorinv`, `svd_lowrank`, `pca_lowrank`, `lobpcg`.
3. **`fire.optim` & `fire.optim.lr_scheduler`:** `Adamax`, `ASGD`, `Rprop`, `SparseAdam`; `ConstantLR`, `MultiplicativeLR`, `CosineAnnealingWarmRestarts`, `CyclicLR`, `ChainedScheduler`, `SequentialLR` (reusing existing `CosineAnnealingLR` and `LinearLR`).
4. **`fire.distributions`:** `constraints`, `Transform` hierarchy (`IdentityTransform`, `AffineTransform`, `ExpTransform`, `PowerTransform`, `SigmoidTransform`, `TanhTransform`, `SoftplusTransform`, `AbsTransform`, `ReshapeTransform`, `StickBreakingTransform`, `LowerCholeskyTransform`, `ComposeTransform`), `biject_to`, `transform_to`, `TransformedDistribution`, plus 22 extended distributions (`Multinomial`, `Binomial`, `NegativeBinomial`, `Geometric`, `Poisson`, `LogNormal`, `LogisticNormal`, `StudentT`, `Chi2`, `Cauchy`, `HalfNormal`, `HalfCauchy`, `Pareto`, `Weibull`, `VonMises`, `Wishart`, `LKJCholesky`, `Independent`, `MixtureSameFamily`, `OneHotCategorical`, `RelaxedBernoulli`, `RelaxedOneHotCategorical`).
5. **`fire.sparse` / `special` / `fft` / `signal.windows` / `masked` Tails:** `SparseCscTensor` (`sparse_csc_tensor`), `spdiags`, differentiable `spsolve`, `sparse.{mm, addmm, sum, softmax, log_softmax}`; `special.{modified_bessel_i0/i1/k0/k1, scaled_modified_bessel_k0/k1, spherical_bessel_j0, airy_ai, chebyshev_polynomial_v/w, shifted_chebyshev_polynomial_t/u/v/w}`; `fft.{hfft2, ihfft2, hfftn, ihfftn}`; `signal.windows.{nuttall, general_cosine, general_hamming}`; `masked.{median, logaddexp}`.
