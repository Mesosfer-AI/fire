# Wave 12 Behavioral Contracts — `surface_gpu_compile` (Items 1–4 / Groups 27–30)

Reference oracle: **PyTorch 2.14.1+cpu** (`scripts/pytorch_oracle_surface_ops.py`, dispatched via `scripts/pytorch_oracle_driver.py`).
Canonical JSON float rounding: IEEE round-half-to-even to 3 decimal places (`canon_f32`), normalizing `-0.0` to `0.0`. All test outputs are strictly finite and audited to avoid `.xxx5` rounding half-boundaries (`|frac(1000 * |v|) - 0.5| >= 0.008`).

## Shared Autograd Loss Contract
When `"backward": true` is passed on real-valued ops, gradients are computed via a deterministic weighted scalar loss:
- If `out.ndim == 0`: `loss = out`.
- Otherwise, let `w[i] = sin((i + 1) * 0.37 + 91.0 * 1.13)` reshaped to `out.shape` (`f32`), and `loss = (out * w).sum()`.
- For multi-output real ops (`aminmax`, `linalg_polar`), `loss = weighted_loss(first) + 0.5 * weighted_loss(second)`.
- For complex-valued ops (`acosh_c64`, `asinh_c64`, `atanh_c64`, `cross_c64`), `w_re[i] = sin((i + 1) * 0.37 + 91.0 * 1.13)`, `w_im[i] = cos((i + 1) * 0.37 + 91.0 * 1.13)`, and `loss = (out.real * w_re + out.imag * w_im).sum()`, yielding PyTorch Wirtinger gradients `grad.real = dL/dx_re`, `grad.imag = dL/dx_im`.

## Error Code Mapping
- `INVALID_ARGUMENT`: unknown dtype name, `init_fan` with `ndim < 2`, `init_dirac` with `ndim not in (3, 4, 5)` or `out_channels % groups != 0`, `init_eye` with `ndim != 2`, `trunc_normal` with `std <= 0` or `a >= b`, `fliplr` with `ndim < 2`, `flipud` with `ndim < 1`, out-of-range `dim` / `dims`, invalid `edge_order`, leaf `requires_grad=True` in-place mutation (`inplace_version_check`), invalid distribution domain parameters (`InverseGamma` `rate <= 0`, `LKJCholesky` `concentration <= 0`), wrong `permute` dims length, or unknown `fn`/`subop`/`graph`/`kind`.
- `SHAPE_MISMATCH`: incompatible `broadcast_to` / `broadcast_shapes`, `addcmul`/`addcdiv`/`addmv`/`addbmm` shape mismatch, `cross` dimension size `!= 3`, non-square `cholesky_inverse`, `linalg_polar` with `M < N`, in-place binary/fused broadcast expanding target shape, `fuse_conv_bn` / `fuse_linear_bn` channel mismatch.
- `DTYPE_MISMATCH`: non-complex tensor supplied to `*_c64` ops or unsupported tensor spec `dtype`.
- `OUT_OF_BOUNDS`: `index_put_` indices outside target axis bounds.
- `UNKNOWN_OP`: unrecognized top-level `op`.

---

## 1. `surf_types_init_ops`
- **`dtype_props`**: `{"dtype": name}` for canonical names `f32`, `f64`, `f16`, `bf16`, `i64`, `i32`, `i8`, `u8`, `bool`, `c64`, `c128`, `f8e4m3`, `f8e5m2`.
  - Returns `{"dtype", "is_floating_point", "is_complex", "is_signed", "itemsize"}`.
  - Key invariants: `f8e4m3` (`float8_e4m3fn`) and `f8e5m2` (`float8_e5m2`) have `is_floating_point=true, is_complex=false, is_signed=true, itemsize=1`; `u8` and `bool` have `is_signed=false, itemsize=1`; `c64`/`c128` have `is_complex=true, is_signed=true, itemsize=8/16`.
- **`init_fan`**: `{"shape", "nonlinearity"?, "param"?}` (`ndim >= 2`). Returns `{"fan_in", "fan_out", "gain"}` matching `nn.init._calculate_fan_in_and_fan_out` and `nn.init.calculate_gain`.
- **`init_eye`**: `{"shape": [rows, cols]}` (`ndim == 2`). Returns `{"shape", "values"}` from `nn.init.eye_`.
- **`init_dirac`**: `{"shape", "groups"?}` (`ndim in (3, 4, 5)`, `shape[0] % groups == 0`). Returns `{"shape", "values"}` from `nn.init.dirac_`.
- **`init_constant`**: `{"shape", "val"}`. Returns `{"shape", "values"}` from `nn.init.constant_`.
- **`init_orthogonal_check`**: `{"shape", "gain"?, "seed"?}` (`ndim >= 2`). Initializes `M = init.orthogonal_(empty(shape), gain)` reshaped to `[rows, cols]`, computes `gram = M @ M^T` (`rows <= cols`) or `M^T @ M` (`rows > cols`). Returns RNG-invariant `{"shape", "gram_shape", "gram_values", "gain_sq", "frobenius_norm", "orth_ok"}` (`gram == gain^2 * I`, `frobenius_norm == |gain| * sqrt(min(rows, cols))`).
- **`init_trunc_normal_stats`**: `{"shape", "mean"?, "std"?, "a"?, "b"?, "seed"?}`. Returns RNG-invariant `{"shape", "numel", "within_bounds", "all_finite"}`.
- **`size_numel`**: `{"shape", "dim"?}`. Returns `{"shape", "ndim", "numel", "dim_size"?}` matching `torch.Size`.

---

## 2. `surf_math_reduce_ops`
- **`acosh` / `asinh` / `atanh`**: `{"x", "backward"?}`. Returns `{"shape", "values", "grad_x"?}`.
- **`acosh_c64` / `asinh_c64` / `atanh_c64`**: `{"x"` (complex64 spec `{"shape", "dtype": "complex64", "real", "imag"}`), `"backward"?}`. Returns `{"shape", "real", "imag", "grad_x_real"?, "grad_x_imag"?}`.
- **`logsumexp`**: `{"x", "dims": [int, ...], "keepdim"?, "backward"?}`. Numerically stable max-shifted log-sum-exp with softmax backward. Returns `{"shape", "values", "grad_x"?}`.
- **`amax` / `amin`**: `{"x", "dims"?, "keepdim"?, "backward"?}`. Backward splits `grad_out` evenly across all tied extrema (`grad_out / tie_count`). Returns `{"shape", "values", "grad_x"?}`.
- **`aminmax`**: `{"x", "dim"?, "keepdim"?, "backward"?}`. Returns `{"shape", "min_values", "max_values", "grad_x"?}` with even tie-splitting backward on both `min` and `max`.
- **`prod`**: `{"x", "dim"?, "keepdim"?, "backward"?}`. Backward is zero-safe:
  - 0 zeros: `grad_x[i] = grad_out * (prod / x[i])`.
  - 1 zero at `k`: `grad_x[k] = grad_out * prod_{j != k} x[j]`, `grad_x[i != k] = 0`.
  - `>= 2` zeros: `grad_x[:] = 0`.
- **`count_nonzero`**: `{"x", "dim"?}`. Returns integer `{"shape", "values"}`.
- **`argwhere`**: `{"x"}`. Returns 2D row-major index coordinates `[K, ndim]` as `{"shape", "values"}`.
- **`fliplr`** (`ndim >= 2`), **`flipud`** (`ndim >= 1`): `{"x"}`. Returns `{"shape", "values"}`.
- **`broadcast_to`**: `{"x", "shape"}`. Returns `{"shape", "values"}`.
- **`broadcast_shapes`**: `{"shapes": [[...], ...]}`. Returns `{"shape"}`.

---

## 3. `surf_algebra_ops`
- **`addcmul` / `addcdiv`**: `{"input", "tensor1", "tensor2", "value"?, "backward"?}`. Broadcasted `input + value * (t1 * t2)` or `input + value * (t1 / t2)`. Returns `{"shape", "values", "grad_input"?, "grad_t1"?, "grad_t2"?}` with broadcast-summed gradients.
- **`addmv`**: `{"input", "mat", "vec", "beta"?, "alpha"?, "backward"?}`. Computes `beta * input + alpha * (mat @ vec)` (when `beta == 0.0`, `input` contributes 0 to output and `grad_input == 0`). Returns `{"shape", "values", "grad_input"?, "grad_mat"?, "grad_vec"?}`.
- **`addbmm`**: `{"input", "batch1", "batch2", "beta"?, "alpha"?, "backward"?}`. Computes `beta * input + alpha * sum_b (batch1[b] @ batch2[b])` (same `beta == 0.0` guarantee). Returns `{"shape", "values", "grad_input"?, "grad_batch1"?, "grad_batch2"?}`.
- **`cross` / `cross_c64`**: `{"a", "b", "dim"?, "backward"?}` (`size(dim) == 3`). Uses `torch.linalg.cross`. Returns `{"shape", "values", "grad_a"?, "grad_b"?}` (or `real`/`imag` + `grad_{a,b}_{real,imag}` for `cross_c64`).
- **`combinations`**: `{"x"` (1D), `"r"?, "with_replacement"?}`. Returns `{"shape", "values"}`.
- **`gradient`**: `{"x", "spacing"?, "dim"?, "edge_order"?}` (`edge_order in {1, 2}`). Returns `{"outputs": [{"shape", "values"}, ...]}`.
- **`histogramdd`**: `{"x"` (`[N, D]`), `"bins", "range"?: [[lo, hi], ...], "density"?}`. Returns `{"shape", "hist", "bin_edges"}`.
- **`cholesky_inverse`**: `{"u"` (square `[..., N, N]`), `"upper"?, "backward"?}`. Computes `(L L^T)^{-1}` (`upper=false`) or `(U^T U)^{-1}` (`upper=true`). Returns `{"shape", "values", "grad_u"?}`.
- **`lu_unpack`**: `{"lu_data", "lu_pivots"` (1-indexed `i32_data`), `"unpack_data"?, "unpack_pivots"?}`. Returns `{"p", "l", "u"}`; `/eval` JSON normalizes skipped outputs (`unpack_pivots=false` or `unpack_data=false`) to `{"shape": [0], "values": []}` matching PyTorch ATen, while Python `fire.lu_unpack` returns `None` for skipped outputs.
- **`linalg_polar`**: `{"a"` (`[M, N]`, `M >= N`, full column rank), `"backward"?}`. Computes unique right polar decomposition `A = U P` with `U` semi-unitary (`U^T U = I_N`) and `P` symmetric PSD (`P = (A^T A)^{1/2}`). Returns `{"u_shape", "u_values", "p_shape", "p_values", "grad_a"?}`.

---

## 4. `surf_inplace_ops`
- **`inplace_binary`**: `{"subop" in ["add_", "sub_", "mul_", "div_", "pow_"], "x", "y", "alpha"?}`. Target `x` is mutated in-place; broadcast expansion of `x` fails with `SHAPE_MISMATCH`.
- **`inplace_clamp`**: `{"subop" in ["clamp_", "clamp_min_", "clamp_max_"], "x", "min"?, "max"?}`.
- **`inplace_unary`**: `{"subop" in ["abs_", "neg_", "exp_", "log_", "sqrt_", "rsqrt_", "sin_", "cos_", "tanh_", "sigmoid_", "relu_", "silu_", "gelu_", "floor_", "ceil_", "round_", "trunc_", "reciprocal_", "square_", "erf_", "erfc_", "expm1_", "log1p_"], "x"}`.
- **`inplace_fused`**: `{"subop" in ["addcmul_", "addcdiv_"], "x", "t1", "t2", "value"?}`.
- **`fill_diagonal_`**: `{"x"` (`ndim >= 2`), `"fill_value", "wrap"?}`.
- **`index_put_`**: `{"x", "indices": [int_tensor_spec, ...], "values", "accumulate"?}`. Out-of-bounds indices raise `OUT_OF_BOUNDS`.
- **`inplace_version_check`**: `{"mode" in ["leaf_requires_grad", "non_leaf", "no_grad"], "x", "delta"?}`.
  - `leaf_requires_grad`: mutating a leaf tensor with `requires_grad=True` raises `INVALID_ARGUMENT`.
  - `non_leaf` / `no_grad`: succeeds and increments version counter (`version_bumped: true, delta_version: 1`).

---

## 5. `surf_nn_autograd_ops`
- **`params_vector_roundtrip`**: `{"params": [...], "scale"?, "bias"?}`. Flattens via `parameters_to_vector`, applies `vec * scale + bias`, unpacks via `vector_to_parameters`. Returns `{"vector_shape", "vector_values", "reconstructed"}`.
- **`fuse_conv_bn`**: `{"conv_w", "conv_b"?, "bn_rm", "bn_rv", "bn_eps"?, "bn_w"?, "bn_b"?, "x", "stride"?, "padding"?}` for 1D/2D/3D conv weights (`ndim in {3, 4, 5}`). Returns `{"fused_w_shape", "fused_w_values", "fused_b_values", "out_shape", "out_values", "seq_match": true}`.
- **`fuse_linear_bn`**: `{"lin_w", "lin_b"?, "bn_rm", "bn_rv", "bn_eps"?, "bn_w", "bn_b", "x"}`. Returns `{"fused_w_shape", "fused_w_values", "fused_b_values", "out_shape", "out_values", "seq_match": true}`.
- **`lazy_conv_transpose`**: `{"dims" in {1, 2, 3}, "x", "weight", "bias"?, "stride"?, "padding"?, "output_padding"?, "backward"?}`. Verifies lazy `in_channels` materialization, assigns deterministic `weight`/`bias`, returns `{"materialized_in_channels", "weight_shape", "shape", "values", "grad_x"?}`.
- **`lazy_instance_norm`**: `{"dims" in {1, 2, 3}, "x", "weight", "bias", "eps"?, "backward"?}`. Verifies lazy `num_features` materialization, assigns deterministic affine `weight`/`bias`, returns `{"materialized_num_features", "shape", "values", "grad_x"?}`.
- **`gradgradcheck_case`**: `{"target" in ["asinh", "logsumexp", "addcmul", "sin_sq"], "x", "t1"?, "t2"?, "value"?}` (evaluated in `float64`). Verifies `torch.autograd.gradgradcheck` passes (`passed: true`) and returns `{"target", "passed", "first_grad": [[...], ...], "second_grad": [[...], ...]}` where `g1 = grad(f(*inputs).sum(), inputs, create_graph=True)` and `g2 = grad(sum((g*g).sum() for g in g1 if g.requires_grad), inputs)`.
- **`autograd_functional`**: `{"subop" in ["vjp", "jvp", "jacobian", "hessian", "vhp", "hvp"], "x", "v"?}`.
  - Vector test function (for `vjp`, `jvp`, `jacobian`, 1D `x` of len 3): `f_vec(t) = [t[0]^2 + t[1]*t[2], sin(t[1]) + t[2]^2, t[0]*t[2] - t[1]]`.
  - Scalar test function (for `hessian`, `vhp`, `hvp`, 1D `x` of len `>= 2`): `f_sc(t) = sum(t^3) + 0.5 * sum(t[:-1] * t[1:])`.
- **`detect_anomaly_check`**: `{"trigger_nan": bool}`. Runs `((x / x).sum().backward())` with `x=[0.0, 1.0]` when `trigger_nan=true` (clean `(x * x).sum().backward()` on `[1.0, 2.0]` when `false`) inside `detect_anomaly()`. Returns `{"trigger_nan", "detected"}`.

---

## 6. `surf_dist_tails_ops`
- **`transform_eval`**: `{"kind", "x", ...}` for `kind in {"softmax", "corr_cholesky", "cat", "stack", "cdf_normal", "independent"}`.
  - `cat` uses `[ExpTransform(), AffineTransform(1.0, 2.0)]` along `dim=-1` with `lengths` (default `[2, 2]`).
  - `stack` uses `[ExpTransform(), SigmoidTransform()]` along `dim=-1`.
  - `cdf_normal` uses `CumulativeDistributionTransform(Normal(loc, scale))`.
  - `independent` uses `IndependentTransform(ExpTransform(), reinterpreted_batch_ndims)`.
  - Returns `{"y_shape", "y_values", "x_rec_shape", "x_rec_values", "ladj_shape", "ladj_values"}` (`ladj_*` is `null` for non-bijective `softmax`).
- **`dist_eval`**: `{"kind", "value", ...}` (with `validate_args=True`) for `kind in {"low_rank_mvn", "lkj_cholesky", "logistic_normal", "kumaraswamy", "inverse_gamma", "fisher_snedecor", "generalized_pareto", "continuous_bernoulli", "one_hot_cat_st"}`.
  - Returns `{"log_prob", "mean", "variance", "entropy"}` where each present field is `{"shape", "values"}` and unimplemented/non-finite stats are `null` (`fisher_snedecor.entropy = null`; `lkj_cholesky` and `logistic_normal` return `null` for `mean`, `variance`, `entropy`).

---

## 7. `surf_compile_ops`
Evaluates deterministic forward (`compile_forward`) and joint forward + AOT backward (`compile_aot_backward`) numerical parity across all 15 new Wave 12 `IrOp`s and 5 multi-op composed graphs:
- Request: `{"op": "surf_compile_ops", "fn": "compile_forward" | "compile_aot_backward", "graph": name, "params": {...}, "inputs": [tensor_spec, ...]}`.
- `compile_forward` response: `{"shape", "values"}`.
- `compile_aot_backward` response: `{"loss", "out_shape", "out_values", "grads": [[...], ...]}` (using the shared `_weighted_loss(out)`).
- **15 Individual `IrOp` graphs**: `permute`, `slice`, `select`, `unsqueeze`, `squeeze`, `cat`, `stack`, `log_softmax`, `logsumexp`, `amax`, `amin`, `conv3d`, `interpolate`, `grid_sample`, `addcmul`.
- **5 Composed multi-op graphs**:
  1. `comp_permute_cat_lse_addcmul`: `a` `[2,3,2]` -> `permute(0,2,1)` -> `cat([., b], dim=1)` -> `logsumexp(dim=[2], keepdim=True)` -> `addcmul(c, ., d, value)`.
  2. `comp_conv3d_amax`: `conv3d(x, w, b, stride=1, padding=0)` -> `amax(dim=[2, 3], keepdim=False)`.
  3. `comp_interpolate_grid_sample`: `interpolate(x, size=[4, 4], mode="bilinear", align_corners=False)` -> `grid_sample(., grid, mode="bilinear", padding_mode="zeros", align_corners=False)`.
  4. `comp_stack_log_softmax_amin`: `stack([a, b], dim=1)` -> `log_softmax(dim=-1)` -> `amin(dim=[1], keepdim=False)`.
  5. `comp_slice_select_unsq_sq`: `x[:, 1:4:2, :]` -> `select(dim=1, index=0)` -> `unsqueeze(1)` -> `squeeze(1)`.
