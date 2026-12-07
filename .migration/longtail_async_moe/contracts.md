# Wave 13 Behavioral Contracts — `longtail_async_moe` (Items 1–4 / Groups 31–34)

Reference oracle: **PyTorch 2.14.1+cpu** (`scripts/pytorch_oracle_longtail_ops.py`, wired via `pytorch_oracle_longtail_ops.HANDLE_OPS` in `scripts/pytorch_oracle_driver.py`).
Frozen baseline SHA-256 (`baseline.jsonl`): `c5068cca6493c7ea6df3b1b80b7584aed175171e5b091c0181330ce63a2249db` (**200** POST `/eval` cases: 186 HTTP 200 + 14 HTTP 400; plus **18** GET `/eval?case=...` cases in `real-traffic-cases.jsonl`).

## Shared Canonicalization, Tensor Specs & Autograd Loss Contract
- **Canonical float rounding (`canon_f32`)**: IEEE round-half-to-even to 3 decimal places, normalizing `-0.0` (`|r| < 1e-6`) to `0.0`. Every float output in both suites is strictly finite and audited to satisfy `|frac(1000 * |v|) - 0.5| >= 0.008` (zero half-boundary hazards).
- **Extended tensor spec (`_make_lt_tensor`)**: supports standard Wave 1–12 specs (`data`, `i32_data`, `bool_data`, `gen: "sin"|"mod"`) plus:
  - `"dtype"` canonical/alias names (`float64`/`f64`, `float32`/`f32`, `float16`/`f16`, `bfloat16`/`bf16`, `float8_e4m3fn`/`f8e4m3`, `float8_e5m2`/`f8e5m2`, `complex64`/`c64`, `complex128`/`c128`, `int64`/`i64`, `int32`/`i32`, `int16`/`i16`/`short`, `int8`/`i8`, `uint64`/`u64`, `uint32`/`u32`, `uint16`/`u16`, `uint8`/`u8`, `bool`).
  - `"values"` + `"dtype"` + `"shape"` for exact integer tensors (preserving full `uint64` range up to `18446744073709551615`).
  - `"real"` + `"imag"` + `"shape"` for `complex64` / `complex128`.
  - `"special_data"` accepting JSON numbers or strings `"nan"`, `"inf"`, `"-inf"` (for `nan_to_num_` and `assert_close`).
- **Shared Autograd Weighted Loss** (identical to Wave 12):
  - Real `out`: if `out.ndim == 0`, `loss = out`; else `w[i] = sin((i + 1) * 0.37 + 91.0 * 1.13)` reshaped to `out.shape` (`dtype = out.dtype`) and `loss = (out * w).sum()`.
  - Complex `out`: `w_re[i] = sin((i + 1) * 0.37 + 91.0 * 1.13)`, `w_im[i] = cos((i + 1) * 0.37 + 91.0 * 1.13)` (in `out.real.dtype`), `loss = (out.real * w_re + out.imag * w_im).sum()` (PyTorch Wirtinger gradients `grad.real = dL/dx_re`, `grad.imag = dL/dx_im`).
- **Canonical Error Codes** (matching `fire_types::FireError::error_code()`):
  - `INVALID_ARGUMENT`: invalid scalar/dim/mode arguments, `renorm` `p <= 0` or `maxnorm < 0`, `retain_grad` on `requires_grad=False`, `register_post_accumulate_grad_hook` on non-leaf, view mutators (`*_`) on leaf with `requires_grad=True`, non-monotonic/invalid `grouped_mm` `offs`, invalid `WeightedRandomSampler` negative/all-zero/over-draw weights, invalid `profiler.schedule` args, `assert_close` with only one of `rtol`/`atol` or negative tolerance.
  - `DTYPE_MISMATCH`: unknown/non-integer dtype for `iinfo`, unsupported mixed `uint16`/`uint32`/`uint64` `promote_types`, non-bool `where`/`masked_scatter_` mask, unknown `safetensors` dtype.
  - `SHAPE_MISMATCH`: `ger` on non-1D tensors, non-square `matrix_sqrth`, incompatible `grouped_mm`/`linear_cross_entropy`/`t_`/`unflatten`/`sum_to_size`/`split_with_sizes`/`expand_copy`/`all_to_all_single` shapes, values length mismatch.
  - `OUT_OF_BOUNDS`: `gather`, `narrow_copy`, `scatter_reduce_`, `index_reduce_`, or `linear_cross_entropy` target index outside valid bounds.
  - `UNKNOWN_OP`: unrecognized top-level `op`.

---

## Group 31 — Complementary Integer DTypes

### 1. `lt_dtype_cast`
- Request: `{"op": "lt_dtype_cast", "src_dtype": str, "dst_dtype"?: str, "use_short_alias"?: bool, "shape": [int, ...], "values": [...]}`.
- When `use_short_alias: true`, casts via `t.short()` (`int16`).
- Response: `{"src_dtype": canon, "dtype": canon, "shape": [...], "itemsize": int, "values": [bool|int|float, ...]}`.

### 2. `lt_iinfo`
- **`fn: "iinfo"`**: `{"dtype": str}` (8 integer dtypes) -> `{"dtype": canon, "bits": int, "min": int, "max": int}` (`uint64.max = 18446744073709551615`). Non-integer -> `DTYPE_MISMATCH`.
- **`fn: "dtype_props"`**: `{"dtype": str}` (all 17 dtypes) -> `{"dtype": canon, "is_signed": bool, "is_floating_point": bool, "is_complex": bool, "itemsize": int}`.
- **`fn: "all_is_signed"`**: `{}` -> `{"count": 17, "dtypes": [...], "is_signed": [...], "itemsize": [...]}` in canonical order: `float64, float32, float16, bfloat16, float8_e4m3fn, float8_e5m2, complex64, complex128, int64, int32, int16, int8, uint64, uint32, uint16, uint8, bool`.
- **`fn: "promote_types"`**: `{"a": str, "b": str}` -> `{"a": canon, "b": canon, "promoted": canon}`. `int8 + uint8 -> int16`, `int16 + uint8 -> int16`, `int16 + int32 -> int32`; mixed `uint16`/`uint32`/`uint64` with other integer types -> `DTYPE_MISMATCH`.

### 3. `lt_int16_ops`
- Request: `{"op": "lt_int16_ops", "fn": str, ...}` on `int16` tensor specs (`{"shape", "dtype": "int16", "values": [int, ...]}`).
- Response: `{"dtype": canon, "shape": [...], "values": [...], "indices"?: [int, ...]}`.
- Exact output dtypes:
  - `add`, `sub`, `mul`, `maximum`, `minimum`, `neg`, `abs`, `sign`, `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`, `bitwise_lshift`, `bitwise_rshift`, `gcd`, `lcm`, `where`, `gather`, `tril`, `triu` -> `dtype: "int16"`.
  - `eq`, `lt`, `ge` -> `dtype: "bool"`.
  - `sum`, `prod`, `cumsum`, `cumprod`, `argmax` -> `dtype: "int64"` (matching PyTorch promotion).
  - `max`, `min` (with `dim`) and `sort` (`stable=True`) -> `dtype: "int16"` + `"indices": [int, ...]`.

### 4. `lt_safetensors_u_dtypes`
- Request: `{"op": "lt_safetensors_u_dtypes", "dtype": "I16"|"U16"|"U32"|"U64", "shape": [...], "values": [int, ...]}`.
- Encodes standard Safetensors binary framing (8-byte LE header length + UTF-8 JSON header + LE raw bytes) and decodes back.
- Response: `{"safetensors_dtype": str, "shape": [...], "nbytes": int, "raw_bytes": [int, ...], "roundtrip_values": [int, ...], "exact_match": true}`.

---

## Group 32 — Complementary `Tensor.*`, Autograd, View Mutators, In-Place Tails & `matrix_sqrth`

### 5. `lt_kron`
- Request: `{"op": "lt_kron", "a": spec, "b": spec, "backward"?: bool}`.
- Supports real floats (1D/2D/3D + bwd), `int16`, and `complex64` (+ Wirtinger bwd).
- Response (real/int): `{"shape", "dtype", "values", "grad_a"?, "grad_b"?}`.
- Response (complex): `{"shape", "dtype", "real", "imag", "grad_a_real"?, "grad_a_imag"?, "grad_b_real"?, "grad_b_imag"?}`.

### 6. `lt_ger`
- Request: `{"op": "lt_ger", "a": spec, "b": spec, "backward"?: bool}`. Requires 1D `a` and `b` (else `SHAPE_MISMATCH`).
- Response: `{"shape", "values", "grad_a"?, "grad_b"?}`.

### 7. `lt_msort`
- Request: `{"op": "lt_msort", "x": spec, "backward"?: bool}` (supports 0D/1D/2D+).
- Response: `{"shape", "values", "grad_x"?}`.

### 8. `lt_renorm`
- Request: `{"op": "lt_renorm", "x": spec, "p": float, "dim": int, "maxnorm": float, "inplace"?: bool, "backward"?: bool}`.
- `p <= 0` or `maxnorm < 0` -> `INVALID_ARGUMENT`.
- Response: `{"shape", "values", "grad_x"?, "version_bumped"?}`.

### 9. `lt_hardshrink`
- Request: `{"op": "lt_hardshrink", "x": spec, "lambd"?: float (default 0.5), "backward"?: bool}`. Boundary `|x| == lambd` yields `0.0` (value and grad).
- Response: `{"shape", "values", "grad_x"?}`.

### 10. `lt_matrix_sqrth`
- Request: `{"op": "lt_matrix_sqrth", "a": spec, "backward"?: bool}`. Requires square `[..., N, N]` (else `SHAPE_MISMATCH`).
- Reference: `A_h = 0.5 * (A + A^H)`, `(w, V) = eigh(A_h)`, `S = V @ diag(sqrt(clamp(w, min=0))) @ V^H` (verified identical to `torch.linalg.matrix_sqrth` to `~1e-16` forward and backward; gradients are Hermitian/symmetric).
- Response (real): `{"shape", "dtype", "values", "grad_a"?}`; (complex): `{"shape", "dtype", "real", "imag", "grad_a_real"?, "grad_a_imag"?}`.

### 11. `lt_retain_grad`
- Request: `{"op": "lt_retain_grad", "mode": "non_leaf"|"leaf"|"no_grad", "x": spec, "scale"?: float (default 1.5)}`.
- `non_leaf`: `h = sin(x * scale)`, `h.retain_grad()`, `(h * h).sum().backward()` -> `{"mode", "retains_grad": true, "has_grad": true, "grad_h", "grad_x"}`.
- `leaf`: `x.retain_grad()` (no-op), `(x * scale).sum().backward()` -> `{"mode", "retains_grad": false, "has_grad": true, "grad_x"}`.
- `no_grad`: `requires_grad=False` -> `INVALID_ARGUMENT`.

### 12. `lt_post_accumulate_hook`
- Request: `{"op": "lt_post_accumulate_hook", "mode": "leaf"|"leaf_two_backward"|"non_leaf", "x": spec, "scale"?: float (default 1.5)}`.
- `leaf`: runs `((x * scale).pow(2).sum()).backward()`; `leaf_two_backward`: runs `(x * scale).sum().backward()` then `(x * (scale + 0.5)).sum().backward()` without zeroing grad.
- Response: `{"mode", "hook_calls": int, "observed_grads": [[...], ...], "final_grad": [...]}`.
- `non_leaf`: raises `INVALID_ARGUMENT`.

### 13. `lt_tensor_views`
- `unfold`: `{"x", "dim", "size", "step", "backward"?}` -> `{"shape", "strides", "values", "grad_x"?}`.
- `unflatten`: `{"x", "dim", "sizes", "backward"?}` (supports `-1` inference) -> `{"shape", "values", "grad_x"?}`.
- `sum_to_size`: `{"x", "size", "backward"?}` -> `{"shape", "values", "grad_x"?}`.
- `split_with_sizes`: `{"x", "split_sizes", "dim"?}` (supports `0` sizes) -> `{"shapes", "values_list"}`.
- `narrow_copy`: `{"x", "dim", "start", "length"}` -> `{"shape", "is_contiguous": true, "values"}`.
- `expand_copy`: `{"x", "size"}` -> `{"shape", "is_contiguous": true, "values"}`.
- `is_same_size`: `{"a", "b"}` -> `{"is_same_size": bool}`.
- `isreal`: `{"x"}` (real or complex) -> `{"shape", "bool_values"}`.

### 14. `lt_view_mutators`
- Request: `{"op": "lt_view_mutators", "fn": "squeeze_"|"unsqueeze_"|"transpose_"|"t_"|"swapaxes_"|"swapdims_", "mode"?: "no_grad"|"non_leaf_bwd"|"leaf_requires_grad", "x": spec, ...}`.
- `no_grad`: returns `{"mode", "version_before": 0, "version_after": 1, "shape", "strides", "values"}`.
- `non_leaf_bwd`: builds `y = x * 1.5 + 0.25`, mutates `y` in-place, runs `_weighted_loss(y).backward()`, adds `"grad_x"`.
- `leaf_requires_grad`: mutating leaf with `requires_grad=True` raises `INVALID_ARGUMENT`.

### 15. `lt_inplace_ext`
- Request: `{"op": "lt_inplace_ext", "fn": str, "x": spec, ...}` covering all 43 in-place tail ops:
  - `tril_`, `triu_`, `cumsum_`, `cumprod_`, `nan_to_num_`, `masked_scatter_`, `scatter_reduce_` (`sum`/`prod`/`mean`/`amax`/`amin`), `index_reduce_` (`prod`/`mean`/`amax`/`amin`), `eq_`/`ne_`/`lt_`/`le_`/`gt_`/`ge_`, `atan2_`, `fmod_`, `remainder_`, `copysign_`, `hypot_`, `ldexp_`, `logit_`, `i0_`, `erfinv_`, `digamma_`, `lgamma_`, `polygamma_`, `xlogy_`, `addmm_`, `baddbmm_`, `addmv_`, `addbmm_`, `addr_` -> `{"shape", "values", "version_bumped": true}`.
  - `bitwise_{and,or,xor,not,left_shift,right_shift}_` & `logical_{and,or,xor,not}_` -> `{"shape", "dtype", "values", "version_bumped": true}`.
  - `nextafter_` -> `{"shape", "values", "f32_bits": [u32, ...], "delta_sign": [-1|0|1, ...], "version_bumped": true}` (exact IEEE-754 1-ULP bit check).

---

## Group 33 — MoE & Ecosystem Submodules

### 16. `lt_grouped_mm`
- Request: `{"op": "lt_grouped_mm", "mode": "batched_3d"|"ragged_2d"|"scaled_batched"|"scaled_ragged", "a", "b", "offs"?: [int,...], "scale_a"?, "scale_b"?, "bias"?, "backward"?}`.
- `batched_3d`: `[G, M, K] @ [G, K, N] -> [G, M, N]`.
- `ragged_2d`: `[TotalM, K] @ [G, K, N]` with non-decreasing cumulative `offs` (`offs[-1] == TotalM`).
- `scaled_batched` / `scaled_ragged`: multiplies `a_g * scale_a_g` and `b_g * scale_b_g` prior to matmul, plus optional per-group `bias[g]`.
- Response: `{"shape", "values", "grad_a"?, "grad_b"?, "grad_bias"?}`.

### 17. `lt_linear_cross_entropy`
- Request: `{"op": "lt_linear_cross_entropy", "x": [N,D], "weight": [V,D], "targets": [N], "bias"?: [V], "ignore_index"?: -100, "label_smoothing"?: 0.0, "reduction"?: "mean"|"sum"|"none", "backward"?}`.
- Exact equivalence to `F.cross_entropy(F.linear(x, weight, bias), targets, ignore_index=..., label_smoothing=..., reduction=...)`.
- Response: `{"loss", "grad_x"?, "grad_weight"?, "grad_bias"?}` (or `{"shape", "values", ...}` when `reduction == "none"`).

### 18. `lt_max_pool_with_indices`
- Request: `{"op": "lt_max_pool_with_indices", "dims": 1|2|3, "adaptive"?: bool, "x", "kernel_size"?, "stride"?, "padding"?, "output_size"?, "unpool"?: bool, "backward"?}`.
- When `unpool: true`, feeds `(pool_values, indices)` directly into `F.max_unpool{1,2,3}d(..., output_size=x.shape)` and backprops through `unpooled` when `backward: true`.
- Response: `{"pool_shape", "pool_values", "indices_shape", "indices", "unpool_shape"?, "unpool_values"?, "grad_x"?}`.

### 19. `lt_nn_longtail`
- `adaptive_log_softmax`: deterministic `head_weight`, `head_bias_vals`, `tail_weights` loaded into `AdaptiveLogSoftmaxWithLoss` -> `{"output", "loss", "log_prob_shape", "log_prob", "predict"}`.
- `feature_alpha_dropout`: `training=false` returns `{"training": false, "shape", "values", "exact_identity": true}`; `training=true` returns RNG-invariant `{"training": true, "shape", "numel", "ndim", "all_finite": true}`.
- `parametrize_linear`: registers `X -> scale * X + bias` on `Linear.weight`, records `effective_weight`/`out_before`, calls `remove_parametrizations(..., leave_parametrized=...)`, returns `{"is_parametrized_before", "effective_weight", "out_before", "is_parametrized_after", "weight_after", "out_after"}`.
- `grad_norm_clip`: runs `get_total_norm` + `clip_grads_with_norm_` -> `{"total_norm", "clipped_grads"}`.

### 20. `lt_data_samplers`
- `distributed`:
  - `shuffle: false` -> exact `{"length", "indices"}`.
  - `shuffle: true` -> RNG-independent invariants across all ranks (`epoch` & `epoch+1`): `{"per_rank_len", "same_rank_lens", "total_yielded", "all_in_range", "unique_count", "all_indices_covered", "epoch_changes_order"}`.
- `weighted_random`: validates non-negative finite weights, positive sum, and `num_samples <= count(w > 0)` when `replacement=false` (else `INVALID_ARGUMENT`). Returns RNG-independent `{"length", "all_in_range", "only_positive_weights_drawn", "unique_count_when_no_replacement", "sorted_indices_if_exhaustive", "exact_indices_if_single_support"}`.

### 21. `lt_dist_moe`
- Deterministic multi-rank collective contracts:
  - `all_to_all` -> `{"outputs_per_rank"}` (`out[dst][src] == in[src][dst]`).
  - `all_to_all_single` (equal or variable `input_splits`/`output_splits`) -> `{"outputs_per_rank", "output_lengths"}`.
  - `gather` -> `{"dst", "gathered"}`.
  - `scatter` -> `{"outputs_per_rank"}`.
  - `new_group_all_reduce` (`sum`/`avg`/`max`/`min` over `group_ranks`, non-members untouched) -> `{"group_ranks", "outputs_per_rank"}`.
  - `batch_isend_irecv` -> `{"received_per_rank"}`.

### 22. `lt_forward_ad`
- Request: `{"op": "lt_forward_ad", "fn": "linear"|"quadratic"|"sin_exp"|"matmul"|"silu_chain", "primal", "tangent", ...}`.
- Executes inside `forward_ad.dual_level()`, returns `{"shape", "primal", "tangent"}`.

### 23. `lt_profiler_schedule`
- Request: `{"op": "lt_profiler_schedule", "wait", "warmup", "active", "repeat"?, "skip_first"?, "num_steps"? (default 16)}`.
- Response: `{"steps": num_steps, "actions": ["NONE"|"WARMUP"|"RECORD"|"RECORD_AND_SAVE", ...]}`.

### 24. `lt_testing_assert_close`
- Request: `{"op": "lt_testing_assert_close", "actual", "expected", "rtol"?, "atol"?, "equal_nan"?, "check_dtype"?}`.
- Only one of `rtol`/`atol` or negative tolerance -> `INVALID_ARGUMENT`.
- Response: `{"passed": bool, "reason": null | "dtype_mismatch" | "shape_mismatch" | "value_mismatch"}`.

---

## Group 34 — Async GPU Runtime & Discrete-GPU Native Ops

### 25. `lt_pin_memory`
- Request: `{"op": "lt_pin_memory", "x": spec}`.
- Response: `{"dtype", "shape", "orig_is_pinned": false, "pinned_is_pinned": true, "data_equal": true, "values"}`.

### 26. `lt_gpu_native_ops`
- `conv3d_backward`: `{"x", "weight", "bias"?, "stride"?, "padding"?, "dilation"?, "groups"?}` -> `{"out_shape", "out_values", "grad_x", "grad_weight", "grad_bias"?}`.
- `conv_transpose2d_backward`: `{"x", "weight", "bias"?, "stride"?, "padding"?, "output_padding"?, "dilation"?, "groups"?}` -> `{"out_shape", "out_values", "grad_x", "grad_weight", "grad_bias"?}`.
- `unfold_2d` (`F.unfold` / `im2col`): `{"x", "kernel_size", "dilation"?, "padding"?, "stride"?, "backward"?}` -> `{"shape", "values", "grad_x"?}`.
- `fold_2d` (`F.fold` / `col2im`): `{"x", "output_size", "kernel_size", "dilation"?, "padding"?, "stride"?, "backward"?}` -> `{"shape", "values", "grad_x"?}`.
- `adaptive_avg_pool2d_backward`: `{"x", "output_size"}` -> `{"out_shape", "out_values", "grad_x"}`.
- `adaptive_max_pool2d_backward`: `{"x", "output_size"}` -> `{"out_shape", "out_values", "indices", "grad_x"}`.
