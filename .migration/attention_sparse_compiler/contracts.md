# Wave 14 Behavioral Contracts — `attention_sparse_compiler` (Groups 35–38)

Reference oracle: **PyTorch 2.14.1+cpu** (`scripts/pytorch_oracle_wave14_ops.py`, wired via `pytorch_oracle_wave14_ops.eval_wave14_op` in `scripts/pytorch_oracle_driver.py`).
Suites: **200** POST `/eval` cases in `synthetic-cases.jsonl` (173 HTTP 200 + 27 HTTP 400) and **18** GET `/eval?case=...` cases in `real-traffic-cases.jsonl` (pure LF `\n`).

## Shared Canonicalization, Tensor Specs & Autograd Loss Contract
- **Canonical float rounding (`canon_f32`)**: IEEE round-half-to-even to 3 decimal places, normalizing `-0.0` (`|r| < 1e-6`) to `0.0`. Every float output across all 218 cases (6,137 floats) is strictly finite and audited to satisfy `|frac(1000 * |v|) - 0.5| >= 0.008` (zero `.xxx5` half-boundary hazards).
- **Tensor specs (`_make_w14_tensor`)**: supports standard Wave 1–13 specs (`shape` + `data` / `i32_data` / `bool_data` / `values`+`dtype` / `real`+`imag`+`dtype` / `gen: "sin"|"mod"`).
- **Backward trigger**: `"return_grads": true` (or alias `"backward": true`).
- **Shared Autograd Weighted Loss** (identical to Waves 10–13):
  - Real `out`: if `out.ndim == 0`, `loss = out`; else `w[i] = sin((i + 1) * 0.37 + 91.0 * 1.13)` reshaped to `out.shape` (`dtype = out.dtype`), `loss = (out * w).sum()`.
  - Complex `out`: `w_re[i] = sin((i + 1) * 0.37 + 91.0 * 1.13)`, `w_im[i] = cos((i + 1) * 0.37 + 91.0 * 1.13)`, `loss = (out.real * w_re + out.imag * w_im).sum()` (PyTorch Wirtinger gradients).
- **Canonical Error Codes**:
  - `INVALID_ARGUMENT`: invalid scalar/dim/mode/block/stride/bound parameter, `enable_gqa=false` when `Hq != Hkv`, `softcap <= 0`, `window_size <= 0`, `SobolEngine` `dimension not in [1, 21201]`, invalid `memory_format` rank (`channels_last` requires 4D, `channels_last_3d` requires 5D), negative stride/offset/pad, `fractional_max_pool` `output_size + kernel_size - 1 > input_size`, `rrelu` `lower > upper`, invalid `vec_to_tril_matrix` length, `gumbel_softmax` `tau <= 0`, unknown `ir_op`/`fn`/`reduce_op`/`constraint`, invalid `dst`/`group_size`/`num_microbatches`/`upper_bound`.
  - `SHAPE_MISMATCH`: incompatible shapes for `flex_attention`, `conv_tbc`, `fractional_max_pool`, `BSR`/`BSC` non-divisible blocksize or matmul shape, `sampled_addmm`, `2:4` semi-structured `K % 4 != 0`, `view_copy`, `rope` odd/non-4D shape, `nuclear_norm`/`adjoint` `ndim < 2`, `reduce_scatter`/`dtensor_distribute` shape mismatch.
  - `DTYPE_MISMATCH`: unknown dtype name or unsupported `SobolEngine` dtype.
  - `OUT_OF_BOUNDS`: `as_strided_`/`as_strided_scatter`/`set_`/`as_strided_copy` exceeding storage bounds, `select_copy` index out of bounds, `scatter_add` index out of bounds.
  - `UNKNOWN_OP`: unrecognized top-level `op`.

---

## Group 35 — `FlexAttention`, `SobolEngine`, Memory Formats, Storage Mutators, `conv_tbc`, Fractional Pool, `RReLU`/`Threshold`

### 1. `w14_flex_attention`
- **Request**: `{"op": "w14_flex_attention", "q", "k", "v", "score_mod", "mask_mod"?, "scale"?, "window_size"?, "softcap"?, "alibi_slopes"?, "doc_ids"?, "causal_doc"?, "bias"?, "block_size"?, "enable_gqa"?, "report_block_stats"?, "return_grads"?}`.
  - `q [B, Hq, Tq, D]`, `k [B, Hkv, Tk, D]`, `v [B, Hkv, Tk, Dv]`, `Hq % Hkv == 0`, `scale = 1 / sqrt(D)` if omitted.
  - `score_mod`:
    - `"noop"`: `s`
    - `"causal"`: `s` + mask `q_idx >= kv_idx`
    - `"sliding_window"`: `s` + mask `(q_idx >= kv_idx) & ((q_idx - kv_idx) < window_size)`
    - `"alibi"`: `s + alibi_slopes[h] * (kv_idx - q_idx)` (equals `s - alibi_slopes[h] * |q_idx - kv_idx|` for causal `kv_idx <= q_idx`)
    - `"softcap"`: `softcap * tanh(s / softcap)`
    - `"softcap_causal"`: `softcap * tanh(s / softcap)` + causal mask
    - `"document_mask"`: `s` + mask `(doc_ids[b, q_idx] == doc_ids[b, kv_idx])` (and `& (q_idx >= kv_idx)` if `causal_doc: true`)
    - `"bias_tensor"`: `s + bias[b, h, q_idx, kv_idx]`
  - `mask_mod` (optional override): `"none"`, `"causal"`, `"sliding_window"`, `"document_mask"`, `"strict_lower"` (`q_idx > kv_idx`, making row `0` all-masked -> output row `0` is `0.0` with finite `0.0` gradients), `"block_sparse"` (`(q_idx // block_size) == (kv_idx // block_size)`).
- **Oracle Note**: Forward runs live PyTorch 2.14.1 `torch.nn.attention.flex_attention.flex_attention` + `create_block_mask(..., BLOCK_SIZE=block_size, _compile=False)`. Because PyTorch CPU `flex_attention` raises `NotImplementedError` for backward on CPU, `return_grads: true` runs the exact differentiable PyTorch formulation cross-checked against live `flex_attention` (`max_abs_diff < 1e-4`).
- **Response**: `{"shape", "values", "num_active_blocks"?, "total_blocks"?, "dq"?, "dk"?, "dv"?, "dbias"?}`.

### 2. `w14_sobol`
- **Request**: `{"op": "w14_sobol", "fn": "draw"|"draw_base2"|"fast_forward_draw"|"reset_draw", "dimension": int (1..21201), "n"?, "m"?, "fast_forward"?, "pre_draw"?, "dtype"?: "float32"|"float64"}`.
- Uses `torch.quasirandom.SobolEngine(dimension, scramble=False)`.
- **Response**: `{"shape": [N, D], "num_generated": int, "matches_fresh"?: true, "values": [...]}`.

### 3. `w14_memory_format`
- **Request**: `{"op": "w14_memory_format", "fn": "to_format"|"is_contiguous_check", "format": "contiguous_format"|"channels_last"|"channels_last_3d", "src_format"?, "x": spec}`.
- `channels_last` requires 4D; `channels_last_3d` requires 5D (else `INVALID_ARGUMENT`).
- **Response**:
  - `to_format`: `{"shape", "strides", "is_contiguous_default", "is_contiguous_channels_last", "is_contiguous_channels_last_3d", "values"}` (exact PyTorch strides including degenerate `C==1` and `H==W==1` cases).
  - `is_contiguous_check`: `{"shape", "strides", "is_contiguous_target", "is_contiguous_default"}`.

### 4. `w14_storage_mut`
- **`fn: "empty_strided"`**: `{"shape", "strides", "fill"}` -> `{"shape", "strides", "is_contiguous", "values"}`.
- **`fn: "empty_permuted"`**: `{"shape", "physical_layout", "fill"}` -> `{"shape", "strides", "is_contiguous", "values"}`.
- **`fn: "as_strided_"`**: `{"x", "size", "stride", "storage_offset"?}` -> `{"shape", "strides", "storage_offset", "values"}`.
- **`fn: "as_strided_scatter"`**: `{"x", "src", "size", "stride", "storage_offset"?, "return_grads"?}` -> `{"shape", "values", "grad_x"?, "grad_src"?}`.
  - *Oracle Note*: Forward matches `torch.as_strided_scatter` bit-for-bit. Because PyTorch 2.14.1 `torch.as_strided_scatter` has an upstream `derivatives.yaml` bug on `grad_self` (fails `torch.autograd.gradcheck`), `return_grads: true` computes exact `gradcheck`-verified PyTorch autograd via `out = x.clone(); out.as_strided(size, stride, offset).copy_(src)` (so `grad_x` is zeroed at overwritten storage slots and preserved elsewhere, while `grad_src = grad_out.as_strided(size, stride, offset)`).
- **`fn: "resize_"`**: `{"x", "new_shape"}` -> `{"shape", "old_numel", "numel", "preserved_prefix", "values"?}` (`values` included when shrinking `new_numel <= old_numel`; `preserved_prefix` covers `min(old_numel, new_numel)` elements).
- **`fn: "set_"`**: `{"src", "storage_offset", "size", "stride"}` -> `{"shape", "strides", "storage_offset", "values"}`.

### 5. `w14_conv_tbc`
- **Request**: `{"op": "w14_conv_tbc", "input" ([T, B, Cin]), "weight" ([K, Cin, Cout]), "bias" ([Cout]), "pad"?: int (0), "return_grads"?}`.
- **Response**: `{"shape": [T_out, B, Cout], "values", "grad_input"?, "grad_weight"?, "grad_bias"?}`.

### 6. `w14_fractional_max_pool`
- **Request**: `{"op": "w14_fractional_max_pool", "dims": 2|3, "x", "kernel_size", "output_size", "random_samples" ([N, C, dims] in [0, 1)), "return_grads"?}`.
- **Response**: `{"shape", "values", "indices_shape", "indices": [int, ...], "grad_x"?}`.

### 7. `w14_rrelu_threshold`
- **`fn: "threshold"`**: `{"x", "threshold", "value", "return_grads"?}` (`x <= threshold` -> `value`, `grad = 0`).
- **`fn: "rrelu"`**: `{"x", "lower"?: 0.125, "upper"?: 1/3, "return_grads"?}` (eval mode: deterministic negative slope `(lower + upper) / 2`).
- **Response**: `{"shape", "values", "grad_x"?}`.

---

## Group 36 — Block-Sparse (`BSR`/`BSC`), `sampled_addmm`, `2:4` Sparsity, `*_copy` Ops & Aliases

### 8. `w14_sparse_bsr`
- **`fn: "to_sparse_bsr"`**: `{"dense", "blocksize": [br, bc]}` -> `{"shape", "blocksize", "crow_indices", "col_indices", "values_shape", "values", "dense_values"}`.
- **`fn: "to_dense"`**: `{"crow_indices", "col_indices", "values", "size"}` -> `{"shape", "values"}`.
- **`fn: "bsr_mm"`**: `{"dense_a", "blocksize", "dense_b", "return_grads"?}` -> `{"shape", "nnz_blocks", "values", "grad_bsr_values"?, "grad_b"?}`.
- **`fn: "bsr_addmm"`**: `{"bias", "dense_a", "blocksize", "dense_b", "beta"?: 1.0, "alpha"?: 1.0, "return_grads"?}` -> `{"shape", "nnz_blocks", "values", "grad_bias"?, "grad_bsr_values"?, "grad_b"?}`.
- *Note*: `grad_bsr_values` is ordered identically to the BSR `(crow_indices, col_indices)` non-zero block sequence `[nnz_blocks, br, bc]`.

### 9. `w14_sparse_bsc`
- **`fn: "to_sparse_bsc"`**: `{"dense", "blocksize": [br, bc]}` -> `{"shape", "blocksize", "ccol_indices", "row_indices", "values_shape", "values", "dense_values"}`.
- **`fn: "to_dense"`**: `{"ccol_indices", "row_indices", "values", "size"}` -> `{"shape", "values"}`.
- **`fn: "bsc_mm"`**: `{"dense_a", "blocksize", "dense_b", "return_grads"?}` -> `{"shape", "nnz_blocks", "values", "grad_bsc_values"?, "grad_b"?}`. (`grad_bsc_values` ordered by BSC `(ccol_indices, row_indices)` block sequence.)

### 10. `w14_sampled_addmm`
- **Request**: `{"op": "w14_sampled_addmm", ("csr_dense" | "crow_indices"+"col_indices"+"csr_values"+"size"), "mat1", "mat2", "beta"?: 1.0, "alpha"?: 1.0, "return_grads"?}`.
- Executes live `torch.sparse.sampled_addmm(csr, mat1, mat2, beta=beta, alpha=alpha)`. When `return_grads: true`, backpropagates `_weighted_loss(out.values())` wrt `csr_values`, `mat1`, `mat2`.
- **Response**: `{"shape", "crow_indices", "col_indices", "values", "dense_values", "grad_csr_values"?, "grad_mat1"?, "grad_mat2"?}`.

### 11. `w14_semi_structured_2_4`
- **`fn: "prune_to_dense"`**: `{"x": [M, K] (K % 4 == 0)}` -> keeps the 2 largest-magnitude elements per 4-element group along dim `-1` (in ascending column index order within each 4-group). Returns `{"shape", "values", "compressed_shape": [M, K/2], "compressed_values", "nnz_per_group_all_2": true}`.
- **`fn: "mm"`**: `{"a": [M, K], "b": [K, N], "return_grads"?}` -> computes `a_24 @ b` and optional `grad_a` (masked to the 2:4 support), `grad_b`. Returns `{"shape", "values", "grad_a"?, "grad_b"?}`.

### 12. `w14_copy_ops`
- **Request**: `{"op": "w14_copy_ops", "fn": str, "x": spec, ..., "return_grads"?}`.
- Covers all 11 ops: `view_copy` (`shape`), `permute_copy` (`dims`), `transpose_copy` (`dim0`, `dim1`), `squeeze_copy` (`dim`?), `unsqueeze_copy` (`dim`), `slice_copy` (`dim`, `start`, `end`, `step`?), `select_copy` (`dim`, `index`), `unbind_copy` (`dim`?), `split_copy` (`split_size`, `dim`?), `diagonal_copy` (`offset`?, `dim1`?, `dim2`?), `as_strided_copy` (`size`, `stride`, `storage_offset`?).
- **Response**:
  - Single-output: `{"shape", "values", "independent_copy": true, "grad_x"?}`.
  - Multi-output (`unbind_copy`, `split_copy`): `{"outputs": [{"shape", "values"}, ...], "independent_copy": true}`.

### 13. `w14_cross_aliases`
- **`can_cast`**: `{"from_dtype", "to_dtype"}` -> `{"from_dtype", "to_dtype", "can_cast": bool}`.
- **`result_type`**: `{"dtype_a", ("dtype_b" | "scalar_b")}` -> `{"result_dtype": canon}`.
- **`scalar_tensor`**: `{"value", "dtype"?}` -> `{"shape": [], "ndim": 0, "dtype": canon, "values": [val]}`.
- **`frobenius_norm`**: `{"x", "dim"?, "keepdim"?, "return_grads"?}` -> `{"shape", "values", "grad_x"?}`.
- **`nuclear_norm`**: `{"x", "dim"?, "keepdim"?, "return_grads"?}` -> `{"shape", "values", "grad_x"?}`.
- **`chain_matmul`**: `{"matrices": [...], "return_grads"?}` -> `{"shape", "values", "grads"?}`.
- **`dist`**: `{"a", "b", "p"?: 2.0, "return_grads"?}` -> `{"shape": [], "values": [val], "grad_a"?, "grad_b"?}`.
- **`adjoint`**: `{"x", "return_grads"?}` -> real `{"shape", "values", "grad_x"?}` or complex `{"shape", "dtype", "real", "imag", "grad_x_real"?, "grad_x_imag"?}`.
- **`conj_physical`**: `{"x"}` -> real `{"shape", "values"}` or complex `{"shape", "dtype", "real", "imag"}`.
- **`gumbel_softmax`**: `{"logits", "tau"?: 1.0, "hard"?: true, "dim"?: -1}` -> `{"shape", "values"}` (cases use `>= 50` logit separation so `hard=True` argmax is deterministic).
- **`tril_matrix_to_vec`** / **`vec_to_tril_matrix`**: `{"x", "diag"?: 0}` -> `{"shape", "values"}`.

---

## Group 37 — `w14_compile_op` (24 New Wave 14 `IrOp`s + 2 Composed Graphs)

### 14. `w14_compile_op`
- **Request**: `{"op": "w14_compile_op", "ir_op": str, "inputs": [tensor_spec, ...], "params"?: {...}, "return_grads"?: bool}`.
- **Differentiable input rule**: Every floating-point tensor in `inputs` receives `requires_grad=True` when `return_grads: true`. Integer/bool inputs (`targets` in `linear_cross_entropy`, `index` in `scatter_add`, `mask` in `masked_fill`) are non-differentiable and omitted from `grads`; `grads` lists gradients in exact floating-point input order.
- **Response**:
  - Forward (`return_grads: false`): `{"shape", "values", "indices"?}` (`indices` included for `adaptive_max_pool2d` and `topk`).
  - Joint Forward+Backward (`return_grads: true`): `{"loss", "shape", "values", "indices"?, "grads": [[...], ...]}` (using shared `_weighted_loss(out)`).
- **All 24 new `IrOp`s**:
  1. `grouped_mm` (`[a, b, (bias)]`, `mode: "batched_3d"|"ragged_2d"`, `offs`?)
  2. `scaled_grouped_mm` (`[a, b, scale_a, scale_b, (bias)]`, `mode`, `offs`?)
  3. `rope` (`[x [B, H, T, D]]`, `theta`, `offset`; half-split `inv_freq[k] = theta^(-2k/D)`, `y1 = x1*cos - x2*sin`, `y2 = x2*cos + x1*sin`)
  4. `linear_cross_entropy` (`[x, weight, targets, (bias)]`, `ignore_index`, `label_smoothing`, `reduction`)
  5. `flex_attention` (`[q, k, v, (bias)]`, `score_mod`, `softcap`?, `window_size`?, `block_size`?)
  6. `conv_transpose1d` (`[x, weight, (bias)]`, `stride`, `padding`, `output_padding`, `dilation`, `groups`)
  7. `conv_transpose2d` (same)
  8. `conv_transpose3d` (same)
  9. `instance_norm` (`[x, (weight, bias)]`, `eps`)
  10. `adaptive_max_pool2d` (`[x]`, `output_size`)
  11. `affine_grid` (`[theta]`, `size`, `align_corners`)
  12. `cdist` (`[x1, x2]`, `p`)
  13. `kron` (`[a, b]`)
  14. `unfold` (`[x]`, `dim`, `size`, `step`)
  15. `cumsum` (`[x]`, `dim`)
  16. `topk` (`[x]`, `k`, `dim`, `largest`, `sorted`)
  17. `scatter_add` (`[x, index, src]`, `dim`)
  18. `triu` (`[x]`, `diagonal`)
  19. `tril` (`[x]`, `diagonal`)
  20. `masked_fill` (`[x, mask]`, `value`)
  21. `roll` (`[x]`, `shifts`, `dims`)
  22. `flip` (`[x]`, `dims`)
  23. `repeat_interleave` (`[x]`, `repeats`, `dim`?)
  24. `addcdiv` (`[x, t1, t2]`, `value`)
- **2 Composed multi-op graphs**:
  - `comp_rope_flex_attn`: `rope(q)` + `rope(k)` -> `flex_attention(..., score_mod="softcap_causal", softcap=5.0)`.
  - `comp_unfold_cumsum_addcdiv`: `unfold(x, 1, 2, 1)` -> `cumsum(dim=-1)` -> `addcdiv(., t1, t2, value)`.

---

## Group 38 — `w14_dist_collectives_pp`

### 15. `w14_dist_collectives_pp`
- **`fn: "reduce"`**: `{"world_size", "dst", "reduce_op": "Sum"|"Min"|"Max"|"Product", "inputs_per_rank"}` -> `{"dst", "reduce_op" (lowercase), "dst_output", "outputs_per_rank"}` (non-`dst` ranks retain their original input).
- **`fn: "all_reduce_coalesced"`**: `{"world_size", "reduce_op", "tensors_per_rank": [[[...], ...], ...]}` -> `{"reduce_op", "num_tensors", "reduced_tensors"}`.
- **`fn: "reduce_scatter"`**: `{"world_size", "reduce_op", "input_lists_per_rank": [[[...], ...], ...]}` -> `{"reduce_op", "outputs_per_rank"}`.
- **`fn: "new_subgroups"`**: `{"world_size", "group_size", "reduce_op"?, "inputs_per_rank"}` -> `{"subgroups": [[...], ...], "outputs_per_rank"}`.
- **`fn: "pipeline_interleaved_1f1b"`** / **`fn: "pipeline_interleaved_zero_bubble"`**: `{"num_ranks"?: 2, "stages_per_rank"?: 2, "num_microbatches", "x", "y", "weights": [4], "biases": [4]}` -> 4-stage sequential-equivalent MLP (`3 x Linear+ReLU` + `Linear`, MSE loss) -> `{"schedule", "num_stages": 4, "num_microbatches", "loss", "pred", "grad_weights", "grad_biases"}`.
- **`fn: "fsdp2_grad_avg"`**: `{"world_size", "x_ranks", "y_ranks", "w1", "b1", "w2", "b2", "lr"?}` -> dim-0 sharded 2-layer ReLU MLP grad averaging -> `{"loss", "grad_w1", "grad_b1", "grad_w2", "grad_b2", "w1_grad_shards", "w2_grad_shards", "updated_w1"?, "updated_w2"?}`.
- **`fn: "dtensor_distribute"`**: `{"world_size", "x", "placement": "replicate"|"shard", "shard_dim"?, "redistribute_to"?, "redistribute_dim"?}` -> `{"full_shape", "local_shapes", "local_shards", "reconstructed", "redistributed_shards"?}`.
- **`fn: "constraint_check"`**: `{"constraint": "lower_triangular"|"positive_semidefinite"|"symmetric"|"nonnegative"|"positive_integer"|"multinomial"|"one_hot"|"half_open_interval", "x", "upper_bound"?, "lower_bound"?}` -> `{"constraint", "shape", "values": [bool, ...], "all_valid": bool}`.
