# Phase 2 — Wave 9 Advanced Research / LLM / Vision Contracts (`advanced_research`)

Extends [`.migration/medium_subsystems/contracts.md`](../medium_subsystems/contracts.md) with 8 deterministic `GET /eval` contract operations (`45 -> 53` total ops) without modifying any prior op.

## 1. Shared Conventions
- **Transport:** Idempotent `GET /eval?case=<url_encoded_json>` (and `POST /eval`).
- **Canonical float rounding:** IEEE round-half-to-even to 3 decimal places (`canon(v)`), `-0.0 -> 0.0`. Full raw `f32`/`f64` parity, `F64` `gradcheck`, and iGPU `cpu_fallback_ops == 0` are verified in `cargo test` and `python/tests/test_advanced_research_parity.py`.
- **Weighted backward (`backward: true`):** Deterministic gradient weight `w[i] = sin((i + 1) * 0.37 + 77.0 * 1.13)` (`f32`) reshaped to `out.shape`, minimizing `(out * w).sum()`.
- **Canonical error codes (`HTTP 400`):** `INVALID_ARGUMENT`, `SHAPE_MISMATCH`, `OUT_OF_BOUNDS`, `DTYPE_MISMATCH`, `UNKNOWN_OP`.
- **Volatile fields ignored:** `timestamp`, `request_id`, `backend_meta`.

## 2. New Operations (`8` ops)

### 2.1 `adv_func_transforms_ops`
Fields: `fn`, `device`.
- `fn = "jvp"`: `x`, `v` (tangent), `expr: "poly_sin" | "mlp_silu"` (`w`, `b`). Computes exact `(primals_out, tangents_out)` via forward-mode AD. Returns `{primal, tangent}`.
- `fn = "vjp"`: `x`, `cotangent`, `w`, `b`. Returns `{primal, vjp_x, vjp_w}`.
- `fn = "grad_and_value"`: `x`, `w` (scalar objective `sum(silu(x @ w)^2)`). Non-scalar output in `fn = "grad_non_scalar_err"` returns `INVALID_ARGUMENT`. Returns `{value, grad_x}`.
- `fn = "vmap_per_sample_grad"`: batched `xs [B, D_in]`, `ys [B, D_out]`, shared `w [D_out, D_in]`, `b [D_out]`. Computes exact per-sample gradients `vmap(grad(mse_linear), in_dims=(None, None, 0, 0))(w, b, xs, ys)`. Returns `{grad_w_shape, grad_w, grad_b}`.
- `fn = "jacrev_jacfwd_hessian"`: `x [N]`, `w [M, N]` (`y = tanh(w @ x) + 0.5 * x[:M]^2` for Jacobians; scalar `sum(sin(x) * x^2)` for Hessian). Returns `{jacrev, jacfwd, hessian}`.
- `fn = "functional_call_ensemble"`: `xs [B, D_in]`, stacked `weights [K, D_out, D_in]`, `biases [K, D_out]`. Evaluates `K`-model ensemble via `stack_module_state` + `vmap(functional_call)` and verifies base module parameters remain mutated `false`. Returns `{shape, values, base_untouched}`.

### 2.2 `adv_quant_lora_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `true`).
- `fn = "int4_linear"`: `x [B, In]`, `weight [Out, In]`, optional `bias [Out]`, `group_size: int` (default 4; must be `> 0` and divide `In`, else `INVALID_ARGUMENT`), `symmetric: bool` (default `true`).
  - Symmetric INT4 per group: `scale = max(|g|) / 7.0` (`1.0` if zero), `q = clamp(round_ties_even(w / scale), -7, 7)`, packed nibble `u = (q + 8) as u8`, dequant `w_hat = (u as f32 - 8.0) * scale`.
  - Asymmetric INT4 per group: `min_v, max_v`, `scale = (max_v - min_v) / 15.0` (`1.0` if `max_v == min_v`), `zp = clamp(round_ties_even(-min_v / scale), 0, 15)`, `q = clamp(round_ties_even(w / scale + zp), 0, 15)`, dequant `w_hat = (q - zp) * scale`.
  - Returns `{shape, values, weight_bytes, [grad_x]}`.
- `fn = "nf4_linear"`: `x [B, In]`, `weight [Out, In]`, optional `bias [Out]`, `block_size: int` (default 4; must be `> 0` and divide `Out * In`, else `INVALID_ARGUMENT`), `double_quant: bool` (default `false`), `dq_block_size: int` (default 4).
  - Exact 16-entry QLoRA NormalFloat codebook `[-1.0, -0.6961928009986877, ..., 0.7229568362236023, 1.0]`. Per block `absmax = max(|block|)`; nearest codebook centroid (tie -> lower index); if `double_quant`, quantize `absmax` into `U8` per `dq_block_size` superblock with `s2 = max(sb) / 255.0` (`1.0` if zero), `q_s = clamp(round_ties_even(absmax / s2), 0, 255)`, `absmax_hat = q_s * s2`.
  - Returns `{shape, values, weight_bytes, [grad_x]}`.
- `fn = "lora_linear"`: `x`, `weight`, optional `bias`, `lora_a [R, In]`, `lora_b [Out, R]`, `alpha: float`, `base_kind: "fp32" | "int4" | "nf4"`, optional `merge_check: bool`. Returns `{shape, values, [merged_diff], [grad_x, grad_a, grad_b]}`.
- `fn = "dora_linear"`: `x`, `weight`, optional `bias`, `lora_a [R, In]`, `lora_b [Out, R]`, `magnitude [Out]`, `alpha: float`. `W_dir = weight + (alpha / R) * (lora_b @ lora_a)`, `W_eff = magnitude[:, None] * W_dir / ||W_dir||_{row, 2}`. Returns `{shape, values, [grad_x, grad_a, grad_b, grad_m]}`.

### 2.3 `adv_fake_quant_ptq_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `true`).
- `fn = "fake_quant_per_tensor"`: `x`, `scale: float` (`> 0`, else `INVALID_ARGUMENT`), `zero_point: int`, `quant_min: int`, `quant_max: int` (`quant_min <= quant_max`, else `INVALID_ARGUMENT`). Exact `torch.fake_quantize_per_tensor_affine` + STE `grad_x`. Returns `{shape, values, [grad_x]}`.
- `fn = "fake_quant_per_channel"`: `x`, `scale [C]`, `zero_point [C]` (`i32_data`), `axis: int`, `quant_min: int`, `quant_max: int`. Exact `torch.fake_quantize_per_channel_affine` + STE `grad_x`. Returns `{shape, values, [grad_x]}`.
- `fn = "minmax_observer_ptq"`: `x`, `symmetric: bool`, `quant_min: int`, `quant_max: int`. Computes `(scale, zero_point)` matching PyTorch `MinMaxObserver` and runs `fake_quant_per_tensor`. Returns `{scale, zero_point, values}`.

### 2.4 `adv_fsdp_zero3_ops`
Fields: `fn`, `device`.
- `fn = "fsdp_train_steps"`: `world_size: int` (2), `w1 [H, D]`, `b1 [H]`, `w2 [O, H]`, `b2 [O]`, per-rank `xs`, `ys`, `lr: float`, `steps: int`, `sharding: "full_shard" | "shard_grad_op"`. Runs multi-step FSDP ZeRO-3 / ZeRO-2 training across ranks and verifies exact parameter parity against single-rank reference full-batch training + sharded memory `< full_bytes`. Returns `{final_loss, w1, w2, shard_smaller}`.

### 2.5 `adv_dtensor_tp_sp_ops`
Fields: `fn`, `device`.
- `fn = "tp_mlp"`: `world_size: int` (2), `x [B, D]`, `w_col [H, D]`, `b_col [H]` (`H % world_size == 0`, else `INVALID_ARGUMENT`), `w_row [D, H]`, `b_row [D]`. Runs `ColwiseParallelLinear -> GeLU -> RowwiseParallelLinear` across ranks + backward and verifies exact forward and gradient parity against single-rank reference. Returns `{shape, values, grad_x, grad_w_col, grad_w_row}`.
- `fn = "sp_rmsnorm"`: `world_size: int` (2), `x [B, T, D]` (`T % world_size == 0`), `weight [D]`, `eps: float`. Runs Sequence-Parallel `RMSNorm` across sequence shards + backward. Returns `{shape, values, grad_x, grad_w}`.

### 2.6 `adv_pipeline_ckpt_ops`
Fields: `fn`, `device`.
- `fn = "pipeline_1f1b"`: `schedule: "gpipe" | "1f1b"`, `num_microbatches: int` (`>= 1`), `x [B, D]`, `y [B, O]`, `w0 [H, D]`, `b0 [H]`, `w1 [O, H]`, `b1 [O]`. Runs 2-stage pipeline (`Stage0: Linear0->ReLU`, `Stage1: Linear1->MSE`) over `InProc` point-to-point `send`/`recv` and matches single-device reference loss & gradients. Returns `{loss, grad_w0, grad_w1}`.
- `fn = "sync_batch_norm"`: `world_size: int` (2), `x_ranks: [tensor_spec, ...]`, `weight [C]`, `bias [C]`, `eps: float`. Runs cross-rank `SyncBatchNorm` (train mode) + backward matching full-batch `BatchNorm2d`. Returns `{values, grad_x, grad_w, grad_b}`.
- `fn = "sharded_ckpt_roundtrip"`: `world_size: int` (2), `w1`, `w2`. Saves sharded Safetensors checkpoints across ranks, consolidates/reloads, and verifies bit-exact match. Returns `{exact_match, num_shards}`.

### 2.7 `adv_grid_sample_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `true`).
- `fn = "affine_grid"`: `theta` (`[N, 2, 3]` or `[N, 3, 4]`), `size: [N, C, H, W]` or `[N, C, D, H, W]`, `align_corners: bool`. Returns `{shape, values, [grad_theta]}`.
- `fn = "grid_sample"`: `input` (4D or 5D), `grid` (4D `[N, H_o, W_o, 2]` or 5D `[N, D_o, H_o, W_o, 3]`), `mode: "bilinear" | "nearest" | "bicubic"`, `padding_mode: "zeros" | "border" | "reflection"`, `align_corners: bool`. Bicubic on 5D returns `INVALID_ARGUMENT`. Returns `{shape, values, [grad_input, grad_grid]}`.

### 2.8 `adv_vision_metric_rnn_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `true`).
- `fn = "cosine_similarity"`: `x1`, `x2`, `dim: int`, `eps: float`. Returns `{shape, values, [grad_x1, grad_x2]}`.
- `fn = "pairwise_distance"`: `x1`, `x2`, `p: float`, `eps: float`, `keepdim: bool`. Returns `{shape, values, [grad_x1, grad_x2]}`.
- `fn = "triplet_margin_loss"`: `anchor`, `positive`, `negative`, `margin: float`, `p: float`, `eps: float`, `swap: bool`, `reduction`. Returns `{shape, values, [grad_anchor, grad_positive, grad_negative]}`.
- `fn = "margin_ranking_loss"`: `x1`, `x2`, `y`, `margin: float`, `reduction`. Returns `{shape, values, [grad_x1, grad_x2]}`.
- `fn = "hinge_embedding_loss"`: `input`, `target`, `margin: float`, `reduction`. Returns `{shape, values, [grad_input]}`.
- `fn = "poisson_nll_loss"`: `input`, `target`, `log_input: bool`, `full: bool`, `eps: float`, `reduction`. Returns `{shape, values, [grad_input]}`.
- `fn = "gaussian_nll_loss"`: `input`, `target`, `var`, `full: bool`, `eps: float`, `reduction`. Negative `var` returns `INVALID_ARGUMENT`. Returns `{shape, values, [grad_input, grad_var]}`.
- `fn = "max_pool1d" | "avg_pool1d" | "adaptive_avg_pool1d" | "adaptive_max_pool1d" | "max_pool3d" | "avg_pool3d" | "adaptive_avg_pool3d" | "adaptive_max_pool3d"`: `x`, pool params. Returns `{shape, values, [grad_x]}`.
- `fn = "max_unpool2d"`: `x [N, C, H, W]`, `kernel_size`, `stride`, `padding`. Runs `max_pool2d(return_indices=True)` then `max_unpool2d` + backward. Returns `{shape, values, [grad_x]}`.
- `fn = "batch_norm3d" | "instance_norm3d"`: `x [N, C, D, H, W]`, `weight`, `bias`, `running_mean`, `running_var`, `training: bool`, `momentum: float`, `eps: float`. Returns `{shape, values, [grad_x, grad_w, grad_b]}`.
- `fn = "local_response_norm"`: `x`, `size: int`, `alpha: float`, `beta: float`, `k: float`. Returns `{shape, values, [grad_x]}`.
- `fn = "channel_shuffle"`: `x [N, C, H, W]`, `groups: int` (`C % groups != 0` returns `INVALID_ARGUMENT`). Returns `{shape, values, [grad_x]}`.
- `fn = "bilinear"`: `x1 [B, In1]`, `x2 [B, In2]`, `weight [Out, In1, In2]`, optional `bias [Out]`. Returns `{shape, values, [grad_x1, grad_x2, grad_w]}`.
- `fn = "pack_pad_rnn"`: `seqs: [tensor_spec, ...]` (variable-length `[L_i, D]`), `padding_value: float`, `enforce_sorted: bool`, plus `w_ih`, `w_hh`, `b_ih`, `b_hh` (`tanh` RNN). Packs padded sequences, runs packed RNN, unpacks via `pad_packed_sequence`. Returns `{batch_sizes, padded_out, lengths}`.
- `fn = "prune_l1"`: `weight [Out, In]`, `amount: float` (`0.0 <= amount <= 1.0`, else `INVALID_ARGUMENT`), optional `dim: int` (for `ln_structured` with `n: float`). Returns `{pruned_weight, mask_sum}`.
