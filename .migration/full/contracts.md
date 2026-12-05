# Phase 2 — Full Migration Input/Output Contracts (`full`)

This contract extends [`.migration/foundation/contracts.md`](../foundation/contracts.md) without altering any of the 15 existing operations (`view_meta`, `elementwise`, `reduce`, `matmul`, `rms_norm`, `layer_norm`, `cross_entropy`, `sdpa`, `embedding`, `autograd_mlp`, `adamw_step`, `compiled_fused_chain`, `shape_ops`, `indexing_ops`, `compare_ops`).

## 1. Shared Conventions
- **Transport:** `GET /eval?case=<url_encoded_json>` (idempotent, used for both `verify` and concurrent `live-compare --concurrency 4`) and `POST /eval`.
- **Canonical float normalization:** IEEE round-half-to-even to 3 decimal places (`canon(v)`) with `-0.0` normalized to `0.0`. Raw unrounded `f32`/`f64`/`f16`/`bf16` parity is verified in `cargo test` (`gradcheck` + ported PyTorch unit tests) and `python/tests/test_full_migration_parity.py`.
- **Weighted backward convention (`backward: true`):** Unless the op already yields a scalar loss, backward passes use deterministic gradient weight `w[i] = sin((i + 1) * 0.37 + 77.0 * 1.13)` (in `f32`) reshaped to `out.shape`, minimizing `(out * w).sum()`.
- **Canonical error codes (`HTTP 400`):** `SHAPE_MISMATCH`, `INVALID_ARGUMENT`, `OUT_OF_BOUNDS`, `DTYPE_MISMATCH`, `UNKNOWN_OP`.
- **Volatile fields ignored in diff:** `timestamp`, `request_id`, `backend_meta`.

## 2. New Operations (`op`)

### 2.1 `math_linalg_ops`
Fields: `fn`, `device` (`cpu` | `igpu`), optional `backward: bool` (default `false`).
- `fn = "sin" | "cos" | "square" | "reciprocal"`: input `x`. Returns `{shape, values, [grad_x]}`.
- `fn = "clamp"`: input `x`, optional `min: float | null`, optional `max: float | null` (at least one required). Returns `{shape, values, [grad_x]}`.
- `fn = "nd_matmul"`: inputs `a`, `b` (1D..5D broadcast N-D PyTorch `torch.matmul` semantics). Returns `{shape, values, [grad_a, grad_b]}`.
- `fn = "addmm"`: inputs `bias` (broadcastable to `[M, N]`), `mat1 [M, K]`, `mat2 [K, N]`, optional `beta` (default `1.0`), `alpha` (default `1.0`). Returns `{shape, values, [grad_bias, grad_mat1, grad_mat2]}`.
- `fn = "outer"`: 1D inputs `a [M]`, `b [N]`. Returns `{shape, values, [grad_a, grad_b]}`.
- `fn = "reduce_dims"`: input `x`, `reduce: "sum" | "mean"`, `dims: [int, ...]` (or `null` for global reduction), `keepdim: bool`. Returns `{shape, values, [grad_x]}`.
- `fn = "var_ext"`: input `x`, `dims: [int, ...]` (or `null`), `correction: int` (default `1`, matching PyTorch Bessel correction), `keepdim: bool`. Returns `{shape, values, [grad_x]}`.
- `fn = "vector_norm"`: input `x`, `ord: float | "inf"` (default `2.0`), `dims: [int, ...]` (or `null`), `keepdim: bool`. Returns `{shape, values, [grad_x]}`.
- `fn = "min_dim"`: input `x`, `dim: int`, `keepdim: bool`. Returns `{shape, values, indices, [grad_x]}`.

### 2.2 `conv_pool_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `false`).
- `fn = "conv1d"`: `x [N, Cin, L]`, `weight [Cout, Cin/groups, K]`, optional `bias [Cout]`, `stride: int` (1), `padding: int` (0), `dilation: int` (1), `groups: int` (1). Returns `{shape, values, [grad_x, grad_w, grad_b]}`.
- `fn = "conv2d"`: `x [N, Cin, H, W]`, `weight [Cout, Cin/groups, KH, KW]`, optional `bias [Cout]`, `stride: [int, int]`, `padding: [int, int]`, `dilation: [int, int]`, `groups: int` (1). Returns `{shape, values, [grad_x, grad_w, grad_b]}`.
- `fn = "max_pool2d"`: `x [N, C, H, W]`, `kernel_size: [int, int]`, `stride: [int, int]`, `padding: [int, int]`. Returns `{shape, values, [grad_x]}`.
- `fn = "avg_pool2d"`: `x [N, C, H, W]`, `kernel_size: [int, int]`, `stride: [int, int]`, `padding: [int, int]`, `count_include_pad: bool` (true). Returns `{shape, values, [grad_x]}`.
- `fn = "pad"`: `x`, `pad: [int, ...]` (even length, PyTorch last-dim-first `(left, right, ...)` constant pad), `value: float` (0.0). Returns `{shape, values, [grad_x]}`.

### 2.3 `loss_norm_bwd_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `false`).
- `fn = "cross_entropy_ext"`: `logits [N, V]`, `targets [N]` (`i32_data`, may include `ignore_index`), `ignore_index: int` (-100), `reduction: "mean" | "sum" | "none"` ("mean"), `label_smoothing: float` (0.0). Returns `{shape, values, [grad_logits]}` for `"none"` or `{loss, [grad_logits]}` for `"mean"`/`"sum"`.
- `fn = "fused_linear_ce"`: `x [N, D]`, `weight [V, D]`, optional `bias [V]`, `targets [N]`, `ignore_index: int` (-100), `label_smoothing: float` (0.0), `chunk_size: int` (4). Returns `{loss, [grad_x, grad_w, grad_b]}`.
- `fn = "rms_norm_opt"`: `x`, optional `weight [D]` (may be omitted/null for parameterless RMSNorm), `eps: float` (1e-5). Returns `{shape, values, [grad_x, grad_w]}`.
- `fn = "layer_norm_bwd"`: `x`, `weight [D]`, `bias [D]`, `eps: float` (1e-5). Always runs weighted backward and returns `{shape, values, grad_x, grad_w, grad_b}`.
- `fn = "embedding_bwd"`: `weight [V, D]`, `indices [...]` (`i32_data`). Always runs weighted backward and returns `{shape, values, grad_w}`.

### 2.4 `sdpa_gqa_bwd_ops`
Fields: `device`, `q [B, Hq, Tq, D]`, `k [B, Hkv, Tk, D]`, `v [B, Hkv, Tk, D]`, `is_causal: bool` (false), `enable_gqa: bool` (false), optional `window_size: int | null` (when `> 0`: for causal, allow `j <= i` and `i - j < window_size`; for non-causal, allow `|i - j| < window_size`), optional `scale: float | null` (default `1/sqrt(D)`), `backward: bool` (false).
- Validation: if `enable_gqa` is false and `Hq != Hkv`, return `SHAPE_MISMATCH`; if `enable_gqa` is true and (`Hkv == 0` or `Hq % Hkv != 0`), return `SHAPE_MISMATCH`.
- Returns `{shape, values, [grad_q, grad_k, grad_v]}`.

### 2.5 `nn_llm_block_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `false`).
- `fn = "rope"`: `x [B, H, T, D]` (`D` even), `theta: float` (10000.0), `offset: int` (0). Half-split rotation (`x1 = x[..., :D/2], x2 = x[..., D/2:]`, `inv_freq[k] = theta^(-2k/D)`, `out = cat([x1*cos - x2*sin, x2*cos + x1*sin], -1)`). Returns `{shape, values, [grad_x]}`.
- `fn = "kv_cache_decode"`: `q_prefill [B, H, T0, D]`, `k_prefill [B, Hkv, T0, D]`, `v_prefill [B, Hkv, T0, D]`, `q_step [B, H, 1, D]`, `k_step [B, Hkv, 1, D]`, `v_step [B, Hkv, 1, D]`, `max_seq_len: int`, `enable_gqa: bool`. Returns `{prefill_values, step_values, cache_len}`.
- `fn = "swiglu_mlp"`: `x [B, T, D]`, `w_gate [H, D]`, `w_up [H, D]`, `w_down [D, H]`. Returns `{shape, values, [grad_x, grad_w_gate, grad_w_up, grad_w_down]}`.
- `fn = "batch_norm2d"`: `x [N, C, H, W]`, `weight [C]`, `bias [C]`, `running_mean [C]`, `running_var [C]`, `training: bool`, `momentum: float` (0.1), `eps: float` (1e-5). Returns `{shape, values, running_mean, running_var, [grad_x, grad_w, grad_b]}`.
- `fn = "group_norm"`: `x [N, C, H, W]`, `num_groups: int`, `weight [C]`, `bias [C]`, `eps: float` (1e-5). Returns `{shape, values, [grad_x, grad_w, grad_b]}`.
- `fn = "gpt_step"`: mini-GPT forward + cross-entropy + backward (`tokens [B, T]`, `targets [B, T]`, `wte [V, D]`, `wq [D, D]`, `wk [Dkv, D]`, `wv [Dkv, D]`, `wo [D, D]`, `w_gate [H, D]`, `w_up [H, D]`, `w_down [D, H]`, `lm_head [V, D]`, `n_head`, `n_kv_head`, `theta`, `eps`). Uses parameterless RMSNorm pre-norm + RoPE + QK-Norm + GQA causal SDPA + SwiGLU MLP + final parameterless RMSNorm + `lm_head` + `cross_entropy`. Returns `{loss, grad_wte, grad_lm_head}`.

### 2.6 `optim_groups_muon_ops`
Fields: `fn`, `device`.
- `fn = "adamw_groups"`: `p0, g0, lr0, wd0`, `p1, g1, lr1, wd1`, `beta1` (0.9), `beta2` (0.999), `eps` (1e-8), `steps` (>= 1). Returns `{param0, param1}`.
- `fn = "sgd_nesterov"`: `param`, `grad`, `lr`, `momentum`, `weight_decay`, `nesterov: bool`, `steps` (>= 1). Returns `{shape, param}`.
- `fn = "muon_step"`: `param [M, N]`, `grad [M, N]`, `lr`, `weight_decay`, `momentum` (0.95), `nesterov: bool` (true), `ns_steps: int` (5), `eps` (1e-7), `adjust_lr_fn: "original" | "match_rms_adamw" | "spectral_unclamped"` ("original"), `steps` (>= 1). Matches PyTorch 2.14.1 `torch.optim.Muon` (`bfloat16` quintic Newton-Schulz `(3.4445, -4.7750, 2.0315)`). Returns `{shape, param}`.
- `fn = "clip_grad_norm"`: `grads: [tensor_spec, ...]`, `max_norm: float`, `norm_type: float | "inf"` (2.0). Returns `{total_norm, grads: [[...], ...]}`.

### 2.7 `amp_compile_data_ops`
Fields: `fn`, `device`.
- `fn = "grad_scaler_step"`: `param`, `grad`, `lr`, `init_scale` (65536.0), `growth_factor` (2.0), `backoff_factor` (0.5), `growth_interval` (2), `inject_inf_step: int | null` (0-indexed step that multiplies scaled grad by `inf`), `steps: int` (>= 1). Matches PyTorch `torch.amp.GradScaler` (`scale`, `unscale_`, `step`, `update` with `SGD`). Returns `{scale, skipped_steps, param}`.
- `fn = "compiled_joint_bwd"`: `x [B, D]`, `w1 [H, D]`, `b1 [H]`, `w2 [V, H]`, `targets [B]`. Evaluates `CrossEntropy(SiLU(x @ w1^T + b1) @ w2^T, targets)` via AOT joint compiled training graph (`fire-compile`) vs eager PyTorch. Returns `{loss, grad_x, grad_w1, grad_b1, grad_w2}`.
- `fn = "token_batcher"`: `tokens: [int, ...]`, `batch_size: int`, `seq_len: int`, `drop_last: bool` (true). Produces deterministic causal LLM next-token `(inputs, targets)` batches where `targets[i] = tokens[pos + 1]`. Returns `{num_batches, inputs: [[...]], targets: [[...]]}`.
