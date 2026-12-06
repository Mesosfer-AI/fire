# Phase 2 — Medium-Priority & Domain Subsystems Input/Output Contracts (`medium_subsystems`)

This contract extends [`.migration/high_priority/contracts.md`](../high_priority/contracts.md) without altering any of the 34 existing operations.

## 1. Shared Conventions
- **Transport:** `GET /eval?case=<url_encoded_json>` (idempotent, used for both `verify` and concurrent `live-compare --concurrency 4`) and `POST /eval`.
- **Canonical float normalization:** IEEE round-half-to-even to 3 decimal places (`canon(v)`) with `-0.0` normalized to `0.0`. Unrounded raw `f32`/`f64`/`c64`/`c128` precision, `F64` `gradcheck`, and zero-copy Complex DLPack/NumPy interop are verified in `cargo test` and `python/tests/test_medium_subsystems_parity.py`.
- **Weighted backward convention (`backward: true`):** Deterministic gradient weight `w[i] = sin((i + 1) * 0.37 + 77.0 * 1.13)` (in `f32`) reshaped to `out.shape`, minimizing `(out * w).sum()`.
- **Canonical error codes (`HTTP 400`):** `SHAPE_MISMATCH`, `INVALID_ARGUMENT`, `OUT_OF_BOUNDS`, `DTYPE_MISMATCH`, `UNKNOWN_OP`.
- **Volatile fields ignored in diff:** `timestamp`, `request_id`, `backend_meta`.

## 2. New Operations (`op`, 11 operations)

### 2.1 `med_losses_ops`
Fields: `fn`, `device` (`cpu` | `igpu`), optional `backward: bool` (default `true`), `reduction: "none" | "mean" | "sum" | "batchmean"`.
- `fn = "mse" | "l1"`: `input`, `target`, `reduction`. Returns `{shape, values, [grad_input]}`.
- `fn = "smooth_l1"`: `input`, `target`, `beta: float` (>= 0.0; `0.0` matches L1), `reduction`. Negative `beta` returns `INVALID_ARGUMENT`.
- `fn = "huber"`: `input`, `target`, `delta: float` (> 0.0), `reduction`. Non-positive `delta` returns `INVALID_ARGUMENT`.
- `fn = "bce_with_logits"`: `input`, `target`, optional `weight`, optional `pos_weight`, `reduction`.
- `fn = "bce"`: `input` (in `[0, 1]`), `target`, optional `weight`, `reduction` (uses PyTorch `-100.0` log clamp).
- `fn = "nll"`: `input` (`[N, C]` or `[N, C, d1]`), `target` (`i32_data`), optional `weight`, `ignore_index: int` (-100), `reduction`.
- `fn = "kl_div"`: `input`, `target`, `log_target: bool` (false), `reduction` (`none` | `batchmean` | `sum` | `mean`).
- `fn = "cosine_embedding"`: `x1 [N, D]`, `x2 [N, D]`, `y [N]` (`1` or `-1`), `margin: float` (0.0), `reduction`.
- `fn = "ctc"`: `log_probs [T, N, C]`, `targets` (`i32_data` 1D), `input_lengths` (`[int]`), `target_lengths` (`[int]`), `blank: int` (0), `reduction`, `zero_infinity: bool` (false). Returns `{shape, values, [grad_log_probs]}`.

### 2.2 `med_activations_pad_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `true`).
- `fn = "leaky_relu"` (`negative_slope`), `"elu"` (`alpha`), `"selu"`, `"celu"` (`alpha`), `"mish"`, `"hardswish"`, `"hardsigmoid"`, `"hardtanh"` (`min_val`, `max_val`), `"softplus"` (`beta`, `threshold`), `"softsign"`, `"logsigmoid"`: input `x`. Returns `{shape, values, [grad_x]}`.
- `fn = "prelu"`: `x`, `weight` (1-elem or channel `C`). Returns `{shape, values, [grad_x, grad_weight]}`.
- `fn = "glu"`: `x`, `dim: int` (-1). Odd size along `dim` returns `INVALID_ARGUMENT`. Returns `{shape, values, [grad_x]}`.
- `fn = "pad_mode"`: `x`, `pad: [int, ...]`, `mode: "constant" | "reflect" | "replicate" | "circular"`, optional `value: float` (0.0). Invalid reflect pad `>= dim_size` returns `INVALID_ARGUMENT`. Returns `{shape, values, [grad_x]}`.

### 2.3 `med_spatial_vision_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `true`).
- `fn = "conv3d"`: `x [N, C, D, H, W]`, `weight`, optional `bias`, `stride`, `padding`, `dilation`, `groups`. Returns `{shape, values, [grad_x, grad_w, [grad_b]]}`.
- `fn = "conv_transpose1d" | "conv_transpose2d" | "conv_transpose3d"`: `x`, `weight`, optional `bias`, `stride`, `padding`, `output_padding`, `dilation`, `groups`. Returns `{shape, values, [grad_x, grad_w, [grad_b]]}`.
- `fn = "adaptive_avg_pool2d" | "adaptive_max_pool2d"`: `x [N, C, H, W]`, `output_size: [H_out, W_out]`. Returns `{shape, values, [grad_x]}`.
- `fn = "interpolate"`: `x`, `size: [int, ...]`, `mode: "nearest" | "linear" | "bilinear" | "bicubic" | "trilinear"`, `align_corners: bool | null`. Returns `{shape, values, [grad_x]}`.
- `fn = "unfold" | "fold"`: `x`, `kernel_size`, `stride`, `padding`, `dilation`, optional `output_size` (for `fold`). Returns `{shape, values, [grad_x]}`.
- `fn = "pixel_shuffle" | "pixel_unshuffle"`: `x`, `factor: int`. Non-divisible channels/spatial dims return `INVALID_ARGUMENT` / `SHAPE_MISMATCH`. Returns `{shape, values, [grad_x]}`.
- `fn = "batch_norm1d" | "instance_norm2d"`: `x`, `weight`, `bias`, `running_mean`, `running_var`, `training: bool`, `momentum: float`, `eps: float`. Returns `{shape, values, [grad_x, grad_w, grad_b]}`.
- `fn = "embedding_bag"`: `weight [V, D]`, `indices` (`i32_data`), `offsets` (`i32_data`), `mode: "sum" | "mean" | "max"`, optional `per_sample_weights`. Returns `{shape, values, [grad_w]}`.

### 2.4 `med_rnn_transformer_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `true`).
- `fn = "rnn" | "lstm" | "gru"`: `x [L, N, D_in]` (or `[N, L, D_in]` if `batch_first: true`), `hidden_size`, `bidirectional: bool`, explicit `weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0`, `bias_hh_l0` (plus `*_reverse` if bidirectional). Returns `{shape, values, h_n, [c_n], [grad_x, grad_w_ih]}`.
- `fn = "mha"`: `q`, `k`, `v` (`[B, T, E]`), `num_heads`, `w_q`, `w_k`, `w_v`, `w_o`, `b_q`, `b_k`, `b_v`, `b_o`, `is_causal: bool`. Returns `{shape, values, [grad_q, grad_k, grad_v]}`.
- `fn = "transformer_encoder_layer"`: `x [B, T, E]`, `num_heads`, `ffn_dim`, explicit deterministic weights (pre/post-norm, `eps`). Returns `{shape, values, [grad_x]}`.
- `fn = "weight_norm" | "spectral_norm"`: `x [B, In]`, `weight [Out, In]`, optional `bias [Out]`, optional `v_g`/`u` init vectors. Returns `{shape, values, [grad_x, grad_w]}`.

### 2.5 `med_optim_sched_ops`
Fields: `fn`, `device`.
- `fn = "adam" | "rmsprop" | "adagrad" | "adadelta" | "nadam" | "radam" | "adafactor"`: `params: [tensor_spec, ...]`, `grads_per_step: [[tensor_spec, ...], ...]`, optimizer hyperparameters (`lr`, `betas`, `eps`, `weight_decay`, `amsgrad`, `alpha`, `centered`, `momentum`, `rho`, `momentum_decay`, `decoupled_weight_decay`). Runs `len(grads_per_step)` steps and returns `{params: [[...], ...]}`.
- `fn = "lbfgs"`: quadratic objective `0.5 * x^T A x - b^T x`, `x0`, `a`, `b`, `lr`, `max_iter`, `history_size`, `line_search_fn: null | "strong_wolfe"`. Returns `{x, loss}`.
- `fn = "ema"`: `param_steps: [tensor_spec, ...]`, `decay: float`. Returns `{averaged}`.
- `fn = "scheduler"`: `sched: "onecycle" | "plateau" | "exponential" | "polynomial" | "multistep" | "lambda"`, `base_lr`, `steps`, scheduler params (`max_lr`, `total_steps`, `pct_start`, `gamma`, `milestones`, `power`, `metrics`). Returns `{lrs: [float, ...]}`.
- `fn = "clip_grad_value"`: `grads: [tensor_spec, ...]`, `clip_value: float`. Returns `{grads: [[...], ...]}`.

### 2.6 `med_linalg_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `true`).
- `fn = "qr"`: `a` (`[..., M, N]`), `mode: "reduced" | "complete" | "r"`. Returns `{q_shape, r_shape, [q], r, [recon_err], [grad_a]}`.
- `fn = "svd" | "svdvals"`: `a`, `full_matrices: bool`. Returns `{s, [u_shape, vh_shape, recon, ut_u], [grad_a]}` (sign-invariant outputs + `grad_a` of `sum(s * w)`).
- `fn = "cholesky"`: `a` (SPD), `upper: bool`. Non-SPD returns `INVALID_ARGUMENT`. Returns `{shape, values, [grad_a]}`.
- `fn = "lu"`: `a`. Returns `{p_shape, l_shape, u_shape, recon}` (`P @ L @ U`).
- `fn = "solve" | "solve_triangular"`: `a`, `b`, optional `upper`, `left`, `unitriangular`. Singular `a` returns `INVALID_ARGUMENT`. Returns `{shape, values, [grad_a, grad_b]}`.
- `fn = "inv" | "pinv"`: `a`, optional `rcond`. Singular `a` in `inv` returns `INVALID_ARGUMENT`. Returns `{shape, values, [grad_a]}`.
- `fn = "eigh" | "eigvalsh"`: symmetric `a`, `uplo: "L" | "U"`. Returns `{eigenvalues, [recon, vt_v], [grad_a]}` (sign-invariant + `grad_a` of `sum(eigenvalues * w)`).
- `fn = "det" | "slogdet"`: square `a`. Returns `{value | sign, logabsdet, [grad_a]}`.
- `fn = "matrix_norm" | "cond"`: `a`, `ord`. Returns `{shape, values}`.
- `fn = "lstsq"`: `a`, `b`. Returns `{solution_shape, solution, rank, singular_values}`.
- `fn = "kron" | "cross"`: `a`, `b`, optional `dim` (for `cross`). Returns `{shape, values, [grad_a, grad_b]}`.

### 2.7 `med_compile_aot_ops`
Fields: `fn`, `device`.
- `fn = "conv_bn_pool_train"`: `x [N, C, H, W]`, `conv_w`, `conv_b`, `bn_w`, `bn_b`, `bn_mean`, `bn_var`, `target`. Compiles and runs joint forward+backward (`Conv2d -> BatchNorm2d(eval) -> LeakyReLU -> MaxPool2d -> Clamp -> MseLoss`) and returns `{loss, grad_x, grad_w, grad_b}`.
- `fn = "where_gather_pad"`: `x`, `cond`, `other`, `indices`, `pad`. Compiles graph containing `Pad(reflect)` -> `Where` -> `Gather`/`IndexSelect` -> `Softplus` and returns `{shape, values, grad_x}`.

### 2.8 `med_distributions_ops`
Fields: `dist`, `fn` (`"stats_logprob"` | `"kl"` | `"gumbel_softmax"`).
- `dist = "categorical" | "bernoulli" | "normal" | "uniform" | "exponential" | "laplace" | "gamma" | "beta" | "dirichlet" | "multivariate_normal"`: distribution params + evaluation `value` (optional `u` for deterministic `icdf`/reparameterized gradient check). Invalid domain params (e.g., negative `scale`/`concentration`) return `INVALID_ARGUMENT`. Returns `{mean, variance, entropy, log_prob, [cdf, icdf, grad_params]}`.
- `fn = "kl"`: `dist`, `p_params`, `q_params`. Returns `{shape, values}` (exact analytical `kl_divergence(p, q)`).
- `fn = "gumbel_softmax"`: `logits`, `gumbels` (explicit deterministic noise tensor), `tau: float`, `hard: bool`, `dim: int`. Returns `{shape, values, grad_logits}`.

### 2.9 `med_complex_fft_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `true`).
- `fn = "complex_arith"`: `a_re`, `a_im`, `b_re`, `b_im`, `subop: "add" | "sub" | "mul" | "div" | "conj" | "abs" | "angle"`. Returns `{re, [im], [grad_a_re, grad_a_im]}`.
- `fn = "fft" | "ifft"`: `re`, `im`, optional `n: int`, `dim: int` (-1), `norm: "backward" | "ortho" | "forward"`. Returns `{shape, re, im, [grad_re, grad_im]}`.
- `fn = "rfft"`: real `x`, optional `n`, `dim`, `norm`. Returns `{shape, re, im, [grad_x]}`.
- `fn = "irfft"`: `re`, `im`, optional `n`, `dim`, `norm`. Returns `{shape, values, [grad_re, grad_im]}`.
- `fn = "fft2" | "rfft2" | "irfft2"`: 2D transforms (`s`, `norm`). Returns `{shape, [re, im | values]}`.
- `fn = "fftshift" | "ifftshift"`: `x`, optional `dims`. Returns `{shape, values}`.
- `fn = "fftfreq" | "rfftfreq"`: `n: int`, `d: float` (1.0). Returns `{shape, values}`.
- `fn = "stft" | "istft"`: 1D/2D `x`, `n_fft`, `hop_length`, `win_length`, `window: "hann" | "hamming" | "blackman"`, `center: bool`, `normalized: bool`. Returns `{shape, re, im | values, [grad_x]}`.

### 2.10 `med_sparse_nested_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `true`).
- `fn = "sparse_coo_coalesce_dense"`: `rows`, `cols`, `values`, `shape: [M, N]`. Returns `{nnz, rows, cols, values, dense}`.
- `fn = "sparse_csr_spmm"`: `crow`, `col`, `values`, `shape: [M, K]`, `dense_b [K, N]`. Returns `{shape, values, [grad_values, grad_b]}`.
- `fn = "nested_to_padded"`: `seqs: [tensor_spec, ...]`, `padding_value: float`. Returns `{lengths, padded_shape, padded_values}`.
- `fn = "nested_varlen_sdpa"`: `q_seqs`, `k_seqs`, `v_seqs` (variable sequence lengths per batch item, `[H, T_i, D]`), `is_causal: bool`. Returns `{outputs: [[...], ...], [grad_q: [[...], ...]]}`.

### 2.11 `med_profiler_export_onnx_ops`
Fields: `fn`, `device`.
- `fn = "export_and_onnx_mlp"`: `x_example [2, 4]`, `x_dynamic [3, 4]`, `w1 [6, 4]`, `b1 [6]`, `w2 [3, 6]`, `b2 [3]`, `min_batch: int` (1), `max_batch: int` (8). Traces `Linear -> ReLU -> Linear`, validates dynamic batch constraint (out-of-range batch returns `INVALID_ARGUMENT`), executes `ExportedProgram` on `x_dynamic`, exports binary ONNX `ModelProto` (`ir_version=9`, `opset=18`), and parses/verifies the ONNX wire header & graph structure. Returns `{dynamic_shape, dynamic_values, ir_version, opset, num_initializers, has_matmul_or_gemm, has_relu, profile_has_events}`.
