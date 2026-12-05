# Phase 2 — High-Priority Migration Input/Output Contracts (`high_priority`)

This contract extends [`.migration/full/contracts.md`](../full/contracts.md) without altering any of the 22 existing operations.

## 1. Shared Conventions
- **Transport:** `GET /eval?case=<url_encoded_json>` (idempotent, used for both `verify` and concurrent `live-compare --concurrency 4`) and `POST /eval`.
- **Canonical float normalization:** IEEE round-half-to-even to 3 decimal places (`canon(v)`) with `-0.0` normalized to `0.0`. Unrounded raw `f32`/`f64`/`f16`/`bf16`/`fp8` precision, zero-copy `data_ptr` equality, and `DLPack` / `NumPy` interop are verified in `cargo test` and `python/tests/test_high_priority_parity.py`.
- **Weighted backward convention (`backward: true`):** Deterministic gradient weight `w[i] = sin((i + 1) * 0.37 + 77.0 * 1.13)` (in `f32`) reshaped to `out.shape`, minimizing `(out * w).sum()`.
- **Canonical error codes (`HTTP 400`):** `SHAPE_MISMATCH`, `INVALID_ARGUMENT`, `OUT_OF_BOUNDS`, `DTYPE_MISMATCH`, `UNKNOWN_OP`.
- **Volatile fields ignored in diff:** `timestamp`, `request_id`, `backend_meta`.

## 2. New Operations (`op`)

### 2.1 `hp_scan_transform_einsum_ops`
Fields: `fn`, `device` (`cpu` | `igpu`), optional `backward: bool` (default `false`).
- `fn = "cumsum" | "cumprod"`: `x`, `dim: int`. `cumprod` backward handles 0, 1, or multiple zeros along `dim` without NaN/Inf. Returns `{shape, values, [grad_x]}`.
- `fn = "roll"`: `x`, `shifts: [int, ...]`, optional `dims: [int, ...] | null`. Returns `{shape, values, [grad_x]}`.
- `fn = "flip"`: `x`, `dims: [int, ...]`. Duplicate dims return `INVALID_ARGUMENT`. Returns `{shape, values, [grad_x]}`.
- `fn = "repeat"`: `x`, `repeats: [int, ...]` (len >= `x.ndim`). Returns `{shape, values, [grad_x]}`.
- `fn = "tile"`: `x`, `reps: [int, ...]`. Returns `{shape, values, [grad_x]}`.
- `fn = "unbind"`: `x`, `dim: int` (0). Returns `{count, shapes, slices: [[...], ...]}`.
- `fn = "movedim"`: `x`, `source: [int, ...]`, `destination: [int, ...]`. Returns `{shape, strides, values, [grad_x]}`.
- `fn = "diag"`: `x` (1D or 2D), `diagonal: int` (0). Returns `{shape, values, [grad_x]}`.
- `fn = "diagonal"`: `x` (ndim >= 2), `offset: int` (0), `dim1: int` (0), `dim2: int` (1). Zero-copy view. Returns `{shape, strides, storage_offset, values, [grad_x]}`.
- `fn = "trace"`: 2D `x`. Returns `{value, [grad_x]}`.
- `fn = "einsum"`: `equation: str`, `operands: [tensor_spec, ...]`. Supports explicit `->`, implicit alphabetical output, ellipsis `...`, repeated labels (trace/diagonal), broadcasting, and N-operand contraction. Returns `{shape, values, [grads: [[...], ...]]}`.

### 2.2 `hp_math_set_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `false`).
- `fn = "asin" | "acos" | "atan" | "sinh" | "cosh" | "erf" | "erfc" | "expm1" | "log1p" | "floor" | "ceil" | "round" | "trunc" | "sign"`: input `x`. Returns `{shape, values, [grad_x]}`. (`floor`/`ceil`/`round`/`trunc`/`sign` have zero derivative when `backward: true`.)
- `fn = "atan2"`: `y`, `x`. Returns `{shape, values, [grad_y, grad_x]}`.
- `fn = "fmod" | "remainder"`: `a`, `b`. Returns `{shape, values, [grad_a]}`.
- `fn = "lerp"`: `start`, `end`, `weight` (float or tensor spec). Returns `{shape, values, [grad_start, grad_end, [grad_weight]]}`.
- `fn = "nan_to_num"`: `x_special: [number | "nan" | "inf" | "-inf", ...]`, `shape`, optional `nan` (0.0), `posinf` (1e4), `neginf` (-1e4). Returns `{shape, values}`.
- `fn = "one_hot"`: `indices` (`i32_data`), `num_classes: int` (-1 for auto `max + 1`). Negative indices or `index >= num_classes` return `OUT_OF_BOUNDS` / `INVALID_ARGUMENT`. Returns `{shape, values}`.
- `fn = "nonzero"`: `x`. Returns `{shape, indices: [int, ...]}` (flattened `[N, ndim]`).
- `fn = "unique"`: `x` (`i32_data` or float `data`), `sorted: bool` (true), `return_inverse: bool` (true), `return_counts: bool` (true). Returns `{values, [inverse], [counts]}`.
- `fn = "bincount"`: 1D non-negative `x` (`i32_data`), optional `weights`, `minlength: int` (0). Negative values return `INVALID_ARGUMENT`. Returns `{shape, values}`.

### 2.3 `hp_adv_indexing_ops`
Fields: `fn`, `device`, optional `backward: bool` (default `false`).
- `fn = "scatter"`: `x`, `dim: int`, `index` (`i32_data`), `src`. Returns `{shape, values, [grad_x, grad_src]}`.
- `fn = "scatter_scalar"`: `x`, `dim: int`, `index` (`i32_data`), `value: float`. Returns `{shape, values, [grad_x]}`.
- `fn = "scatter_add"`: `x`, `dim: int`, `index` (`i32_data`), `src`. Returns `{shape, values, [grad_x, grad_src]}`.
- `fn = "take_along_dim"`: `x`, `indices` (`i32_data`), `dim: int`. Returns `{shape, values, [grad_x]}`.
- `fn = "index_add"`: `x`, `dim: int`, `index` (`i32_data` 1D), `source`, `alpha: float` (1.0). Returns `{shape, values, [grad_x, grad_source]}`.
- `fn = "index_copy"`: `x`, `dim: int`, `index` (`i32_data` 1D), `source`. Returns `{shape, values, [grad_x, grad_source]}`.
- `fn = "index_fill"`: `x`, `dim: int`, `index` (`i32_data` 1D), `value: float`. Returns `{shape, values, [grad_x]}`.
- `fn = "adv_index"`: `x`, `indices: [tensor_spec, ...]` (1 or more broadcastable `i32_data` index tensors starting at dim 0, with negative index normalization and bounds checking). Returns `{shape, values, [grad_x]}`.
- `fn = "adv_index_put"`: `x`, `indices: [tensor_spec, ...]`, `values`, `accumulate: bool` (false). Returns `{shape, values, [grad_x, grad_values]}`.

### 2.4 `hp_autograd_higher_hooks_ops`
Fields: `fn`, `device`.
- `fn = "grad_create_graph"`: `expr: "cubic" | "sin_sq" | "quadratic_mm"`, `x`, optional `w` (for `quadratic_mm`). Computes first derivative `g1 = grad(y, x, create_graph=True)` and second derivative `g2 = grad((g1 * w_g).sum(), x)` (with `w_g` deterministic sin weight if `x` is non-scalar, or scalar sum). Returns `{y, grad1, grad2}`.
- `fn = "tensor_hook"`: `x`, `scale: float`, `hook_scale: float`, `remove_second: bool`. Registers a hook multiplying grad by `hook_scale` (and optionally registers + immediately removes a second hook), computes `loss = (x * x * scale).sum()`. Returns `{grad_x}`.
- `fn = "custom_function"`: `x`, `scale: float`, `bias: float`. Executes custom differentiable function `y = scale * x^2 + bias` with explicit `saved_tensors` backward `dx = dy * 2 * scale * x` and weighted loss backward. Returns `{shape, values, grad_x}`.
- `fn = "module_hooks"`: `x [B, D]`, `weight [O, D]`, `bias [O]`, `pre_scale: float`, `post_add: float`, `bwd_scale: float`. Registers `forward_pre_hook` (`x -> x * pre_scale`), `forward_hook` (`out -> out + post_add`), and `full_backward_hook` (`grad_in -> grad_in * bwd_scale`) on a `Linear` module. Returns `{shape, values, grad_x, grad_w, grad_b}`.

### 2.5 `hp_fp8_dlpack_meta_ops`
Fields: `fn`, `device`.
- `fn = "fp8_roundtrip"`: `dtype: "f8e4m3fn" | "f8e5m2"`, `values: [float | "inf" | "-inf" | "nan", ...]`. Casts f32 -> FP8 -> f32 and extracts raw `u8` bit encodings (`bytes`) and canonical decoded values (`decoded`, with `"nan"`/`"inf"`/`"-inf"` strings for non-finite). Returns `{bytes, decoded}`.
- `fn = "scaled_mm"`: `a` (`[M, K]`), `b` (`[K, N]`), `a_dtype: "f8e4m3fn" | "f8e5m2"`, `b_dtype: "f8e4m3fn" | "f8e5m2"`, `scale_a: float`, `scale_b: float`, optional `bias` (`[N]`), `out_dtype: "f32" | "bf16" | "f16"`. Quantizes `a` and `b` to their FP8 dtypes (column-major `b`), executes `scaled_mm`, returns `{shape, values}`.
- `fn = "float8_linear"`: `x [B, K]`, `weight [N, K]`, optional `bias [N]`, `backward: bool` (true). Matches `nanochat/fp8.py` dynamic tensorwise FP8 scaling (`e4m3fn` fwd, `e5m2` grad_output bwd, `EPS = 1e-12`). Returns `{shape, values, [grad_x, grad_w, grad_b]}`.
- `fn = "finfo_iinfo"`: `dtype: "f32" | "f64" | "f16" | "bf16" | "f8e4m3fn" | "f8e5m2" | "i32" | "i64" | "u8"`. Returns exact PyTorch `finfo` (`bits`, `eps`, `max`, `min`, `tiny`, `smallest_normal`, `resolution`) or `iinfo` (`bits`, `min`, `max`).
- `fn = "empty_like"`: `x`, optional `dtype: "f32" | "f64" | "f16" | "bf16" | "i32" | "i64" | "u8" | "bool" | "f8e4m3fn" | "f8e5m2"`. Returns `{shape, strides, dtype, numel}`.

### 2.6 `hp_foreach_dist_ops`
Fields: `fn`, `device`.
- `fn = "foreach_scalar"`: `subop: "add" | "mul"`, `tensors: [tensor_spec, ...]`, `scalar: float`, `inplace: bool` (false). Returns `{outputs: [[...], ...]}`.
- `fn = "foreach_list"`: `subop: "add" | "sub" | "mul" | "div"`, `a: [tensor_spec, ...]`, `b: [tensor_spec, ...]`, `alpha: float` (1.0, for `add`/`sub`), `inplace: bool` (false). Length mismatch returns `INVALID_ARGUMENT`. Returns `{outputs: [[...], ...]}`.
- `fn = "foreach_lerp"`: `start: [tensor_spec, ...]`, `end: [tensor_spec, ...]`, `weight: float`. Returns `{outputs: [[...], ...]}`.
- `fn = "foreach_unary"`: `subop: "neg" | "abs" | "sqrt" | "reciprocal" | "clamp_min" | "clamp_max"`, `tensors: [tensor_spec, ...]`, optional `bound: float`. Returns `{outputs: [[...], ...]}`.
- `fn = "foreach_norm"`: `tensors: [tensor_spec, ...]`, `ord: float | "inf"` (2.0). Returns `{norms: [float, ...]}`.
- `fn = "dist_collective"`: `collective: "all_reduce" | "broadcast" | "all_gather" | "reduce_scatter"`, `backend: "inproc" | "tcp"` (default `"inproc"`), `reduce_op: "sum" | "avg" | "min" | "max" | "product"` (for `all_reduce`), `src_rank: int` (0, for `broadcast`), `ranks: [tensor_spec, ...]` (`world_size = len(ranks)`). Executes real multi-thread (`inproc`) or multi-socket (`tcp`) distributed collective across all ranks and returns `{rank_outputs: [[...], ...]}`.
- `fn = "dist_ddp_step"`: `world_size: int` (2), `w1 [H, D]`, `b1 [H]`, `w2 [O, H]`, `inputs: [tensor_spec, ...]` (per-rank), `targets: [tensor_spec, ...]` (per-rank), `lr: float`. Runs `DDP` forward + backward + average gradient all-reduce + AdamW step across `world_size` workers; must match single-rank global batch training. Returns `{w1, b1, w2}`.
- `fn = "dist_sharded_muon_adamw"`: `world_size: int` (2), `muon_params: [tensor_spec, ...]` (2D), `muon_grads_per_rank: [[tensor_spec, ...], ...]`, `adam_params: [tensor_spec, ...]`, `adam_grads_per_rank: [[tensor_spec, ...], ...]`, `muon_lr`, `adam_lr`, `steps`. Runs ZeRO-2 owner-sharded `DistributedMuonAdamW` matching `nanochat/optim.py` and returns `{muon_params: [[...], ...], adam_params: [[...], ...]}`.
