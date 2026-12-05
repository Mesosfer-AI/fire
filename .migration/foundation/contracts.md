# Phase 2 — Input/Output Contracts (`foundation`)

## 1. Transport Interfaces

Both the PyTorch reference oracle (`scripts/pytorch_oracle_driver.py`, default `127.0.0.1:18000`) and the Rust implementation (`fire-cli`, default `127.0.0.1:18080`) expose identical HTTP and CLI contracts:

- **HTTP Endpoints**:
  - `GET /health` -> `200 OK`: `{"ok": true, "status": "healthy", "backend_meta": {...}, "timestamp": "..."}`
  - `POST /eval` with `Content-Type: application/json` body containing a `CasePayload`.
  - `GET /eval?case=<url_encoded_json>` with URL-encoded `CasePayload` (safe idempotent method for concurrent `traffic_diff.py live-compare`).
- **CLI Mode**:
  - `eval` subcommand accepts JSON on `stdin` (or `--json <payload>`), prints canonical JSON to `stdout`, returns exit code `0` on success or `1` on contract error.

## 2. Tensor Input Encoding

Every tensor parameter in a `CasePayload` uses one of three deterministic specs:
1. Explicit f32 values: `{"shape": [2, 3], "data": [1.0, -2.0, ...]}`
2. Explicit i32 values: `{"shape": [4], "i32_data": [0, 2, 1, 3]}`
3. Deterministic mathematical generator (bit-identical across Python & Rust):
   - Float: `{"shape": [M, N], "gen": "sin", "seed": 7, "scale": 0.5}` -> flat index `i` produces `f32(sin((i + 1) * 0.37 + seed * 1.13) * scale)` computed in `f64` and rounded to `f32`.
   - Int32: `{"shape": [N], "gen": "mod", "seed": 3, "mod": 11}` -> flat index `i` produces `((i * 7 + seed * 13) % mod) as i32`.

## 3. Canonical Numerical Normalization

Because PyTorch (MKL/OpenMP) and `fire` (Rust CPU / Intel UHD OpenCL 3.0 NEO) differ in FMA contraction order at `~1e-6`, JSON float outputs are canonicalized deterministically in both drivers via:
- `canon(v)`: scale `v` in `f64` by `1000.0`, apply IEEE round-half-to-even (`round(v, 3)` in Python, `(v * 1000.0).round_ties_even() / 1000.0` in Rust), and normalize `-0.0` (`|x| < 1e-6`) to `0.0`.
- Raw unrounded `f32` precision (`max_abs_diff < 1e-5` on CPU, `< 5e-5` on iGPU) is verified separately in `cargo test` and `python/tests/test_pytorch_parity.py`.

## 4. Operations & Output Schemas

All success responses return HTTP `200`:
```json
{
  "ok": true,
  "op": "<op_name>",
  "result": { ... },
  "backend_meta": { "engine": "...", "device": "...", "compile_ms": 0.0 },
  "timestamp": "..."
}
```

Supported `op` values:
1. `view_meta`: Applies sequential views (`transpose`, `narrow`, `expand`, `reshape`) to `x`. Returns `{shape, strides, storage_offset, is_contiguous, numel, storage_numel, values}`.
2. `elementwise`: `fn` in `{add, sub, mul, div, silu, gelu, relu, exp, tanh, sigmoid, neg, abs, sqrt, rsqrt}` with tensor `a` (and optional `b`, supporting NumPy/PyTorch broadcasting). Returns `{shape, values}`.
3. `reduce`: `fn` in `{sum, mean, var, max, argmax, softmax, log_softmax}` on `x` along `dim` (`keepdim` bool; `var` uses `unbiased=false`). Returns `{shape, values}` (or `{shape, indices}` for `argmax`).
4. `matmul`: 2D or 3D batched matrix multiplication `a @ b`. Returns `{shape, values}`.
5. `rms_norm`: `x * rsqrt(mean(x^2, -1) + eps) * weight`. Returns `{shape, values}`.
6. `layer_norm`: Standard PyTorch `layer_norm(x, [D], weight, bias, eps)`. Returns `{shape, values}`.
7. `cross_entropy`: `logits [N, V]` and `targets [N]` (`i32`). Returns `{loss}`.
8. `sdpa`: Scaled dot-product attention `q, k, v [B, H, T, D]` with `is_causal` bool. Returns `{shape, values}`.
9. `embedding`: Lookup `weight [V, D]` by `indices [...]` (`i32`). Returns `{shape, values}`.
10. `autograd_mlp`: Forward + backward pass on `x -> Linear(w1,b1) -> SiLU -> RMSNorm(norm_w) -> Linear(w2) -> CrossEntropy(targets)` with optional `checkpoint: bool`. Returns `{loss, grad_x, grad_w1, grad_b1, grad_norm_w, grad_w2}`.
11. `adamw_step`: Runs `steps` decoupled `AdamW` updates on `param` given `grad`, `lr`, `beta1`, `beta2`, `eps`, `weight_decay`. Returns `{shape, param}`.
12. `compiled_fused_chain`: Computes `rms_norm(silu(x * scale + bias) + residual, norm_w, eps)`. PyTorch evaluates eagerly; `fire` executes via `fire-compile` fused graph + static liveness planner on the requested `device` (`cpu` or `igpu`). Returns `{shape, values}`.

## 5. Error & Volatile Field Contracts

Invalid inputs return HTTP `400` (CLI exit code `1`):
```json
{
  "ok": false,
  "error": { "code": "<ERROR_CODE>" },
  "backend_meta": { "engine": "...", "message": "..." },
  "timestamp": "..."
}
```
Canonical `error.code` values: `SHAPE_MISMATCH`, `INVALID_ARGUMENT`, `OUT_OF_BOUNDS`, `UNKNOWN_OP`.
Volatile fields normalized via `--ignore-fields timestamp,request_id,backend_meta`.
