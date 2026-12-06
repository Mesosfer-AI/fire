# Wave 10 Behavioral Contracts — `complementary_math` (Groups 19–22)

## Wire Envelope & Normalization
- Endpoint: `GET /eval?case=<url-encoded JSON>` or `POST /eval` with JSON body.
- Success (`HTTP 200`): `{"ok": true, "op": "<op>", "result": {...}, "backend_meta": {...}, "timestamp": "..."}`.
- Error (`HTTP 400`): `{"ok": false, "error": {"code": "<CODE>"}, "backend_meta": {...}, "timestamp": "..."}` where `<CODE>` is one of `INVALID_ARGUMENT`, `SHAPE_MISMATCH`, `DTYPE_MISMATCH`, `OUT_OF_BOUNDS`, `UNKNOWN_OP`.
- Volatile ignored fields: `timestamp`, `request_id`, `backend_meta`.
- Float normalization: IEEE round-half-to-even to 3 decimal places (`canon_f32`), snapping `|v| < 1e-6` to `0.0`. Non-finite edge outcomes (`NaN`, `±Inf`) are checked via explicit boolean flags in JSON (keeping RFC-8259 validity) and exact float assertions in Rust/Python unit tests.

## Semantic Parity Rules (PyTorch 2.14.1)
1. **`comp_special_ops`:**
   - `xlogy(0, y) = 0` (`!y.is_nan()`), `dx = 0`, `dy = x / y` (`NaN` at `(0, 0)`); `xlog1py(0, y) = 0`, `dx = 0`, `dy = x / (1 + y)` (`0` at `(0, 0)`).
   - `entr(x) = -x ln(x)` for `x > 0`, `0` at `x == 0`, `-inf` for `x < 0`.
   - `logit(x, eps=Some(e))` clamps to `[e, 1 - e]` with zero grad outside; `eps=None` evaluates `ln(x / (1 - x))`.
   - `erfcx` and `log_ndtr` stay finite and accurate in deep tails (`x = 10`, `x = -20`).
   - `sinc(x) = sin(pi * x) / (pi * x)` (normalized).
   - `gammainc` / `gammaincc`: differentiable wrt `x` (`other`), rejects `a.requires_grad` with `INVALID_ARGUMENT`.
   - `polygamma(n, x)` differentiable (`d/dx = polygamma(n+1, x)`), `multigammaln(x, p)` rejects `p < 1`, `zeta(x, q)` rejects `requires_grad`.
   - Bessel `i0`/`i0e`/`i1`/`i1e`/`bessel_j0`/`bessel_j1`/`bessel_y0`/`bessel_y1` and orthogonal polynomials (`chebyshev_t/u`, `hermite_h/he`, `laguerre_l`, `legendre_p`) match PyTorch forward + backward (including `x == 0` and `x == ±1`).
2. **`comp_windows_ops`:**
   - `signal.windows.{kaiser, gaussian, cosine, exponential}` default to `sym=True`; `M == 0` -> empty `[0]`; `M == 1` -> `[1.0]`; `exponential` rejects `sym=True` when `center` is specified (`INVALID_ARGUMENT`); `gaussian` rejects `std <= 0`; `exponential` rejects `tau <= 0`; `kaiser` rejects `beta < 0`.
3. **`comp_distance_search_grid_ops`:**
   - `cdist`: rejects `p < 0` or rank `< 2`; `tensordot`: rejects mismatched contracted dim sizes; `einsum_opt`: produces identical values & grads to PyTorch while minimizing contraction cost; `searchsorted`/`bucketize`: `right=False` lower-bound, `right=True` upper-bound, `out_int32` selects `I32` vs `I64`; `histc`/`histogram`: closed final bin `[edge_{B-1}, edge_B]`, rejects `bins <= 0`; `isin`, `meshgrid`, `cartesian_prod`, `block_diag`, `vander` match exact PyTorch shapes & values.
4. **`comp_scan_calc_ops`:**
   - `cummax` uses `>=` tie-breaking, `cummin` uses `<=` tie-breaking, `NaN` dominates once seen, indices are `I64`, backward scatters `grad_values` to `indices`.
   - `logcumsumexp`, `diff`, `trapezoid`, `cumulative_trapezoid`, `hypot`, `copysign`, `heaviside`, `ldexp` preserve full differentiable parity; `frexp` returns `(mantissa, exponent: I32)`.
5. **`comp_bitwise_layout_ops`:**
   - `gcd`/`lcm` return non-negative integers (`gcd(0,0)=0`, `lcm(0,x)=0`); `bitwise_not` on `Bool` is logical negation; `bitwise_right_shift` is arithmetic on signed ints and logical on `U8`; `hstack`/`vstack`/`dstack`/`column_stack`, `tensor_split` (uneven sections & indices), `rot90`, `broadcast_tensors` match PyTorch shapes and values.
6. **`comp_complex_linalg_ops`:**
   - `eig`/`eigvals` always produce complex outputs (`Complex64`/`Complex128`); JSON canonicalizes eigenvalues sorted by `(round(re, 4), round(im, 4))` and verifies `max|A V - V diag(W)| < 1e-3`.
   - Complex `cholesky`, `lu`, `solve`, `solve_triangular`, `inv`, `pinv`, `det`, `slogdet`, `qr`, `svd`/`svdvals`, `eigh`/`eigvalsh`, `matrix_norm`, `cond`, `lstsq`, `matmul` preserve exact PyTorch return dtypes (real for `svdvals`/`eigvalsh`/`matrix_norm`/`cond`/`logabsdet`, complex for matrices/complex factors).
7. **`comp_masked_ops`:**
   - All 16 `fire.masked.*` ops match `torch.masked.*` forward & backward; masked `NaN` positions never leak non-finite gradients; all-False rows match `NaN`/`-Inf`/`+Inf`/`0`/`1` identities per op.
