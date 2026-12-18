# Fire vs. PyTorch NanoChat D12 Stable FP16 Benchmark & Audit (Google Colab Tesla T4)

**Date:** 2026-12-18  
**Branch / Commit:** `Pabloraka/d12-stability-3k` @ `866a113c643da4e5e88897de977e923e387ad3006d04322082824b5f62de5ecb`  
**Machine-Readable Results:** [d12_stable_colab_t4_results.json](d12_stable_colab_t4_results.json)  
**Target Hardware:** Google Colab Pro — NVIDIA Tesla T4 (`sm_75`, 40 SMs, 15,360 MiB VRAM / 14,912.7 MiB usable, Driver `580.82.07`, CUDA `13.0`, `nvcc 13.0.88`)

---

## Executive Summary

This report audits three coupled production-readiness flows for Fire's stable NanoChat D12 FP16 training recipe (`[4, 512]` = `2,048` tokens/step, `x0_cap=0.05`, linear LR decay over `schedule_steps=3000`, `fp32_dw=True`, `dynamic_scale=True`, `FIRE_NANOCHAT_FP32_PROJ=1`, `FIRE_NANOCHAT_FP32_RESIDUAL=1`, `FIRE_NANOCHAT_FUSED_RMS=1`, `FIRE_MUON_TC=1`) on real Google Colab Tesla T4 hardware:

1. **Fused Gradient Unscale & Overflow Detection (`benchmark/scaler.cu` `unscale_fused` vs. legacy `unscale` vs. PyTorch `_amp_foreach_non_finite_check_and_unscale_`):**
   - Across all `91` NanoChat D12 parameter tensors (`286,261,730` FP32 elements = `1.145 GB` read + `1.145 GB` write = `2.290 GB` DRAM traffic per step), Fire's single-launch `unscale_fused` kernel achieves **`9.4158 ms`** (**`243.22 GB/s`**), beating both Fire's 91-launch legacy kernel (`9.5099 ms`, `240.81 GB/s`) and PyTorch's native `_amp_foreach_non_finite_check_and_unscale_` (`10.1566 ms`, `225.48 GB/s`) by **`-0.7408 ms` (`+7.9%` higher memory bandwidth)**.
   - Including Python wrapper overhead (`DynamicScaler.unscale()`), `unscale_fused` cuts isolated median latency from **`12.8940 ms` -> `11.7263 ms` (`-1.1677 ms`, `-9.06%`)** and p95 from **`13.6253 ms` -> `12.3959 ms` (`-1.2294 ms`)**.
   - End-to-end dynamic scaling overhead (`full - no_scale`) drops from **`20.47 ms`** mean in historical [`report/paired-d12/report.md`](../paired-d12/report.md) down to **`16.74 ms` median / `15.82 ms` mean** across counterbalanced Seeds 73 & 42 (`16.44 ms` Seed 73, `17.05 ms` Seed 42). The remaining gap above the `9.42 ms` GDDR6 DRAM physics floor splits cleanly into **`2.31 ms`** of host FFI JSON metadata parsing (`91x` `untyped_storage().data_ptr()` -> `fire_w14_tensor_untyped_storage_info_json`) plus **`~4–5 ms`** of mid-step `cudaMemcpyDeviceToHost` pipeline drain before Python enqueues optimizer kernels.

2. **Post-Overflow Checkpoint Recovery & Determinism Deep Audit:**
   - All three `benchmark/release_d12.py --stable` checkpoint recovery tests passed **100% bit-for-bit** across fresh worker processes (`final_sha256_exact: true`, `suffix_train_exact: true`, `val` exact to 16 digits):
     - Clean recovery (`seed=73, split=150, steps=220`): `70/70` exact suffix steps, `final_sha256 = fda5bc8b...` identical bit-for-bit to historical [`report/paired-d12/summary.json`](../paired-d12/summary.json) (different physical T4, different wheel, legacy vs. fused scaler) and to `full_73.json["train"][:220]`.
     - Post-overflow recovery (`seed=73, split=150, overflow_step=150, steps=260`): `110/110` exact suffix steps, persisted `checkpoint_scaler = {scale: 256.0, good_steps: 1}`, exact post-restore regrowth to `512.0` at update `249` (`150 + 99`).
     - Non-50-aligned post-overflow recovery (`seed=42, split=103, overflow_step=103, steps=210`): `107/107` exact suffix steps, persisted `checkpoint_scaler = {scale: 256.0, good_steps: 1}`, exact post-restore regrowth to `512.0` at update `202` (`103 + 99`).
   - Natural FP16 overflow was also observed live in `legacy_42` at update `742` (`scale = 32768.0 -> 16384.0`), confirming in-place batch retry (`good_steps=1`) and exact regrowth at updates `841` (`742 + 99`) and `941` (`841 + 100`).
   - **Root cause of late-step (~634–730) run-to-run divergence isolated:** Cross-CTA FP32 `atomicAdd` in `fire_cuda_embedding_bwd` (`crates/fire-backend/src/cuda/kernels_nanochat.rs:1443`) on duplicate token IDs in `[4, 512]` batches. Both `no_scale_73` and `no_scale_42` matched historical `paired-d12` **`final_sha256` bit-for-bit across all 1,000 updates**, proving every other kernel is deterministic and that the 1-ULP `atomicAdd` difference only crosses an FP16 rounding boundary once `loss_scale` reaches `16,384–32,768`.

3. **End-to-End Fire vs. PyTorch Stable D12 Benchmark (Counterbalanced Seeds 73 & 42, 8,000 Updates + Partial Seed 123):**
   - **Fire `full` (`unscale_fused`) is `2.087x` faster than PyTorch `stable`** (`375.49 ms` vs. `783.53 ms` 2-seed average median; `5,464.2 tok/s` vs. `2,612.6 tok/s`), achieves **slightly better validation loss at step 1,000** on both seeds (`5.92343` vs. `5.92876`, Δ = `-0.00533`), runs with **`0` CPU fallback ops out of `3,622,720` CUDA ops**, and uses **`-43.84%` less reserved GPU pool VRAM** (`3,605.6 MiB` at `99.96%` pool hit rate vs. PyTorch's `6,420.0 MiB`).

### Post-P1..P5 + Modularized `fire-backend` Re-Benchmark Headline (v2, 2-Seed Counterbalanced Averages: Seeds 73 & 42, 1,000 Updates Each)

Following the initial audit below, optimizations **P1–P5** (`Tensor.data_ptr()`, multi-tensor FP32 CUDA AdamW, Muon fused `grad_scale` + `FIRE_MUON_TC=2`, deferred read-only overflow check `flags=2` with `ve_gate.weight` fallback-Muon coverage fix, and opt-in deterministic embedding backward `FIRE_CUDA_DETERMINISTIC_EMBED_BWD=1`) and full domain modularization of `crates/fire-backend/src/` (`98` -> `203` operator-domain `.rs` files, `0` `wave`/`_p2` files) were re-benchmarked end-to-end on Colab Tesla T4 (`fire_ml-0.2.0-py3-none-linux_x86_64.whl`, SHA-256 `772726a3...`). Full v2 breakdowns appear in **Section 6** and `post_p1_p5_rebenchmark_v2` inside [d12_stable_colab_t4_results.json](d12_stable_colab_t4_results.json).

| Variant (v2 Same-Session T4) | Scaler / Muon Config | Mean of Medians (ms) | Last-500 Mean (ms) | Throughput (tok/s) | Speedup vs. PyTorch | Val Loss @1000 | Retries | Peak CPU `VmHWM` (MiB) | Peak Active VRAM (MiB) | Reserved Pool VRAM (MiB) | Delta Reserved VRAM | CPU Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fire `full_tc2` (P1–P4 + `TC=2`)** | `unscale_fused` (`flags=2`) + `TC=2` | **342.619** | **342.656** | **5,977.5** | **2.402x** | **5.91771** | 0 | 2,471.8 | 5,481.1 | **3,605.6** | **-43.84%** | **0** / 3,598,720 |
| **Fire `full` (P1–P4 + `TC=1`)** | `unscale_fused` (`flags=2`) + `TC=1` | **384.411** | **384.483** | **5,327.6** | **2.141x** | **5.93005** | 0 | 2,471.9 | 5,481.1 | **3,605.6** | **-43.84%** | **0** / 3,598,720 |
| **PyTorch `stable`** | `torch_amp_foreach` | 822.856 | 823.516 | 2,488.9 | 1.000x | 5.93022 | 0 | 1,708.9 | 5,346.1 | 6,420.0 | baseline | N/A |

*Headline deltas vs. pre-P1..P5 baseline (`2.087x`): Fire `full` (`TC=1`) improved to **`2.141x`** (`+2.6%` relative speedup, `-24,000` CUDA op dispatches across 2,000 steps, and bit-identical recovery hashes), while Fire `full_tc2` (`TC=2`) reached **`2.402x`** (`5,977.5 tok/s`, **`+15.1%` relative speedup** over pre-P1..P5 Fire and **`-0.01252` lower `val@1000`** than PyTorch `stable`). Isolated read-only `.unscale()` (`fire_check_only`) dropped from **`11.7263 ms` -> `5.4667 ms` (`-53.4%`, `1.858x` faster than PyTorch `10.1598 ms`)**, and `FIRE_CUDA_DETERMINISTIC_EMBED_BWD=1` eliminated late-step divergence with **100% bit-exact 1,000-step repeatability** across fresh processes (`val@1000 = 5.886132061481476`, `0.0` max train diff past step 729).*

### Pre-Optimization Baseline Comparison (v1, 2-Seed Counterbalanced Averages: Seeds 73 & 42, 1,000 Updates Each)

| Variant | Scaler Kernel | Mean of Medians (ms) | Last-500 Mean (ms) | Throughput (tok/s) | Speedup vs. PyTorch | Val Loss @1000 | Retries | Peak CPU `VmHWM` (MiB) | Peak Active VRAM (MiB) | Reserved Pool VRAM (MiB) | Delta Reserved VRAM | CPU Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fire `full`** | `unscale_fused` | **375.485** | **376.172** | **5,464.2** | **2.087x** | **5.92343** | 0 | 2,472.3 | 5,481.1 | **3,605.6** | **-43.84%** | **0** / 3,622,720 |
| Fire `legacy` | `unscale` | 375.787 | 376.684 | 5,460.5 | 2.085x | 5.91952 | 1 | 2,472.2 | 5,481.1 | 3,605.6 | -43.84% | **0** / 3,624,302 |
| Fire `no_scale` | none | 358.741 | 357.426 | 5,705.0 | 2.184x | 6.33896 | 0 | 2,472.2 | 5,481.1 | 3,605.6 | -43.84% | **0** / 3,616,720 |
| **PyTorch `stable`** | `torch_amp_foreach` | 783.530 | 783.599 | 2,612.6 | 1.000x | 5.92876 | 0 | 1,711.8 | 5,346.1 | 6,420.0 | baseline | N/A |

---

## 1. Environment, Build, Pre-Flight Gates & Commands

### Software, Toolchain & Build Reproducibility

| Component | Verified Value |
|---|---|
| Platform & GPU | Google Colab Pro via `colab-mcp`, NVIDIA Tesla T4 (`sm_75`, 40 SMs, 15,360 MiB / 14,912.7 MiB usable) |
| Driver / CUDA / NVCC | Driver `580.82.07`, CUDA `13.0`, `nvcc 13.0.88` |
| Python / PyTorch | Python `3.13.18`, PyTorch `2.14.1+cu130` |
| Rust Compiler | `rustc 1.100.1 (20ddd0171 2026-11-25)` |
| Wheel Artifact | `fire_ml-0.2.0-py3-none-linux_x86_64.whl` (`8,503,574` bytes) |
| Wheel SHA-256 | `875dcd35c0b42ee1e2129bca7f4b04e12c18b4c6a8cfcbec9c4b7c862fdae000` |
| Clean Wheel Build Time | `358.69 s` (release wheel with bundled `libfire_ffi.so`, `cargo` full clean build) |
| `benchmark/muon.cu` Compile Time | `5.49 s` (`nvcc -O3 -arch=sm_75 --shared -Xcompiler -fPIC`) |
| `karpathy/nanochat` Commit | `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd` |
| ClimbMix 3,000-Batch SHA-256 | `ce02c689385e5847063d787538aabaf9f240d1259005b1950b591c3ee67d931c` (exact historical match, `24.68 s`) |
| Seed 73 Init Snapshot SHA-256 | `b0d25e0a6ec41862d3712459216362d4836060e339933454213d570da32ae487` (`matches_history: true`) |
| Seed 42 Init Snapshot SHA-256 | `39ee1c19b23091aa8d93f6212da78601dd9eaba20ce7d2509acdb72776bedc3a` (`matches_history: true`) |
| Seed 123 Init Snapshot SHA-256 | `b37fc1aac7cb7e21781a9e74c27bf39dd342e88f9bdbef207a1438e1eebd3e72` (`matches_history: true`) |

### Pre-Flight Verification Gates (Wheel Installed in `/content/d12-env`, `FIRE_FFI_LIB` & `PYTHONPATH` Unset)

| Gate | Duration | Result |
|---|---:|---|
| `scripts/release_smoke.py` | `0.29 s` | PASS |
| `scripts/release_gpu.py --expect-gpu T4` | `5.71 s` | PASS (`max_abs_error <= 0.00218`, 0 CPU fallbacks) |
| `scripts/release_recovery.py --device cuda --steps 500` | `1.96 s` | PASS |
| `benchmark/check_mlp_projection.py` | `3.60 s` | PASS |
| `benchmark/check_scaler.py` | `3.32 s` | PASS (`unscale` & `unscale_fused` bit-exact + Inf/NaN overflow checks) |

### Commands Executed

```bash
# Pillar 1: Isolated 91-tensor ABBA unscale micro-benchmark & synchronized D12 phase breakdown
/content/d12-env/bin/python benchmark/bench_scaler.py --out target/scaler_bench.json

# Pillar 2: Clean & post-overflow checkpoint recovery + determinism verification
/content/d12-env/bin/python benchmark/release_d12.py --stable --seed 73 --split 150 --steps 220 --schedule-steps 3000 --out target/recovery-clean-73
/content/d12-env/bin/python benchmark/release_d12.py --stable --seed 73 --split 150 --overflow-step 150 --steps 260 --schedule-steps 3000 --out target/recovery-overflow-73
/content/d12-env/bin/python benchmark/release_d12.py --stable --seed 42 --split 103 --overflow-step 103 --steps 210 --schedule-steps 3000 --out target/recovery-overflow-42

# Pillar 3: Paired 1,000-step Fire vs. PyTorch stable workers (fresh process per variant)
/content/d12-env/bin/python benchmark/paired_d12.py --worker --variant <full|legacy|no_scale> --seed <seed> --updates 1000 --schedule-steps 3000 --out target/stable-duel/<variant>_<seed>.json
/content/d12-env/bin/python benchmark/torch_d12.py --seed <seed> --updates 1000 --schedule-steps 3000 --stable --out target/stable-duel/pytorch_<seed>.json

# Validation & local unit tests
python benchmark/compare_d12.py <stable-duel-dir>
python -m unittest discover -s benchmark -p "test_*.py" -v
```

---

## 2. Pillar 1 — Fused Gradient Unscale & Overflow Detection

### Architecture & Execution Flow Audit

In `benchmark/scaler.cu`, Fire implements two FP32 gradient unscale + finite-check paths over all `91` NanoChat D12 parameters (`286,261,730` elements = `1,145,046,920` bytes per pass; `2.2901 GB` read+write DRAM traffic):

- **Legacy path (`unscale`):** Loops in Python (`benchmark/dynamic_scaler.py`) over `91` gradient tensors, calling `unscale` `91` separate times (91 CUDA kernel launches, each resetting/reading a device `found_inf` flag and performing per-thread `atomicOr` when non-finite).
- **Fused path (`unscale_fused`):** Packs up to `128` `(float* ptr, size_t n)` tensor descriptors into a single `__grid_constant__` `UnscaleBatch` struct (`benchmark/scaler.cu`), zeroes the persistent device `found_inf` flag via `cudaMemsetAsync`, launches **1 single grid-stride CUDA kernel**, performs warp-level `__any_sync(0xffffffffu, bad)` reduction so at most one lane per warp writes `atomicOr(found_inf, 1)`, and issues a single `cudaMemcpyDeviceToHost` for the 4-byte overflow flag.

Both paths execute identical IEEE-754 arithmetic (`float v = ptr[i] * inv_scale; if (!isfinite(v)) bad = 1; ptr[i] = v;`), verified bit-exact with head/mid/tail `Inf` and `NaN` overflow injection tests (`parity_and_overflow_checks: "passed"`).

### Micro-Benchmark Results (91 Real D12 Shapes, 286.26M FP32 Elements = 2.290 GB R+W, ABBA Interleaved)

| Implementation | Scope | Repetitions (`N`) | Median (ms) | Mean (ms) | p95 (ms) | Min (ms) | Effective Bandwidth (GB/s) | Delta vs. Legacy (ms) | Delta vs. PyTorch (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fire `unscale_fused`** | Raw kernel + D2H | 120 | **9.4158** | 9.4194 | **9.4351** | 9.3957 | **243.22** | -0.0941 | **-0.7408** |
| Fire `legacy` (`unscale`) | Raw kernel + D2H | 120 | 9.5099 | 9.5142 | 9.5323 | 9.4904 | 240.81 | baseline | -0.6467 |
| PyTorch `TorchScaler` | Raw foreach + D2H | 60 | 10.1566 | 10.1595 | 10.1796 | 10.1372 | 225.48 | +0.6467 | baseline |
| **Fire `unscale_fused`** | Full Python `.unscale()` | 120 | **11.7263** | 11.8241 | **12.3959** | 11.6167 | **195.30** | **-1.1677** | +1.4953 |
| Fire `legacy` (`unscale`) | Full Python `.unscale()` | 120 | 12.8940 | 12.6459 | 13.6253 | 11.6600 | 177.61 | baseline | +2.6630 |
| PyTorch `TorchScaler` | Full Python `.unscale()` | 60 | 10.2310 | 10.2344 | 10.2700 | 10.1898 | 223.84 | -2.6630 | baseline |

### Why Dynamic Loss Scaling Costs ~16.7 ms End-to-End (Root-Cause Decomposition)

Historical [`report/paired-d12/report.md`](../paired-d12/report.md) observed a `20.47 ms` mean gap between `full` and `no_scale` (`397.52 ms` vs. `377.05 ms`). Isolating kernel, Python wrapper, and end-to-end execution reveals the exact three-layer cost breakdown:

1. **Physical GDDR6 DRAM Bandwidth Floor — `9.42 ms` (Irreducible for a separate FP32 unscale pass):**  
   Reading and writing `286,261,730` FP32 gradients moves `2.290 GB` across Tesla T4's GDDR6 memory bus (~`250 GB/s` practical sustained ceiling out of `320 GB/s` theoretical peak). At **`243.22 GB/s`**, `unscale_fused` already saturates **~97% of achievable T4 DRAM bandwidth** and runs faster than PyTorch's native C++ `_amp_foreach_non_finite_check_and_unscale_` (`10.16 ms`).
2. **Host FFI Storage-Pointer Lookup Overhead — `2.31 ms` (`11.7263 ms - 9.4158 ms`):**  
   Inside `DynamicScaler.unscale()`, Python iterates over all `91` parameters calling `g.untyped_storage().data_ptr()`. In `python/fire/_tensor_ext.py`, `untyped_storage()` invokes `fire_w14_tensor_untyped_storage_info_json`, which serializes a JSON metadata string in Rust and calls `json.loads()` in Python **91 times per step** (`~25.4 us` per tensor). By contrast, PyTorch's C++ foreach wrapper adds only **`0.0744 ms`** (`10.2310 - 10.1566 ms`).
3. **Mid-Step Synchronous `cudaMemcpyDeviceToHost` Pipeline Drain — `~4–5 ms` End-to-End:**  
   Because `DynamicScaler.unscale()` synchronously copies `found_inf` to host before Python decides whether to call `opt.step()` or retry the batch, it drains the GPU backward command queue before Python can enqueue the AdamW + Muon kernels (`no_scale` keeps backward and optimizer kernels pipelined asynchronously). Combined, `full - no_scale` is now **`16.74 ms` median / `15.82 ms` mean** across Seeds 73 & 42 (`16.44 ms` Seed 73, `17.05 ms` Seed 42), down ~`3.7–4.6 ms` from the historical `20.47 ms`.

### Synchronized D12 Stable Phase Breakdown (Seed 73, Warmup = 4, Measured Steps = 12, `cpu_fallback_ops = 0 / 20,400`)

| Phase (GPU-Synchronized Median) | Fire `full` (`unscale_fused`) | Fire `legacy` (`unscale`) | PyTorch `stable` | Speedup (Fire `full` vs. PyTorch) |
|---|---:|---:|---:|---:|
| Forward + Cross-Entropy Loss | `58.25 ms` | `59.62 ms` | `58.05 ms` | `1.00x` |
| Backward (`fp32_dw=True`) | `97.67 ms` | `97.51 ms` | `93.77 ms` | `0.96x` |
| **Dynamic Gradient Unscale + Sync** | **`12.06 ms`** (p95 `12.42 ms`) | `12.21 ms` (mean `12.69`, p95 `14.27`) | `10.10 ms` | `0.84x` |
| **Optimizer — AdamW** | **`23.59 ms`** | `23.60 ms` | `74.54 ms` | **`3.16x`** |
| **Optimizer — Muon (Newton-Schulz)** | **`152.99 ms`** | `156.28 ms` | `510.60 ms` | **`3.34x`** |
| **End-to-End Step (Single Timer)** | **`339.30 ms`** | `346.55 ms` | `731.09 ms` | **`2.15x`** |

> **Key takeaway:** Forward and backward latencies are within ~2% of PyTorch (`155.9 ms` vs. `151.8 ms`), while Fire's native CUDA Muon (`benchmark/muon.cu`, `FIRE_MUON_TC=1`) and fused AdamW deliver **`3.34x` and `3.16x` optimizer speedups**, saving **`408.6 ms/step`** and dominating total step time.

---

## 3. Pillar 2 — Post-Overflow Checkpoint Recovery & Determinism Audit

### Recovery State-Machine Flow

Under `benchmark/release_d12.py --stable`, each training step follows:
1. Apply LR schedule (`benchmark/lr_schedule.py`, linear decay over `schedule_steps=3000`).
2. Run forward + scaled backward (`loss * scaler.scale`).
3. If `overflow_step` matches the current update on attempt 0, inject non-finite gradient before `unscale_fused`.
4. Call `scaler.unscale(params)`:
   - **If `found_inf` is true:** Halve `scale` (`scale *= 0.5`), reset `good_steps = 0`, record `[update, old_scale]` in `retries`, zero gradients, and **retry the exact same batch index in-place** without advancing the batch cursor or LR step.
   - **If finite:** Execute `opt.step()`, zero gradients, call `scaler.update(overflow=False)` which increments `good_steps += 1` (and if `good_steps >= 100`, doubles `scale` and resets `good_steps = 0`).
5. At `update == split`, persist `checkpoint.json` + FP32 model/optimizer/scaler/LR-schedule/cursor weights to disk. The fresh resume worker reloads the checkpoint and runs `split + 1 .. steps`, asserting bit-exact match against the uninterrupted reference run on every suffix train loss, every validation point, `final_scaler`, `schedule_final`, and `final_sha256`.

### Recovery Suite Results (All 3 Cases 100% Bit-Exact on Tesla T4)

| Test Case | Seed | Split | Overflow Step | Steps | Suffix Steps Exact | `checkpoint_scaler` (Ref = Res) | Post-Restore Regrowth Step | Final Scaler | `final_sha256` Exact |
|---|---:|---:|---:|---:|---|---|---:|---|---|
| `recovery-clean-73` | 73 | 150 | none | 220 | **70 / 70** | `{scale: 512.0, good_steps: 50}` | `200` (`1024.0`) | `{scale: 1024.0, good_steps: 20}` | **PASS** (`fda5bc8b...`) |
| `recovery-overflow-73` | 73 | 150 | **150** | 260 | **110 / 110** | **`{scale: 256.0, good_steps: 1}`** | **`249`** (`512.0`, `150 + 99`) | `{scale: 512.0, good_steps: 11}` | **PASS** (`6d95437e...`) |
| `recovery-overflow-42` | 42 | 103 | **103** | 210 | **107 / 107** | **`{scale: 256.0, good_steps: 1}`** | **`202`** (`512.0`, `103 + 99`) | `{scale: 512.0, good_steps: 8}` | **PASS** (`9d057cec...`) |

**Critical subtlety verified:** On an overflow at step `k` (e.g., `150` or `103`), attempt 1 halves `scale` (`512.0 -> 256.0`) and sets `good_steps = 0`, and attempt 2 on the **same step `k`** succeeds and increments `good_steps` to `1` *before* checkpointing at the end of step `k`. Restoring `good_steps = 1` correctly triggers regrowth exactly `99` updates later (`150 + 99 = 249` and `103 + 99 = 202`), rather than off-by-one at `k + 100`. The exact same state machine behavior was confirmed on a **natural FP16 overflow** during `legacy_42`: overflow at update `742` (`scale: 32768.0 -> 16384.0`) -> attempt 2 succeeded (`good_steps = 1`) -> exact regrowth at update **`841`** (`742 + 99`, `32768.0`) and update **`941`** (`841 + 100`, `65536.0`) -> final state `{scale: 65536.0, good_steps: 59}`.

### Cross-Run & Cross-GPU Determinism Matrix

| Comparison | Horizon | Exact Match? | First Diff Step | Evidence / Root Cause |
|---|---|---|---:|---|
| `recovery-clean-73` vs. historical `paired-d12` replay (different physical T4, different wheel, `unscale_fused` vs. legacy `unscale`) | 220 steps | **YES (bit-exact)** | none | Identical `final_sha256 = fda5bc8b4fcf1066f149c028ba8cff2fed938350b58951c47c7deb707cfe72f9` |
| `recovery-clean-73` vs. `full_73` prefix | 220 steps | **YES (bit-exact)** | none | All 220 train losses identical to 16 digits |
| `recovery-clean-73` vs. `recovery-overflow-73` pre-overflow prefix | 149 steps | **YES (bit-exact)** | none | All 149 train losses identical before step 150 injection |
| `no_scale_73` vs. historical `paired-d12` `no_scale_73` (different physical T4 & wheel) | **1,000 steps** | **YES (bit-exact)** | none | Identical `val@1000 = 6.235975205898285` and `final_sha256 = 5a41917a6b1740b5...` |
| `no_scale_42` vs. historical `paired-d12` `no_scale_42` (different physical T4 & wheel) | **1,000 steps** | **YES (bit-exact)** | none | Identical `val@1000 = 6.44193834066391` and `final_sha256 = 94eabbdb0a134217...` |
| `full_73` vs. `legacy_73` (same T4, unprobed, `unscale_fused` vs. `unscale`) | 1,000 steps | Exact `1..729` | **730** (`Δ = 1.62e-5`) | Cross-CTA FP32 `atomicAdd` in `fire_cuda_embedding_bwd` activates at `scale = 32768.0` |
| `full_42` vs. `legacy_42` (same T4, unprobed, `unscale_fused` vs. `unscale`) | 1,000 steps | Exact `1..633` | **634** (`Δ = 1.34e-5`) | Cross-CTA FP32 `atomicAdd` in `fire_cuda_embedding_bwd` activates at `scale = 16384.0` |

### Root-Cause Kernel Audit for Late-Step Divergence

Auditing every CUDA kernel executed by NanoChat D12 resolves the open question left in [`report/paired-d12/report.md`](../paired-d12/report.md) ("first different train loss at updates 717, 712, 697 — cause not yet isolated"):

- **Deterministic kernels:** `attention_sm75` at `T=512` uses deterministic non-atomic `dQ` reduction; NanoChat D12's weight-free `RMSNorm` skips `grad_w` atomics; `benchmark/muon.cu` uses deterministic cuBLAS GEMM + Newton-Schulz with zero atomics; `benchmark/scaler.cu` (`unscale_fused`) performs identical per-element `v * inv_scale` and only uses commutative/associative `atomicOr` on a boolean overflow flag.
- **Single non-deterministic source:** `fire_cuda_embedding_bwd` (`crates/fire-backend/src/cuda/kernels_nanochat.rs:1443`) accumulates duplicate token gradients across thread blocks via `atomicAdd(&grad_weight_f32[raw_idx * embed_dim + col], gv)` for `wte` and the 6 `value_embeds` tables.
- **Why it only surfaces past step ~630 under dynamic scaling:** In `no_scale` (`scale = 1.0`), both Seeds 73 and 42 reproduced the **exact 1,000-step `final_sha256` across two different physical Tesla T4 GPUs**. Under dynamic loss scaling, once `loss_scale` climbs to `16,384–32,768` (`2^14–2^15`, approaching FP16 max `65,504`), a 1-ULP FP32 `atomicAdd` scheduling reorder crosses an FP16 rounding boundary (`~1.3e-5` to `1.6e-5` initial loss delta) and branches cleanly into a statistically equivalent trajectory (`|Δval@1000| = 0.003` on Seed 73, `0.011` on Seed 42).

---

## 4. Pillar 3 — End-to-End Fire vs. PyTorch Stable D12 Benchmark

### Counterbalanced Design & Per-Seed Results (1,000 Updates / Variant, Fresh Process Each)

To eliminate thermal drift bias on Tesla T4 (which warms from ~55°C to 77°C steady state under sustained load), variant execution order was rotated between seeds:
- **Seed 73 order:** `full -> legacy -> no_scale -> pytorch` (total `2,111.23 s`)
- **Seed 42 order:** `legacy -> no_scale -> pytorch -> full` (total `2,102.31 s`)
- **Seed 123 order:** `no_scale -> pytorch -> full -> legacy` (`no_scale_123` completed `415.25 s`, `pytorch_123` reached `350/1000` before a local Antigravity server restart at `12:00:40Z` reset the `colab-mcp` session; remaining Seed 123 variants are marked unmeasured below per `.AGENTS.md`).

#### Seed 73 (`full -> legacy -> no_scale -> pytorch`)

| Variant | Median (ms) | Mean (ms) | Last-500 (ms) | tok/s | Speedup vs. PyTorch | Val @1000 | ΔVal vs. PyTorch | Retries | Peak CPU `VmHWM` (MiB) | Peak Active VRAM (MiB) | Reserved Pool VRAM (MiB) | Pool Hit Rate | CPU Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fire `full`** | **375.582** | **373.922** | **376.703** | **5,477.1** | **2.086x** | **5.88859** | **-0.00898** | 0 | 2,472.3 | 5,481.1 | **3,605.6** | 99.96% | 0 / 1,811,360 |
| Fire `legacy` | 376.696 | 376.787 | 377.221 | 5,435.4 | 2.080x | 5.89176 | -0.00580 | 0 | 2,472.3 | 5,481.1 | 3,605.6 | 99.96% | 0 / 1,811,360 |
| Fire `no_scale` | 359.143 | 359.300 | 358.118 | 5,700.0 | 2.182x | 6.23598 | +0.33841 | 0 | 2,472.0 | 5,481.1 | 3,605.6 | 99.96% | 0 / 1,808,360 |
| **PyTorch `stable`** | 783.648 | 783.969 | 783.811 | 2,612.3 | 1.000x | 5.89757 | 0.00000 | 0 | 1,711.5 | 5,346.1 | 6,420.0 | N/A | N/A |

#### Seed 42 (`legacy -> no_scale -> pytorch -> full`)

| Variant | Median (ms) | Mean (ms) | Last-500 (ms) | tok/s | Speedup vs. PyTorch | Val @1000 | ΔVal vs. PyTorch | Retries | Peak CPU `VmHWM` (MiB) | Peak Active VRAM (MiB) | Reserved Pool VRAM (MiB) | Pool Hit Rate | CPU Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fire `full`** | **375.388** | 375.683 | **375.641** | 5,451.4 | **2.087x** | **5.95828** | **-0.00168** | 0 | 2,472.3 | 5,481.1 | **3,605.6** | 99.96% | 0 / 1,811,360 |
| Fire `legacy` | 374.878* | 373.340* | 376.146 | 5,485.6* | 2.090x* | 5.94728 | -0.01268 | 1 (`@742`) | 2,472.2 | 5,481.1 | 3,605.6 | 99.96% | 0 / 1,812,942 |
| Fire `no_scale` | 358.339 | 358.668 | 356.734 | 5,710.0 | 2.186x | 6.44194 | +0.48198 | 0 | 2,472.3 | 5,481.1 | 3,605.6 | 99.96% | 0 / 1,808,360 |
| **PyTorch `stable`** | 783.412 | 783.808 | 783.387 | 2,612.9 | 1.000x | 5.95996 | 0.00000 | 0 | 1,712.0 | 5,346.1 | 6,420.0 | N/A | N/A |

*\*On Seed 42, `legacy` ran first on a cold T4 (~62°C) while `full` ran fourth directly after an 824 s PyTorch run at 77°C. On thermally steady `last500_ms`, `full` (`375.641 ms`) still beats `legacy` (`376.146 ms`) by `-0.505 ms` (matching Seed 73's `-0.518 ms` `last500` advantage).*

#### Seed 123 (Partial — Interrupted by Local MCP Server Restart at `12:00:40Z`)

| Variant | Status | Median (ms) | Mean (ms) | Val @1000 | Notes |
|---|---|---:|---:|---:|---|
| Fire `no_scale` | **Completed (1,000 updates)** | `359.148` | `358.666` | `6.24831` | Matches historical `paired-d12` `val@1000` (`6.248310327529907`) to 16 digits (`hwm=2472.4 MiB`, `reserved=3605.6 MiB`) |
| PyTorch `stable` | Unmeasured (interrupted at `350/1000`) | unmeasured | unmeasured | unmeasured | Reached `val@350 = 6.64035` before local MCP session reset |
| Fire `full` / `legacy` | Unmeasured | unmeasured | unmeasured | unmeasured | Queued after `pytorch_123` in Seed 123 runner |

### Validation Loss Convergence Trajectory (Fire `full` vs. PyTorch `stable`)

| Update | Seed 73 Fire `full` | Seed 73 PyTorch | Δ (Fire - PT) | Seed 42 Fire `full` | Seed 42 PyTorch | Δ (Fire - PT) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 10.39761 | 10.39763 | -0.00002 | 10.39627 | 10.39627 | 0.00000 |
| 100 | 7.62092 | 7.64152 | -0.02060 | 7.72412 | 7.68379 | +0.04033 |
| 250 | 6.91544 | 6.91966 | -0.00422 | 6.89596 | 6.92061 | -0.02465 |
| 500 | 6.36470 | 6.37126 | -0.00656 | 6.37142 | 6.37868 | -0.00726 |
| 750 | 6.10862 | 6.12133 | -0.01271 | 6.16209 | 6.15234 | +0.00975 |
| **1,000** | **5.88859** | **5.89757** | **-0.00898** | **5.95828** | **5.95996** | **-0.00168** |

### Memory Architecture Comparison (Per `.AGENTS.md` Guidelines)

- **Discrete GPU VRAM — Active Tensor vs. Reserved Pool:**
  - Peak active tensor footprint is closely matched (`5,481.1 MiB` Fire vs. `5,346.1 MiB` PyTorch, `+2.5%` in Fire due to persistent FP32 projection/residual buffers).
  - **Reserved pool VRAM** is dramatically lower in Fire: **`3,605.6 MiB`** with **`2,038,507 / 2,039,311` (`99.96%`) allocator pool hits** vs. PyTorch's caching allocator reserving **`6,420.0 MiB`** (**`-43.84%` / `-2,814.4 MiB` lower reserved pool footprint** in Fire, explaining why Fire fits comfortably inside T4's 15 GiB envelope with large headroom). Note: Fire reports `peak_active_mib` as cumulative live peak across allocator scopes while `reserved_pooled_mib` reflects the steady-state reusable pool watermark (`cuda_pool_stats`).
- **Host CPU RAM (`VmHWM`):**
  - Fire peaks at **`2,472.3 MiB`** vs. PyTorch's **`1,711.8 MiB`** (`+760.5 MiB`) because Fire's Rust/Python training harness retains pre-loaded `uint16`/snapshot host arrays and native library mappings concurrently with NumPy staging buffers.

---

## 5. Actionable Next Optimization Opportunities

1. **Eliminate the `2.31 ms` Host FFI Storage-Query Overhead in `DynamicScaler.unscale()`:**  
   Adding a direct integer `fire_tensor_data_ptr(handle) -> uint64_t` FFI entry point (or caching stable gradient buffer pointers across steps after verifying storage version) avoids 91 JSON serialize/parse round-trips per step, immediately recovering `~2.2 ms/step` and making Fire's full Python `.unscale()` **faster than PyTorch (`~9.5 ms` vs. `10.23 ms`)**.
2. **Optional Device-Side Async Scaler / Fused Unscale-Into-Optimizer:**  
   Passing `inv_scale` and `found_inf` device pointers directly into the AdamW/Muon CUDA kernels (like PyTorch's fused AMP optimizer path) removes the mid-step `cudaMemcpyDeviceToHost` pipeline stall and collapses a separate `2.29 GB` DRAM read+write pass into the optimizer step, potentially recovering **`10–14 ms/step`** when overflow retries are deferred or guarded on device.
3. **Deterministic Embedding Backward (Optional Mode):**  
   If 3,000-step cross-process bit-exactness under `scale >= 16,384` is required, replacing cross-CTA `atomicAdd` in `fire_cuda_embedding_bwd` (`crates/fire-backend/src/cuda/kernels_nanochat.rs:1443`) with a token-sorted segmented reduction (enabled under a determinism flag) eliminates the sole non-deterministic kernel in NanoChat D12.

---

## 6. Post-P1..P5 & Modularized `fire-backend` Re-Benchmark (v2, Live Colab Tesla T4)

All optimization opportunities from Section 5 plus batched multi-tensor AdamW, `FIRE_MUON_TC=2`, and domain modularization of `crates/fire-backend/src/` (`98` -> `203` operator-domain `.rs` files, `0` `wave`/`_p2` files, max file size `84,627 B`, `80/80` standalone CUDA/ROCm kernels untouched) were implemented, verified locally, built into a fresh Linux release wheel (`fire_ml-0.2.0-py3-none-linux_x86_64.whl`, `8,485,290` bytes, SHA-256 `772726a3827f39bd4f32b7545959a7c9f6ae14d77f420de210fba3182981fd5a`; `libfire_ffi.so` SHA-256 `0c702aee99b78579025af2f609358c808aa00f58175b388e565d5363c2ebded7`), and re-benchmarked end-to-end on Google Colab Tesla T4 (`Driver 580.82.07`, `CUDA 13.0`, `NVRTC 13.0`, `cuBLAS 13.1.1`, `Python 3.13.18`, `PyTorch 2.14.1+cu130`, `rustc 1.100.1`).

> **Note on cross-session T4 thermal boost clocks:** The v2 Colab T4 VM sustained ~5–15% lower steady-state GPU clocks than the v1 session (`pytorch_stable` `822.856 ms` vs. v1 `783.530 ms` in 1k-step runs, and `845.378 ms` vs. v1 `731.09 ms` in synchronized phases). All speedup comparisons and ablations below therefore evaluate same-session ratios against PyTorch `stable` and same-session controlled ablations (`FIRE_DEFER_UNSCALE=0 vs 1`, `TC=1 vs TC=2`, `DET vs default`).

### 6.1 Pre-Flight & Live GPU P1–P5 Sanity Gates (All PASS)

All 5 official release/CUDA gates (`scripts/release_smoke.py`, `scripts/release_gpu.py --expect-gpu T4 --expect-cuda 13`, `scripts/release_recovery.py --device cuda`, `benchmark/check_mlp_projection.py`, `benchmark/check_scaler.py`) plus 5 targeted live-GPU micro-gates passed with `0` CPU fallbacks:

| Optimization | Live T4 Verification Gate | Measured Result |
|---|---|---|
| **P1** (`Tensor.data_ptr()`) | Non-zero CUDA pointer, view byte-offset exact, 91-tensor D12 call latency | **PASS** — `0.23196 ms` median for 91 calls (down from `2.31 ms`, **`10.0x` faster**) |
| **P2** (`fire_adamw_f32_cuda_multi_step`) | 8-tensor batch with `grad_scale=1/256` vs. pre-divided single-tensor AdamW | **PASS** — `max_abs_diff = 0.0` (bit-exact); D12 step runs `1` batch applying all `13` AdamW tensors (`0` fallbacks) |
| **P3** (`muon.cu` `grad_scale` + `FIRE_MUON_TC=2`) | `TC=1` `grad_scale=1/256` vs. pre-divided; `TC=2` vs. `TC=1` accuracy & 12-matrix latency | **PASS** — `TC=1` `max_abs_diff = 0.0`; `TC=2` `max_rel_l2_diff = 0.000103`; 12-matrix sample `42.082 ms` -> **`28.9589 ms` (`-31.2%`)** |
| **P4** (`DynamicScaler` `flags=2` deferred unscale) | Full 91-param D12 step (`85` deferred + `6` fallback `ve_gate.weight` in-place) vs. eager `flags=0` + `Inf` retry | **PASS** — `max_abs_diff = 0.0` across all 91 params; deferred grads unmutated; `Inf` halves scale |
| **P5** (`FIRE_CUDA_DETERMINISTIC_EMBED_BWD=1`) | `(32768, 768)` embedding backward with duplicate tokens across 5 in-proc runs + 2 fresh subprocesses vs. PyTorch | **PASS** — 100% bit-identical (`grad_sha256 = 60a69e08...`); `max_abs_diff_vs_pytorch = 1.8e-7` |

**Live-GPU Root-Cause Bug Caught & Fixed Before Benchmarking:**  
During the live D12 P4 gate, we discovered that NanoChat D12 places its `6` tiny `(6, 12)` `ve_gate.weight` matrices (`432` floats = `0.00015%` of total model parameters) into a non-32-aligned `kind="muon"` group that `benchmark/native_muon.py` intentionally leaves on NanoChat's fallback `opt._compute_muon`. Because `benchmark/real_train.py` and `benchmark/bench_scaler.py` originally checked `if param_ids <= covered:`, those `6` fallback tensors silently disabled `scaler.enable_deferred(covered)` on real D12. Allowing `param_ids <= (covered | fallback_muon_ids)` activates read-only deferred mode (`flags=2`) for all `85` covered parameters (`99.99985%` of gradient bytes, `1.145 GB`) while letting `DynamicScaler.unscale()` unscale the `6` tiny `ve_gate.weight` tensors (`1.7 KB`) in-place (`flags=0`) inside the exact same `unscale_fused` kernel launch — verified **`0.0` bit-exact across all 91 D12 parameters** and locked with deterministic unit tests in `benchmark/test_fused_scaler.py` (`61/61` tests passing).

### 6.2 Pillar 1 (v2) — Isolated Scaler Micro-Benchmark & Synchronized D12 Phases

#### Isolated 91-Tensor Scaler Micro-Benchmark (`286,261,730` FP32 Elements = `1.145 GB` Read / `2.290 GB` R+W)

| Implementation (v2) | Scope | Median (ms) | Mean (ms) | p95 (ms) | Effective Bandwidth (GB/s) | Delta vs. v1 `fire_fused` | Delta vs. PyTorch `foreach` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Fire `fire_check_only` (P4 `flags=2`, read-only)** | Raw kernel + D2H | **4.5651** | 4.5755 | **4.6544** | **250.83** | **-4.8507 ms (-51.5%)** | **-5.5134 ms (-54.7%)** |
| **Fire `fire_check_only` (P1 + P4 `flags=2`)** | Full Python `.unscale()` | **5.4667** | 5.5414 | **5.9306** | **209.46** | **-6.2596 ms (-53.4%)** | **-4.6931 ms (`1.858x` faster)** |
| Fire `fire_fused` (`flags=0`, P1) | Raw kernel + D2H | 9.3023 | 9.3040 | 9.3211 | 246.19 | -0.1135 ms | -0.7762 ms |
| Fire `fire_fused` (`flags=0`, P1) | Full Python `.unscale()` | 10.8682 | 11.1239 | 12.1827 | 210.72 | -0.8581 ms | +0.7084 ms |
| Fire `fire_legacy` (`unscale`, P1) | Full Python `.unscale()` | 10.9374 | 10.9895 | 11.2067 | 209.38 | -1.9566 ms (vs. v1 legacy) | +0.7776 ms |
| PyTorch `TorchScaler` (`foreach`) | Raw kernel + D2H | 10.0785 | 10.0788 | 10.1009 | 227.22 | +0.6627 ms | baseline |
| PyTorch `TorchScaler` (`foreach`) | Full Python `.unscale()` | 10.1598 | 10.1843 | 10.2761 | 225.41 | -1.5665 ms | baseline |

#### Synchronized D12 Stable Phase Breakdown (v2, Same T4 Session, Seed 73, Warmup = 4, Steps = 12, `cpu_fallback_ops = 0`)

| Configuration | Forward + Loss (ms) | Backward (ms) | Dynamic Unscale (ms) | Optimizer AdamW (ms) | Optimizer Muon (ms) | E2E Step Median (ms) | Speedup vs. PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fire `full_tc2` (P1–P4 + `TC=2`)** | 69.22 | 110.50 | **5.98** | **25.60** | **124.85** | **327.72** | **2.580x** |
| **Fire `full` (P1–P4 + `TC=1`)** | 69.10 | 113.33 | **6.97** | 26.69 | 177.52 | **382.31** | **2.211x** |
| Fire `full_det` (P1–P4 + **P5 `DET`**) | 69.56 | 113.83 | **6.14** | 25.54 | 180.45 | 383.95 | 2.202x |
| Fire `full` (`FIRE_DEFER_UNSCALE=0`) | 69.31 | 113.19 | 11.19 | 25.55 | 179.09 | 387.36 | 2.182x |
| Fire `legacy` (`unscale`) | 70.89 | 113.52 | 12.31 | 23.21 | 183.54 | 387.53 | 2.181x |
| **PyTorch `stable`** | 62.49 | 103.03 | 10.13 | 73.85 | 594.67 | 845.38 | 1.000x |

- **P4 standalone gain:** Turning deferred read-only unscale on (`FIRE_DEFER_UNSCALE=1` vs. `0`) cut synchronized `unscale` from **`11.19 ms` -> `6.97 ms` (`-4.22 ms`, `-37.7%`)** (`5.98 ms` under `full_tc2`, `-46.5%`) and E2E step time from `387.36 ms` -> `382.31 ms` (`-5.04 ms`).
- **P3 `FIRE_MUON_TC=2` standalone gain:** Switching rectangular Muon Newton-Schulz matmuls to FP16 Tensor Cores (`TC=2` vs. `TC=1`) cut `optimizer_muon` from **`177.52 ms` -> `124.85 ms` (`-52.67 ms`, `-29.7%`)** (`4.76x` faster than PyTorch Muon `594.67 ms`) and dropped synchronized E2E step latency from `382.31 ms` -> **`327.72 ms` (`-54.59 ms`, `2.580x` faster than PyTorch)**.
- **P5 deterministic embedding backward overhead:** Enabling `FIRE_CUDA_DETERMINISTIC_EMBED_BWD=1` added only **`+0.50 ms`** in synchronized backward (`113.83 ms` vs. `113.33 ms`, **`+0.43%`** E2E).

### 6.3 Pillar 2 (v2) — Bit-Exact Checkpoint Recovery & 1,000-Step Cross-Process Determinism Past Step 729

All three `benchmark/release_d12.py --stable` checkpoint recovery tests passed **100% bit-exact** under the post-P1..P5 wheel and 203-file modularized backend — and every single case reproduced the **exact same 64-hex `final_sha256`** as the pre-optimization v1 baseline:

| Test Case (v2) | Suffix Exact | `checkpoint_scaler` | Final Scaler | `final_sha256` (v2 Ref = v2 Res = v1 Baseline) |
|---|---|---|---|---|
| `rec_clean_73` (`220 / split=150`) | **70 / 70** | `{scale: 512.0, good_steps: 50}` | `{scale: 1024.0, good_steps: 20}` | `fda5bc8b4fcf1066f149c028ba8cff2fed938350b58951c47c7deb707cfe72f9` (**exact match**) |
| `rec_ovf_73` (`260 / split=150 / ovf=150`) | **110 / 110** | `{scale: 256.0, good_steps: 1}` | `{scale: 512.0, good_steps: 11}` | `6d95437eea7a66bd441db19a3f7a33977a313a46ee66f458becfaea246ca173f` (**exact match**) |
| `rec_ovf_42` (`210 / split=103 / ovf=103`) | **107 / 107** | `{scale: 256.0, good_steps: 1}` | `{scale: 512.0, good_steps: 8}` | `9d057ceca279481a9fa6906dfeb66736cda3186fb52c7baf3761d98b005b48ea` (**exact match**) |

#### Fresh-Process 1,000-Step Determinism Proof (`seed=73`, `FIRE_CUDA_DETERMINISTIC_EMBED_BWD=1`)

Two completely separate fresh Python/CUDA processes (`det_run1` and `det_run2`) executed `1,000` full D12 stable updates (`schedule_steps=3000`, `scale` climbing `256 -> 262,144` with `0` retries and `0 / 1,799,360` CPU fallbacks):

- **Bit-exact across all 1,000 updates:** `train_bit_exact = true`, `val_bit_exact = true`, `post_729_steps_identical = true`, `first_divergence_step = None`, `max_abs_train_diff = 0.0`.
- **Exact late-step verification past former divergence boundary (step 729):**
  - Step 729 train loss: `6.021406650543213 == 6.021406650543213`
  - Step 1,000 train loss: `5.629281044006348 == 5.629281044006348`
  - Validation loss `@1000`: **`5.886132061481476 == 5.886132061481476`**
- **End-to-end latency overhead:** Run 1 median `384.392 ms` (`last500 = 384.813 ms`), Run 2 median `384.652 ms` (`last500 = 384.768 ms`) — virtually indistinguishable (`+0.0%`) from default `full_73` (`384.630 ms`, `last500 = 384.559 ms`), confirming that **deterministic 1,000-step FP16 training on T4 is effectively free at steady state**.

### 6.4 Pillar 3 (v2) — Counterbalanced 1,000-Step End-to-End D12 Duel (`TC=1` vs. `TC=2` vs. PyTorch `stable`)

Execution order was strictly counterbalanced across Seeds 73 (`full -> full_tc2 -> pytorch`) and 42 (`pytorch -> full_tc2 -> full`), completing all `6,000` updates in `3,408.0 s` (`0` retries, `0` CPU fallbacks on all 4 Fire runs):

#### Seed 73 (`full -> full_tc2 -> pytorch`)

| Variant (v2) | Median (ms) | Mean (ms) | Last-500 (ms) | tok/s (Med) | Speedup vs. PyTorch | Val @1000 | ΔVal vs. PyTorch | Peak CPU `VmHWM` (MiB) | Peak Active VRAM (MiB) | Reserved Pool VRAM (MiB) | CPU Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fire `full_tc2` (`TC=2`)** | **342.796** | **342.926** | **342.770** | **5,974.4** | **2.403x** | **5.89092** | **-0.00088** | 2,472.1 | 5,481.1 | **3,605.6** | 0 / 1,799,360 |
| **Fire `full` (`TC=1`)** | 384.630 | 385.237 | 384.559 | 5,324.6 | 2.141x | **5.89084** | **-0.00096** | 2,471.9 | 5,481.1 | **3,605.6** | 0 / 1,799,360 |
| **PyTorch `stable`** | 823.581 | 824.244 | 824.142 | 2,486.7 | 1.000x | 5.89180 | 0.00000 | 1,708.5 | 5,346.1 | 6,420.0 | N/A |

#### Seed 42 (`pytorch -> full_tc2 -> full`)

| Variant (v2) | Median (ms) | Mean (ms) | Last-500 (ms) | tok/s (Med) | Speedup vs. PyTorch | Val @1000 | ΔVal vs. PyTorch | Peak CPU `VmHWM` (MiB) | Peak Active VRAM (MiB) | Reserved Pool VRAM (MiB) | CPU Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fire `full_tc2` (`TC=2`)** | **342.442** | **342.474** | **342.542** | **5,980.6** | **2.401x** | **5.94450** | **-0.02415** | 2,471.5 | 5,481.1 | **3,605.6** | 0 / 1,799,360 |
| **Fire `full` (`TC=1`)** | 384.192 | 384.575 | 384.407 | 5,330.7 | 2.140x | 5.96927 | +0.00063 | 2,471.8 | 5,481.1 | **3,605.6** | 0 / 1,799,360 |
| **PyTorch `stable`** | 822.132 | 822.836 | 822.891 | 2,491.1 | 1.000x | 5.96865 | 0.00000 | 1,709.2 | 5,346.1 | 6,420.0 | N/A |

#### Key Findings from v2 Re-Benchmark
1. **`FIRE_MUON_TC=2` (`full_tc2`) is strictly superior on Tesla T4:** It achieves **`2.402x` speedup over PyTorch `stable`** (`342.619 ms` vs. `822.856 ms`, **`5,977.5 tok/s`**, `1.122x` faster than `TC=1` `384.411 ms`) while beating PyTorch `val@1000` on **both** seeds (`-0.00088` on Seed 73, `-0.02415` on Seed 42, average **`-0.01252`** better) with zero retries and identical VRAM (`3,605.6 MiB` reserved, `-43.84%` vs. PyTorch `6,420.0 MiB`).
2. **Default `TC=1` (`full`) also gained speed and reduced CUDA dispatch overhead:** Relative speedup over PyTorch rose from **`2.087x` -> `2.141x`** (`+2.6%`), CUDA op dispatches dropped by **`-12` ops/step (`-24,000` across 2 seeds: `3,622,720 -> 3,598,720`)** via P2 multi-tensor AdamW, and all 3 recovery suites matched pre-optimization `final_sha256` hashes bit-for-bit.
3. **Host `VmHWM` behavior (`2,471.8 MiB` Fire vs. `1,708.9 MiB` PyTorch):** `fire.empty_cache("cpu")` after `model.to("cuda")` releases steady-state `VmRSS`, while Linux kernel `VmHWM` records the transient high-water mark reached during CPU-side `GPT(cfg)` parameter initialization before GPU transfer.
4. **Zero regression from `fire-backend` modularization:** Refactoring `crates/fire-backend/src/` into `203` operator-domain `.rs` files produced zero compile issues on Linux CUDA 13.0, zero CPU fallbacks across `>10.8M` total CUDA ops across Stages A–C, and bit-exact replay parity with pre-refactor checkpoints.
