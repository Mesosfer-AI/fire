# Fire `v0.2.0-beta.5` vs PyTorch `torch.compile` — Tesla V100-PCIE-32GB (`sm_70`) KV-Cache Decode & Sampling Benchmark

- **Date (UTC):** `2026-12-24T19:37:38Z`
- **Commits:** `Mesosfer-AI/fire@6803776` (PR #8 merged) · `PabloRaka/galactus@b298b14` (`feat/fire-backend`) · `karpathy/nanochat@92d63d4`
- **Hardware & OS:** Ubuntu 24.04.5 LTS (`glibc 2.39`), Dual-Socket Intel Xeon E5-2696 v4 (88 vCPUs, 188 GiB RAM), **NVIDIA Tesla V100-PCIE-32GB (`sm_70`, Volta, 900 GB/s HBM2 peak)**, Driver `560.35.05`, CUDA `12.6` (`CUDA_VISIBLE_DEVICES=0`)
- **Runtimes:** Fire `fire-ml 0.2.0` (`libnvrtc 12.6.85`, `libcublas 12.6.4.1`, auto-discovered from `site-packages/nvidia/*/lib` with **zero `FIRE_*` env vars** and **`torch_absent=True`**) vs PyTorch `2.7.1+cu126` (`Triton 3.3.1`, `torch.compile(..., dynamic=False)`)
- **Model:** NanoChat `d12` (`286,261,730` parameters, `n_layer=12`, `n_head=6`, `n_kv_head=6`, `n_embd=768`, `vocab_size=32768`, `window_pattern="SSSL"`, `smear` + `value_embeds` + `backout` active, `dtype=float16` compute with FP32 residual stream and `0.5 * relu(x)^2` / `4x` MLP scaling)

## 1. Executive Summary

Across every evaluated batch size and context length on Tesla V100 (`sm_70`), **Fire `v0.2.0-beta.5` (`CUDAGraph` decode + Split-K `flash_attn_with_kvcache` + device-cursor `qk_rope_rms_norm` + auto inference weight cache + native CUDA `topk`/`multinomial`) outperforms the fastest `PyTorch + torch.compile` baseline by `2.04x` to `4.43x` in autoregressive decode throughput** while keeping **`cpu_fallback_ops == 0`** (using `fire.topk(logits, 1, dim=-1)[1]` for greedy decoding) and delivering fast cold warmup (`0.14–1.05 s` vs `4.5–45.8 s` for the fastest tabulated PyTorch baseline; sub-second up to `B=32`).

| Workload (`FP16`, `d12`) | Fire Best Throughput | Best PyTorch `torch.compile` | Fire Decode Speedup | Fire Cold Warmup | Fire vs PyTorch Active VRAM (Decode) |
|---|---:|---:|---:|---:|---|
| Suite A (`greedy`, `T=512`, `B=1`) | **482.9 tok/s** (`2.07 ms`) | 227.4 tok/s (`4.40 ms`, `static_fullgraph`) | **2.12x** | **0.143 s** | 1,363.1 vs 1,734.3 MiB |
| Suite A (`greedy`, `T=512`, `B=4`) | **1,573.4 tok/s** (`2.54 ms`) | 769.8 tok/s (`5.20 ms`, `static_fullgraph`) | **2.04x** | **0.159 s** | 1,542.5 vs 1,948.0 MiB |
| Suite A (`greedy`, `T=512`, `B=16`) | **4,440.6 tok/s** (`3.60 ms`) | 1,029.3 tok/s (`15.55 ms`, `static_fullgraph`) | **4.31x** | **0.153 s** | 2,260.3 vs 2,795.6 MiB |
| Suite B (`greedy`, `T=2048`, `B=1`) | **423.8 tok/s** (`2.36 ms`) | 156.5 tok/s (`6.39 ms`, `static_fullgraph`) | **2.71x** | **0.142 s** | 1,545.9 vs 1,956.2 MiB |
| Suite B (`greedy`, `T=2048`, `B=4`) | **994.4 tok/s** (`4.02 ms`) | 224.4 tok/s (`17.82 ms`, `static_fullgraph`) | **4.43x** | **0.189 s** | 2,262.5 vs 2,801.4 MiB |
| Suite B (`greedy`, `T=2048`, `B=16`) | **1,895.1 tok/s** (`8.44 ms`) | 672.1 tok/s (`23.81 ms`, `upstream_sliced`) | **2.82x** | **0.340 s** | 5,129.1 vs 2,465.8 MiB |
| Suite B (`greedy`, `T=2048`, `B=32`) | **3,678.5 tok/s** (`8.70 ms`) | 1,481.3 tok/s (`21.60 ms`, `upstream_sliced`) | **2.48x** | **0.558 s** | 8,951.2 vs 3,826.3 MiB |
| Suite B (`greedy`, `T=2048`, `B=64`) | **6,161.5 tok/s** (`10.39 ms`) | 2,823.7 tok/s (`22.67 ms`, `upstream_sliced`) | **2.18x** | **1.037 s** | 16,595.4 vs 6,547.4 MiB |
| Suite B (`topk50`, `T=2048`, `B=1`) | **388.2 tok/s** (`2.58 ms`) | 153.3 tok/s (`6.52 ms`, `static_fullgraph`) | **2.53x** | **0.149 s** | 1,545.9 vs 1,956.2 MiB |
| Suite B (`topk50`, `T=2048`, `B=4`) | **951.2 tok/s** (`4.21 ms`) | 234.5 tok/s (`17.06 ms`, `static_fullgraph`) | **4.06x** | **0.190 s** | 2,262.5 vs 2,801.4 MiB |
| Suite B (`topk50`, `T=2048`, `B=16`) | **1,886.7 tok/s** (`8.48 ms`) | 566.3 tok/s (`28.25 ms`, `upstream_sliced`) | **3.33x** | **0.352 s** | 5,129.1 vs 2,465.8 MiB |
| Suite B (`topk50`, `T=2048`, `B=32`) | **3,591.8 tok/s** (`8.91 ms`) | 1,177.8 tok/s (`27.17 ms`, `upstream_sliced`) | **3.05x** | **0.582 s** | 8,951.2 vs 3,826.3 MiB |
| Suite B (`topk50`, `T=2048`, `B=64`) | **6,009.4 tok/s** (`10.65 ms`) | 1,965.0 tok/s (`32.57 ms`, `upstream_sliced`) | **3.06x** | **1.045 s** | 16,595.4 vs 6,547.4 MiB |

**Honest Tradeoffs Observed on Volta (`sm_70`):**
1. **Warm Prefill (`TTFT`):** Fire's warm prefill is `1.17x–6.32x` slower than PyTorch across Suites A & B (`1.17x–3.00x` in Suite A, e.g. `27.27 ms` vs `23.40 ms` at `Suite A B=16`; `1.75x–6.32x` in Suite B, up to `882.54 ms` vs `139.72 ms` at `Suite B B=64`). On `sm_70`, `try_run_tc_attn_fwd_sm75` disables the `sm_75+` Tensor-Core FlashAttention path, routing prefill to the scalar `fire_cuda_kv_prefill_fwd` kernel (`14.05 ms/layer` at `B=16, T_q=512`, or ~80% of total prefill time).
2. **Prefill Logit Materialization & FP32 Master Weights at `B=64`:** Fire retains FP32 master weights (`1,097 MiB`) alongside cached FP16 active weights (`~420 MiB`), and `galactus/nanochat/gpt.py` projects all `T=512` prompt tokens through `lm_head` + `logit_softcap` during prefill (`[B, 512, 32768]` FP32 = `4,096 MiB` at `B=64`). Because `model.forward(...)[:, -1, :]` creates a zero-copy view over `[B, 512, 32768]`, holding that view across the prefill->TTFT boundary pushed peak active VRAM to `16,595.4 MiB` at `B=64` (vs `12,499.4 MiB` single-prefill peak and `6,547.4 MiB` on `upstream_sliced` PyTorch, which projected only `x[:, -1:, :]`).
3. **Three Concrete Upstream Bugs/Gaps Found:**
   - `fire.argmax` on CUDA (`crates/fire-backend/src/dispatch_cuda_rocm/ops_router/core_norm_ce.rs:285-294`) falls back to host CPU (`1 cpu_fallback_op` per call). Native CUDA `fire.topk(logits, 1, dim=-1)[1]` achieves identical greedy tokens with `cpu_fallback_ops == 0`.
   - `galactus@b298b14` (`nanochat/engine.py:227,420`) calls `fire.cuda.cuda_graph`, whereas `fire@main` exports `fire.cuda.graph` (`gpu_async.cuda_graph`), silently disabling `CUDAGraph` on unmodified `galactus` without an alias shim.
   - Rust unit test `cuda::async_rt::tests::graph_capture_flag_tls_auto_install_and_ordinal_validation` SIGSEGVs on a live GPU host because `CudaStream::wait_event` (`async_rt.rs:289-297`) sends a mock `CUevent` handle into live `libcuda.so.1` `cuStreamWaitEvent` whenever ordinal 0 has an active live context.

## 2. Release Gates & Live CUDA `sm_70` Parity Verification

### 2.1 Rust Workspace & Official Release Gates

| Check | Result | Key Details |
|---|---|---|
| `cargo fmt --all -- --check` | **PASS** | 0 formatting diffs |
| `cargo clippy --workspace --all-targets -- -D warnings` | **PASS** | 0 warnings across 16 crates |
| `cargo test -p fire-backend --test module_hygiene` & `workspace_module_hygiene` | **PASS** | 80 CUDA / 80 ROCm kernels, all file size & naming invariants satisfied |
| `fire-backend --lib` (isolated `CUDA_VISIBLE_DEVICES='' FIRE_ALLOW_NO_IGPU=1`) | **327 passed, 0 failed** | See live-GPU `wait_event` SIGSEGV note above when `CUDA_VISIBLE_DEVICES=0` |
| `fire-tensor --lib` (`CUDA_VISIBLE_DEVICES='' -- --test-threads=1`) | **315 passed, 0 failed** | 1 global mock-counter race (`sigmoid_gated_add`) when run parallel on 88 cores |
| `scripts/release_smoke.py` (clean `/tmp/fire_venv`, zero third-party deps) | **PASS** | Verified RECORD hash, `loss=14.0`, `grad=[2.0, 4.0, 6.0]`, Safetensors roundtrip |
| `scripts/release_gpu.py --expect-gpu V100 --expect-cuda 12` | **PASS** | `sm=[7,0]`, `bf16_supported=false`, `nvrtc=12.6`, `cublas=12.6.4`, `cpu_fallback_ops=0` everywhere, `training_plan hits=10 misses=0` |
| `scripts/release_recovery.py --device cuda --steps 5000` | **PASS** | `2500/2500` bit-exact resume losses, `cuda_ops=85001/42500`, `cpu_fallback_ops=0` |

### 2.2 Standalone CUDA `sm_70` Decode/Sampling Parity & `galactus` Verification

| Probe (`FP16` & `FP32` vs FP32 NumPy / `GPT.generate`) | Cases | Min Cosine Sim | `cpu_fallback_ops` | Notes |
|---|---:|---:|---:|---|
| `F.qk_rope_rms_norm(..., cache_seqlens=...)` | 48 | **1.000000** | **0** | Non-uniform `[0, 17, 128, 511]`, MHA `6/6` & GQA `6/2`, `2D/3D/4D` cos/sin, `conj` |
| `F.flash_attn_with_kvcache` | 136 | **1.000000** | **0** | Prefill `T_q=128`, chunk `T_q=16`, Split-K `T_q=1` (`B=1..32`, `pos=128,511,1535`), causal & `win=128`, `max_abs=4.70e-04` |
| Zero-copy strided `F.scaled_dot_product_attention` | 24 | **1.000000** | **0** | Non-contiguous `(B, T_max, H, D).transpose(1, 2)` decode views, MHA & GQA |
| Native CUDA `topk` + `gather` + `multinomial` | 32 + 48 | Exact | **0** | `vocab=32768`, `k=1,50,200,600`, `replacement=True/False`, deterministic seed replay |
| Auto inference weight cache (`linear_fp32_grad` & `qkv_linear_fp32_grad`) | 4 sub-checks | **1.000000** | **0** | `cuda_ops` `2->1` / `4->2` on hit; bit-exact `CUDAGraph` pin across `empty_cache()` + baits; `add_`/`copy_` eviction; `enable_grad()` purge |
| `galactus` `pytest tests/test_engine.py` (`b298b14`) | 11 | Exact | N/A | All 11 unit tests passed in `0.42 s` (after `pip install rustbpe`) |
| `galactus` live V100 `d12` `Engine.generate_batch` vs `GPT.generate` | 2 prompts × (`B=1`, `B=4`) | **100% token-exact** | **0** (with `topk(1)`) | Prompt 1 warmup->capture->30 replays, Prompt 2 31 direct replays; `smear` + `SSSL` active; `32` fallbacks if `fire.argmax` used |

Cross-framework numerical parity between Fire and PyTorch `torch.compile` on the shared `d12` checkpoint (`/tmp/v100_bench_assets/d12_weights.safetensors`, `Suite A B=4`):
- **Prefill last-token logits (`[4, 32768]`):** `cos = 0.9999999`, `max_abs = 1.9187e-03`, `top1_match = 1.000`
- **Decode step-0 logits (`[4, 32768]`):** `cos = 0.9999999`, `max_abs = 1.9171e-03`, `top1_match = 1.000`

## 3. Head-to-Head Benchmark Methodology & Dual PyTorch Baselines

Because `karpathy/nanochat@92d63d4` uses `cache_seqlens[0].item()` and dynamic `:end_pos` slicing inside `flash_attn_with_kvcache` (which triggers Dynamo recompilation limits under `torch.compile(dynamic=False)`), we benchmarked Fire against **two complementary `PyTorch 2.7.1+cu126 + torch.compile(dynamic=False)` baselines**:
1. **`static_fullgraph` (0 Dynamo graph breaks, 2 compiled frames):** Static-shape FP16 model using `index_copy_` into `(B, seq_len, H, D)` KV buffers, device `index_select` RoPE, and a static boolean causal/window `attn_mask` `(1, 1, T, seq_len)` over `F.scaled_dot_product_attention`. Fastest PyTorch baseline for `Suite A` and small batches (`B=1, 4`), but on Volta `sm_70` the boolean mask routes `SDPA` to `math_sdp` across all `seq_len=2048` slots at `B >= 16`. *(Note: FP32 master weights were freed after casting to FP16 in this wrapper, giving PyTorch an intentionally lighter weight VRAM baseline.)*
2. **`upstream_sliced` (12 Dynamo graph breaks, 30 compiled frames):** Literal `karpathy/nanochat@92d63d4` `GPT` + `KVCache` (preserving FP32 master weights) with `@torch.compiler.disable` isolating only `flash_attn_with_kvcache` and `_rotary_slice`, allowing PyTorch's fast `:end_pos` sliced SDPA without `attn_mask` thrashing. Fastest PyTorch baseline for `Suite B` `B >= 16` (`2,823.7 tok/s` at `B=64`) and small VRAM (`6,547.4 MiB`), at the cost of a ~`21–24 ms` per-token graph-break floor at low `B`.

Every `(framework, suite, mode, B)` measurement ran in a **fresh child OS process** (`CUDA_VISIBLE_DEVICES=0`, EOS disabled so all steps complete, GPU-resident `[B, 1]` next-token loop, `cuda.synchronize()` only around complete prefill, TTFT, and decode+sampling loops). **Fire ran with zero `FIRE_*` env vars** (`torch_absent=True`).

## 4. Full Benchmark Results

### 4.1 Suite A — Historical Baseline (`seq_len=512`, `prompt=128`, `decode=32`, Greedy `T=0.0`, 5 reps)

| `B` | Fire Decode (`tok/s`) | Fire TPOT (`ms`) | Best PyTorch (`tok/s`, variant) | PyTorch TPOT (`ms`) | Fire Speedup | Fire Prefill (`ms`) | Best PT Prefill (`ms`) | Fire Warmup (`s`) | Best PT Warmup (`s`) | Fire MBU (W / Eff %) | Fire VRAM Act / Res (`MiB`) | Best PT VRAM Act (`MiB`) | Fire / PT RSS (`MiB`) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| **1** | **482.9** | 2.071 | 227.4 (`static_fullgraph`) | 4.398 | **2.12x** | 14.11 | 4.71 | 0.143 | 33.38 | 11.81% / 12.08% | 1,363.1 / 1,496.7 | 1,734.3 | 2,232 / 2,872 |
| **4** | **1,573.4** | 2.542 | 769.8 (`static_fullgraph`) | 5.196 | **2.04x** | 13.46 | 7.51 | 0.159 | 9.30 | 9.62% / 10.48% | 1,542.5 / 1,709.4 | 1,948.0 | 2,233 / 2,871 |
| **16** | **4,440.6** | 3.603 | 1,029.3 (`static_fullgraph`) | 15.545 | **4.31x** | 27.27 | 23.40 | 0.153 | 45.76 | 6.79% / 9.21% | 2,260.3 / 2,352.4 | 2,795.6 | 2,233 / 2,871 |

### 4.2 Suite B (Greedy) — Long-Context Decode (`seq_len=2048`, `prompt=512`, `decode=128`, `T=0.0`, 3 reps)

| `B` | Fire Decode (`tok/s`) | Fire TPOT (`ms`) | Best PyTorch (`tok/s`, variant) | PyTorch TPOT (`ms`) | Fire Speedup | Fire Prefill (`ms`) | Best PT Prefill (`ms`) | Fire Warmup (`s`) | Best PT Warmup (`s`) | Fire MBU (W / Eff %) | Fire VRAM Act / Res (`MiB`) | Best PT VRAM Act (`MiB`) | Fire / PT RSS (`MiB`) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| **1** | **423.8** | 2.360 | 156.5 (`static_fullgraph`) | 6.388 | **2.71x** | 16.39 | 9.36 | 0.142 | 32.63 | 10.37% / 11.29% | 1,545.9 / 1,711.4 | 1,956.2 | 2,233 / 2,860 |
| **4** | **994.4** | 4.022 | 224.4 (`static_fullgraph`) | 17.822 | **4.43x** | 56.84 | 27.69 | 0.189 | 43.47 | 6.08% / 8.24% | 2,262.5 / 2,349.3 | 2,801.4 | 2,233 / 2,861 |
| **16** | **1,895.1** | 8.443 | 672.1 (`upstream_sliced`) | 23.806 | **2.82x** | 211.53 | 39.41 | 0.340 | 12.53 | 2.90% / 7.01% | 5,129.1 / 5,129.1 | 2,465.8 | 2,232 / 2,862 |
| **32** | **3,678.5** | 8.699 | 1,481.3 (`upstream_sliced`) | 21.602 | **2.48x** | 430.63 | 72.77 | 0.558 | 14.02 | 2.81% / 10.78% | 8,951.2 / 8,951.2 | 3,826.3 | 2,233 / 2,863 |
| **64** | **6,161.5** | 10.387 | 2,823.7 (`upstream_sliced`) | 22.665 | **2.18x** | 882.54 | 139.72 | 1.037 | 14.74 | 2.36% / 15.71% | 16,595.4 / 16,595.4 | 6,547.4 | 2,233 / 2,863 |

### 4.3 Suite B (Top-K=50) — Long-Context Decode + Sampling (`seq_len=2048`, `prompt=512`, `decode=128`, `T=0.8, k=50`, 3 reps)

| `B` | Fire Decode (`tok/s`) | Fire TPOT (`ms`) | Best PyTorch (`tok/s`, variant) | PyTorch TPOT (`ms`) | Fire Speedup | Fire Prefill (`ms`) | Best PT Prefill (`ms`) | Fire Warmup (`s`) | Best PT Warmup (`s`) | Fire MBU (W / Eff %) | Fire VRAM Act / Res (`MiB`) | Best PT VRAM Act (`MiB`) | Fire / PT RSS (`MiB`) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| **1** | **388.2** | 2.576 | 153.3 (`static_fullgraph`) | 6.521 | **2.53x** | 16.44 | 9.22 | 0.149 | 5.96 | 9.50% / 10.34% | 1,545.9 / 1,711.4 | 1,956.2 | 2,232 / 2,860 |
| **4** | **951.2** | 4.205 | 234.5 (`static_fullgraph`) | 17.058 | **4.06x** | 56.91 | 27.76 | 0.190 | 4.54 | 5.82% / 7.88% | 2,262.5 / 2,349.3 | 2,801.4 | 2,232 / 2,861 |
| **16** | **1,886.7** | 8.480 | 566.3 (`upstream_sliced`) | 28.254 | **3.33x** | 209.50 | 53.43 | 0.352 | 7.45 | 2.89% / 6.97% | 5,129.1 / 5,129.1 | 2,465.8 | 2,232 / 2,863 |
| **32** | **3,591.8** | 8.909 | 1,177.8 (`upstream_sliced`) | 27.169 | **3.05x** | 435.19 | 91.20 | 0.582 | 7.63 | 2.75% / 10.53% | 8,951.2 / 8,951.2 | 3,826.3 | 2,231 / 2,863 |
| **64** | **6,009.4** | 10.650 | 1,965.0 (`upstream_sliced`) | 32.571 | **3.06x** | 887.21 | 184.56 | 1.045 | 7.80 | 2.30% / 15.32% | 16,595.4 / 16,595.4 | 6,547.4 | 2,232 / 2,863 |

### 4.4 Full Comparison Against Both PyTorch `torch.compile` Variants (`Suite B`)

| Mode | `B` | Fire (`tok/s`) | PyTorch `static_fullgraph` (`tok/s`, VRAM `MiB`) | PyTorch `upstream_sliced` (`tok/s`, VRAM `MiB`) | Speedup vs `static` | Speedup vs `upstream` |
|---|---:|---:|---|---|---:|---:|
| `greedy` | 1 | **423.8** | 156.5 (1,956 MiB) | 46.5 (1,231 MiB) | **2.71x** | **9.11x** |
| `greedy` | 4 | **994.4** | 224.4 (2,801 MiB) | 168.8 (1,461 MiB) | **4.43x** | **5.89x** |
| `greedy` | 16 | **1,895.1** | 268.9 (6,189 MiB) | 672.1 (2,466 MiB) | **7.05x** | **2.82x** |
| `greedy` | 32 | **3,678.5** | 282.4 (10,705 MiB) | 1,481.3 (3,826 MiB) | **13.03x** | **2.48x** |
| `greedy` | 64 | **6,161.5** | 283.6 (19,737 MiB) | 2,823.7 (6,547 MiB) | **21.73x** | **2.18x** |
| `topk50` | 1 | **388.2** | 153.3 (1,956 MiB) | 42.1 (1,231 MiB) | **2.53x** | **9.22x** |
| `topk50` | 4 | **951.2** | 234.5 (2,801 MiB) | 167.8 (1,461 MiB) | **4.06x** | **5.67x** |
| `topk50` | 16 | **1,886.7** | 274.7 (6,189 MiB) | 566.3 (2,466 MiB) | **6.87x** | **3.33x** |
| `topk50` | 32 | **3,591.8** | 282.0 (10,705 MiB) | 1,177.8 (3,826 MiB) | **12.74x** | **3.05x** |
| `topk50` | 64 | **6,009.4** | 283.4 (19,737 MiB) | 1,965.0 (6,547 MiB) | **21.20x** | **3.06x** |

**MBU Calculation Note:** NanoChat `d12` has `286,261,730` total parameters, of which `110,100,936` (`210.00 MiB` in FP16) are dense matmul/gate weights read every decode step while `176,160,768` (`wte` + 6 `value_embeds`) are sparse embedding lookup tables reading only `B` rows per step. `MBU (W)` divides `210.00 MiB` by `TPOT * 900 GB/s`; `MBU (Eff)` adds the average per-step KV-cache R/W bytes across all 12 `SSSL` layers (`18.60 MiB` at `B=1` up to `1,190.53 MiB` at `B=64` in Suite B). At `B=64`, Fire reaches **`15.71%` effective HBM2 bandwidth utilization (`141.4 GB/s` sustained)** across decode + sampling.

## 5. Diagnostics & Component Micro-Profile on V100 (`sm_70`)

### 5.1 Fire `CUDAGraph` & `argmax` Diagnostics (`Suite A`, Greedy)

| Variant | `B` | TPOT (`ms`) | Throughput (`tok/s`) | `cpu_fallback_ops` | Impact |
|---|---:|---:|---:|---:|---|
| Fire `CUDAGraph` + native `topk(1)` | 1 | **2.071** | **482.9** | **0** | Baseline (`6.79x` over eager) |
| Fire ungraphed eager + `topk(1)` | 1 | 14.055 | 71.1 | 0 | `5,280` kernel launches per 32 steps |
| Fire `CUDAGraph` + `fire.argmax` (host fallback) | 1 | 2.039 | 490.3 | **32** | Violates `cpu_fallback_ops == 0`; D2H copy scales poorly with `B` |
| Fire `CUDAGraph` + native `topk(1)` | 16 | **3.603** | **4,440.6** | **0** | Baseline (`3.84x` over eager) |
| Fire ungraphed eager + `topk(1)` | 16 | 13.825 | 1,157.3 | 0 | Host launch-bound |

### 5.2 Per-Component Synchronized Kernel Breakdown (`batched_mean_ms` over 60 iters, `FP16`)

| Component / Kernel | `B=1` (`ms`) | `B=4` (`ms`) | `B=16` (`ms`) | `B=32` (`ms`) | `B=64` (`ms`) | `cpu_fallback_ops` |
|---|---:|---:|---:|---:|---:|---:|
| `qk_rope_rms_norm_pos` (`T_q=1`, `D=128`) | 0.1377 | 0.1527 | 0.1380 | 0.1376 | 0.1475 | 0 |
| `flash_attn_with_kvcache` Split-K (`ctx=512`, causal) | 0.1122 | 0.1315 | 0.5145 | 0.5360 | 0.6175 | 0 |
| `flash_attn_with_kvcache` Split-K (`ctx=1536`, `win=512` `S`-layer) | 0.1121 | 0.1308 | 0.5142 | 0.5324 | 0.6169 | 0 |
| `flash_attn_with_kvcache` Split-K (`ctx=1536`, causal `L`-layer) | 0.1191 | 0.5032 | 1.5056 | 1.5613 | 1.8373 | 0 |
| `qkv_linear_fp32_grad` (`768 -> 3x768`, cached hit) | 0.0984 | 0.0942 | 0.0943 | 0.0942 | 0.0955 | 0 |
| `linear_fp32_grad` (`c_proj 768->768`, cached hit) | 0.0529 | 0.0564 | 0.0558 | 0.0525 | 0.0529 | 0 |
| `linear_fp32_grad` (`c_fc 768->3072`, cached hit) | 0.0482 | 0.0526 | 0.0523 | 0.0893 | 0.0550 | 0 |
| `linear_fp32_grad` (`mlp_proj 3072->768, fp32_out`, hit) | 0.0508 | 0.0562 | 0.0559 | 0.0571 | 0.0572 | 0 |
| `linear_fp32_grad` (`lm_head 768->32768`, cached hit) | 0.0745 | 0.0766 | 0.0801 | 0.0871 | 0.1454 | 0 |
| `residual_rms_norm` (`768`) | 0.0454 | 0.0459 | 0.0452 | 0.0448 | 0.0453 | 0 |
| `mix_rms_norm` (`768`) | 0.0566 | 0.0571 | 0.0566 | 0.0568 | 0.0562 | 0 |
| `scaled_relu2` (`3072`) | 0.0130 | 0.0128 | 0.0128 | 0.0127 | 0.0127 | 0 |
| `mlp_residual4` (`768`) | 0.0343 | 0.0346 | 0.0339 | 0.0340 | 0.0342 | 0 |
| `logit_softcap` (`32768, cap=15`) | 0.0135 | 0.0135 | 0.0138 | 0.0138 | 0.0221 | 0 |
| `fire.topk(logits, 1)` (native CUDA greedy) | 0.2530 | 0.2332 | 0.2649 | 0.2695 | 0.3707 | 0 |
| `fire.argmax(logits)` (CPU fallback!) | 0.1194 | 0.4109 | 1.4795 | 3.0430 | 5.7940 | **60** |
| `topk(50)+softmax+multinomial+gather` | 0.3365 | 0.3722 | 0.3859 | 0.4115 | 0.5428 | 0 |

Prefill kernel (`fire_cuda_kv_prefill_fwd` on `sm_70`, 10 iters per layer):
- `kv_prefill_t128_causal`: `B=1` **0.1143 ms/layer** (`1.37 ms` ×12) · `B=4` **0.2848 ms/layer** (`3.42 ms` ×12) · `B=16` **1.2462 ms/layer** (`14.95 ms` ×12)
- `kv_prefill_t512_causal`: `B=1` **0.9472 ms/layer** (`11.37 ms` ×12) · `B=4` **3.7269 ms/layer** (`44.72 ms` ×12) · `B=16` **14.0489 ms/layer** (`168.59 ms` ×12)

This explains the prefill gap quantitatively: at `B=16, T_q=512`, `12 × 14.0489 ms = 168.59 ms` out of `211.53 ms` (`79.7%` of total prefill time) is spent inside `fire_cuda_kv_prefill_fwd` because Volta (`sm_70`) lacks `sm_75+` `ldmatrix`/`mma.m16n8k8` instructions and has no `wmma`-backed prefill kernel yet. Meanwhile, during `T_q=1` autoregressive decode, `CUDAGraph` replay compresses ~163 CUDA ops/step from `14.06 ms` (`B=1`) down to `2.07–2.36 ms`, and Split-K attention with `SSSL` sliding windows keeps `B=64, T=2048` TPOT at just **`10.39 ms` (`6,161.5 tok/s`)**.

## 6. Reproduction Commands

```bash
# 1. Build clean wheel and run V100 release gates (zero FIRE_* env vars, torch absent)
env -u FIRE_FFI_LIB -u PYTHONPATH -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 \
  /tmp/fire_venv/bin/python -I /tmp/fire_src/scripts/release_smoke.py
env -u FIRE_FFI_LIB -u PYTHONPATH -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 \
  /tmp/fire_venv/bin/python -I /tmp/fire_src/scripts/release_gpu.py --expect-gpu V100 --expect-cuda 12 --out /tmp/v100_gpu.json
env -u FIRE_FFI_LIB -u PYTHONPATH -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 \
  /tmp/fire_venv/bin/python -I /tmp/fire_src/scripts/release_recovery.py --device cuda --steps 5000

# 2. Live CUDA sm_70 decode parity & galactus tests
env -u FIRE_FFI_LIB -u PYTHONPATH -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 \
  /tmp/fire_venv/bin/python -I /tmp/verify_v100_decode_parity.py --out /tmp/v100_decode_parity.json
env -u FIRE_FFI_LIB -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/tmp/galactus \
  /tmp/fire_venv/bin/pytest /tmp/galactus/tests/test_engine.py -v

# 3. Head-to-head Suite A & B benchmarks and component micro-profile
/tmp/fire_venv/bin/python /tmp/prepare_v100_bench_assets.py
/tmp/fire_venv/bin/python -u /tmp/bench_v100_runner.py --out /tmp/v100_bench_sweep.json
/tmp/torch_venv/bin/python -u /tmp/bench_v100_pt_upstream.py --out /tmp/v100_pt_upstream.json
env -u FIRE_FFI_LIB -u PYTHONPATH -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 \
  /tmp/fire_venv/bin/python -I /tmp/profile_v100_components.py --out /tmp/v100_component_profile.json
```

## 7. Post-Benchmark Remediation Wave

All five issues surfaced during this V100 run were remediated immediately afterward across `Mesosfer-AI/fire` (`perf/v0.2.0-beta.6-v100-prefill-argmax-fixes`) and `PabloRaka/galactus` (`feat/fire-backend`):

1. **`fire.cuda.cuda_graph` SDK alias (`python/fire/device_backends.py` + `nanochat/engine.py`):** Exported `fire.cuda.cuda_graph` as a direct alias of `fire.cuda.graph` and updated `Engine` to accept either `fire.cuda.graph` or `fire.cuda.cuda_graph`, ensuring unmodified callers capture `CUDAGraph` out of the box without a shim.
2. **1-pass native CUDA `argmax` / `argmin` (`crates/fire-backend/src/cuda/ops_dispatch/argext.rs`, `crates/fire-backend/src/dispatch_cuda_rocm/ops_router/core_norm_ce.rs`, `crates/fire-backend/src/dispatch_ext/reduce_linalg.rs`):** Replaced host CPU fallback with a single-pass CUDA warp/block reduction kernel preserving lowest-index tie-breaking and first-`NaN` propagation so greedy `fire.argmax` / `fire.argmin` run natively on GPU with `cpu_fallback_ops == 0`.
3. **`t_q <= t_max` + Volta `P3` Tensor-Core prefill cascade (`crates/fire-backend/src/cuda/ops_dispatch/kv_decode_prefill.rs`, `kv_decode.rs`):** Extracted the prefill fast path, relaxed the `pos == 0` guard from `t_q == t_max` to `t_q <= t_max`, and cascaded Volta (`sm_70`) `pos == 0` prefills through the `P3` cuBLAS Tensor-Core attention path behind the `sm_75+` SRAM FlashAttention-2 kernel rather than dropping to scalar `fire_cuda_kv_prefill_fwd`.
4. **Last-token prefill logit slicing (`nanochat/gpt.py`, `nanochat/engine.py`):** Added backward-compatible `GPT.forward(..., last_logits_only=False)` slicing hidden states (`x` and `x_backout`) to `[:, -1:, :]` after all KV-cache layers populate and before final norm / `lm_head` / `logit_softcap`, eliminating `[B, T_prompt, 32768]` prefill logit materialization and zero-copy view retention across prefill→TTFT.
5. **Live-GPU `wait_event` & 88-core mock-counter test fixes (`crates/fire-backend/src/cuda/async_rt.rs`, `ops_dispatch/mock_runtime.rs`, `crates/fire-tensor/src/ops/unary/tests.rs`):** Prevented mock `CUevent` handles from invoking live `libcuda.so.1` `cuStreamWaitEvent` when ordinal 0 has an active live context, and isolated mock CUDA launch counts per thread to eliminate parallel test races on high-core-count CPUs.

> Updated post-remediation V100 prefill latency, native `argmax` throughput, and peak VRAM numbers are `unmeasured` pending a live V100 GPU rerun.
