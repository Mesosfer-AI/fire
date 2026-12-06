# Fire vs PyTorch — Code-Verified Gap Audit & Phased Per-Module Roadmap

> [!IMPORTANT]
> **Full + High-Priority + Medium-Priority + Advanced Research + Complementary Math & Discrete GPU PyTorch-to-Rust Migration (Waves 1–10) Completed & Verified (2026-12-06):**
> - All 10 migration waves (including Wave 7 High-Priority Groups 1–6, Wave 8 Medium-Priority & Domain Subsystems Groups 7–14, Wave 9 High-Value Advanced Research / LLM / Vision Groups 15–18, and Wave 10 Complementary Math, Special, Complex Linalg, MaskedTensor & Discrete GPU Groups 19–22) are implemented across **16 Cargo workspace crates** (`#![forbid(unsafe_code)]` outside `fire-alloc`/`fire-backend::{igpu,cuda,rocm}`/`fire-ffi`, zero proc-macros, offline-capable, zero new external Cargo dependencies), **13 dtypes**, **608 C-ABI FFI symbols** (`+41` in Wave 10), **60 modular Python SDK files** (each strictly `< 450` lines, max `tensor.py` 446), and **38 standalone CUDA NVRTC + 38 standalone ROCm HIPRTC discrete GPU kernels**.
> - Verified **100% PASS** across `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings across all 16 crates), **579/579 Rust unit/integration tests across 37 suites** (including all 5 live OpenCL iGPU zero-fallback gates `full`, `hp`, `med`, `adv`, and `comp` with `cpu_fallback_ops == 0` on Intel UHD OpenCL 3.0 NEO, plus 5/5 stress runs on `complementary_math_pytorch_parity`), **87/87 Python parity/regression tests** (`608/608` bidirectional FFI symbol parity), **446/446 frozen SHA-256 baseline verify** (`38/38` foundation + `57/57` full + `77/77` high-priority + `102/102` medium-subsystems + `81/81` advanced-research + `91/91` complementary-math), **480/480 concurrent live-compare** (`--concurrency 4` vs live PyTorch 2.14.1 across all 7 suites), and **3/3 unanimous fresh-memory auditor PASS (`0` Critical, `0` Major, `0` Minor)**.
> - Apples-to-apples benchmark updates (`.github/workflows/benchmark.yml` and `scripts/benchmark_pytorch_vs_fire.py`) remain intentionally scheduled for the dedicated post-migration optimization & benchmarking phase per user instruction.

---

## 1. Completed Workspace Inventory (Waves 1–10 Delivered)

| Wave | Scope & Target Crates | Status | Verified Exit Evidence |
| --- | --- | --- | --- |
| **Wave 1** | Core Tensor Algebra, Indexing, Stateful `Generator`, Python `__getitem__`/`__setitem__` & scalar dunders (`fire-types`, `fire-tensor`, `fire-ffi`, `python/fire`) | **DONE** | `7/7` Rust + `9/9` Python + `34/34` live-compare PASS |
| **Wave 2** | Thread-Local `CpuSlabPool`, Math/Linalg/Conv/Pool, Native OpenCL `F32`/`F16`/`BF16` Zero-Fallback Kernels (`fire-alloc`, `fire-backend`) | **DONE** | `full_igpu_zero_fallback_gate` `cpu_fallback_ops == 0` on Intel UHD NEO; IEEE-754 F16 subnormal RNE bit-exact |
| **Wave 3** | Tiled `O(T)` GQA/Window SDPA Backward, Fused Norms/CE/Linear-CE, `autograd::grad`, `retain_graph` + cascading GC, `InferenceMode`, Multi-Output `checkpoint`, `F64` `gradcheck` (`fire-tensor`, `fire-backend`) | **DONE** | `gradcheck` PASS across all differentiable ops; `53/53` Rust tests PASS |
| **Wave 4** | Full `Module` Lifecycle (`state_dict`, `buffers`, `train`/`eval`, `to_device_dtype`, containers, `nn::init`), `RoPE`, GQA/QK-Norm/Sliding-Window `CausalSelfAttention`, `KVCache`, `SwiGLU`, `Conv1d`/`Conv2d`, `BatchNorm2d`/`GroupNorm`, `GPT`, Device-Resident `AdamW`/`AdamW8bit`/`Sgd`/`Muon`/`clip_grad_norm_`/Schedulers (`fire-nn`, `fire-optim`, `fire-ffi`, `python/fire`) | **DONE** | End-to-end GPT forward/backward/step/checkpoint/KV-cache generation + `Muon` exact PyTorch 2.14.1 parity |
| **Wave 5** | Proxy Tracer (`trace_fn` / `@fire.compile`), Expanded `IrOp`s, Symbolic Dims (`SymDim`), Matmul Epilogue Fusion, Joint Forward-Backward `CompiledTrainingGraph` (AOT Autograd + static liveness), `autocast(BF16/F16)` & Dynamic `GradScaler` (`fire-compile`, `fire-tensor`, `fire-ffi`, `python/fire`) | **DONE** | `CompiledTrainingGraph` matches eager autograd (incl. F16 subnormals/±Inf & mixed dtypes); `autocast` + `GradScaler` parity verified |
| **Wave 6** | Native Rust `fire-data` (`Dataset`, `TensorDataset`, `SequentialSampler`/`RandomSampler`, `BatchSampler`, multi-worker deterministic `DataLoader`, zero-GIL `TokenBatchLoader`), Runtime Dynamic `CUDA` Driver Discovery (`nvcuda`/`libcuda` via `libloading`) | **DONE** | `7/7` `fire-data` + `5/5` `cuda` tests PASS; apples-to-apples benchmark phase queued next |
| **Wave 7 (High-Priority Groups 1–6)** | Essential Tensor Ops (`cumsum`, zero-safe `cumprod`, `roll`, `flip`, `repeat`/`tile`, `unbind`, `movedim`/`swapaxes`, `diag`, zero-copy `diagonal`, `trace`, general `einsum`, 14 unary math ops, `atan2`, `fmod`, `remainder`, `lerp`, `nan_to_num`, `one_hot`, `nonzero`, `unique`, `bincount`, `scatter`/`scatter_add`/`take_along_dim`, `index_add`/`copy`/`fill`, multi-tensor `adv_index`/`adv_index_put`), Higher-Order Autograd (`create_graph=True`, hooks, `Module` hooks, true multi-output `autograd.Function`), Zero-Copy `DLPack` v0.8/v1.0+ & `NumPy` (with end-to-end read-only enforcement), Bit-Exact `FP8` (`F8E4M3Fn`/`F8E5M2`, `scaled_mm`, `Float8Linear`, `finfo`/`iinfo`), Runtime-Loaded `CUDA` (NVRTC PTX + atomic `.fire_cache/cuda/`, cuBLAS, `CudaSlabPool`) & `ROCm` discovery, 12th crate `fire-distributed` (`InProc`/`Tcp` ring & star collectives, `WorkHandle`, `DDP`, ZeRO-2 `DistributedMuonAdamW`), and Atomic Multi-Tensor `_foreach_*` Ops (`fire-types`, `fire-alloc`, `fire-backend`, `fire-tensor`, `fire-nn`, `fire-distributed`, `fire-ffi`, `fire-cli`, `python/fire`) | **DONE** | `184/184` Rust (incl. `hp_igpu_zero_fallback_gate` `cpu_fallback_ops == 0`, 5/5 stress runs) + `45/45` Python (326/326 FFI parity, 22 files `< 450` lines) + `172/172` frozen SHA-256 `verify` + `206/206` concurrent `live-compare` + **3/3 unanimous fresh-memory auditor PASS** |
| **Wave 8 (Medium-Priority & Domain Subsystems Groups 7–14)** | Extended `nn` Losses (10: `mse`, `l1`, `smooth_l1`, `huber`, `bce_with_logits`, `bce`, `nll`, `kl_div`, `cosine_embedding`, `ctc`), Activations (13: `leaky_relu`, `elu`, `selu`, `celu`, `mish`, `hardswish`, `hardsigmoid`, `hardtanh`, `softplus`, `softsign`, `logsigmoid`, `prelu`, `glu`), 4-Mode Padding (`constant`/`reflect`/`replicate`/`circular`), Spatial Vision (`Conv3d`, `ConvTranspose1d/2d/3d`, `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, 5-mode `interpolate`/`Upsample`, `Unfold`/`Fold`, `PixelShuffle`/`Unshuffle`, `BatchNorm1d`, `InstanceNorm1d/2d`, `EmbeddingBag`), `RNN`/`LSTM`/`GRU`, `MultiheadAttention`/`Transformer*`, `weight_norm`/`spectral_norm`; Extended Optimizers (`Adam`, `RMSprop`, `Adagrad`, `Adadelta`, `NAdam`, `RAdam`, `Adafactor`, `LBFGS`, `AveragedModel` SWA/EMA) & 6 LR Schedulers (`OneCycleLR`, `ReduceLROnPlateau`, `ExponentialLR`, `PolynomialLR`, `MultiStepLR`, `LambdaLR`, `clip_grad_value_`); Full `fire.linalg` (20 ops + analytical backwards); Expanded `fire-compile` (+22 `IrOp`s, `IrPadMode`, CNN & control-flow Joint AOT Autograd); 13th crate `fire-distributions` (11 distributions, `gumbel_softmax`, analytical `kl_divergence`); `Complex64`/`Complex128` + full `fire.fft` + windows + `stft`/`istft` + Wirtinger autograd + OpenCL Stockham/Bluestein iGPU; 14th crate `fire-sparse` (`COO`/`CSR`, native OpenCL CSR `spmm`/`sparse_addmm`, `NestedTensor` + `varlen_sdpa`); 15th crate `fire-export` (`ProfileSession`/Chrome Trace JSON, dynamic-shape `ExportedProgram`, zero-dep Protobuf Opset-18 ONNX `ModelProto`) | **DONE** | `364/364` Rust (incl. `med_igpu_zero_fallback_gate` `219` iGPU ops, `cpu_fallback_ops == 0`, 5/5 stress runs) + `58/58` Python (`496/496` FFI parity, 38 files `< 450` lines) + `274/274` frozen SHA-256 `verify` + `308/308` concurrent `live-compare` + **3/3 unanimous fresh-memory auditor PASS (`0` Critical, `0` Major)** |
| **Wave 9 (High-Value Advanced Research / LLM / Vision Groups 15–18)** | 16th crate `fire-func` (`#![forbid(unsafe_code)]`, 0 external deps: `DualTensor`, `jvp`, `vjp`, `grad`, `grad_and_value`, composable `vmap`/`BatchedTensor`, `vmap_grad`, `jacrev`, `jacfwd`, `hessian`/`hessian_rev`, stateless `functional_call`, `stack_module_state`); Low-Bit Quantization, PTQ/QAT & PEFT (packed `U8` groupwise `Int4Linear` & QLoRA `Nf4Linear` + optional `U8` double quantization on CPU + OpenCL iGPU `cpu_fallback_ops == 0`, `fake_quantize_per_tensor/channel_affine`, `MinMax`/`MovingAverageMinMax`/`PerChannelMinMax`/`Histogram` observers, `FakeQuantize`, `DynamicQuantizedLinear`, `LoRALinear` + `merge`/`unmerge`, `DoRALinear`); Large-Scale Distributed (`FSDP` ZeRO-3 `FullShard` with real 0-byte `Device::Meta` storage release via `Tensor::release_to_meta_`/`materialize_from_` & ZeRO-2 `ShardGradOp`, 1D/2D `DeviceMesh`, `Placement`, `DTensor`, 6 differentiable TP/SP collectives, `ColwiseParallelLinear`, `RowwiseParallelLinear`, `SequenceParallelRMSNorm`/`LayerNorm`, `PipelineStage` + `ScheduleGPipe`/`Schedule1F1B`, cross-rank `SyncBatchNorm`, sharded Safetensors distributed checkpointing `save`/`load`/`consolidate`); Differentiable Spatial Warping, Metric/NLL Losses, 1D/3D Pool/Unpool & `nn.utils.{rnn,prune}` (4D/5D `affine_grid` & `grid_sample` fwd+`grad_input`+`grad_grid` on CPU + OpenCL iGPU `cpu_fallback_ops == 0`, `cosine_similarity`, `pairwise_distance`, `triplet_margin_loss`, `margin_ranking_loss`, `hinge_embedding_loss`, `poisson_nll_loss`, `gaussian_nll_loss`, 1D/3D pooling & `max_unpool2d`, 28 `nn` modules incl. `BatchNorm3d`/`InstanceNorm3d`/`LocalResponseNorm`/`ChannelShuffle`/`Dropout1d..3d`/`AlphaDropout`/`Bilinear`/`Flatten`/`Unflatten`/`Identity`, `PackedSequence` + packed RNN/LSTM/GRU, `nn.utils.prune`) | **DONE** | `475/475` Rust across 36 suites (incl. all 4 iGPU zero-fallback gates `cpu_fallback_ops == 0`) + `78/78` Python (`567/567` FFI parity, 53 files `< 450` lines max 446) + `355/355` frozen SHA-256 `verify` + `389/389` concurrent `live-compare` (`--concurrency 4`) + **3/3 unanimous fresh-memory auditor PASS (`0` Critical, `0` Major)** |
| **Wave 10 (Complementary Math, Special, Complex Linalg, MaskedTensor & Discrete GPU Groups 19–22)** | `fire.special` & `fire.signal.windows` (30+ special ops: `xlogy`, `xlog1py`, `entr`, `logit`, `expit`, `exp2`, `erfcx`, `ndtr`, `log_ndtr`, `gammainc`/`gammaincc` with Temme uniform asymptotic expansion, `polygamma`, `multigammaln`, Bessel `i0`/`i0e`/`i1`/`i1e`/`bessel_j0`/`j1`/`y0`/`y1`, 6 orthogonal polynomials `chebyshev_t/u`, `hermite_h/he`, `laguerre_l`, `legendre_p`, `sinc`, `zeta` with `ZetaBackward` wrt `q`, plus `kaiser`/`kaiser_window`/`gaussian`/`cosine`/`exponential` windows on CPU `f64` + OpenCL iGPU `cpu_fallback_ops == 0`); Complementary Tensor & Algebra (`cdist` fwd+bwd, `tensordot`, FLOP/memory-optimal greedy `einsum` contraction path optimizer + `einsum_path`, exact int/float `searchsorted`/`bucketize`, `histc`/`histogram`, `isin`, `meshgrid`, `cartesian_prod`, `block_diag`, `vander`, `cummax`/`cummin`, `logcumsumexp`, wrapping integer + float `diff`, `trapezoid`/`cumulative_trapezoid`, `hypot`, `copysign`, `nextafter` incl. FP8, `heaviside`, `frexp`/`ldexp`, `gcd`/`lcm`, category-promoted integer & bool bitwise ops `&`/`\|`/`^`/`~`/`<<`/`>>`, `hstack`/`vstack`/`row_stack`/`dstack`/`column_stack`, `tensor_split`, `rot90`, `broadcast_tensors` on CPU + OpenCL iGPU `cpu_fallback_ops == 0`); Complex `fire.linalg`, General Non-Symmetric `eig`/`eigvals` & `fire.masked` (pure-Rust `#![forbid(unsafe_code)]` Francis/Wilkinson QR `eig`/`eigvals`, complex `matmul`, full `Complex64`/`Complex128` `cholesky`/`lu`/`lu_factor`/`lu_solve`/`solve`/`solve_triangular`/`inv`/`inv_ex`/`pinv`/`qr` real-diagonal gauge/`svd`/`svdvals`/`eigh`/`eigvalsh`/`det`/`slogdet`/`matrix_norm`/`cond`/`lstsq` with Wirtinger autograd, plus `MaskedTensor` & 17 NaN-isolated differentiable `fire.masked.*` ops); Full Discrete GPU Coverage (**38** standalone NVRTC CUDA C++ kernels + single canonical `CudaContext` registry; full dynamic `libloading` ROCm HIP runtime, HIPRTC + 2-tier `.fire_cache/rocm/` HSACO cache, optional hipBLAS, `RocmSlabPool`/`RocmBuffer`, **38** standalone HIP C++ kernels, `StorageBuffer::Rocm`, graceful `BackendUnavailable` when drivers are absent) | **DONE** | `579/579` Rust across 37 suites (incl. all 5 iGPU zero-fallback gates `cpu_fallback_ops == 0`, 5/5 stress runs) + `87/87` Python (`608/608` FFI parity, 60 files `< 450` lines max 446) + `446/446` frozen SHA-256 `verify` + `480/480` concurrent `live-compare` (`--concurrency 4`) + **3/3 unanimous fresh-memory auditor PASS (`0` Critical, `0` Major, `0` Minor)** |

### 1.1 Intentionally Excluded PyTorch Surfaces (Category C — YAGNI / Deprecated)

- **`torch.jit` / TorchScript, `torch.legacy`, `torch.package`, `torch.rpc`:** Deprecated upstream or superseded in Fire by `@fire.compile` (`fire-compile`, AOT autograd tracing) and `fire.export` / `fire.onnx` (`fire-export`).
- **Non-target proprietary hardware backends (`mps`, `mtia`, `xpu`):** Out of scope for Fire's Linux/Windows CPU + OpenCL iGPU + discrete CUDA/ROCm target matrix.

---

## 2. Original Gap Audit & Wave Design Reference (Archived for Provenance)

Fire initially started from a 10-crate vertical foundation slice (~14,000 LoC Rust, ~1,500 LoC Python, 38/38 Golden Oracle parity) and systematically closed every gap below across Waves 1–6 against `../pytorch/` (2.14.1) and `../nanochat/nanochat/gpt.py`.

| Layer | Fire Crate(s) | Current LoC | Status | Primary Blocking Gaps |
| --- | --- | ---: | --- | --- |
| **0–1: Allocator & Types** | `fire-types`, `fire-alloc` | ~1,200 | Partial | Missing `I64`/`F64`, `-1` shape inference, stateful `Generator`, thread-local slab caches, zero-copy unified-memory iGPU mapping |
| **2: Tensor Views & Python SDK** | `fire-tensor` (views/factories), `fire-ffi`, `python/fire` | ~2,700 | Partial | Missing `unsqueeze`/`squeeze`/`cat`/`stack`/`slice`/`select`, `where`/`masked_fill`/`gather`/`scatter_add`/`topk`, `Bool` compare ops, Python `__getitem__`/`__setitem__`, scalar dunders, DLPack/buffer zero-copy |
| **3–4: Dispatcher & Kernels** | `fire-backend` (`cpu`, `igpu`, `meta`) | ~5,500 | Partial | 5 major iGPU host-CPU fallbacks (`LayerNorm`, `CrossEntropy`, `CrossEntropyBackward`, `SDPA`, `Embedding`); F16/BF16 fall back to CPU on iGPU; missing `Sin`/`Cos`/`Pow`/`Clamp`/`Outer`, multi-axis reductions, N-D matmul (`rank >= 4`), AVX2 SIMD & OpenCL subgroup GEMM; `Cuda`/`Rocm` stubs |
| **5: Autograd & Backward Ops** | `fire-tensor` (`autograd`, `ops/*`, `checkpoint`) | ~1,400 | Partial | `SdpaBackward` materializes `O(B*H*T^2)` matrices + host mask; `EmbeddingBackward` runs on host CPU `Vec<f32>`; decomposed norm backward; `cross_entropy` lacks `ignore_index`/`reduction`/`label_smoothing`; missing `autograd::grad`, `retain_graph`, `InferenceMode`, `gradcheck` |
| **6: Graph Compiler & Liveness** | `fire-compile` | ~1,100 | Minimal | Manual `GraphBuilder` (6 static forward `IrOp`s only); no proxy tracing (`@fire.compile`), no AOT Autograd training compilation, no symbolic dims (`SymDim`), no matmul epilogue fusion |
| **7–9: `nn`, Optimizers, AMP & Data** | `fire-nn`, `fire-optim` | ~1,800 | Minimal | Missing `state_dict`/`load_state_dict`, `buffers`, `train()`/`eval()`, `nn::init`, `RoPE`, GQA/QK-Norm/sliding-window/`KVCache`, `Dropout`/`Conv`; optimizers store state on CPU host `Vec` and copy on every `step()`, lack Parameter Groups, `Muon`, `clip_grad_norm_`; no `autocast`/`GradScaler`, no `fire-data` |

---

## 2. Layer-by-Layer Verified Gap Audit

### Layer 0 & 1 — Types, RNG & Allocator (`fire-types`, `fire-alloc` vs `../pytorch/c10/core/`)
- **Implemented:** `DType` (`F32, F16, BF16, I32, I8, U8, Bool`), `Device` (`Cpu, Igpu, Cuda, Rocm, Meta`), inline `Shape`/`Strides` (`SmallVec<[usize; 6]>`), 64-byte aligned `CpuSlabPool`, lock-free `MemoryTracker`.
- **Verified Gaps:**
  - **Missing dtypes & mixed-precision compute:** No `DType::I64` (`torch.long` interoperability across Safetensors and PyTorch models) and no `DType::F64` (needed for high-precision numerical `gradcheck`). `F16` and `BF16` currently fall back to host CPU for every OpenCL op in [lib.rs](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-backend/src/lib.rs#L530-L796), and [adamw.rs](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-optim/src/adamw.rs#L88-L94) rejects non-`F32` parameters/gradients.
  - **Inferred `-1` dimension:** [views.rs](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-tensor/src/tensor/views.rs#L115-L160) accepts `&[usize]` only and cannot resolve `-1` (blocking standard patterns like `x.view(B, T, -1)` and `logits.view(-1, V)` in [gpt.py](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/nanochat/nanochat/gpt.py#L126)).
  - **Stateful RNG (`c10/core/GeneratorImpl.h`):** Only stateless `randn(shape, seed)` exists; missing `Generator` (`manual_seed`, `get_state`, `set_state`) and `rand`, `uniform_`, `normal_`, `randint`, `bernoulli`, `multinomial`.
  - **Allocator concurrency & unified memory:** `CpuSlabPool` locks a single global `Mutex` rather than thread-local caches; `IgpuBuffer` still copies bytes to host RAM on `HostUnifiedMemory=1` devices instead of zero-copy `CL_MEM_USE_HOST_PTR` / `clEnqueueMapBuffer` mapping.

### Layer 2 — Tensor Views, Indexing & Python Ergonomics (`fire-tensor`, `fire-ffi`, `python/fire` vs `TensorShape.cpp`, `Indexing.cpp`)
- **Implemented:** `view`, `reshape`, `transpose`, `t`, `permute`, `narrow`, `expand`, `contiguous`, `clone`, `detach`, `to_device`, `to_dtype`, `add_scaled_`.
- **Verified Gaps:**
  - **Missing shape & structural ops:** `unsqueeze`, `squeeze`, `flatten`, `select` (rank-reducing index), stepped `slice(dim, start, end, step)`, `cat`, `stack`, `chunk`, `split`, `repeat_interleave`, `triu`, `tril` (required for RoPE channel splitting/concat, KV-cache appending, and sequence slicing in [gpt.py](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/nanochat/nanochat/gpt.py#L57-L65)).
  - **Missing indexing & conditionals:** `where_cond`, `masked_fill`/`masked_fill_`, `index_select`, `gather`, `scatter_add`, `topk`, `sort`/`argsort`.
  - **Missing comparison & logical ops (`DType::Bool`):** `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `isnan`, `isinf`, `any`, `all`.
  - **Missing factories & in-place ops:** `arange`, `linspace`, `empty`, `zeros_like`, `ones_like`, `full_like`, `fill_`, `zero_`, `copy_`, `uniform_`, `normal_`.
  - **Python SDK friction ([tensor.py](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/python/fire/tensor.py#L224-L339)):**
    - Completely lacks `__getitem__` and `__setitem__` (`x[:, 1:, :24]`, `x[..., :d]`, `None` unsqueeze, negative indexing, boolean masks).
    - Binary operators (`__add__`, `__mul__`, `__truediv__`, etc.) require another `Tensor` and fail on Python scalars (`x * 1.2`, `3 * x`, `x ** 2`, reflected `__radd__`/`__rmul__`/`__rsub__`/`__rtruediv__`).
    - `from_torch` and `to_torch` serialize through Python `.tolist()` instead of zero-copy buffer protocol / DLPack (`__dlpack__`, `from_dlpack`).

### Layer 3 & 4 — Backend Dispatcher & Kernels (`fire-backend` vs `../pytorch/aten/src/ATen/native/`)
- **Implemented:** 11 unary ops, 6 binary ops, 4 single-axis reductions (`Sum, Mean, Var, Max`), `Argmax`, `Softmax`/`LogSoftmax`, 2D/3D `Matmul`, weighted `RMSNorm`, `LayerNorm`, `CrossEntropy`, `SDPA`, `Embedding`, `Int8Linear`, `FusedPointwise`.
- **Verified Gaps:**
  - **Five iGPU host-CPU fallbacks ([lib.rs](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-backend/src/lib.rs#L838-L1006)):** `run_layer_norm`, `run_cross_entropy`, `run_cross_entropy_backward`, `run_sdpa`, and `run_embedding` all copy device buffers back to CPU RAM (`host_copy_buffer` + `record_fallback_op()`), compute on CPU, and re-upload to OpenCL.
  - **Missing math & linear algebra primitives:** `Sin`, `Cos`, `Pow`/`Square`, `Clamp`, `Reciprocal`, `Outer`, multi-axis reductions (`dims: &[isize]`), global reductions & L2 norm, parameterless `rms_norm(x, weight=None)`, N-D batched `Matmul` (`rank >= 4`), and fused `addmm`.
  - **Kernel throughput:** CPU GEMM/elementwise kernels rely on scalar Rust auto-vectorization without explicit AVX2+FMA microkernels; OpenCL GEMM uses basic 16x16 tiling without register blocking or Intel subgroup SIMD (`cl_intel_subgroups`).
  - **Discrete GPUs:** `Device::Cuda` and `Device::Rocm` return `BackendUnavailable`; need optional runtime-loaded CUDA Driver + NVRTC/cuBLAS via `libloading` (zero compile-time CUDA SDK bloat).

### Layer 5 — Autograd Engine & Backward Kernels (`fire-tensor` vs `../pytorch/torch/csrc/autograd/`)
- **Implemented:** Post-order topological reverse-mode engine ([autograd.rs](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-tensor/src/autograd.rs#L166-L288)), `NoGradGuard`, `SavedTensor` storage-version checks, eager intermediate grad drop, single-tensor `checkpoint`.
- **Verified Gaps:**
  - **Quadratic-memory `SdpaBackward` ([sdpa.rs](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-tensor/src/ops/sdpa.rs#L66-L110)):** Materializes dense `O(B * H * T^2)` score and probability matrices and allocates a host `vec![0.0f32; t_q * t_k]` causal mask on every backward call instead of FlashAttention-style tiled `O(T)` recomputation using saved `logsumexp`. Also lacks GQA (`n_kv_head < n_head`) and sliding-window causal support.
  - **Host-fallback `EmbeddingBackward` ([loss_embed.rs](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-tensor/src/ops/loss_embed.rs#L64-L85)):** Copies `indices` and `grad_output` to host `Vec<f32>`, allocates a full `[vocab, dim]` heap buffer, scatters in scalar Rust, and re-uploads.
  - **Decomposed norm backwards:** `RmsNormBackward` and `LayerNormBackward` expand into multiple intermediate tensors instead of single-pass fused backward kernels.
  - **Incomplete `cross_entropy` ([loss_embed.rs](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-tensor/src/ops/loss_embed.rs#L97-L135)):** Missing `ignore_index` (e.g., `-1` or `-100`), `reduction` (`none` / `mean` / `sum`), `label_smoothing`, and fused chunked `linear_cross_entropy` (avoids materializing `[B*T, V]` FP32 logits).
  - **Engine capabilities:** Missing functional `autograd::grad(outputs, inputs)`, `retain_graph`, `InferenceModeGuard`, multi-tensor RNG-preserving `checkpoint`, and finite-difference `gradcheck`.

### Layer 6 — Graph Compiler & Static Memory Planner (`fire-compile` vs `torch/_dynamo`, `aot_autograd`, `torch/_inductor`)
- **Implemented:** Manual [GraphBuilder](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-compile/src/ir.rs#L119-L285) with 6 static-shape forward `IrOp`s (`Input`, `Unary`, `Binary`, `FusedChain`, `Matmul`, `RmsNorm`, `Softmax`), single-consumer pointwise fusion, linear-scan forward slot planner.
- **Verified Gaps:**
  - **No automatic tracing:** Users must build `IrGraph` manually instead of tracing standard `Tensor`/`Module` code (`fire::compile::trace` / `@fire.compile`).
  - **Forward-only:** No AOT Autograd joint forward-backward graph lowering for training fusion and activation/gradient lifetime packing.
  - **Limited IR & static shapes:** Missing views, slicing, `cat`, `RoPE`, `Embedding`, `SDPA`, `CrossEntropy`, `LayerNorm`, multi-axis reductions, matmul epilogue fusion, multi-output graphs, and symbolic dimensions (`SymDim`).

### Layer 7–9 — `nn` Modules, Optimizers, Mixed Precision & Data (`fire-nn`, `fire-optim` vs `torch/{nn,optim,amp,utils/data}`)
- **Implemented:** `Linear`, `Int8Linear`, weighted `RMSNorm`, `LayerNorm`, `Embedding`, basic MHA [CausalSelfAttention](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-nn/src/attention.rs#L11-L150), flat `Safetensors` save/load, host-fallback `SGD`/`AdamW`/`AdamW8bit`, `WarmupCosineScheduler`.
- **Verified Gaps:**
  - **`Module` lifecycle:** Missing `state_dict` / `load_state_dict(strict)`, persistent/non-persistent `buffers`, `train()` / `eval()` propagation, `to(device, dtype)`, containers (`Sequential`, `ModuleList`, `ModuleDict`), and `nn::init`.
  - **Modern LLM & general layers:** Missing `RotaryEmbedding` (`RoPE`), GQA + QK-Norm + sliding window + preallocated `KVCache` in `CausalSelfAttention`, `MLP` (`SwiGLU` / `GeGLU` / `ReluSquared`), `Dropout`, and `Conv1d`/`Conv2d`.
  - **Host-bound optimizers ([adamw.rs](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/crates/fire-optim/src/adamw.rs#L96-L135)):** `AdamW`, `AdamW8bit`, and `SGD` store states in CPU `Vec` and round-trip device tensors through host RAM on every `step()`. Missing device-resident states/kernels, **Parameter Groups** (per-group `lr`, `betas`, `eps`, `weight_decay`), **`Muon`** (Newton-Schulz orthogonalized momentum), **`clip_grad_norm_`**, and optimizer `state_dict` checkpointing.
  - **AMP & DataLoader:** Missing `autocast(BF16/F16)` + `GradScaler` and native Rust streaming `fire-data` (`mmap` shard reader, deterministic shuffle, double-buffered prefetch).

---

## 3. Phased Per-Module Roadmap (6 Dependency-Ordered Waves)

```mermaid
flowchart TD
    W1["Wave 1: Core Tensor Algebra, Indexing, RNG & Python Ergonomics (fire-types, fire-tensor, fire-ffi, python/fire)"]
    W2["Wave 2: Zero-Fallback iGPU OpenCL Kernels, Math & Native BF16/F16 (fire-alloc, fire-backend)"]
    W3["Wave 3: Memory-Optimal Autograd, Tiled SDPA Backward, Fused Loss & gradcheck (fire-tensor, fire-backend)"]
    W4["Wave 4: Complete nn Hierarchy, LLM Stack (RoPE, GQA, KVCache) & Device-Resident Optimizers (fire-nn, fire-optim)"]
    W5["Wave 5: Trace Compiler (@fire.compile), AOT Autograd Training Planner & AMP (fire-compile, fire-tensor)"]
    W6["Wave 6: Rust DataLoader (fire-data), Runtime CUDA/ROCm & Apples-to-Apples Benchmarks"]

    W1 --> W2
    W1 --> W3
    W2 --> W3
    W3 --> W4
    W4 --> W5
    W4 --> W6
    W5 --> W6
```

Every wave follows [`.AGENTS.md`](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/.AGENTS.md):
1. Select wave components against `../pytorch/` reference implementations and update `.migration/` contracts.
2. Partition independent crate/module ownership across parallel subagents.
3. Implement modular, zero-proc-macro Rust preserving shape, dtype, stride, storage offset, aliasing, and liveness invariants.
4. Run a fresh-context independent auditor plus ported PyTorch raw-float parity tests (Rust + Python FFI) and full Linux/Windows CI checks.

---

### Wave 1 — Core Tensor Algebra, Indexing, Stateful RNG & Zero-Copy Python Ergonomics
- **Goal:** Make Fire's core `Tensor` API expressive enough to write real PyTorch model code without workarounds.
- **Target Crates:** `fire-types`, `fire-tensor`, `fire-ffi`, `python/fire`.
- **PyTorch References:** `../pytorch/c10/core/ScalarType.h`, `aten/src/ATen/native/TensorShape.cpp`, `Indexing.cpp`, `TensorFactories.cpp`, `CompareOps`.
- **Parallel Subagent Partition:**
  - *Agent A (`fire-types` + `fire-tensor` shapes/RNG):* `DType::I64` & `DType::F64`, signed `-1` inference in `view`/`reshape`, `unsqueeze`, `squeeze`, `flatten`, `select`, stepped `slice`, `cat`, `stack`, `chunk`, `split`, `repeat_interleave`, `triu`/`tril`, stateful `Generator` + `arange`/`linspace`/`empty`/`*_like`/`fill_`/`zero_`/`copy_`/`uniform_`/`normal_`/`multinomial`.
  - *Agent B (`fire-tensor` indexing & compare ops):* `Bool` comparison/logical ops (`eq, ne, lt, le, gt, ge, isnan, isinf, any, all`), `where_cond`, `masked_fill`/`masked_fill_`, `index_select`, `gather`, `scatter_add`, `topk`, `sort`/`argsort` with autograd backward nodes.
  - *Agent C (`fire-ffi` + `python/fire`):* Export new C-ABI symbols, implement full Python `__getitem__`/`__setitem__` (`...`, `None`, negative slices, boolean masks), scalar-tensor dunders (`__radd__`, `__rmul__`, `__pow__`, etc.), and raw-byte buffer interop (`from_bytes`/`to_bytes` + direct `data_ptr`/`frombuffer` implemented in Wave 1; DLPack capsule interop `from_dlpack`/`__dlpack__` is planned alongside CUDA in Wave 6).
- **Exit Gate:** Ported PyTorch `test_view_ops` / `test_indexing` / `test_shape_ops` raw-float + gradient parity tests pass on CPU & iGPU, zero clippy warnings, CI green.

### Wave 2 — Zero-Fallback iGPU OpenCL Kernels, Math Completeness & Native `BF16`/`F16`
- **Goal:** Achieve `cpu_fallback_ops == 0` across all core ops on `Device::Igpu` and real reduced-precision `BF16`/`F16` compute (not storage-only).
- **Target Crates:** `fire-alloc`, `fire-backend`.
- **PyTorch References:** `../pytorch/aten/src/ATen/native/cpu/`, `aten/src/ATen/native/ReduceOps.cpp`, `c10/core/CPUAllocator.cpp`.
- **Parallel Subagent Partition:**
  - *Agent A (`fire-alloc` + CPU kernels):* Thread-local CPU slab caches in `CpuSlabPool`, AVX2+FMA SIMD microkernels for GEMM & elementwise ops, `Sin`/`Cos`/`Pow`/`Square`/`Clamp`/`Reciprocal`/`Outer`, multi-axis & global reductions + L2 norm, parameterless `rms_norm`, N-D batched `Matmul` (`rank >= 4`), fused `addmm`, and native `BF16`/`F16` compute with `F32` accumulation.
  - *Agent B (`fire-backend/src/igpu`):* Native OpenCL kernels for `LayerNorm` (fwd+bwd), `RMSNorm` (optional weight, fwd+bwd), `Embedding` (fwd + atomic scatter-add bwd), chunked `CrossEntropy` (fwd+bwd), tiled `SDPA`, register-blocked GEMM, native `F16`/`BF16` OpenCL kernels, and zero-copy `CL_MEM_USE_HOST_PTR` / `clEnqueueMapBuffer` mapping for unified-memory iGPU.
- **Exit Gate:** Full Transformer forward + loss + backward runs on `Device::Igpu` with `cpu_fallback_ops == 0`; raw-float parity verified against PyTorch CPU for `F32`, `F16`, and `BF16`.

### Wave 3 — Memory-Optimal Autograd, Tiled Flash-Attention Backward, Fused Loss & `gradcheck`
- **Goal:** Eliminate all quadratic or host-copy memory bottlenecks in training backward passes and harden autograd verification.
- **Target Crates:** `fire-tensor`, `fire-backend`.
- **PyTorch References:** `../pytorch/torch/csrc/autograd/{engine.cpp, variable.cpp}`, `aten/src/ATen/native/transformers/attention.cpp`, `torch/autograd/gradcheck.py`.
- **Parallel Subagent Partition:**
  - *Agent A (Fused Backwards):* Tiled `O(B * H * T)` `SdpaBackward` using saved row-wise `logsumexp` + GQA (`n_kv_head`) & sliding-window causal support; wire fused `RmsNormBackward`, `LayerNormBackward`, and native device `EmbeddingBackward`.
  - *Agent B (Loss & Autograd Engine):* Full `cross_entropy` (`ignore_index`, `reduction = None | Mean | Sum`, `label_smoothing`), memory-saving `fused_linear_cross_entropy`, `autograd::grad`, `retain_graph`, `InferenceModeGuard`, multi-tensor RNG-preserving `checkpoint`, and `F64` finite-difference `gradcheck`.
- **Exit Gate:** `gradcheck` passes across every differentiable op; long-sequence SDPA backward peak memory scales linearly `O(T)` instead of `O(T^2)`; `EmbeddingBackward` executes with `cpu_fallback_ops == 0`.

### Wave 4 — Complete `nn` Module Hierarchy, Modern LLM Stack & Device-Resident Optimizers
- **Goal:** Support full real-world Transformer/LLM pretraining and autoregressive inference (equivalent to `../nanochat/nanochat/gpt.py`) cleanly in Rust and Python.
- **Target Crates:** `fire-nn`, `fire-optim`, `fire-ffi`, `python/fire`.
- **PyTorch References:** `../pytorch/torch/nn/modules/`, `torch/nn/init.py`, `torch/optim/`, `torch/nn/utils/clip_grad.py`, plus `../nanochat/nanochat/{gpt.py, optim.py}`.
- **Parallel Subagent Partition:**
  - *Agent A (`fire-nn` lifecycle & layers):* `state_dict` / `load_state_dict`, persistent/non-persistent `buffers`, `train()`/`eval()`, `to(device, dtype)`, `Sequential`/`ModuleList`/`ModuleDict`, `nn::init`, `RotaryEmbedding` (`RoPE`), upgraded `CausalSelfAttention` (GQA, QK-Norm, sliding window, `KVCache`), `MLP` (`SwiGLU`/`GeGLU`/`ReluSquared`), `Dropout`, `Conv1d`/`Conv2d`.
  - *Agent B (`fire-optim` device-resident):* Move `AdamW`, `AdamW8bit`, and `SGD` states to device-resident `Tensor`s with fused CPU/OpenCL update kernels (zero CPU copy on `step()`), add multi-hyperparameter **Parameter Groups**, **`Muon`** (Newton-Schulz orthogonalized momentum), fused **`clip_grad_norm_`**, and optimizer `state_dict` save/resume via Safetensors.
  - *Agent C (`fire-ffi` + `python/fire`):* Expose full `Module`, `KVCache`, `ParamGroup`, `Muon`, `clip_grad_norm_`, and checkpoint save/load APIs to Python.
- **Exit Gate:** End-to-end mini-GPT pretraining step (forward + loss + backward + `clip_grad_norm_` + `AdamW`/`Muon` step + checkpoint round-trip + KV-cached generation) matches PyTorch raw outputs & parameter updates within tolerance.

### Wave 5 — Trace-Based Graph Compiler (`@fire.compile`), AOT Autograd & Mixed Precision
- **Goal:** Bring Fire's low-overhead graph compilation and static liveness memory planner to real user modules and training loops.
- **Target Crates:** `fire-compile`, `fire-tensor`, `fire-ffi`, `python/fire`.
- **PyTorch References:** `../pytorch/torch/fx/`, `torch/_functorch/aot_autograd.py`, `torch/_inductor/`, `torch/amp/{autocast_mode.py, grad_scaler.py}`.
- **Parallel Subagent Partition:**
  - *Agent A (`fire-compile` tracing & IR):* Proxy/lazy tracer (`fire::compile::trace` & `@fire.compile`), expanded `IrOp` set (views, `cat`, `RoPE`, `Embedding`, `SDPA`, `CrossEntropy`, `LayerNorm`, reductions), multi-output graphs, matmul epilogue fusion, and symbolic dimensions (`SymDim`).
  - *Agent B (AOT Autograd + AMP):* Joint forward-backward graph lowering with static liveness buffer reuse across activations and gradients; `autocast(BF16/F16)` policy context and dynamic `GradScaler` with on-device `inf`/`nan` detection.
- **Exit Gate:** Compiled Transformer training step matches eager autograd numerically while measurably reducing peak activation/gradient memory vs eager execution.

### Wave 6 — Native Rust Data Pipeline, Optional Discrete GPU (`CUDA`/`ROCm`) & Apples-to-Apples Benchmarks
- **Goal:** Complete the end-to-end training system and execute fair, component-matched PyTorch vs Fire benchmarks.
- **Target Crates & Workflows:** `crates/fire-data` (new), `fire-backend` (`cuda`/`rocm`), `scripts/benchmark_pytorch_vs_fire.py`, `.github/workflows/benchmark.yml`.
- **PyTorch References:** `../pytorch/torch/utils/data/`, `c10/cuda/`, plus `../nanochat/nanochat/dataloader.py`.
- **Deliverables:**
  - `crates/fire-data`: zero-GIL `mmap` token/shard dataset reader, deterministic epoch/step shuffler, BOS-aligned packed batcher, and double-buffered background prefetcher into `fire::Tensor`.
  - Optional runtime-loaded `Device::Cuda` backend (`libloading` over `nvcuda`/`libcuda` + NVRTC/cuBLAS, keeping zero compile-time CUDA SDK dependencies).
  - **Apples-to-Apples Benchmark Suite (Deferred Until Scope Matches):**
    - End-to-end identical GPT pretraining + KV-cached inference benchmark (PyTorch vs Fire on identical device, shape, dtype, batch, and precision).
    - Equivalent-scope C++ vs Rust build-time benchmark (comparing matched native operator/module scope instead of full 1,662-target `libtorch`), saved to `report/banchmark pytorch vs fire/` per [`.AGENTS.md`](file:///c:/Users/Lenovo/Documents/projects/research-pretrain/fire/.AGENTS.md#L18-L30).
