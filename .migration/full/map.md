# Phase 1 — Full Migration Map (`full`, Waves 2–6)

## Scope
Complete PyTorch 2.14.1 behavioral migration across all 11 Fire workspace crates (`fire-types`, `fire-alloc`, `fire-backend`, `fire-tensor`, `fire-nn`, `fire-optim`, `fire-compile`, `fire-data`, `fire`, `fire-ffi`, `fire-cli`) and the modular Python SDK (`python/fire/*`).

## Reference Tree Mapping (`../pytorch/` -> `fire/`)

| Wave | Subsystem | PyTorch Reference (`../pytorch/`) | Fire Target Files |
| --- | --- | --- | --- |
| **W2** | Allocator & Dynamic CUDA Probe | `c10/core/CPUAllocator.cpp`, `c10/cuda/CUDAFunctions.cpp` | `crates/fire-alloc/src/{lib.rs, slab_pool.rs}`, `crates/fire-backend/src/cuda.rs` |
| **W2** | CPU Math, N-D Linalg, Multi-Reduce, Conv/Pool, Fused Bwd | `aten/src/ATen/native/{UnaryOps.cpp, ReduceOps.cpp, LinearAlgebra.cpp, Convolution.cpp, Pooling.cpp, PadNd.cpp, layer_norm.cpp, Embedding.cpp, LossNLL.cpp}` | `crates/fire-backend/src/cpu/{elementwise.rs, reduce.rs, matmul.rs, conv_pool.rs, fused.rs}` |
| **W2** | OpenCL iGPU Zero-Fallback & Native `F16`/`BF16` | `aten/src/ATen/native/` | `crates/fire-backend/src/igpu/{kernels.rs, kernels_ext.rs, mod.rs, pool.rs}` |
| **W3** | Autograd Engine, Multi-Checkpoint, AMP, `GradScaler`, `gradcheck` | `torch/csrc/autograd/engine.cpp`, `torch/utils/checkpoint.py`, `torch/amp/{autocast_mode.py, grad_scaler.py}`, `torch/autograd/gradcheck.py` | `crates/fire-tensor/src/{autograd.rs, checkpoint.rs, ops/amp.rs, ops/gradcheck.rs}` |
| **W3** | Differentiable Math, N-D Linalg, Multi-Reduce, Conv/Pool/Pad | `tools/autograd/derivatives.yaml`, `aten/src/ATen/native/Convolution.cpp` | `crates/fire-tensor/src/ops/{unary.rs, linalg.rs, reduce.rs, conv.rs}` |
| **W3** | Tiled `O(T)` SDPA Backward (GQA + Sliding Window), Fused Norms, Cross-Entropy Ext & Fused Linear CE | `aten/src/ATen/native/transformers/attention.cpp`, `torch/nn/functional.py` | `crates/fire-tensor/src/ops/{sdpa.rs, norm.rs, loss_embed.rs}` |
| **W4** | `Module` Lifecycle, `init`, Containers, `MLP`, `Dropout`, `Conv1d`/`Conv2d`, `BatchNorm2d`, `GroupNorm`, Safetensors Metadata | `torch/nn/modules/{module.py, container.py, conv.py, batchnorm.py, normalization.py, dropout.py}`, `torch/nn/init.py` | `crates/fire-nn/src/{module.rs, init.rs, containers.rs, mlp_drop.rs, conv_norm.rs, linear.rs, norm.rs, safetensors.rs}` |
| **W4** | `RotaryEmbedding`, `KVCache`, GQA/QK-Norm/Sliding-Window `CausalSelfAttention`, `TransformerBlock`, `GPT` | `../nanochat/nanochat/gpt.py`, `torch/nn/modules/activation.py` | `crates/fire-nn/src/{rope_kv.rs, attention.rs}` |
| **W4** | Device-Resident Optimizers, `ParamGroup`, `Muon`, `clip_grad_norm_`, LR Schedulers | `torch/optim/{adamw.py, sgd.py, _muon.py, lr_scheduler.py}`, `torch/nn/utils/clip_grad.py` | `crates/fire-optim/src/{param_group.rs, adamw.rs, adamw_8bit.rs, sgd.rs, muon.rs, scheduler.rs}` |
| **W5** | Expanded IR, Epilogue Fusion, Symbolic Shapes, Functional Tracer & AOT Joint Forward-Backward Compiler | `torch/fx/`, `torch/_functorch/aot_autograd.py`, `torch/_inductor/` | `crates/fire-compile/src/{ir.rs, fusion.rs, liveness.rs, executor.rs, trace.rs, aot_autograd.rs}` |
| **W6** | Native Rust Streaming DataLoader & Causal LLM Token Batcher | `torch/utils/data/{dataset.py, sampler.py, dataloader.py}`, `../nanochat/nanochat/dataloader.py` | `crates/fire-data/src/{lib.rs, dataset.rs, sampler.rs, dataloader.rs, token_stream.rs}` |
| **W2–W6** | C-ABI FFI, Modular Python SDK (`<450` LoC/file), `fire-cli` Parity Server, Ported Rust & Python Test Suites | `torch/{__init__.py, nn, optim, amp, utils/data}` | `crates/fire-ffi/src/*`, `python/fire/*`, `crates/fire-cli/src/eval.rs`, `crates/fire/src/lib.rs`, `crates/fire/tests/full_pytorch_migration_parity.rs`, `python/tests/test_full_migration_parity.py` |

## Invariants
- Preserve all 15 existing `foundation` + `wave1` contract ops, `.migration/foundation/baseline.jsonl` (SHA-256 unchanged), and `.migration/wave1/wave1-cases.jsonl`.
- Zero new external Cargo crates; zero proc-macros workspace-wide; `#![forbid(unsafe_code)]` enforced on `fire-types`, `fire-tensor`, `fire-nn`, `fire-optim`, `fire-compile`, `fire-data`, `fire`, `fire-cli`.
- Zero iGPU host fallbacks (`cpu_fallback_ops == 0`) for all core training/inference ops on `Device::Igpu` across `F32`, `F16`, and `BF16`.
- Leave `.github/workflows/benchmark.yml` and `scripts/benchmark_pytorch_vs_fire.py` untouched until after full migration is verified.
