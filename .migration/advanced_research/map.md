# Phase 1 — Wave 9 High-Value Advanced Research / LLM / Vision Migration Map (`advanced_research`)

This migration wave extends Waves 1–8 (15 workspace crates, 45 HTTP contract ops, 496 C-ABI symbols) with **Groups 15–18** — the high-value modern research, LLM quantization/PEFT, large-scale distributed parallelism, and differentiable vision/sequence subsystems from PyTorch `2.14.1`:

## 1. Crate & Subsystem Inventory (15 -> 16 Workspace Crates)

| Group | Subsystem | Target Rust Crate(s) & Modules | Python SDK Module(s) | PyTorch 2.14.1 Reference |
| --- | --- | --- | --- | --- |
| **15** | `torch.func` Composable Function Transforms | **16th crate `crates/fire-func`** (`dual_jvp.rs`, `vmap.rs`, `jac_hessian.rs`, `module_func.rs`; `#![forbid(unsafe_code)]`, 0 external deps) | `python/fire/func.py` | `torch/func/`, `torch/_functorch/{apis,eager_transforms,functional_call}.py` |
| **16** | Low-Bit Quantization (`INT4`/`NF4`), PTQ/QAT & PEFT (`LoRA`/`DoRA`) | `fire-backend` (`cpu/quant_adv.rs`, `igpu/kernels_quant_adv.rs`, `dispatch_adv.rs`), `fire-tensor` (`ops/quant_grid_ops.rs`), `fire-nn` (`quant_adv.rs`, `lora_dora.rs`) | `python/fire/quantization.py` | `torch/ao/quantization/`, `ATen/native/quantized/FakeQuantPerTensorAffine.cpp`, QLoRA/LoRA/DoRA specs |
| **17** | Large-Scale Distributed (`FSDP` ZeRO-3, `DTensor` TP/SP, `GPipe`/`1F1B`, `SyncBatchNorm`, Sharded Checkpoint) | `fire-distributed` (`fsdp.rs`, `dtensor_tp.rs`, `pipeline_ckpt.rs`) | `python/fire/distributed_adv.py` | `torch/distributed/{fsdp,tensor,pipelining,checkpoint}/`, `torch/nn/modules/batchnorm.py` (`SyncBatchNorm`) |
| **18** | Differentiable `affine_grid`/`grid_sample`, Metric/NLL Losses, 1D/3D Pool/Unpool, `BatchNorm3d`/`InstanceNorm3d`/`LRN`/`ChannelShuffle`/`Bilinear` & `nn.utils.{rnn,prune}` | `fire-backend` (`cpu/grid_pool_adv.rs`, `igpu/kernels_grid_pool_adv.rs`), `fire-tensor` (`ops/quant_grid_ops.rs`, `ops/metric_pool_ops.rs`), `fire-nn` (`vision_metric_layers.rs`, `rnn_pack_prune.rs`) | `python/fire/grid_metric_ops.py`, `python/fire/nn_adv_layers.py`, `python/fire/nn_rnn_prune.py` | `ATen/native/GridSampler.cpp`, `ATen/native/AffineGridGenerator.cpp`, `torch/nn/modules/{distance,loss,pooling,batchnorm,instancenorm,normalization,channelshuffle,dropout,linear,flatten}.py`, `torch/nn/utils/{rnn,prune}.py` |

## 2. Coexistence & Verification Boundary
- **HTTP Golden Oracle Bridge:** Adds 8 deterministic `GET /eval` ops (`adv_*`) to `scripts/pytorch_oracle_adv_ops.py` & `crates/fire-cli/src/eval_adv.rs` without altering any of the 45 existing ops or frozen baselines.
- **FFI & Python SDK:** Appends Wave 9 C-ABI symbols in `crates/fire-ffi/src/{handles.rs, adv_func_quant_api.rs, adv_dist_vision_api.rs}` and mirrors them 1-to-1 in `python/fire/_ffi_adv.py` (keeping every `python/fire/*.py` strictly `< 450` lines).
- **Untouched Boundaries:** `.github/workflows/benchmark.yml`, `scripts/benchmark_pytorch_vs_fire.py`, and all 4 prior frozen `baseline.jsonl` files remain untouched.
