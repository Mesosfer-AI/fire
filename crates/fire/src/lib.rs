#![forbid(unsafe_code)]
//! `fire` — fast-compiling, memory-efficient deep learning framework in Rust.
//!
//! This umbrella crate re-exports the layered Fire workspace crates (`types`, `alloc`, `backend`,
//! `tensor`, `compile`, `nn`, `optim`, `data`) alongside a curated [`prelude`] for ergonomic model
//! construction, compilation, training, data loading, and serialization.

pub use fire_alloc as alloc;
pub use fire_backend as backend;
pub use fire_compile as compile;
pub use fire_data as data;
pub use fire_distributed as distributed;
pub use fire_distributions as distributions;
pub use fire_export as export;
pub use fire_func as func;
pub use fire_nn as nn;
pub use fire_optim as optim;
pub use fire_sparse as sparse;
pub use fire_tensor as tensor;
pub use fire_tensor::masked;
pub use fire_types as types;

/// PyTorch-compatible `fire::special` special mathematical functions.
pub mod special {
    pub use fire_tensor::ops::special_fft_masked_dropin::{
        airy_ai, chebyshev_polynomial_v, chebyshev_polynomial_w, modified_bessel_i0,
        modified_bessel_i1, modified_bessel_k0, modified_bessel_k1, scaled_modified_bessel_k0,
        scaled_modified_bessel_k1, shifted_chebyshev_polynomial_t, shifted_chebyshev_polynomial_u,
        shifted_chebyshev_polynomial_v, shifted_chebyshev_polynomial_w, spherical_bessel_j0,
    };
    pub use fire_tensor::ops::special_windows::{
        bessel_j0, bessel_j1, bessel_y0, bessel_y1, chebyshev_polynomial_t, chebyshev_polynomial_u,
        digamma, entr, erf, erfc, erfcx, exp2, expit, gammainc, gammaincc, hermite_polynomial_h,
        hermite_polynomial_he, i0, i0e, i1, i1e, laguerre_polynomial_l, legendre_polynomial_p,
        lgamma, log_ndtr, logit, multigammaln, ndtr, polygamma, sinc, xlog1py, xlogy, zeta,
    };
}

/// PyTorch-compatible `fire::signal::windows` spectral window generators.
pub mod signal {
    pub mod windows {
        pub use fire_tensor::ops::special_fft_masked_dropin::{
            signal_window_general_cosine as general_cosine,
            signal_window_general_hamming as general_hamming, signal_window_nuttall as nuttall,
        };
        pub use fire_tensor::ops::special_windows::{
            signal_window_cosine as cosine, signal_window_exponential as exponential,
            signal_window_gaussian as gaussian, signal_window_kaiser as kaiser,
        };
    }
}

/// Curated re-exports for everyday tensor, compilation, neural network, optimizer, AMP, and data usage.
pub mod prelude {
    pub use fire_backend::cuda::{cuda_kernel_names, full_kernel_catalog as cuda_kernel_catalog};
    pub use fire_backend::rocm::kernels::{
        full_kernel_catalog as rocm_kernel_catalog, rocm_kernel_names,
    };
    pub use fire_backend::rocm::{rocm_device_count, rocm_driver_version, rocm_is_available};
    pub use fire_backend::{
        cuda_device_count, cuda_is_available, CrossEntropyOpts, ReductionMode, SdpaOpts,
    };
    pub use fire_compile::{
        compile_training_graph, trace_fn, CompileReport, CompiledGraph, CompiledTrainingGraph,
        GraphBuilder, MemoryPlanStats, SymDim, TracedTensor, Tracer, TrainingStepReport,
    };
    pub use fire_data::{
        BatchSampler, DataLoader, DataLoaderConfig, Dataset, RandomSampler, Sampler,
        SequentialSampler, TensorDataset, TokenBatchLoader, TokenFileFormat, TokenStreamDataset,
    };
    pub use fire_distributed::{
        DTensor, DeviceMesh, FullyShardedDataParallel, PipelineStage, SyncBatchNorm,
    };
    pub use fire_nn::safetensors::{
        load_safetensors, load_safetensors_with_metadata, save_safetensors,
        save_safetensors_with_metadata,
    };
    pub use fire_nn::{
        fuse_conv_bn_weights, fuse_linear_bn_weights, parameters_to_vector, remove_spectral_norm,
        remove_weight_norm, skip_init, vector_to_parameters, BatchNorm2d, CausalSelfAttention,
        Conv1d, Conv2d, DoRALinear, Dropout, Embedding, FakeQuantize, GPTConfig, GroupNorm,
        Int4Linear, Int8Linear, KVCache, LayerNorm, LazyConvTranspose1d, LazyConvTranspose2d,
        LazyConvTranspose3d, LazyInstanceNorm1d, LazyInstanceNorm2d, LazyInstanceNorm3d, Linear,
        LoRALinear, LoadStateDictReport, MlpActivation, Module, ModuleDict, ModuleList, Nf4Linear,
        PackedSequence, RMSNorm, RotaryEmbedding, Sequential, TransformerBlock, GPT, MLP,
    };
    pub use fire_optim::{
        clip_grad_norm, clip_grad_norm_, clip_grad_value_, AdamW, AdamW8bit, AdamWConfig,
        AdjustLrFn, CosineAnnealingLR, LinearLR, Muon, MuonConfig, OptimizerStateDict, ParamGroup,
        Sgd, StepLR, WarmupCosineScheduler,
    };
    pub use fire_tensor::{
        autocast, autocast_dtype, broadcast_shapes, checkpoint, checkpoint_multi, detect_anomaly,
        enable_grad, grad, gradcheck, gradgradcheck, inference_mode, is_anomaly_check_nan_enabled,
        is_anomaly_enabled, is_autocast_enabled, is_grad_enabled, is_inference_mode, no_grad,
        set_detect_anomaly, set_grad_enabled, AnomalyModeGuard, AutocastGuard, GradScaler,
        GradScalerConfig, GradcheckConfig, GradgradcheckConfig, InferenceModeGuard, NoGradGuard,
        SetGradEnabledGuard, Tensor,
    };
    pub use fire_types::{DType, Device, FireError, FireResult, Generator, Shape, Strides};
}
