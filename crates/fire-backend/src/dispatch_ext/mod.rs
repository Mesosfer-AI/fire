#![forbid(unsafe_code)]
//! Extended backend parameter structs and dispatchers (`clamp`, multi-reduce, N-D linalg,
//! conv/pool/pad, fused backwards, extended cross-entropy, tiled GQA/window SDPA, CUDA probe).

mod conv_pool;
mod decode_sampling;
mod norm_loss_attn;
mod reduce_linalg;

pub use conv_pool::*;
pub use decode_sampling::*;
pub use norm_loss_attn::*;
pub use reduce_linalg::*;

use fire_types::{DType, FireError, FireResult};

use crate::cuda;
use crate::dispatch_flex_sparse::FlexScoreModKind;
/// 1D convolution hyperparameters matching `torch.nn.functional.conv1d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conv1dParams {
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Default for Conv1dParams {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
        }
    }
}

/// 2D convolution hyperparameters matching `torch.nn.functional.conv2d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conv2dParams {
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2dParams {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

/// 2D pooling hyperparameters matching `torch.nn.functional.{max_pool2d, avg_pool2d}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pool2dParams {
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub count_include_pad: bool,
}

/// Loss reduction mode matching PyTorch `reduction` (`none` / `mean` / `sum`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReductionMode {
    None,
    Mean,
    Sum,
}

/// Extended cross-entropy options matching `torch.nn.functional.cross_entropy`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossEntropyOpts {
    pub ignore_index: i64,
    pub reduction: ReductionMode,
    pub label_smoothing: f32,
}

impl Default for CrossEntropyOpts {
    fn default() -> Self {
        Self {
            ignore_index: -100,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.0,
        }
    }
}

/// Extended SDPA options matching `torch.nn.functional.scaled_dot_product_attention` + sliding window.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SdpaOpts {
    pub is_causal: bool,
    pub enable_gqa: bool,
    pub window_size: Option<usize>,
    pub scale: Option<f32>,
}

/// Returns the number of discovered CUDA GPUs via dynamic runtime driver probing (`0` if unavailable).
pub fn cuda_device_count() -> usize {
    cuda::cuda_device_count()
}

/// Returns `true` if a live CUDA driver + at least one CUDA device is available.
pub fn cuda_is_available() -> bool {
    cuda::cuda_is_available()
}

#[inline]
pub(crate) fn is_igpu_native_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

#[inline]
fn sdpa_opts_to_flex_args(opts: SdpaOpts, head_dim: usize) -> FireResult<Option<(u8, f32, i32)>> {
    let score_mod = match (opts.is_causal, opts.window_size) {
        (false, None) => FlexScoreModKind::Noop,
        (true, None) => FlexScoreModKind::Causal,
        (true, Some(_)) => FlexScoreModKind::SlidingWindow,
        (false, Some(_)) => return Ok(None),
    };
    let window = opts
        .window_size
        .map(|w| {
            i32::try_from(w).map_err(|_| {
                FireError::InvalidArgument(format!("sdpa_ext window_size ({w}) overflows i32"))
            })
        })
        .transpose()?
        .unwrap_or(0);
    let scale = opts.scale.unwrap_or(1.0f32 / (head_dim as f32).sqrt());
    Ok(Some((score_mod.as_code(), scale, window)))
}
