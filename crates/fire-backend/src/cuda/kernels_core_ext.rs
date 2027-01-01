//! Wave 10 Group 22 extended standalone NVRTC CUDA C++ kernels covering Waves 2–10.
//!
//! Every kernel source compiles standalone through NVRTC with zero external CUDA SDK `#include`
//! directives and reuses the self-contained F32/F16/BF16/F8E4M3Fn/F8E5M2 conversion preamble from
//! [`crate::cuda::kernels`].

pub mod scan_special_bit_src;
pub mod spatial_quant_src;

pub use scan_special_bit_src::*;
pub use spatial_quant_src::*;

use fire_types::{DType, FireError, FireResult};

use crate::cuda::kernels::{core_kernel_catalog, cuda_dtype_header_str};
use crate::cuda::kernels_spatial_fft::wave12_kernel_catalog;
use crate::ReduceOp;

/// Reduction opcode switched inside [`CUDA_REDUCE_AXIS_SRC`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CudaReduceOp {
    Sum = 0,
    Mean = 1,
    Var = 2,
    Max = 3,
    Min = 4,
    SumSquares = 5,
}

impl CudaReduceOp {
    /// Returns the unsigned integer opcode passed to `fire_cuda_reduce_axis`.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }
}

impl From<ReduceOp> for CudaReduceOp {
    #[inline]
    fn from(op: ReduceOp) -> Self {
        match op {
            ReduceOp::Sum => Self::Sum,
            ReduceOp::Mean => Self::Mean,
            ReduceOp::Var => Self::Var,
            ReduceOp::Max => Self::Max,
        }
    }
}

/// Unary special-function opcode switched inside [`CUDA_SPECIAL_UNARY_SRC`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CudaSpecialUnaryOp {
    Erf = 0,
    Erfc = 1,
    Erfinv = 2,
    Exp2 = 3,
    Log2 = 4,
    Log10 = 5,
    Expm1 = 6,
    Log1p = 7,
    Lgamma = 8,
    Digamma = 9,
    Logit = 10,
    Expit = 11,
    Sinc = 12,
    Ndtr = 13,
    NdtrInv = 14,
    BesselJ0 = 15,
    BesselJ1 = 16,
    BesselI0 = 17,
    BesselI1 = 18,
    Entr = 19,
}

impl CudaSpecialUnaryOp {
    /// Returns the unsigned integer opcode passed to `fire_cuda_special_unary`.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// Binary special-function opcode switched inside [`CUDA_SPECIAL_BINARY_SRC`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CudaSpecialBinaryOp {
    Xlogy = 0,
    Xlog1py = 1,
    LogAddExp = 2,
    LogAddExp2 = 3,
    Hypot = 4,
    Atan2 = 5,
    Pow = 6,
    Beta = 7,
    Copysign = 8,
    Fmod = 9,
}

impl CudaSpecialBinaryOp {
    /// Returns the unsigned integer opcode passed to `fire_cuda_special_binary`.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// Bitwise integer/boolean opcode switched inside [`CUDA_BITWISE_INT_SRC`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CudaBitwiseOp {
    And = 0,
    Or = 1,
    Xor = 2,
    Not = 3,
    LeftShift = 4,
    RightShift = 5,
}

impl CudaBitwiseOp {
    /// Returns the unsigned integer opcode passed to `fire_cuda_bitwise_int`.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// Masked axis-reduction opcode switched inside [`CUDA_MASKED_REDUCE_SRC`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CudaMaskedReduceOp {
    Sum = 0,
    Mean = 1,
    Var = 2,
    Max = 3,
    Min = 4,
    Prod = 5,
}

impl CudaMaskedReduceOp {
    /// Returns the unsigned integer opcode passed to `fire_cuda_masked_reduce`.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// Maps Fire integer/boolean [`DType`] to the integer dtype code used inside [`CUDA_BITWISE_INT_SRC`].
#[inline]
pub fn cuda_int_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        DType::I8 => Ok(2),
        DType::U8 => Ok(3),
        DType::Bool => Ok(4),
        other => Err(FireError::DTypeMismatch(format!(
            "CUDA bitwise integer kernel does not support dtype {other}"
        ))),
    }
}

// 1. Reductions & Norms

/// CUDA C++ axis reduction kernel (`fire_cuda_reduce_axis`) supporting `sum`/`mean`/`var`/`max`/`min`.
pub const CUDA_REDUCE_AXIS_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_reduce_axis(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    if (axis == 0ULL) {
        float empty_val = 0.0f;
        if (op_code == 1u || op_code == 2u) empty_val = __uint_as_float(0x7FC00000u);
        else if (op_code == 3u) empty_val = __uint_as_float(0xFF800000u);
        else if (op_code == 4u) empty_val = __uint_as_float(0x7F800000u);
        fire_store_elem(out, slice, dtype_code, empty_val);
        return;
    }

    float res = 0.0f;
    if (op_code == 0u || op_code == 1u || op_code == 5u) {
        float acc = 0.0f;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            acc += (op_code == 5u) ? __fmul_rn(v, v) : v;
        }
        res = (op_code == 1u) ? (acc / (float)axis) : acc;
    } else if (op_code == 2u) {
        float mean = 0.0f;
        float m2 = 0.0f;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            float count = (float)(a + 1ULL);
            float delta = v - mean;
            mean += delta / count;
            float delta2 = v - mean;
            m2 += delta * delta2;
        }
        res = m2 / (float)axis;
    } else if (op_code == 3u) {
        float best = fire_load_elem(x, x_off + base, dtype_code);
        for (unsigned long long a = 1ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            if (isnan(v) || (!isnan(best) && v > best)) best = v;
        }
        res = best;
    } else {
        float best = fire_load_elem(x, x_off + base, dtype_code);
        for (unsigned long long a = 1ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            if (isnan(v) || (!isnan(best) && v < best)) best = v;
        }
        res = best;
    }
    fire_store_elem(out, slice, dtype_code, res);
}
"#
);

/// CUDA C++ axis argmax/argmin kernel (`fire_cuda_argmax`) writing `I64` indices.
pub const CUDA_ARGMAX_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_argmax(
    const unsigned char* __restrict__ x,
    long long* __restrict__ out_indices,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int find_min,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float best = fire_load_elem(x, x_off + base, dtype_code);
    unsigned long long best_idx = 0ULL;
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
        if (!isnan(best)) {
            bool better = isnan(v) || ((find_min != 0) ? (v < best) : (v > best));
            if (better) {
                best = v;
                best_idx = a;
            }
        }
    }
    out_indices[slice] = (long long)best_idx;
}
"#
);

/// CUDA C++ fused LayerNorm forward kernel (`fire_cuda_layer_norm_fwd`) with optional saved mean/rstd.
pub const CUDA_LAYER_NORM_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_layer_norm_fwd(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long b_off,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int has_bias,
    int save_stats,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float mean = 0.0f;
    float m2 = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, x_off + base + d, dtype_code);
        float c = (float)(d + 1ULL);
        float delta = v - mean;
        mean += delta / c;
        m2 += delta * (v - mean);
    }
    float rstd = rsqrtf(m2 / (float)dim + eps);
    if (save_stats != 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, x_off + base + d, dtype_code);
        float y = (v - mean) * rstd;
        if (has_weight != 0) {
            y *= fire_load_elem(weight, w_off + d, dtype_code);
        }
        if (has_bias != 0) {
            y += fire_load_elem(bias, b_off + d, dtype_code);
        }
        fire_store_elem(out, base + d, dtype_code, y);
    }
}
"#
);

/// CUDA C++ LayerNorm backward kernel (`fire_cuda_layer_norm_bwd`) for `dx` and atomic `dw`/`db`.
pub const CUDA_LAYER_NORM_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_layer_norm_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    unsigned char* __restrict__ grad_x,
    float* __restrict__ grad_weight_f32,
    float* __restrict__ grad_bias_f32,
    unsigned long long rows,
    unsigned long long dim,
    int has_weight,
    int accum_params,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float row_mean = mean[row];
    float row_rstd = rstd[row];

    float sum_dy_w = 0.0f;
    float sum_dy_w_xhat = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float dy = fire_load_elem(grad_out, base + d, dtype_code);
        float xv = fire_load_elem(x, base + d, dtype_code);
        float xhat = (xv - row_mean) * row_rstd;
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        float dyw = dy * w;
        sum_dy_w += dyw;
        sum_dy_w_xhat += dyw * xhat;
        if (accum_params != 0) {
            atomicAdd(&grad_weight_f32[d], dy * xhat);
            atomicAdd(&grad_bias_f32[d], dy);
        }
    }

    float inv_dim = 1.0f / (float)dim;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float dy = fire_load_elem(grad_out, base + d, dtype_code);
        float xv = fire_load_elem(x, base + d, dtype_code);
        float xhat = (xv - row_mean) * row_rstd;
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        float dx = row_rstd * (dy * w - (sum_dy_w + xhat * sum_dy_w_xhat) * inv_dim);
        fire_store_elem(grad_x, base + d, dtype_code, dx);
    }
}
"#
);

/// CUDA C++ RMSNorm backward kernel (`fire_cuda_rms_norm_bwd`) for `dx` and optional atomic `dw`.
pub const CUDA_RMS_NORM_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_rms_norm_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    float* __restrict__ grad_weight_f32,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int accum_weight,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float sum_sq = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float xv = fire_load_elem(x, base + d, dtype_code);
        sum_sq += xv * xv;
    }
    float inv_rms = rsqrtf(sum_sq / (float)dim + eps);

    float dot = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float dy = fire_load_elem(grad_out, base + d, dtype_code);
        float xv = fire_load_elem(x, base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        dot += dy * w * xv;
        if (accum_weight != 0) {
            atomicAdd(&grad_weight_f32[d], dy * xv * inv_rms);
        }
    }

    float scale = (inv_rms * inv_rms * inv_rms) * dot / (float)dim;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float dy = fire_load_elem(grad_out, base + d, dtype_code);
        float xv = fire_load_elem(x, base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        float dx = inv_rms * (dy * w) - scale * xv;
        fire_store_elem(grad_x, base + d, dtype_code, dx);
    }
}
"#
);

// 2. Losses, Attention & Embeddings

/// CUDA C++ cross-entropy forward kernel (`fire_cuda_cross_entropy_fwd`) with `ignore_index` and label smoothing.
pub const CUDA_CROSS_ENTROPY_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_cross_entropy_fwd(
    const unsigned char* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ loss_per_row,
    unsigned long long rows,
    unsigned long long classes,
    int ignore_index,
    float label_smoothing,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || classes == 0ULL) return;

    int target = targets[row];
    if (target == ignore_index || target < 0 || (unsigned long long)target >= classes) {
        loss_per_row[row] = 0.0f;
        return;
    }

    unsigned long long base = row * classes;
    float max_val = fire_load_elem(logits, base, dtype_code);
    for (unsigned long long c = 1ULL; c < classes; ++c) {
        float v = fire_load_elem(logits, base + c, dtype_code);
        if (v > max_val || isnan(v)) max_val = v;
    }

    float sum_exp = 0.0f;
    float sum_logits = 0.0f;
    for (unsigned long long c = 0ULL; c < classes; ++c) {
        float v = fire_load_elem(logits, base + c, dtype_code);
        sum_exp += expf(v - max_val);
        sum_logits += v;
    }
    float lse = max_val + logf(sum_exp);
    float target_logit = fire_load_elem(logits, base + (unsigned long long)target, dtype_code);
    float nll = lse - target_logit;
    if (label_smoothing > 0.0f) {
        float smooth = lse - (sum_logits / (float)classes);
        loss_per_row[row] = (1.0f - label_smoothing) * nll + label_smoothing * smooth;
    } else {
        loss_per_row[row] = nll;
    }
}
"#
);

/// CUDA C++ cross-entropy backward kernel (`fire_cuda_cross_entropy_bwd`).
pub const CUDA_CROSS_ENTROPY_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_cross_entropy_bwd(
    const unsigned char* __restrict__ logits,
    const int* __restrict__ targets,
    const float* __restrict__ grad_out_per_row,
    unsigned char* __restrict__ grad_logits,
    unsigned long long rows,
    unsigned long long classes,
    int ignore_index,
    float label_smoothing,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || classes == 0ULL) return;

    unsigned long long base = row * classes;
    int target = targets[row];
    if (target == ignore_index || target < 0 || (unsigned long long)target >= classes) {
        for (unsigned long long c = 0ULL; c < classes; ++c) {
            fire_store_elem(grad_logits, base + c, dtype_code, 0.0f);
        }
        return;
    }

    float max_val = fire_load_elem(logits, base, dtype_code);
    for (unsigned long long c = 1ULL; c < classes; ++c) {
        float v = fire_load_elem(logits, base + c, dtype_code);
        if (v > max_val || isnan(v)) max_val = v;
    }
    float sum_exp = 0.0f;
    for (unsigned long long c = 0ULL; c < classes; ++c) {
        float v = fire_load_elem(logits, base + c, dtype_code);
        sum_exp += expf(v - max_val);
    }

    float inv_sum = 1.0f / sum_exp;
    float g = grad_out_per_row[row];
    float smooth_base = label_smoothing / (float)classes;
    float on_target = 1.0f - label_smoothing;
    for (unsigned long long c = 0ULL; c < classes; ++c) {
        float v = fire_load_elem(logits, base + c, dtype_code);
        float p = expf(v - max_val) * inv_sum;
        float q = smooth_base + (((unsigned long long)target == c) ? on_target : 0.0f);
        fire_store_elem(grad_logits, base + c, dtype_code, g * (p - q));
    }
}
"#
);

/// CUDA C++ embedding lookup forward kernel (`fire_cuda_embedding_fwd`).
pub const CUDA_EMBEDDING_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_embedding_fwd(
    const unsigned char* __restrict__ weight,
    const int* __restrict__ indices,
    unsigned char* __restrict__ out,
    unsigned long long num_indices,
    unsigned long long vocab_size,
    unsigned long long embed_dim,
    int padding_idx,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_indices * embed_dim;
    if (gid >= total || embed_dim == 0ULL) return;

    unsigned long long row = gid / embed_dim;
    unsigned long long col = gid % embed_dim;
    int tok = indices[row];
    (void)padding_idx;
    float val = 0.0f;
    if (tok >= 0 && (unsigned long long)tok < vocab_size) {
        val = fire_load_elem(weight, (unsigned long long)tok * embed_dim + col, dtype_code);
    }
    fire_store_elem(out, gid, dtype_code, val);
}
"#
);

/// CUDA C++ atomic embedding backward kernel (`fire_cuda_embedding_bwd_atomic`).
pub const CUDA_EMBEDDING_BWD_ATOMIC_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_embedding_bwd_atomic(
    const unsigned char* __restrict__ grad_out,
    const int* __restrict__ indices,
    float* __restrict__ grad_weight_f32,
    unsigned long long num_indices,
    unsigned long long vocab_size,
    unsigned long long embed_dim,
    int padding_idx,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_indices * embed_dim;
    if (gid >= total || embed_dim == 0ULL) return;

    unsigned long long row = gid / embed_dim;
    unsigned long long col = gid % embed_dim;
    int tok = indices[row];
    if (tok == padding_idx || tok < 0 || (unsigned long long)tok >= vocab_size) return;

    float gv = fire_load_elem(grad_out, gid, dtype_code);
    atomicAdd(&grad_weight_f32[(unsigned long long)tok * embed_dim + col], gv);
}
"#
);

/// CUDA C++ FlashAttention-style online-softmax tiled SDPA forward kernel (`fire_cuda_sdpa_tiled_fwd`)
/// supporting GQA/MQA, causal masking, and arbitrary `head_dim` with FP32 accumulation.
pub const CUDA_SDPA_TILED_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_sdpa_tiled_fwd(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    unsigned char* __restrict__ out,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    float scale,
    int is_causal,
    int dtype_code
) {
    const unsigned int TILE_K = 32u;
    __shared__ float s_red[256];
    __shared__ float s_scores[32];
    __shared__ float s_probs[32];
    __shared__ float s_alpha;
    __shared__ float s_m_shared;
    __shared__ float s_l_shared;

    unsigned int q_pos = blockIdx.x;
    unsigned int h = blockIdx.y;
    unsigned int b = blockIdx.z;
    if (b >= batch || h >= num_heads || q_pos >= seq_q || head_dim == 0u || num_kv_heads == 0u) return;

    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;
    if (bdim == 0u || bdim > 256u) return;

    unsigned int group = (num_heads >= num_kv_heads) ? (num_heads / num_kv_heads) : 1u;
    unsigned int kv_h = h / group;

    unsigned long long q_base = ((((unsigned long long)b * num_heads + h) * seq_q + q_pos) * head_dim);
    unsigned long long kv_head_base = (((unsigned long long)b * num_kv_heads + kv_h) * seq_k) * head_dim;
    unsigned long long out_base = q_base;

    for (unsigned int d_base = 0u; d_base < head_dim; d_base += bdim) {
        unsigned int d = d_base + tid;
        float acc = 0.0f;
        if (tid == 0u) {
            s_m_shared = __uint_as_float(0xFF800000u);
            s_l_shared = 0.0f;
        }
        __syncthreads();

        for (unsigned int k_start = 0u; k_start < seq_k; k_start += TILE_K) {
            unsigned int tile_len = seq_k - k_start;
            if (tile_len > TILE_K) tile_len = TILE_K;

            for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                unsigned int k_pos = k_start + tk;
                if (is_causal != 0 && k_pos > q_pos) {
                    if (tid == 0u) s_scores[tk] = __uint_as_float(0xFF800000u);
                    __syncthreads();
                    continue;
                }
                unsigned long long k_row = kv_head_base + (unsigned long long)k_pos * head_dim;
                float partial = 0.0f;
                for (unsigned int kd = tid; kd < head_dim; kd += bdim) {
                    float qv = fire_load_elem(q, q_base + kd, dtype_code);
                    float kv = fire_load_elem(k, k_row + kd, dtype_code);
                    partial += qv * kv;
                }
                s_red[tid] = partial;
                __syncthreads();
                for (unsigned int stride = 128u; stride > 0u; stride >>= 1u) {
                    if (tid < stride && (tid + stride) < bdim) {
                        s_red[tid] += s_red[tid + stride];
                    }
                    __syncthreads();
                }
                if (tid == 0u) {
                    s_scores[tk] = s_red[0] * scale;
                }
                __syncthreads();
            }

            if (tid == 0u) {
                float m_old = s_m_shared;
                float m_new = m_old;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    if (s_scores[tk] > m_new) m_new = s_scores[tk];
                }
                float alpha = (m_old == __uint_as_float(0xFF800000u)) ? 0.0f : expf(m_old - m_new);
                float l_new = s_l_shared * alpha;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    float p = (s_scores[tk] == __uint_as_float(0xFF800000u)) ? 0.0f : expf(s_scores[tk] - m_new);
                    s_probs[tk] = p;
                    l_new += p;
                }
                s_alpha = alpha;
                s_m_shared = m_new;
                s_l_shared = l_new;
            }
            __syncthreads();

            if (d < head_dim) {
                float pv = 0.0f;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    unsigned long long v_row = kv_head_base + (unsigned long long)(k_start + tk) * head_dim;
                    pv += s_probs[tk] * fire_load_elem(v, v_row + d, dtype_code);
                }
                acc = acc * s_alpha + pv;
            }
            __syncthreads();
        }

        if (d < head_dim) {
            float inv_l = (s_l_shared > 0.0f) ? (1.0f / s_l_shared) : 0.0f;
            fire_store_elem(out, out_base + d, dtype_code, acc * inv_l);
        }
        __syncthreads();
    }
}
"#
);

/// CUDA C++ Rotary Position Embedding forward kernel (`fire_cuda_rope_fwd`) supporting half-split and interleaved layouts.
pub const CUDA_ROPE_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_rope_fwd(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ cos_table,
    const unsigned char* __restrict__ sin_table,
    unsigned char* __restrict__ out,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int seq_len,
    unsigned int head_dim,
    unsigned int pos_offset,
    int interleaved,
    int dtype_code
) {
    unsigned int half = head_dim >> 1u;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_pairs = (unsigned long long)batch * num_heads * seq_len * half;
    if (gid >= total_pairs || half == 0u) return;

    unsigned long long tmp = gid;
    unsigned int p = (unsigned int)(tmp % half);
    tmp /= half;
    unsigned int s = (unsigned int)(tmp % seq_len);
    tmp /= seq_len;
    unsigned int h = (unsigned int)(tmp % num_heads);
    unsigned int b = (unsigned int)(tmp / num_heads);

    unsigned long long base = ((((unsigned long long)b * num_heads + h) * seq_len + s) * head_dim);
    unsigned long long i0 = (interleaved != 0) ? (base + (unsigned long long)(2u * p)) : (base + p);
    unsigned long long i1 = (interleaved != 0) ? (base + (unsigned long long)(2u * p + 1u)) : (base + p + half);
    unsigned long long cs_idx = (unsigned long long)(pos_offset + s) * half + p;

    float x0 = fire_load_elem(x, i0, dtype_code);
    float x1 = fire_load_elem(x, i1, dtype_code);
    float c = fire_load_elem(cos_table, cs_idx, dtype_code);
    float sn = fire_load_elem(sin_table, cs_idx, dtype_code);

    fire_store_elem(out, i0, dtype_code, x0 * c - x1 * sn);
    fire_store_elem(out, i1, dtype_code, x0 * sn + x1 * c);
}
"#
);

// Catalog Exports

/// Catalog of `(entry_symbol_name, cuda_cpp_source)` pairs for all 31 extended Wave 2–10 CUDA kernels.
pub fn extended_kernel_catalog() -> &'static [(&'static str, &'static str)] {
    &[
        // Reductions & Norms (5)
        ("fire_cuda_reduce_axis", CUDA_REDUCE_AXIS_SRC),
        ("fire_cuda_argmax", CUDA_ARGMAX_SRC),
        ("fire_cuda_layer_norm_fwd", CUDA_LAYER_NORM_FWD_SRC),
        ("fire_cuda_layer_norm_bwd", CUDA_LAYER_NORM_BWD_SRC),
        ("fire_cuda_rms_norm_bwd", CUDA_RMS_NORM_BWD_SRC),
        // Losses, Attention & Embeddings (6)
        ("fire_cuda_cross_entropy_fwd", CUDA_CROSS_ENTROPY_FWD_SRC),
        ("fire_cuda_cross_entropy_bwd", CUDA_CROSS_ENTROPY_BWD_SRC),
        ("fire_cuda_embedding_fwd", CUDA_EMBEDDING_FWD_SRC),
        (
            "fire_cuda_embedding_bwd_atomic",
            CUDA_EMBEDDING_BWD_ATOMIC_SRC,
        ),
        ("fire_cuda_sdpa_tiled_fwd", CUDA_SDPA_TILED_FWD_SRC),
        ("fire_cuda_rope_fwd", CUDA_ROPE_FWD_SRC),
        // Spatial & Vision (4)
        ("fire_cuda_conv2d_fwd", CUDA_CONV2D_FWD_SRC),
        ("fire_cuda_pool2d_fwd", CUDA_POOL2D_FWD_SRC),
        ("fire_cuda_affine_grid_2d", CUDA_AFFINE_GRID_2D_SRC),
        ("fire_cuda_grid_sample_2d_fwd", CUDA_GRID_SAMPLE_2D_FWD_SRC),
        // Low-Bit Quantization (5)
        ("fire_cuda_int8_linear", CUDA_INT8_LINEAR_SRC),
        ("fire_cuda_int4_linear", CUDA_INT4_LINEAR_SRC),
        ("fire_cuda_nf4_linear", CUDA_NF4_LINEAR_SRC),
        (
            "fire_cuda_fake_quantize_per_tensor",
            CUDA_FAKE_QUANTIZE_PER_TENSOR_SRC,
        ),
        (
            "fire_cuda_fake_quantize_per_channel",
            CUDA_FAKE_QUANTIZE_PER_CHANNEL_SRC,
        ),
        // Scans, Search & Indexing (6)
        ("fire_cuda_cumsum_scan", CUDA_CUMSUM_SCAN_SRC),
        ("fire_cuda_cummax_cummin", CUDA_CUMMAX_CUMMIN_SRC),
        ("fire_cuda_logcumsumexp", CUDA_LOGCUMSUMEXP_SRC),
        ("fire_cuda_searchsorted", CUDA_SEARCHSORTED_SRC),
        ("fire_cuda_isin", CUDA_ISIN_SRC),
        ("fire_cuda_scatter_add", CUDA_SCATTER_ADD_SRC),
        // Wave 10 Complementary Math & Masked (5)
        ("fire_cuda_cdist_fwd", CUDA_CDIST_FWD_SRC),
        ("fire_cuda_special_unary", CUDA_SPECIAL_UNARY_SRC),
        ("fire_cuda_special_binary", CUDA_SPECIAL_BINARY_SRC),
        ("fire_cuda_bitwise_int", CUDA_BITWISE_INT_SRC),
        ("fire_cuda_masked_reduce", CUDA_MASKED_REDUCE_SRC),
    ]
}

/// Returns the combined standalone NVRTC kernel catalog (`core_kernel_catalog()` +
/// `extended_kernel_catalog()` + `wave12_kernel_catalog()` — 56 kernels total).
pub fn full_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    let core = core_kernel_catalog();
    let ext = extended_kernel_catalog();
    let w12 = wave12_kernel_catalog();
    let mut all = Vec::with_capacity(core.len() + ext.len() + w12.len());
    all.extend_from_slice(core);
    all.extend_from_slice(ext);
    all.extend_from_slice(&w12);
    all
}

/// Returns every standalone CUDA kernel entry symbol name in [`full_kernel_catalog()`] (all 56).
pub fn cuda_kernel_names() -> Vec<&'static str> {
    full_kernel_catalog()
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}
