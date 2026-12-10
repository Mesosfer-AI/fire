//! Wave 10 Group 22 extended standalone NVRTC CUDA C++ kernels covering Waves 2–10.
//!
//! Every kernel source compiles standalone through NVRTC with zero external CUDA SDK `#include`
//! directives and reuses the self-contained F32/F16/BF16/F8E4M3Fn/F8E5M2 conversion preamble from
//! [`crate::cuda::kernels`].

use fire_types::{DType, FireError, FireResult};

use crate::cuda::kernels::{core_kernel_catalog, cuda_dtype_header_str};
use crate::cuda::kernels_wave12::wave12_kernel_catalog;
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

// ============================================================================
// 1. Reductions & Norms
// ============================================================================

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

/// CUDA C++ axis argmax/argmin kernel (`fire_cuda_argmax`) writing compact `I32` indices.
pub const CUDA_ARGMAX_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_argmax(
    const unsigned char* __restrict__ x,
    int* __restrict__ out_indices,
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
    int best_idx = 0;
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
        if (!isnan(best)) {
            bool better = isnan(v) || ((find_min != 0) ? (v < best) : (v > best));
            if (better) {
                best = v;
                best_idx = (int)a;
            }
        }
    }
    out_indices[slice] = best_idx;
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

// ============================================================================
// 2. Losses, Attention & Embeddings
// ============================================================================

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

// ============================================================================
// 3. Spatial & Vision
// ============================================================================

/// CUDA C++ NCHW 2D convolution forward kernel (`fire_cuda_conv2d_fwd`) supporting groups, stride, padding, dilation, and bias.
pub const CUDA_CONV2D_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_conv2d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned int n,
    unsigned int c_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_h,
    unsigned int pad_w,
    unsigned int dil_h,
    unsigned int dil_w,
    unsigned int groups,
    int has_bias,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)n * c_out * h_out * w_out;
    if (gid >= total || groups == 0u || c_in < groups || c_out < groups) return;

    unsigned long long tmp = gid;
    unsigned int ow = (unsigned int)(tmp % w_out);
    tmp /= w_out;
    unsigned int oh = (unsigned int)(tmp % h_out);
    tmp /= h_out;
    unsigned int oc = (unsigned int)(tmp % c_out);
    unsigned int b = (unsigned int)(tmp / c_out);

    unsigned int c_in_per_group = c_in / groups;
    unsigned int c_out_per_group = c_out / groups;
    unsigned int g = oc / c_out_per_group;
    unsigned int ic_start = g * c_in_per_group;

    float acc = (has_bias != 0) ? fire_load_elem(bias, oc, dtype_code) : 0.0f;
    for (unsigned int ic = 0u; ic < c_in_per_group; ++ic) {
        unsigned long long in_c_base = ((unsigned long long)b * c_in + (ic_start + ic)) * h_in * w_in;
        unsigned long long w_c_base = ((unsigned long long)oc * c_in_per_group + ic) * k_h * k_w;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            long long ih = (long long)oh * stride_h - (long long)pad_h + (long long)kh * dil_h;
            if (ih < 0LL || ih >= (long long)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                long long iw = (long long)ow * stride_w - (long long)pad_w + (long long)kw * dil_w;
                if (iw < 0LL || iw >= (long long)w_in) continue;
                float iv = fire_load_elem(input, in_c_base + (unsigned long long)ih * w_in + (unsigned long long)iw, dtype_code);
                float wv = fire_load_elem(weight, w_c_base + (unsigned long long)kh * k_w + kw, dtype_code);
                acc += iv * wv;
            }
        }
    }
    fire_store_elem(out, gid, dtype_code, acc);
}
"#
);

/// CUDA C++ NCHW 2D max/avg pooling forward kernel (`fire_cuda_pool2d_fwd`).
pub const CUDA_POOL2D_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_pool2d_fwd(
    const unsigned char* __restrict__ input,
    unsigned char* __restrict__ out,
    int* __restrict__ max_indices,
    unsigned int n,
    unsigned int c,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_h,
    unsigned int pad_w,
    int pool_mode,
    int count_include_pad,
    int write_indices,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)n * c * h_out * w_out;
    if (gid >= total) return;

    unsigned long long tmp = gid;
    unsigned int ow = (unsigned int)(tmp % w_out);
    tmp /= w_out;
    unsigned int oh = (unsigned int)(tmp % h_out);
    tmp /= h_out;
    unsigned int ch = (unsigned int)(tmp % c);
    unsigned int b = (unsigned int)(tmp / c);

    unsigned long long base = ((unsigned long long)b * c + ch) * h_in * w_in;
    if (pool_mode == 0) {
        float best = __uint_as_float(0xFF800000u);
        int best_idx = 0;
        bool initialized = false;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            long long ih = (long long)oh * stride_h - (long long)pad_h + (long long)kh;
            if (ih < 0LL || ih >= (long long)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                long long iw = (long long)ow * stride_w - (long long)pad_w + (long long)kw;
                if (iw < 0LL || iw >= (long long)w_in) continue;
                unsigned long long spatial = (unsigned long long)ih * w_in + (unsigned long long)iw;
                float v = fire_load_elem(input, base + spatial, dtype_code);
                if (!initialized || (!isnan(best) && (isnan(v) || v > best))) {
                    best = v;
                    best_idx = (int)spatial;
                    initialized = true;
                }
            }
        }
        fire_store_elem(out, gid, dtype_code, best);
        if (write_indices != 0) max_indices[gid] = best_idx;
    } else {
        float acc = 0.0f;
        unsigned int valid = 0u;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            long long ih = (long long)oh * stride_h - (long long)pad_h + (long long)kh;
            if (ih < 0LL || ih >= (long long)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                long long iw = (long long)ow * stride_w - (long long)pad_w + (long long)kw;
                if (iw < 0LL || iw >= (long long)w_in) continue;
                acc += fire_load_elem(input, base + (unsigned long long)ih * w_in + (unsigned long long)iw, dtype_code);
                valid += 1u;
            }
        }
        unsigned int denom = (count_include_pad != 0) ? (k_h * k_w) : valid;
        float avg = (denom > 0u) ? (acc / (float)denom) : 0.0f;
        fire_store_elem(out, gid, dtype_code, avg);
    }
}
"#
);

/// CUDA C++ 2D affine sampling grid generator (`fire_cuda_affine_grid_2d`).
pub const CUDA_AFFINE_GRID_2D_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_affine_grid_2d(
    const unsigned char* __restrict__ theta,
    unsigned char* __restrict__ grid,
    unsigned int n,
    unsigned int h,
    unsigned int w,
    int align_corners,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)n * h * w;
    if (gid >= total) return;

    unsigned long long tmp = gid;
    unsigned int x = (unsigned int)(tmp % w);
    tmp /= w;
    unsigned int y = (unsigned int)(tmp % h);
    unsigned int b = (unsigned int)(tmp / h);

    float bx = 0.0f;
    float by = 0.0f;
    if (align_corners != 0) {
        bx = (w > 1u) ? (-1.0f + 2.0f * (float)x / (float)(w - 1u)) : 0.0f;
        by = (h > 1u) ? (-1.0f + 2.0f * (float)y / (float)(h - 1u)) : 0.0f;
    } else {
        bx = (w > 0u) ? ((2.0f * (float)x + 1.0f) / (float)w - 1.0f) : 0.0f;
        by = (h > 0u) ? ((2.0f * (float)y + 1.0f) / (float)h - 1.0f) : 0.0f;
    }

    unsigned long long t_base = (unsigned long long)b * 6ULL;
    float t00 = fire_load_elem(theta, t_base + 0ULL, dtype_code);
    float t01 = fire_load_elem(theta, t_base + 1ULL, dtype_code);
    float t02 = fire_load_elem(theta, t_base + 2ULL, dtype_code);
    float t10 = fire_load_elem(theta, t_base + 3ULL, dtype_code);
    float t11 = fire_load_elem(theta, t_base + 4ULL, dtype_code);
    float t12 = fire_load_elem(theta, t_base + 5ULL, dtype_code);

    unsigned long long out_base = gid * 2ULL;
    fire_store_elem(grid, out_base + 0ULL, dtype_code, t00 * bx + t01 * by + t02);
    fire_store_elem(grid, out_base + 1ULL, dtype_code, t10 * bx + t11 * by + t12);
}
"#
);

/// CUDA C++ 4D NCHW grid_sample forward kernel (`fire_cuda_grid_sample_2d_fwd`) supporting bilinear/nearest/bicubic and zeros/border/reflection padding.
pub const CUDA_GRID_SAMPLE_2D_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_gs_unnorm(float coord, unsigned int size, int align_corners) {
    if (align_corners != 0) {
        return ((coord + 1.0f) * 0.5f) * (float)(size - 1u);
    }
    return ((coord + 1.0f) * (float)size - 1.0f) * 0.5f;
}

__device__ __forceinline__ float fire_gs_clip(float v, unsigned int size) {
    if (v < 0.0f) return 0.0f;
    float hi = (float)(size - 1u);
    return (v > hi) ? hi : v;
}

__device__ __forceinline__ float fire_gs_reflect(float v, long long twice_low, long long twice_high) {
    if (twice_low == twice_high) return 0.0f;
    float min_v = (float)twice_low * 0.5f;
    float span = (float)(twice_high - twice_low) * 0.5f;
    float rel = fabsf(v - min_v);
    float extra = fmodf(rel, span);
    int odd = (fmodf(floorf(rel / span), 2.0f) != 0.0f) ? 1 : 0;
    return (odd == 0) ? (extra + min_v) : (span - extra + min_v);
}

__device__ __forceinline__ float fire_gs_coord(float coord, unsigned int size, int pad_mode, int align_corners) {
    float c = fire_gs_unnorm(coord, size, align_corners);
    if (pad_mode == 1) return fire_gs_clip(c, size);
    if (pad_mode == 2) {
        long long tl = (align_corners != 0) ? 0LL : -1LL;
        long long th = (align_corners != 0) ? (2LL * ((long long)size - 1LL)) : (2LL * (long long)size - 1LL);
        return fire_gs_clip(fire_gs_reflect(c, tl, th), size);
    }
    return c;
}

__device__ __forceinline__ float fire_gs_sample_pt(
    const unsigned char* input,
    unsigned long long base,
    long long iy,
    long long ix,
    unsigned int h_in,
    unsigned int w_in,
    int pad_mode,
    int dtype_code
) {
    if (pad_mode == 1) {
        if (iy < 0LL) iy = 0LL;
        if (iy >= (long long)h_in) iy = (long long)h_in - 1LL;
        if (ix < 0LL) ix = 0LL;
        if (ix >= (long long)w_in) ix = (long long)w_in - 1LL;
        return fire_load_elem(input, base + (unsigned long long)iy * w_in + (unsigned long long)ix, dtype_code);
    }
    if (iy >= 0LL && iy < (long long)h_in && ix >= 0LL && ix < (long long)w_in) {
        return fire_load_elem(input, base + (unsigned long long)iy * w_in + (unsigned long long)ix, dtype_code);
    }
    return 0.0f;
}

__device__ __forceinline__ float fire_gs_cubic_interp(float p0, float p1, float p2, float p3, float t) {
    const float A = -0.75f;
    float x1 = t;
    float x2 = 1.0f - t;
    float c0 = ((A * (x1 + 1.0f) - 5.0f * A) * (x1 + 1.0f) + 8.0f * A) * (x1 + 1.0f) - 4.0f * A;
    float c1 = ((A + 2.0f) * x1 - (A + 3.0f)) * x1 * x1 + 1.0f;
    float c2 = ((A + 2.0f) * x2 - (A + 3.0f)) * x2 * x2 + 1.0f;
    float c3 = ((A * (x2 + 1.0f) - 5.0f * A) * (x2 + 1.0f) + 8.0f * A) * (x2 + 1.0f) - 4.0f * A;
    return p0 * c0 + p1 * c1 + p2 * c2 + p3 * c3;
}

extern "C" __global__ void fire_cuda_grid_sample_2d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ grid,
    unsigned char* __restrict__ out,
    unsigned int n,
    unsigned int c,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    int mode,
    int padding_mode,
    int align_corners,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)n * c * h_out * w_out;
    if (gid >= total || h_in == 0u || w_in == 0u) return;

    unsigned long long tmp = gid;
    unsigned int ox = (unsigned int)(tmp % w_out);
    tmp /= w_out;
    unsigned int oy = (unsigned int)(tmp % h_out);
    tmp /= h_out;
    unsigned int ch = (unsigned int)(tmp % c);
    unsigned int b = (unsigned int)(tmp / c);

    unsigned long long g_idx = (((unsigned long long)b * h_out + oy) * w_out + ox) * 2ULL;
    float gx = fire_load_elem(grid, g_idx, dtype_code);
    float gy = fire_load_elem(grid, g_idx + 1ULL, dtype_code);

    float ix = fire_gs_coord(gx, w_in, padding_mode, align_corners);
    float iy = fire_gs_coord(gy, h_in, padding_mode, align_corners);
    unsigned long long in_base = ((unsigned long long)b * c + ch) * h_in * w_in;

    float val = 0.0f;
    if (mode == 1) {
        long long nx = isfinite(ix) ? (long long)rintf(ix) : -10LL;
        long long ny = isfinite(iy) ? (long long)rintf(iy) : -10LL;
        val = fire_gs_sample_pt(input, in_base, ny, nx, h_in, w_in, padding_mode, dtype_code);
    } else if (mode == 2) {
        long long ix0 = isfinite(ix) ? (long long)floorf(ix) : -10LL;
        long long iy0 = isfinite(iy) ? (long long)floorf(iy) : -10LL;
        float tx = ix - (float)ix0;
        float ty = iy - (float)iy0;
        float rows[4];
        for (int r = 0; r < 4; ++r) {
            long long ry = iy0 - 1LL + r;
            float p0 = fire_gs_sample_pt(input, in_base, ry, ix0 - 1LL, h_in, w_in, padding_mode, dtype_code);
            float p1 = fire_gs_sample_pt(input, in_base, ry, ix0, h_in, w_in, padding_mode, dtype_code);
            float p2 = fire_gs_sample_pt(input, in_base, ry, ix0 + 1LL, h_in, w_in, padding_mode, dtype_code);
            float p3 = fire_gs_sample_pt(input, in_base, ry, ix0 + 2LL, h_in, w_in, padding_mode, dtype_code);
            rows[r] = fire_gs_cubic_interp(p0, p1, p2, p3, tx);
        }
        val = fire_gs_cubic_interp(rows[0], rows[1], rows[2], rows[3], ty);
    } else {
        long long ix0 = isfinite(ix) ? (long long)floorf(ix) : -10LL;
        long long iy0 = isfinite(iy) ? (long long)floorf(iy) : -10LL;
        float dx = ix - (float)ix0;
        float dy = iy - (float)iy0;
        float nw = fire_gs_sample_pt(input, in_base, iy0, ix0, h_in, w_in, padding_mode, dtype_code);
        float ne = fire_gs_sample_pt(input, in_base, iy0, ix0 + 1LL, h_in, w_in, padding_mode, dtype_code);
        float sw = fire_gs_sample_pt(input, in_base, iy0 + 1LL, ix0, h_in, w_in, padding_mode, dtype_code);
        float se = fire_gs_sample_pt(input, in_base, iy0 + 1LL, ix0 + 1LL, h_in, w_in, padding_mode, dtype_code);
        val = (1.0f - dy) * ((1.0f - dx) * nw + dx * ne) + dy * ((1.0f - dx) * sw + dx * se);
    }
    fire_store_elem(out, gid, dtype_code, val);
}
"#
);

// ============================================================================
// 4. Low-Bit Quantization
// ============================================================================

/// CUDA C++ per-channel INT8 weight linear kernel (`fire_cuda_int8_linear`).
pub const CUDA_INT8_LINEAR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_int8_linear(
    const unsigned char* __restrict__ x,
    const signed char* __restrict__ w_i8,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long s_off,
    unsigned long long b_off,
    unsigned int m,
    unsigned int out_features,
    unsigned int in_features,
    int has_bias,
    int dtype_code
) {
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || o >= out_features) return;

    unsigned long long x_base = x_off + (unsigned long long)row * in_features;
    unsigned long long w_base = w_off + (unsigned long long)o * in_features;
    float scale = scales[s_off + (unsigned long long)o];

    float acc = 0.0f;
    for (unsigned int k = 0u; k < in_features; ++k) {
        float xv = fire_load_elem(x, x_base + k, dtype_code);
        float wv = (float)w_i8[w_base + k];
        acc += xv * wv;
    }
    float res = acc * scale;
    if (has_bias != 0) {
        res += fire_load_elem(bias, b_off + (unsigned long long)o, dtype_code);
    }
    fire_store_elem(out, (unsigned long long)row * out_features + o, dtype_code, res);
}
"#
);

/// CUDA C++ packed group-quantized INT4 linear kernel (`fire_cuda_int4_linear`).
pub const CUDA_INT4_LINEAR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_int4_linear(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ w_packed,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ zeros,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long s_off,
    unsigned long long z_off,
    unsigned long long b_off,
    unsigned int m,
    unsigned int out_features,
    unsigned int in_features,
    unsigned int packed_cols,
    unsigned int group_size,
    unsigned int num_groups,
    int has_zeros,
    int has_bias,
    int dtype_code
) {
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || o >= out_features || group_size == 0u) return;

    unsigned long long x_base = x_off + (unsigned long long)row * in_features;
    unsigned long long w_row = w_off + (unsigned long long)o * packed_cols;
    unsigned long long g_row = (unsigned long long)o * num_groups;

    float acc = 0.0f;
    for (unsigned int k = 0u; k < in_features; ++k) {
        unsigned int packed = (unsigned int)w_packed[w_row + (k >> 1u)];
        unsigned int nibble = ((k & 1u) == 0u) ? (packed & 0x0Fu) : ((packed >> 4u) & 0x0Fu);
        unsigned long long g_idx = g_row + (unsigned long long)(k / group_size);
        float s = scales[s_off + g_idx];
        float zp = (has_zeros != 0) ? (float)zeros[z_off + g_idx] : 8.0f;
        float w_hat = ((float)nibble - zp) * s;
        float xv = fire_load_elem(x, x_base + k, dtype_code);
        acc += xv * w_hat;
    }
    if (has_bias != 0) {
        acc += fire_load_elem(bias, b_off + (unsigned long long)o, dtype_code);
    }
    fire_store_elem(out, (unsigned long long)row * out_features + o, dtype_code, acc);
}
"#
);

/// CUDA C++ QLoRA NF4 linear kernel (`fire_cuda_nf4_linear`) with exact 16-entry codebook and optional double quantization.
pub const CUDA_NF4_LINEAR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_nf4_codebook(unsigned int nibble) {
    const float cb[16] = {
        -1.0f,
        -0.6961928009986877f,
        -0.5250730514526367f,
        -0.39491748809814453f,
        -0.28444138169288635f,
        -0.18477343022823334f,
        -0.09105003625154495f,
        0.0f,
        0.07958029955625534f,
        0.16093020141124725f,
        0.24611230194568634f,
        0.33791524171829224f,
        0.44070982933044434f,
        0.5626170039176941f,
        0.7229568362236023f,
        1.0f
    };
    return cb[nibble & 0x0Fu];
}

extern "C" __global__ void fire_cuda_nf4_linear(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ w_packed,
    const unsigned char* __restrict__ absmax,
    const float* __restrict__ dq_scales,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long abs_off,
    unsigned long long dq_off,
    unsigned long long b_off,
    unsigned int m,
    unsigned int out_features,
    unsigned int in_features,
    unsigned long long block_size,
    unsigned long long dq_block_size,
    int has_dq,
    int has_bias,
    int dtype_code
) {
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || o >= out_features || block_size == 0ULL) return;
    if (has_dq != 0 && dq_block_size == 0ULL) return;

    unsigned long long x_base = x_off + (unsigned long long)row * in_features;
    unsigned long long w_row_elem = (unsigned long long)o * in_features;

    float acc = 0.0f;
    for (unsigned int k = 0u; k < in_features; ++k) {
        unsigned long long flat = w_row_elem + k;
        unsigned int packed = (unsigned int)w_packed[w_off + (flat >> 1ULL)];
        unsigned int nibble = ((flat & 1ULL) == 0ULL) ? (packed & 0x0Fu) : ((packed >> 4u) & 0x0Fu);
        unsigned long long blk = flat / block_size;
        float s;
        if (has_dq != 0) {
            float q_abs = (float)absmax[abs_off + blk];
            float s2 = dq_scales[dq_off + (blk / dq_block_size)];
            s = q_abs * s2;
        } else {
            s = ((const float*)absmax)[abs_off + blk];
        }
        float w_hat = fire_nf4_codebook(nibble) * s;
        float xv = fire_load_elem(x, x_base + k, dtype_code);
        acc += xv * w_hat;
    }
    if (has_bias != 0) {
        acc += fire_load_elem(bias, b_off + (unsigned long long)o, dtype_code);
    }
    fire_store_elem(out, (unsigned long long)row * out_features + o, dtype_code, acc);
}
"#
);

/// CUDA C++ per-tensor fake quantization kernel (`fire_cuda_fake_quantize_per_tensor`) with optional STE mask.
pub const CUDA_FAKE_QUANTIZE_PER_TENSOR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_fake_quantize_per_tensor(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned char* __restrict__ mask_out,
    unsigned long long x_off,
    unsigned long long n,
    float scale,
    int zero_point,
    int quant_min,
    int quant_max,
    int write_mask,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float v = fire_load_elem(x, x_off + idx, dtype_code);
    float q = rintf(v / scale) + (float)zero_point;
    float qmin = (float)quant_min;
    float qmax = (float)quant_max;
    unsigned char in_range = (q >= qmin && q <= qmax) ? (unsigned char)1u : (unsigned char)0u;
    float qc = fminf(fmaxf(q, qmin), qmax);
    float dq = (qc - (float)zero_point) * scale;
    fire_store_elem(out, idx, dtype_code, dq);
    if (write_mask != 0) {
        mask_out[idx] = in_range;
    }
}
"#
);

/// CUDA C++ per-channel fake quantization kernel (`fire_cuda_fake_quantize_per_channel`) with optional STE mask.
pub const CUDA_FAKE_QUANTIZE_PER_CHANNEL_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_fake_quantize_per_channel(
    const unsigned char* __restrict__ x,
    const float* __restrict__ scales,
    const int* __restrict__ zero_points,
    unsigned char* __restrict__ out,
    unsigned char* __restrict__ mask_out,
    unsigned long long x_off,
    unsigned long long n,
    unsigned long long channels,
    unsigned long long inner,
    int quant_min,
    int quant_max,
    int write_mask,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || channels == 0ULL || inner == 0ULL) return;

    unsigned long long ch = (idx / inner) % channels;
    float scale = scales[ch];
    int zp = zero_points[ch];
    float v = fire_load_elem(x, x_off + idx, dtype_code);
    float q = rintf(v / scale) + (float)zp;
    float qmin = (float)quant_min;
    float qmax = (float)quant_max;
    unsigned char in_range = (q >= qmin && q <= qmax) ? (unsigned char)1u : (unsigned char)0u;
    float qc = fminf(fmaxf(q, qmin), qmax);
    float dq = (qc - (float)zp) * scale;
    fire_store_elem(out, idx, dtype_code, dq);
    if (write_mask != 0) {
        mask_out[idx] = in_range;
    }
}
"#
);

// ============================================================================
// 5. Scans, Search & Indexing
// ============================================================================

/// CUDA C++ prefix sum / prefix product scan kernel (`fire_cuda_cumsum_scan`).
pub const CUDA_CUMSUM_SCAN_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_cumsum_scan(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int exclusive,
    int reverse,
    int op_mode,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float acc = (op_mode != 0) ? 1.0f : 0.0f;
    for (unsigned long long step = 0ULL; step < axis; ++step) {
        unsigned long long a = (reverse != 0) ? (axis - 1ULL - step) : step;
        unsigned long long pos = base + a * inner;
        float v = fire_load_elem(x, x_off + pos, dtype_code);
        if (exclusive != 0) {
            fire_store_elem(out, pos, dtype_code, acc);
            acc = (op_mode != 0) ? (acc * v) : (acc + v);
        } else {
            acc = (op_mode != 0) ? (acc * v) : (acc + v);
            fire_store_elem(out, pos, dtype_code, acc);
        }
    }
}
"#
);

/// CUDA C++ cumulative max / min with running argmax / argmin indices (`fire_cuda_cummax_cummin`).
pub const CUDA_CUMMAX_CUMMIN_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_cummax_cummin(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ values_out,
    int* __restrict__ indices_out,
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
    int best_idx = 0;
    fire_store_elem(values_out, base, dtype_code, best);
    indices_out[base] = best_idx;

    for (unsigned long long a = 1ULL; a < axis; ++a) {
        unsigned long long pos = base + a * inner;
        float v = fire_load_elem(x, x_off + pos, dtype_code);
        if (!isnan(best)) {
            bool better = isnan(v) || ((find_min != 0) ? (v <= best) : (v >= best));
            if (better) {
                best = v;
                best_idx = (int)a;
            }
        }
        fire_store_elem(values_out, pos, dtype_code, best);
        indices_out[pos] = best_idx;
    }
}
"#
);

/// CUDA C++ numerically stable log-cumulative-sum-exp scan kernel (`fire_cuda_logcumsumexp`).
pub const CUDA_LOGCUMSUMEXP_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_logcumsumexp(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float acc = fire_load_elem(x, x_off + base, dtype_code);
    fire_store_elem(out, base, dtype_code, acc);
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        unsigned long long pos = base + a * inner;
        float v = fire_load_elem(x, x_off + pos, dtype_code);
        if (isnan(acc) || isnan(v)) {
            acc = __uint_as_float(0x7FC00000u);
        } else {
            float hi = fmaxf(acc, v);
            float lo = fminf(acc, v);
            acc = isinf(hi) ? hi : (hi + log1pf(expf(lo - hi)));
        }
        fire_store_elem(out, pos, dtype_code, acc);
    }
}
"#
);

/// CUDA C++ batched binary search kernel (`fire_cuda_searchsorted`) supporting lower/upper bound and 1D broadcast.
pub const CUDA_SEARCHSORTED_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_searchsorted(
    const unsigned char* __restrict__ sorted,
    const unsigned char* __restrict__ values,
    int* __restrict__ out_indices,
    unsigned long long sorted_off,
    unsigned long long values_off,
    unsigned long long num_rows,
    unsigned long long sorted_rows,
    unsigned long long sorted_len,
    unsigned long long values_per_row,
    int right,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_rows * values_per_row;
    if (gid >= total || values_per_row == 0ULL) return;

    unsigned long long row = gid / values_per_row;
    unsigned long long s_row = (sorted_rows == 1ULL) ? 0ULL : row;
    unsigned long long s_base = sorted_off + s_row * sorted_len;
    float q = fire_load_elem(values, values_off + gid, dtype_code);

    if (isnan(q)) {
        out_indices[gid] = (int)sorted_len;
        return;
    }

    unsigned long long lo = 0ULL;
    unsigned long long hi = sorted_len;
    while (lo < hi) {
        unsigned long long mid = lo + ((hi - lo) >> 1ULL);
        float sv = fire_load_elem(sorted, s_base + mid, dtype_code);
        bool go_right = (right != 0) ? (sv <= q) : (sv < q);
        if (go_right) {
            lo = mid + 1ULL;
        } else {
            hi = mid;
        }
    }
    out_indices[gid] = (int)lo;
}
"#
);

/// CUDA C++ elementwise set membership kernel (`fire_cuda_isin`).
pub const CUDA_ISIN_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_isin(
    const unsigned char* __restrict__ elements,
    const unsigned char* __restrict__ test_elements,
    unsigned char* __restrict__ out_bool,
    unsigned long long elem_off,
    unsigned long long test_off,
    unsigned long long num_elements,
    unsigned long long num_test,
    int invert,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float target = fire_load_elem(elements, elem_off + idx, dtype_code);
    bool found = false;
    for (unsigned long long t = 0ULL; t < num_test; ++t) {
        float tv = fire_load_elem(test_elements, test_off + t, dtype_code);
        if (target == tv) {
            found = true;
            break;
        }
    }
    bool res = (invert != 0) ? !found : found;
    out_bool[idx] = res ? (unsigned char)1u : (unsigned char)0u;
}
"#
);

/// CUDA C++ atomic scatter-add along an arbitrary axis (`fire_cuda_scatter_add`).
pub const CUDA_SCATTER_ADD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_scatter_add(
    const unsigned char* __restrict__ src,
    const int* __restrict__ index,
    float* __restrict__ dst_f32,
    unsigned long long src_off,
    unsigned long long outer,
    unsigned long long dst_axis,
    unsigned long long src_axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * src_axis * inner;
    if (gid >= total || inner == 0ULL || src_axis == 0ULL) return;

    unsigned long long tmp = gid;
    unsigned long long i = tmp % inner;
    tmp /= inner;
    unsigned long long sa = tmp % src_axis;
    unsigned long long o = tmp / src_axis;

    int dst_idx = index[gid];
    if (dst_idx < 0 || (unsigned long long)dst_idx >= dst_axis) return;

    unsigned long long dst_pos = (o * dst_axis + (unsigned long long)dst_idx) * inner + i;
    float v = fire_load_elem(src, src_off + (o * src_axis + sa) * inner + i, dtype_code);
    atomicAdd(&dst_f32[dst_pos], v);
}
"#
);

// ============================================================================
// 6. Wave 10 Complementary Math & Masked Ops
// ============================================================================

/// CUDA C++ batched pairwise Lp distance kernel (`fire_cuda_cdist_fwd`) supporting `p=0, 1, 2, inf`, and arbitrary `p > 0`.
pub const CUDA_CDIST_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_cdist_fwd(
    const unsigned char* __restrict__ x1,
    const unsigned char* __restrict__ x2,
    unsigned char* __restrict__ out,
    unsigned long long x1_off,
    unsigned long long x2_off,
    unsigned int batch,
    unsigned int n1,
    unsigned int n2,
    unsigned int d,
    float p,
    int dtype_code
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int b = blockIdx.z;
    if (b >= batch || i >= n1 || j >= n2) return;

    unsigned long long row1 = x1_off + ((unsigned long long)b * n1 + i) * d;
    unsigned long long row2 = x2_off + ((unsigned long long)b * n2 + j) * d;

    float res = 0.0f;
    if (p == 0.0f) {
        float cnt = 0.0f;
        for (unsigned int k = 0u; k < d; ++k) {
            float diff = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code));
            if (isnan(diff)) {
                cnt = diff;
                break;
            }
            if (diff != 0.0f) cnt += 1.0f;
        }
        res = cnt;
    } else if (p == 1.0f) {
        float acc = 0.0f;
        for (unsigned int k = 0u; k < d; ++k) {
            acc += fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code));
        }
        res = acc;
    } else if (p == 2.0f) {
        float max_abs = 0.0f;
        bool has_nan = false;
        for (unsigned int k = 0u; k < d; ++k) {
            float diff = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code));
            if (isnan(diff)) {
                has_nan = true;
                break;
            }
            if (diff > max_abs) max_abs = diff;
        }
        if (has_nan) {
            res = __uint_as_float(0x7FC00000u);
        } else if (max_abs == 0.0f || isinf(max_abs)) {
            res = max_abs;
        } else {
            float acc = 0.0f;
            for (unsigned int k = 0u; k < d; ++k) {
                float scaled = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code)) / max_abs;
                acc += scaled * scaled;
            }
            res = max_abs * sqrtf(acc);
        }
    } else if (isinf(p) && p > 0.0f) {
        float best = 0.0f;
        for (unsigned int k = 0u; k < d; ++k) {
            float diff = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code));
            if (isnan(diff) || (!isnan(best) && diff > best)) best = diff;
        }
        res = best;
    } else {
        float max_abs = 0.0f;
        bool has_nan = false;
        for (unsigned int k = 0u; k < d; ++k) {
            float diff = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code));
            if (isnan(diff)) {
                has_nan = true;
                break;
            }
            if (diff > max_abs) max_abs = diff;
        }
        if (has_nan) {
            res = __uint_as_float(0x7FC00000u);
        } else if (max_abs == 0.0f || isinf(max_abs)) {
            res = max_abs;
        } else {
            float acc = 0.0f;
            for (unsigned int k = 0u; k < d; ++k) {
                float scaled = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code)) / max_abs;
                acc += powf(scaled, p);
            }
            res = max_abs * powf(acc, 1.0f / p);
        }
    }

    fire_store_elem(out, ((unsigned long long)b * n1 + i) * n2 + j, dtype_code, res);
}
"#
);

/// CUDA C++ special unary math kernel (`fire_cuda_special_unary`) covering 20 `fire.special` functions.
pub const CUDA_SPECIAL_UNARY_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_digammaf(float x) {
    if (isnan(x)) return x;
    if (x == 0.0f) return copysignf(__uint_as_float(0x7F800000u), -x);
    float res = 0.0f;
    if (x < 0.0f) {
        const float PI = 3.14159265358979323846f;
        if (x == floorf(x)) return __uint_as_float(0x7FC00000u);
        float frac = x - floorf(x);
        if (frac == 0.0f) return __uint_as_float(0x7FC00000u);
        res = -PI / tanf(PI * ((frac == 1.0f) ? x : frac));
        x = 1.0f - x;
    }
    while (x < 6.0f) {
        res -= 1.0f / x;
        x += 1.0f;
    }
    float inv = 1.0f / x;
    float inv2 = inv * inv;
    res += logf(x) - 0.5f * inv
        - inv2 * (0.08333333333333333f
        - inv2 * (0.008333333333333333f
        - inv2 * (0.003968253968253968f
        - inv2 * 0.004166666666666667f)));
    return res;
}

extern "C" __global__ void fire_cuda_special_unary(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long n,
    unsigned int op_code,
    float param,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float v = fire_load_elem(x, x_off + idx, dtype_code);
    float r = v;
    switch (op_code) {
        case 0u:  r = erff(v); break;
        case 1u:  r = erfcf(v); break;
        case 2u:  r = erfinvf(v); break;
        case 3u:  r = exp2f(v); break;
        case 4u:  r = log2f(v); break;
        case 5u:  r = log10f(v); break;
        case 6u:  r = expm1f(v); break;
        case 7u:  r = log1pf(v); break;
        case 8u:  r = lgammaf(v); break;
        case 9u:  r = fire_digammaf(v); break;
        case 10u: {
            float z = v;
            if (param >= 0.0f && !isnan(z)) {
                z = fminf(fmaxf(z, param), 1.0f - param);
            }
            r = logf(z / (1.0f - z));
            break;
        }
        case 11u: r = 1.0f / (1.0f + expf(-v)); break;
        case 12u: {
            if (v == 0.0f) r = 1.0f;
            else {
                float px = 3.14159265358979323846f * v;
                r = sinf(px) / px;
            }
            break;
        }
        case 13u: r = normcdff(v); break;
        case 14u: r = normcdfinvf(v); break;
        case 15u: r = j0f(v); break;
        case 16u: r = j1f(v); break;
        case 17u: r = cyl_bessel_i0f(v); break;
        case 18u: r = cyl_bessel_i1f(v); break;
        case 19u: {
            if (isnan(v)) r = v;
            else if (v > 0.0f) r = -v * logf(v);
            else if (v == 0.0f) r = 0.0f;
            else r = __uint_as_float(0xFF800000u);
            break;
        }
        default:  r = v; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}
"#
);

/// CUDA C++ special binary math kernel (`fire_cuda_special_binary`) covering 10 `fire.special` binary functions.
pub const CUDA_SPECIAL_BINARY_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_lgamma_sign(float v) {
    if (v < 0.0f) {
        float f = floorf(v);
        if (v != f && fmodf(-f, 2.0f) != 0.0f) {
            return -1.0f;
        }
    }
    return 1.0f;
}

extern "C" __global__ void fire_cuda_special_binary(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = fire_load_elem(a, a_off + idx, dtype_code);
    float y = fire_load_elem(b, b_off + idx, dtype_code);
    float r = 0.0f;
    switch (op_code) {
        case 0u:
            r = (x == 0.0f && !isnan(y)) ? 0.0f : (x * logf(y));
            break;
        case 1u:
            r = (x == 0.0f && !isnan(y)) ? 0.0f : (x * log1pf(y));
            break;
        case 2u: {
            if (isnan(x) || isnan(y)) r = __uint_as_float(0x7FC00000u);
            else {
                float hi = fmaxf(x, y);
                float lo = fminf(x, y);
                r = isinf(hi) ? hi : (hi + log1pf(expf(lo - hi)));
            }
            break;
        }
        case 3u: {
            if (isnan(x) || isnan(y)) r = __uint_as_float(0x7FC00000u);
            else {
                float hi = fmaxf(x, y);
                float lo = fminf(x, y);
                r = isinf(hi) ? hi : (hi + log2f(1.0f + exp2f(lo - hi)));
            }
            break;
        }
        case 4u: r = hypotf(x, y); break;
        case 5u: r = atan2f(x, y); break;
        case 6u: r = powf(x, y); break;
        case 7u: {
            float s = fire_lgamma_sign(x) * fire_lgamma_sign(y) * fire_lgamma_sign(x + y);
            r = s * expf(lgammaf(x) + lgammaf(y) - lgammaf(x + y));
            break;
        }
        case 8u: r = copysignf(x, y); break;
        case 9u: r = fmodf(x, y); break;
        default: r = x + y; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}
"#
);

/// CUDA C++ standalone integer/boolean bitwise kernel (`fire_cuda_bitwise_int`) supporting `I32`/`I64`/`I8`/`U8`/`Bool`.
pub const CUDA_BITWISE_INT_SRC: &str = r#"
extern "C" __global__ void fire_cuda_bitwise_int(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int int_dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (int_dtype_code == 0) {
        int av = ((const int*)a)[a_off + idx];
        int bv = (op_code == 3u) ? 0 : ((const int*)b)[b_off + idx];
        int r = 0;
        if (op_code == 0u) r = av & bv;
        else if (op_code == 1u) r = av | bv;
        else if (op_code == 2u) r = av ^ bv;
        else if (op_code == 3u) r = ~av;
        else if (op_code == 4u) {
            unsigned int s = (unsigned int)bv;
            r = (s < 32u) ? (int)((unsigned int)av << s) : 0;
        } else {
            unsigned int s = (unsigned int)bv;
            r = (s < 32u) ? (av >> s) : ((av < 0) ? -1 : 0);
        }
        ((int*)out)[idx] = r;
    } else if (int_dtype_code == 1) {
        long long av = ((const long long*)a)[a_off + idx];
        long long bv = (op_code == 3u) ? 0LL : ((const long long*)b)[b_off + idx];
        long long r = 0LL;
        if (op_code == 0u) r = av & bv;
        else if (op_code == 1u) r = av | bv;
        else if (op_code == 2u) r = av ^ bv;
        else if (op_code == 3u) r = ~av;
        else if (op_code == 4u) {
            unsigned long long s = (unsigned long long)bv;
            r = (s < 64ULL) ? (long long)((unsigned long long)av << s) : 0LL;
        } else {
            unsigned long long s = (unsigned long long)bv;
            r = (s < 64ULL) ? (av >> s) : ((av < 0LL) ? -1LL : 0LL);
        }
        ((long long*)out)[idx] = r;
    } else if (int_dtype_code == 2) {
        signed char av = ((const signed char*)a)[a_off + idx];
        signed char bv = (op_code == 3u) ? (signed char)0 : ((const signed char*)b)[b_off + idx];
        int r = 0;
        if (op_code == 0u) r = ((int)av) & ((int)bv);
        else if (op_code == 1u) r = ((int)av) | ((int)bv);
        else if (op_code == 2u) r = ((int)av) ^ ((int)bv);
        else if (op_code == 3u) r = ~((int)av);
        else if (op_code == 4u) {
            unsigned int s = (unsigned int)(unsigned char)bv;
            r = (s < 8u) ? (int)((unsigned int)(unsigned char)av << s) : 0;
        } else {
            unsigned int s = (unsigned int)(unsigned char)bv;
            r = (s < 8u) ? (((int)av) >> s) : ((av < 0) ? -1 : 0);
        }
        ((signed char*)out)[idx] = (signed char)r;
    } else if (int_dtype_code == 3) {
        unsigned char av = a[a_off + idx];
        unsigned char bv = (op_code == 3u) ? (unsigned char)0u : b[b_off + idx];
        unsigned int r = 0u;
        if (op_code == 0u) r = (unsigned int)av & (unsigned int)bv;
        else if (op_code == 1u) r = (unsigned int)av | (unsigned int)bv;
        else if (op_code == 2u) r = (unsigned int)av ^ (unsigned int)bv;
        else if (op_code == 3u) r = ~((unsigned int)av);
        else if (op_code == 4u) {
            unsigned int s = (unsigned int)bv;
            r = (s < 8u) ? ((unsigned int)av << s) : 0u;
        } else {
            unsigned int s = (unsigned int)bv;
            r = (s < 8u) ? ((unsigned int)av >> s) : 0u;
        }
        out[idx] = (unsigned char)(r & 0xFFu);
    } else {
        unsigned char av = (a[a_off + idx] != 0u) ? (unsigned char)1u : (unsigned char)0u;
        unsigned char bv = (op_code == 3u) ? (unsigned char)0u : ((b[b_off + idx] != 0u) ? (unsigned char)1u : (unsigned char)0u);
        unsigned char r = 0u;
        if (op_code == 0u) r = av & bv;
        else if (op_code == 1u) r = av | bv;
        else if (op_code == 2u) r = av ^ bv;
        else if (op_code == 3u) r = (av == 0u) ? (unsigned char)1u : (unsigned char)0u;
        else r = 0u;
        out[idx] = r;
    }
}
"#;

/// CUDA C++ masked axis reduction kernel (`fire_cuda_masked_reduce`) supporting `sum`/`mean`/`var`/`max`/`min`/`prod`.
pub const CUDA_MASKED_REDUCE_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_masked_reduce(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ mask,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long m_off,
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

    unsigned long long count = 0ULL;
    float sum = 0.0f;
    float prod = 1.0f;
    float mean = 0.0f;
    float m2 = 0.0f;
    float best = (op_code == 4u) ? __uint_as_float(0x7F800000u) : __uint_as_float(0xFF800000u);

    for (unsigned long long a = 0ULL; a < axis; ++a) {
        unsigned long long offset = base + a * inner;
        if (mask[m_off + offset] == 0u) continue;
        float v = fire_load_elem(x, x_off + offset, dtype_code);
        count += 1ULL;
        if (op_code == 0u || op_code == 1u) {
            sum += v;
        } else if (op_code == 2u) {
            float delta = v - mean;
            mean += delta / (float)count;
            m2 += delta * (v - mean);
        } else if (op_code == 3u) {
            if (count == 1ULL || isnan(v) || (!isnan(best) && v > best)) best = v;
        } else if (op_code == 4u) {
            if (count == 1ULL || isnan(v) || (!isnan(best) && v < best)) best = v;
        } else {
            prod *= v;
        }
    }

    float res = 0.0f;
    if (op_code == 0u) {
        res = sum;
    } else if (op_code == 1u) {
        res = (count > 0ULL) ? (sum / (float)count) : __uint_as_float(0x7FC00000u);
    } else if (op_code == 2u) {
        res = (count > 0ULL) ? (m2 / (float)count) : __uint_as_float(0x7FC00000u);
    } else if (op_code == 3u || op_code == 4u) {
        res = best;
    } else {
        res = prod;
    }
    fire_store_elem(out, slice, dtype_code, res);
}
"#
);

// ============================================================================
// Catalog Exports
// ============================================================================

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn assert_balanced_delimiters(entry: &str, src: &str) {
        let mut stack: Vec<char> = Vec::new();
        let mut in_string = false;
        let mut escaped = false;
        for ch in src.chars() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            match ch {
                '"' => in_string = true,
                '{' | '(' | '[' => stack.push(ch),
                '}' => assert_eq!(
                    stack.pop(),
                    Some('{'),
                    "unbalanced '}}' in kernel '{entry}'"
                ),
                ')' => assert_eq!(stack.pop(), Some('('), "unbalanced ')' in kernel '{entry}'"),
                ']' => assert_eq!(stack.pop(), Some('['), "unbalanced ']' in kernel '{entry}'"),
                _ => {}
            }
        }
        assert!(
            !in_string,
            "unterminated string literal in kernel '{entry}'"
        );
        assert!(
            stack.is_empty(),
            "unclosed delimiter(s) {stack:?} in kernel '{entry}'"
        );
    }

    #[test]
    fn full_kernel_catalog_is_standalone_unique_balanced_and_complete() {
        let ext = extended_kernel_catalog();
        assert_eq!(ext.len(), 31);

        let full = full_kernel_catalog();
        assert!(full.len() >= 31);
        assert_eq!(
            full.len(),
            core_kernel_catalog().len() + ext.len() + wave12_kernel_catalog().len()
        );

        let names = cuda_kernel_names();
        assert_eq!(names.len(), full.len());

        let mut seen = HashSet::new();
        for &(entry, src) in &full {
            assert!(
                seen.insert(entry),
                "duplicate kernel entry symbol '{entry}' in full_kernel_catalog"
            );
            assert!(!src.is_empty(), "empty CUDA source for '{entry}'");
            assert!(
                !src.contains("#include"),
                "kernel '{entry}' must compile standalone via NVRTC with zero #include directives"
            );

            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            let sig_pos = src
                .find(&sig)
                .unwrap_or_else(|| panic!("kernel '{entry}' missing expected signature '{sig}'"));
            let after_sig = &src[sig_pos + sig.len()..];
            let close_paren = after_sig
                .find(')')
                .unwrap_or_else(|| panic!("kernel '{entry}' parameter list missing ')'"));
            let params = after_sig[..close_paren].trim();
            assert!(
                !params.is_empty(),
                "kernel '{entry}' should declare typed parameters"
            );
            let after_params = after_sig[close_paren + 1..].trim_start();
            assert!(
                after_params.starts_with('{'),
                "kernel '{entry}' signature must be followed by a function body"
            );

            assert_balanced_delimiters(entry, src);
        }
        assert_eq!(seen.len(), 56);
    }

    #[test]
    fn extended_opcodes_and_int_dtype_codes_are_unique_and_valid() {
        let reduce_codes: HashSet<u32> = [
            CudaReduceOp::Sum,
            CudaReduceOp::Mean,
            CudaReduceOp::Var,
            CudaReduceOp::Max,
            CudaReduceOp::Min,
        ]
        .iter()
        .map(|op| op.code())
        .collect();
        assert_eq!(reduce_codes.len(), 5);
        assert_eq!(CudaReduceOp::from(ReduceOp::Sum), CudaReduceOp::Sum);
        assert_eq!(CudaReduceOp::from(ReduceOp::Mean), CudaReduceOp::Mean);
        assert_eq!(CudaReduceOp::from(ReduceOp::Var), CudaReduceOp::Var);
        assert_eq!(CudaReduceOp::from(ReduceOp::Max), CudaReduceOp::Max);

        let special_unary: HashSet<u32> = [
            CudaSpecialUnaryOp::Erf,
            CudaSpecialUnaryOp::Erfc,
            CudaSpecialUnaryOp::Erfinv,
            CudaSpecialUnaryOp::Exp2,
            CudaSpecialUnaryOp::Log2,
            CudaSpecialUnaryOp::Log10,
            CudaSpecialUnaryOp::Expm1,
            CudaSpecialUnaryOp::Log1p,
            CudaSpecialUnaryOp::Lgamma,
            CudaSpecialUnaryOp::Digamma,
            CudaSpecialUnaryOp::Logit,
            CudaSpecialUnaryOp::Expit,
            CudaSpecialUnaryOp::Sinc,
            CudaSpecialUnaryOp::Ndtr,
            CudaSpecialUnaryOp::NdtrInv,
            CudaSpecialUnaryOp::BesselJ0,
            CudaSpecialUnaryOp::BesselJ1,
            CudaSpecialUnaryOp::BesselI0,
            CudaSpecialUnaryOp::BesselI1,
            CudaSpecialUnaryOp::Entr,
        ]
        .iter()
        .map(|op| op.code())
        .collect();
        assert_eq!(special_unary.len(), 20);

        let special_binary: HashSet<u32> = [
            CudaSpecialBinaryOp::Xlogy,
            CudaSpecialBinaryOp::Xlog1py,
            CudaSpecialBinaryOp::LogAddExp,
            CudaSpecialBinaryOp::LogAddExp2,
            CudaSpecialBinaryOp::Hypot,
            CudaSpecialBinaryOp::Atan2,
            CudaSpecialBinaryOp::Pow,
            CudaSpecialBinaryOp::Beta,
            CudaSpecialBinaryOp::Copysign,
            CudaSpecialBinaryOp::Fmod,
        ]
        .iter()
        .map(|op| op.code())
        .collect();
        assert_eq!(special_binary.len(), 10);

        let bitwise: HashSet<u32> = [
            CudaBitwiseOp::And,
            CudaBitwiseOp::Or,
            CudaBitwiseOp::Xor,
            CudaBitwiseOp::Not,
            CudaBitwiseOp::LeftShift,
            CudaBitwiseOp::RightShift,
        ]
        .iter()
        .map(|op| op.code())
        .collect();
        assert_eq!(bitwise.len(), 6);

        let masked: HashSet<u32> = [
            CudaMaskedReduceOp::Sum,
            CudaMaskedReduceOp::Mean,
            CudaMaskedReduceOp::Var,
            CudaMaskedReduceOp::Max,
            CudaMaskedReduceOp::Min,
            CudaMaskedReduceOp::Prod,
        ]
        .iter()
        .map(|op| op.code())
        .collect();
        assert_eq!(masked.len(), 6);

        assert_eq!(cuda_int_dtype_code(DType::I32).unwrap(), 0);
        assert_eq!(cuda_int_dtype_code(DType::I64).unwrap(), 1);
        assert_eq!(cuda_int_dtype_code(DType::I8).unwrap(), 2);
        assert_eq!(cuda_int_dtype_code(DType::U8).unwrap(), 3);
        assert_eq!(cuda_int_dtype_code(DType::Bool).unwrap(), 4);
        assert!(cuda_int_dtype_code(DType::F32).is_err());
        assert!(cuda_int_dtype_code(DType::F16).is_err());
    }

    #[test]
    fn cuda_wave10_kernels_enforce_parity_invariants() {
        // Minor #4: embedding forward must NOT zero out padding_idx (matches PyTorch F.embedding).
        assert!(
            !CUDA_EMBEDDING_FWD_SRC.contains("tok != padding_idx"),
            "fire_cuda_embedding_fwd must read weight[padding_idx] in forward"
        );
        // M6 + M11: cdist propagates NaN at p==0 and uses two-pass max_abs scaling for L2/Lp.
        assert!(CUDA_CDIST_FWD_SRC.contains("if (isnan(diff))"));
        assert!(CUDA_CDIST_FWD_SRC.contains("max_abs"));
        assert!(CUDA_CDIST_FWD_SRC.contains("/ max_abs"));
        // M11: digamma signed zero + fractional reduction before tanf.
        assert!(CUDA_SPECIAL_UNARY_SRC
            .contains("if (x == 0.0f) return copysignf(__uint_as_float(0x7F800000u), -x);"));
        assert!(CUDA_SPECIAL_UNARY_SRC.contains("float frac = x - floorf(x);"));
        // M11: logit clamps whenever param >= 0.0f (allowing eps=Some(0.0)).
        assert!(CUDA_SPECIAL_UNARY_SRC.contains("if (param >= 0.0f && !isnan(z))"));
        // M11: beta tracks Gamma signs via fire_lgamma_sign.
        assert!(CUDA_SPECIAL_BINARY_SRC.contains("fire_lgamma_sign"));
        assert!(CUDA_SPECIAL_BINARY_SRC
            .contains("fire_lgamma_sign(x) * fire_lgamma_sign(y) * fire_lgamma_sign(x + y)"));
    }
}
