//! Standalone NVRTC CUDA C++ kernels for broadcast binary, lerp, clamp, and extended
//! cross-entropy NanoChat ops.

use super::{cuda_broadcast2_meta_str, cuda_broadcast3_meta_str};
use crate::cuda::kernels::cuda_dtype_header_str;

macro_rules! cuda_nanochat_int8_helpers_str {
    () => {
        r#"
__device__ __forceinline__ int fire_nc_is_unsigned_int(int dt17) {
    return (dt17 == 5 || dt17 == 14 || dt17 == 15 || dt17 == 16) ? 1 : 0;
}

__device__ __forceinline__ long long fire_nc_load_i64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt17
) {
    if (dt17 == 3) return (long long)(((const int*)buf)[idx]);
    if (dt17 == 4) return (long long)(((const signed char*)buf)[idx]);
    if (dt17 == 7) return ((const long long*)buf)[idx];
    if (dt17 == 13) return (long long)(((const short*)buf)[idx]);
    return 0LL;
}

__device__ __forceinline__ unsigned long long fire_nc_load_u64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt17
) {
    if (dt17 == 5) return (unsigned long long)buf[idx];
    if (dt17 == 14) return (unsigned long long)(((const unsigned short*)buf)[idx]);
    if (dt17 == 15) return (unsigned long long)(((const unsigned int*)buf)[idx]);
    if (dt17 == 16) return ((const unsigned long long*)buf)[idx];
    return 0ULL;
}

__device__ __forceinline__ void fire_nc_store_i64(
    unsigned char* buf,
    unsigned long long idx,
    int dt17,
    long long v
) {
    if (dt17 == 3) ((int*)buf)[idx] = (int)v;
    else if (dt17 == 4) ((signed char*)buf)[idx] = (signed char)v;
    else if (dt17 == 7) ((long long*)buf)[idx] = v;
    else if (dt17 == 13) ((short*)buf)[idx] = (short)v;
}

__device__ __forceinline__ void fire_nc_store_u64(
    unsigned char* buf,
    unsigned long long idx,
    int dt17,
    unsigned long long v
) {
    if (dt17 == 5) buf[idx] = (unsigned char)v;
    else if (dt17 == 14) ((unsigned short*)buf)[idx] = (unsigned short)v;
    else if (dt17 == 15) ((unsigned int*)buf)[idx] = (unsigned int)v;
    else if (dt17 == 16) ((unsigned long long*)buf)[idx] = v;
}
"#
    };
}

// 1. Broadcast Binary (`fire_cuda_binary_broadcast`)

/// Standalone NVRTC broadcast binary kernel (`fire_cuda_binary_broadcast`) supporting rank <= 8
/// with signed strides across `F32`/`F16`/`BF16` and all 8 integer dtypes (`I8..U64`) for
/// `BinaryOp::{Add, Sub, Mul, Div, Maximum, Minimum}`.
pub const CUDA_NANOCHAT_BINARY_BROADCAST_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_broadcast2_meta_str!(),
    cuda_nanochat_int8_helpers_str!(),
    r#"
__device__ __forceinline__ float fire_nc_apply_binary_f32(unsigned int op_code, float a, float b) {
    switch (op_code) {
        case 0u: return a + b;
        case 1u: return a - b;
        case 2u: return a * b;
        case 3u: return a / b;
        case 4u: return (isnan(a) || isnan(b)) ? __int_as_float(0x7FC00000) : fmaxf(a, b);
        case 5u: return (isnan(a) || isnan(b)) ? __int_as_float(0x7FC00000) : fminf(a, b);
        default: return a + b;
    }
}

extern "C" __global__ void fire_cuda_binary_broadcast(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    Broadcast2Meta meta,
    unsigned int op_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    int is_flt = (dt17 == 0 || dt17 == 1 || dt17 == 2) ? 1 : 0;
    int is_u = fire_nc_is_unsigned_int(dt17);

    // FP32 [batch, rows, cols] with dense per-matrix, row or column scales.
    // Only the relative index is 32-bit. Both views may have large offsets.
    if (meta.scale_layout != 0u) {
        const unsigned int cols = (unsigned int)meta.dims[2];
        const unsigned int plane = (unsigned int)meta.dims[1] * cols;
        const float* x = (const float*)a + a_off;
        const float* scales = (const float*)b + b_off;
        for (unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
             flat < n; flat += step) {
            unsigned int i = (unsigned int)flat;
            unsigned int j;
            if (meta.scale_layout == 1u) j = i / plane;
            else if (meta.scale_layout == 2u) j = i / cols;
            else j = (i / plane) * cols + i % cols;
            ((float*)out)[i] = fire_nc_apply_binary_f32(op_code, x[i], scales[j]);
        }
        return;
    }

    for (unsigned long long flat = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         flat < n;
         flat += step) {
        long long ai = (long long)a_off;
        long long bi = (long long)b_off;
        if (meta.rank == 1u) {
            ai += (long long)flat * meta.sa[0];
            bi += (long long)flat * meta.sb[0];
#if defined(__CUDA_ARCH__) && !defined(FIRE_SOFT_FP16)
        } else if (dt17 == 1 && n <= 0xffffffffULL && meta.rank > 1u) {
            // Each dimension is bounded by the nonempty output. Keep signed
            // strides and storage offsets wide, and skip division on axis 0.
            unsigned int rem = (unsigned int)flat;
            for (int d = (int)meta.rank - 1; d > 0; --d) {
                unsigned int dim = (unsigned int)meta.dims[d];
                unsigned int coord = rem % dim;
                rem /= dim;
                ai += (long long)coord * meta.sa[d];
                bi += (long long)coord * meta.sb[d];
            }
            ai += (long long)rem * meta.sa[0];
            bi += (long long)rem * meta.sb[0];
#endif
        } else {
            unsigned long long rem = flat;
            for (int d = (int)meta.rank - 1; d >= 0; --d) {
                unsigned long long dim = meta.dims[d];
                unsigned long long coord = rem % dim;
                rem /= dim;
                ai += (long long)coord * meta.sa[d];
                bi += (long long)coord * meta.sb[d];
            }
        }
        unsigned long long a_idx = (unsigned long long)ai;
        unsigned long long b_idx = (unsigned long long)bi;

        if (is_flt != 0) {
            float av = fire_load_elem(a, a_idx, dt17);
            float bv = fire_load_elem(b, b_idx, dt17);
            fire_store_elem(out, flat, dt17, fire_nc_apply_binary_f32(op_code, av, bv));
        } else if (is_u != 0) {
            unsigned long long av = fire_nc_load_u64(a, a_idx, dt17);
            unsigned long long bv = fire_nc_load_u64(b, b_idx, dt17);
            unsigned long long r = 0ULL;
            if (op_code == 0u) r = av + bv;
            else if (op_code == 1u) r = av - bv;
            else if (op_code == 2u) r = av * bv;
            else if (op_code == 3u) r = (bv != 0ULL) ? (av / bv) : 0ULL;
            else if (op_code == 4u) r = (av > bv) ? av : bv;
            else r = (av < bv) ? av : bv;
            fire_nc_store_u64(out, flat, dt17, r);
        } else {
            long long av = fire_nc_load_i64(a, a_idx, dt17);
            long long bv = fire_nc_load_i64(b, b_idx, dt17);
            long long r = 0LL;
            if (op_code == 0u) r = (long long)((unsigned long long)av + (unsigned long long)bv);
            else if (op_code == 1u) r = (long long)((unsigned long long)av - (unsigned long long)bv);
            else if (op_code == 2u) r = (long long)((unsigned long long)av * (unsigned long long)bv);
            else if (op_code == 3u) {
                if (bv == 0LL) r = 0LL;
                else if (av == (-9223372036854775807LL - 1LL) && bv == -1LL) r = av;
                else r = av / bv;
            } else if (op_code == 4u) r = (av > bv) ? av : bv;
            else r = (av < bv) ? av : bv;
            fire_nc_store_i64(out, flat, dt17, r);
        }
    }
}
"#
);

// 2. Broadcast Lerp (`fire_cuda_lerp_scalar`, `fire_cuda_lerp_tensor`)

/// Standalone NVRTC broadcast `lerp(start, end, weight_scalar)` kernel (`fire_cuda_lerp_scalar`)
/// supporting rank <= 8 across `F32`/`F16`/`BF16` with endpoint-exact branch selection.
pub const CUDA_NANOCHAT_LERP_SCALAR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_broadcast2_meta_str!(),
    r#"
__device__ __forceinline__ float fire_nc_lerp_f32(float start, float end, float weight) {
    if (fabsf(weight) < 0.5f) {
        return start + weight * (end - start);
    }
    return end - (end - start) * (1.0f - weight);
}

extern "C" __global__ void fire_cuda_lerp_scalar(
    const unsigned char* __restrict__ start,
    const unsigned char* __restrict__ end,
    unsigned char* __restrict__ out,
    unsigned long long start_off,
    unsigned long long end_off,
    unsigned long long n,
    Broadcast2Meta meta,
    float weight,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long flat = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         flat < n;
         flat += step) {
        unsigned long long rem = flat;
        long long si = (long long)start_off;
        long long ei = (long long)end_off;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim = meta.dims[d];
            unsigned long long coord = rem % dim;
            rem /= dim;
            si += (long long)coord * meta.sa[d];
            ei += (long long)coord * meta.sb[d];
        }
        float sv = fire_load_elem(start, (unsigned long long)si, dtype_code);
        float ev = fire_load_elem(end, (unsigned long long)ei, dtype_code);
        fire_store_elem(out, flat, dtype_code, fire_nc_lerp_f32(sv, ev, weight));
    }
}

extern "C" __global__ void fire_cuda_lerp_scalar_inplace(
    unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ end,
    unsigned long long dst_off,
    unsigned long long end_off,
    unsigned long long n,
    float weight,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += step) {
        float start_value = fire_load_elem(dst, dst_off + i, dtype_code);
        float end_value = fire_load_elem(end, end_off + i, dtype_code);
        fire_store_elem(dst, dst_off + i, dtype_code, fire_nc_lerp_f32(start_value, end_value, weight));
    }
}
"#
);

/// Standalone NVRTC 3-way broadcast `lerp(start, end, weight_tensor)` kernel (`fire_cuda_lerp_tensor`)
/// supporting rank <= 8 across `F32`/`F16`/`BF16` with endpoint-exact branch selection.
pub const CUDA_NANOCHAT_LERP_TENSOR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_broadcast3_meta_str!(),
    r#"
__device__ __forceinline__ float fire_nc_lerp_f32(float start, float end, float weight) {
    if (fabsf(weight) < 0.5f) {
        return start + weight * (end - start);
    }
    return end - (end - start) * (1.0f - weight);
}

extern "C" __global__ void fire_cuda_lerp_tensor(
    const unsigned char* __restrict__ start,
    const unsigned char* __restrict__ end,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ out,
    unsigned long long start_off,
    unsigned long long end_off,
    unsigned long long weight_off,
    unsigned long long n,
    Broadcast3Meta meta,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long flat = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         flat < n;
         flat += step) {
        unsigned long long rem = flat;
        long long si = (long long)start_off;
        long long ei = (long long)end_off;
        long long wi = (long long)weight_off;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim = meta.dims[d];
            unsigned long long coord = rem % dim;
            rem /= dim;
            si += (long long)coord * meta.sa[d];
            ei += (long long)coord * meta.sb[d];
            wi += (long long)coord * meta.sc[d];
        }
        float sv = fire_load_elem(start, (unsigned long long)si, dtype_code);
        float ev = fire_load_elem(end, (unsigned long long)ei, dtype_code);
        float wv = fire_load_elem(weight, (unsigned long long)wi, dtype_code);
        fire_store_elem(out, flat, dtype_code, fire_nc_lerp_f32(sv, ev, wv));
    }
}
"#
);

// 3. Clamp Forward & Backward (`fire_cuda_clamp`, `fire_cuda_clamp_bwd`)

/// Standalone NVRTC elementwise `clamp(x, min, max)` kernel (`fire_cuda_clamp`) across
/// `F32`/`F16`/`BF16`, matching PyTorch NaN propagation and `min > max -> max` semantics.
pub const CUDA_NANOCHAT_CLAMP_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_clamp(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long n,
    unsigned int has_min,
    float min_val,
    unsigned int has_max,
    float max_val,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < n;
         idx += step) {
        float v = fire_load_elem(x, x_off + idx, dtype_code);
        float r = v;
        if (!isnan(v)) {
            if (has_min != 0u) {
                if (isnan(min_val)) {
                    r = __int_as_float(0x7FC00000);
                } else if (r < min_val) {
                    r = min_val;
                }
            }
            if (!isnan(r) && has_max != 0u) {
                if (isnan(max_val)) {
                    r = __int_as_float(0x7FC00000);
                } else if (r > max_val) {
                    r = max_val;
                }
            }
        }
        fire_store_elem(out, idx, dtype_code, r);
    }
}
"#
);

/// Standalone NVRTC elementwise `clamp` backward kernel (`fire_cuda_clamp_bwd`) across
/// `F32`/`F16`/`BF16`, outputting `grad_out` strictly where `(x > min_q) && (x < max_q)`.
pub const CUDA_NANOCHAT_CLAMP_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_clamp_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long n,
    unsigned int has_min,
    float min_val,
    unsigned int has_max,
    float max_val,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < n;
         idx += step) {
        float xv = fire_load_elem(x, x_off + idx, dtype_code);
        float gv = fire_load_elem(grad_out, go_off + idx, dtype_code);
        int ok_min = (has_min == 0u) || (xv > min_val);
        int ok_max = (has_max == 0u) || (xv < max_val);
        float res = (ok_min && ok_max) ? gv : 0.0f;
        fire_store_elem(out, idx, dtype_code, res);
    }
}
"#
);

// 4. Fused Cross-Entropy Extended Forward, Finalize, Backward, & Valid Count

/// Standalone NVRTC block-reduced cross-entropy forward kernel (`fire_cuda_ce_ext_fwd`).
///
/// Runs 1 block of 256 threads per row `r in 0..rows`, computing per-row `F32` loss and `u32`
/// valid indicator with `ignore_index`, `label_smoothing`, `I32`/`I64` targets, and atomic
/// `err_flag` bounds validation.
pub const CUDA_NANOCHAT_CE_EXT_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_ce_ext_fwd(
    const unsigned char* __restrict__ logits,
    const unsigned char* __restrict__ targets,
    float* __restrict__ row_loss,
    unsigned int* __restrict__ row_valid,
    unsigned int* __restrict__ err_flag,
    unsigned long long l_off,
    unsigned long long t_off,
    unsigned long long rows,
    unsigned long long vocab,
    long long ignore_index,
    float label_smoothing,
    int idx_is_i64,
    int dtype_code
) {
    __shared__ float s_buf[256];
    unsigned int tid = threadIdx.x;

    for (unsigned long long r = (unsigned long long)blockIdx.x;
         r < rows;
         r += (unsigned long long)gridDim.x) {
        long long target = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + r]
            : (long long)(((const int*)targets)[t_off + r]);

        if (target == ignore_index) {
            if (tid == 0u) {
                row_loss[r] = 0.0f;
                row_valid[r] = 0u;
            }
            __syncthreads();
            continue;
        }
        if (target < 0LL || (unsigned long long)target >= vocab) {
            if (tid == 0u) {
                atomicOr(err_flag, 1u);
                row_loss[r] = 0.0f;
                row_valid[r] = 0u;
            }
            __syncthreads();
            continue;
        }

        unsigned long long base = l_off + r * vocab;

        // Pass 1: row max with NaN propagation.
        float local_max = __int_as_float(0xFF800000);
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, base + c, dtype_code);
            if (isnan(v) || (!isnan(local_max) && v > local_max)) {
                local_max = v;
            }
        }
        s_buf[tid] = local_max;
        __syncthreads();
        for (unsigned int s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                float a = s_buf[tid];
                float b = s_buf[tid + s];
                s_buf[tid] = (isnan(a) || isnan(b)) ? __int_as_float(0x7FC00000) : fmaxf(a, b);
            }
            __syncthreads();
        }
        float row_max = s_buf[0];
        __syncthreads();

        // Pass 2: sum_exp and shifted sum(row_max - z) for label smoothing.
        float local_sum_exp = 0.0f;
        float local_sum_diff = 0.0f;
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, base + c, dtype_code);
            local_sum_exp += expf(v - row_max);
            if (label_smoothing > 0.0f) {
                local_sum_diff += (row_max - v);
            }
        }
        s_buf[tid] = local_sum_exp;
        __syncthreads();
        for (unsigned int s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                s_buf[tid] += s_buf[tid + s];
            }
            __syncthreads();
        }
        float sum_exp = s_buf[0];
        __syncthreads();

        float sum_diff = 0.0f;
        if (label_smoothing > 0.0f) {
            s_buf[tid] = local_sum_diff;
            __syncthreads();
            for (unsigned int s = 128u; s > 0u; s >>= 1u) {
                if (tid < s) {
                    s_buf[tid] += s_buf[tid + s];
                }
                __syncthreads();
            }
            sum_diff = s_buf[0];
            __syncthreads();
        }

        if (tid == 0u) {
            float log_sum = logf(sum_exp);
            float lse = row_max + log_sum;
            float nll_part = 0.0f;
            if (label_smoothing < 1.0f) {
                float tz = fire_load_elem(logits, base + (unsigned long long)target, dtype_code);
                nll_part = (1.0f - label_smoothing) * (lse - tz);
            }
            float smooth_part = 0.0f;
            if (label_smoothing > 0.0f) {
                smooth_part = label_smoothing * (log_sum + sum_diff / (float)vocab);
            }
            row_loss[r] = nll_part + smooth_part;
            row_valid[r] = 1u;
        }
        __syncthreads();
    }
}
"#
);

/// Standalone NVRTC single-block cross-entropy scalar reduction finalize kernel
/// (`fire_cuda_ce_reduce_finalize`), computing `Mean` (returns `NaN` when `valid_count == 0`) or
/// `Sum` (`0.0` when `valid_count == 0`) entirely on-device.
pub const CUDA_NANOCHAT_CE_REDUCE_FINALIZE_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_ce_reduce_finalize(
    const float* __restrict__ row_loss,
    const unsigned int* __restrict__ row_valid,
    unsigned char* __restrict__ out,
    unsigned long long rows,
    unsigned int is_mean,
    int dtype_code
) {
    __shared__ double s_sum[256];
    __shared__ unsigned long long s_cnt[256];
    unsigned int tid = threadIdx.x;

    double local_sum = 0.0;
    unsigned long long local_cnt = 0ULL;
    for (unsigned long long i = (unsigned long long)tid; i < rows; i += 256ULL) {
        if (row_valid[i] != 0u) {
            local_sum += (double)row_loss[i];
            local_cnt += 1ULL;
        }
    }
    s_sum[tid] = local_sum;
    s_cnt[tid] = local_cnt;
    __syncthreads();

    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float val;
        if (is_mean != 0u) {
            val = (s_cnt[0] == 0ULL)
                ? __int_as_float(0x7FC00000)
                : (float)(s_sum[0] / (double)s_cnt[0]);
        } else {
            val = (float)s_sum[0];
        }
        fire_store_elem(out, 0ULL, dtype_code, val);
    }
}
"#
);

/// Standalone NVRTC block-reduced extended cross-entropy backward kernel (`fire_cuda_ce_ext_bwd`)
/// supporting `ReductionMode::{None, Mean, Sum}`, `ignore_index`, `label_smoothing`, `ext_scale`,
/// `I32`/`I64` targets, and atomic `err_flag` bounds validation across `F32`/`F16`/`BF16`.
pub const CUDA_NANOCHAT_CE_EXT_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_ce_ext_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ logits,
    const unsigned char* __restrict__ targets,
    unsigned char* __restrict__ grad_logits,
    unsigned int* __restrict__ err_flag,
    unsigned long long go_off,
    unsigned long long l_off,
    unsigned long long t_off,
    unsigned long long rows,
    unsigned long long vocab,
    unsigned long long valid_count,
    long long ignore_index,
    float label_smoothing,
    float ext_scale,
    unsigned int red_mode,
    int idx_is_i64,
    int dtype_code
) {
    __shared__ float s_buf[256];
    unsigned int tid = threadIdx.x;

    for (unsigned long long r = (unsigned long long)blockIdx.x;
         r < rows;
         r += (unsigned long long)gridDim.x) {
        long long target = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + r]
            : (long long)(((const int*)targets)[t_off + r]);

        unsigned long long out_base = r * vocab;
        if (target == ignore_index) {
            for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
                fire_store_elem(grad_logits, out_base + c, dtype_code, 0.0f);
            }
            __syncthreads();
            continue;
        }
        if (target < 0LL || (unsigned long long)target >= vocab) {
            if (tid == 0u) {
                atomicOr(err_flag, 1u);
            }
            for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
                fire_store_elem(grad_logits, out_base + c, dtype_code, 0.0f);
            }
            __syncthreads();
            continue;
        }

        unsigned long long in_base = l_off + r * vocab;

        // Pass 1: row max with NaN propagation.
        float local_max = __int_as_float(0xFF800000);
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, in_base + c, dtype_code);
            if (isnan(v) || (!isnan(local_max) && v > local_max)) {
                local_max = v;
            }
        }
        s_buf[tid] = local_max;
        __syncthreads();
        for (unsigned int s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                float a = s_buf[tid];
                float b = s_buf[tid + s];
                s_buf[tid] = (isnan(a) || isnan(b)) ? __int_as_float(0x7FC00000) : fmaxf(a, b);
            }
            __syncthreads();
        }
        float row_max = s_buf[0];
        __syncthreads();

        // Pass 2: sum_exp.
        float local_sum_exp = 0.0f;
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, in_base + c, dtype_code);
            local_sum_exp += expf(v - row_max);
        }
        s_buf[tid] = local_sum_exp;
        __syncthreads();
        for (unsigned int s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                s_buf[tid] += s_buf[tid + s];
            }
            __syncthreads();
        }
        float sum_exp = s_buf[0];
        __syncthreads();

        float row_scale = 0.0f;
        if (red_mode == 0u) {
            row_scale = fire_load_elem(grad_out, go_off + r, dtype_code) * ext_scale;
        } else if (red_mode == 1u) {
            if (valid_count > 0ULL) {
                float go_s = fire_load_elem(grad_out, go_off, dtype_code);
                row_scale = (go_s / (float)valid_count) * ext_scale;
            }
        } else {
            row_scale = fire_load_elem(grad_out, go_off, dtype_code) * ext_scale;
        }

        float inv_sum = 1.0f / sum_exp;
        float smooth_w = label_smoothing / (float)vocab;
        float target_w = 1.0f - label_smoothing;
        unsigned long long target_u = (unsigned long long)target;

        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float z = fire_load_elem(logits, in_base + c, dtype_code);
            float p = expf(z - row_max) * inv_sum;
            float q = (c == target_u) ? (smooth_w + target_w) : smooth_w;
            fire_store_elem(grad_logits, out_base + c, dtype_code, row_scale * (p - q));
        }
        __syncthreads();
    }
}
"#
);

/// Standalone NVRTC valid-target counter kernel (`fire_cuda_count_valid_targets`) counting
/// `targets[i] != ignore_index` (and `0 <= targets[i] < vocab` when `vocab > 0`) into a single
/// `u64` device counter.
pub const CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC: &str = r#"
extern "C" __global__ void fire_cuda_count_valid_targets(
    const unsigned char* __restrict__ targets,
    unsigned long long* __restrict__ out_count,
    unsigned long long t_off,
    unsigned long long n,
    unsigned long long vocab,
    long long ignore_index,
    int idx_is_i64
) {
    __shared__ unsigned long long s_cnt[256];
    unsigned int tid = threadIdx.x;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long local_cnt = 0ULL;

    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)tid;
         idx < n;
         idx += step) {
        long long t = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + idx]
            : (long long)(((const int*)targets)[t_off + idx]);
        if (t != ignore_index && (vocab == 0ULL || (t >= 0LL && (unsigned long long)t < vocab))) {
            local_cnt += 1ULL;
        }
    }
    s_cnt[tid] = local_cnt;
    __syncthreads();

    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] > 0ULL) {
        atomicAdd(out_count, s_cnt[0]);
    }
}
"#;
