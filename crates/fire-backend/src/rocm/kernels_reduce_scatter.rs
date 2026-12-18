//! Standalone HIPRTC ROCm C++ kernels for predicates, fused binary ops, reductions,
//! scatter/segment reductions, and order statistics (14 standalone kernels).
//!
//! Every kernel source compiles standalone through AMD HIPRTC with zero external `#include`
//! directives and reuses the self-contained F32/F16/BF16/F8E4M3Fn/F8E5M2 conversion preamble
//! from [`crate::rocm::kernels`].

use crate::rocm::kernels::hip_dtype_header_str;

/// Shared Wave 12 HIP device helpers for IEEE-754 float classification, scalar integer/bool
/// loading/storing (`0=F32, 1=F16, 2=BF16, 3=F8E4M3Fn, 4=F8E5M2, 5=I32, 6=I64, 7=I8, 8=U8,
/// 9=Bool`), and I32/I64 index loading.
macro_rules! hip_wave12_helpers_str {
    () => {
        r#"
__device__ __forceinline__ int fire_isfinite_f32(float v) {
    return (fire_f32_to_u32(v) & 0x7FFFFFFFu) < 0x7F800000u;
}

__device__ __forceinline__ int fire_signbit_f32(float v) {
    return (fire_f32_to_u32(v) & 0x80000000u) != 0u;
}

__device__ __forceinline__ float fire_pos_inf_f32() {
    return fire_u32_to_f32(0x7F800000u);
}

__device__ __forceinline__ float fire_neg_inf_f32() {
    return fire_u32_to_f32(0xFF800000u);
}

__device__ __forceinline__ int fire_w12_is_float(int dtype_code) {
    return (dtype_code >= 0 && dtype_code <= 4) ? 1 : 0;
}

__device__ __forceinline__ long long fire_w12_load_i64(
    const unsigned char* buf,
    unsigned long long idx,
    int dtype_code
) {
    if (dtype_code == 5) return (long long)(((const int*)buf)[idx]);
    if (dtype_code == 6) return ((const long long*)buf)[idx];
    if (dtype_code == 7) return (long long)(((const signed char*)buf)[idx]);
    if (dtype_code == 8) return (long long)buf[idx];
    return (buf[idx] != 0u) ? 1LL : 0LL;
}

__device__ __forceinline__ void fire_w12_store_i64(
    unsigned char* buf,
    unsigned long long idx,
    int dtype_code,
    long long val
) {
    if (dtype_code == 5) ((int*)buf)[idx] = (int)val;
    else if (dtype_code == 6) ((long long*)buf)[idx] = val;
    else if (dtype_code == 7) ((signed char*)buf)[idx] = (signed char)val;
    else if (dtype_code == 8) buf[idx] = (unsigned char)val;
    else buf[idx] = (val != 0LL) ? (unsigned char)1u : (unsigned char)0u;
}

__device__ __forceinline__ float fire_w12_load_any_f32(
    const unsigned char* buf,
    unsigned long long idx,
    int dtype_code
) {
    if (fire_w12_is_float(dtype_code) != 0) {
        return fire_load_elem(buf, idx, dtype_code);
    }
    return (float)fire_w12_load_i64(buf, idx, dtype_code);
}

__device__ __forceinline__ void fire_w12_store_any_f32(
    unsigned char* buf,
    unsigned long long idx,
    int dtype_code,
    float val
) {
    if (fire_w12_is_float(dtype_code) != 0) {
        fire_store_elem(buf, idx, dtype_code, val);
    } else {
        fire_w12_store_i64(buf, idx, dtype_code, (long long)val);
    }
}

__device__ __forceinline__ float fire_w12_quantize_float(float v, int dtype_code) {
    if (dtype_code == 1) return fire_f16_to_f32(fire_f32_to_f16(v));
    if (dtype_code == 2) return fire_bf16_to_f32(fire_f32_to_bf16(v));
    if (dtype_code == 3) return fire_f8e4m3fn_to_f32(fire_f32_to_f8e4m3fn(v));
    if (dtype_code == 4) return fire_f8e5m2_to_f32(fire_f32_to_f8e5m2(v));
    return v;
}

__device__ __forceinline__ long long fire_w12_load_idx(
    const unsigned char* buf,
    unsigned long long idx,
    int idx_is_i64
) {
    if (idx_is_i64 != 0) {
        return ((const long long*)buf)[idx];
    }
    return (long long)(((const int*)buf)[idx]);
}
"#
    };
}

pub(crate) use hip_wave12_helpers_str;

/// 1. Unary predicates and `nan_to_num` (`fire_hip_wave12_unary_pred`).
///
/// Opcodes (matching CUDA): `0=isnan`, `1=isinf`, `2=isfinite`, `3=isposinf`, `4=isneginf`,
/// `5=nan_to_num`, `6=isclose` (unary vs 0.0), `7=signbit`.
pub const HIP_WAVE12_UNARY_PRED_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_unary_pred(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long n,
    unsigned int op_code,
    float nan_val,
    float posinf_val,
    float neginf_val,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned long long pos = x_offset + idx;

    if (op_code == 5u) {
        if (fire_w12_is_float(dtype_code) != 0) {
            float v = fire_load_elem(x, pos, dtype_code);
            float r = v;
            if (fire_isnan_f32(v) != 0) {
                r = nan_val;
            } else if (fire_isinf_f32(v) != 0) {
                r = (v > 0.0f) ? posinf_val : neginf_val;
            }
            fire_store_elem(out, idx, dtype_code, r);
        } else {
            long long iv = fire_w12_load_i64(x, pos, dtype_code);
            fire_w12_store_i64(out, idx, dtype_code, iv);
        }
        return;
    }

    unsigned char res = 0u;
    if (fire_w12_is_float(dtype_code) != 0) {
        float v = fire_load_elem(x, pos, dtype_code);
        if (op_code == 0u) {
            res = (fire_isnan_f32(v) != 0) ? 1u : 0u;
        } else if (op_code == 1u) {
            res = (fire_isinf_f32(v) != 0) ? 1u : 0u;
        } else if (op_code == 2u) {
            res = (fire_isfinite_f32(v) != 0) ? 1u : 0u;
        } else if (op_code == 3u) {
            res = (fire_isinf_f32(v) != 0 && v > 0.0f) ? 1u : 0u;
        } else if (op_code == 4u) {
            res = (fire_isinf_f32(v) != 0 && v < 0.0f) ? 1u : 0u;
        } else if (op_code == 6u) {
            res = (v == 0.0f || (fire_isfinite_f32(v) != 0 && fabsf(v) <= posinf_val)) ? 1u : 0u;
        } else if (op_code == 7u) {
            res = (fire_signbit_f32(v) != 0) ? 1u : 0u;
        }
    } else {
        if (op_code == 2u) {
            res = 1u;
        } else if (op_code == 6u) {
            float v = (float)fire_w12_load_i64(x, pos, dtype_code);
            res = (fabsf(v) <= posinf_val) ? 1u : 0u;
        } else if (op_code == 7u) {
            if (dtype_code == 8 || dtype_code == 9) {
                res = 0u;
            } else {
                long long iv = fire_w12_load_i64(x, pos, dtype_code);
                res = (iv < 0LL) ? 1u : 0u;
            }
        } else {
            res = 0u;
        }
    }
    out[idx] = res;
}
"#
);

/// 2. Fused ternary broadcasted `addcmul` / `addcdiv` (`fire_hip_wave12_binary_fused`).
///
/// Computes `input + value * (t1 * t2)` (`is_div == 0`) or `input + value * (t1 / t2)`
/// (`is_div != 0`). When `rank == 0`, runs the dense fast path; when `rank > 0`, reads
/// `[out_dims[rank], in_strides[rank], t1_strides[rank], t2_strides[rank]]` from `meta`.
pub const HIP_WAVE12_BINARY_FUSED_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_binary_fused(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ t1,
    const unsigned char* __restrict__ t2,
    unsigned char* __restrict__ out,
    const unsigned long long* __restrict__ meta,
    unsigned long long in_offset,
    unsigned long long t1_offset,
    unsigned long long t2_offset,
    unsigned long long n,
    unsigned int rank,
    float value,
    int is_div,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long p_in = in_offset;
    unsigned long long p_t1 = t1_offset;
    unsigned long long p_t2 = t2_offset;
    if (rank == 0u) {
        p_in += idx;
        p_t1 += idx;
        p_t2 += idx;
    } else {
        unsigned long long rem = idx;
        for (int d = (int)rank - 1; d >= 0; --d) {
            unsigned int du = (unsigned int)d;
            unsigned long long dim = meta[du];
            unsigned long long coord = (dim > 0ULL) ? (rem % dim) : 0ULL;
            if (dim > 0ULL) rem /= dim;
            p_in += coord * meta[rank + du];
            p_t1 += coord * meta[2u * rank + du];
            p_t2 += coord * meta[3u * rank + du];
        }
    }

    float vi = fire_load_elem(input, p_in, dtype_code);
    float v1 = fire_load_elem(t1, p_t1, dtype_code);
    float v2 = fire_load_elem(t2, p_t2, dtype_code);
    float term = (is_div != 0) ? (v1 / v2) : (v1 * v2);
    fire_store_elem(out, idx, dtype_code, vi + value * term);
}
"#
);

/// 3. Numerically stable max-shifted `logsumexp` forward (`fire_hip_wave12_logsumexp_fwd`).
pub const HIP_WAVE12_LOGSUMEXP_FWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_logsumexp_fwd(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * inner;
    if (slice >= total || inner == 0ULL) return;

    if (axis == 0ULL) {
        fire_store_elem(out, slice, dtype_code, fire_neg_inf_f32());
        return;
    }

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = x_offset + o * axis * inner + i;

    float max_v = fire_load_elem(x, base, dtype_code);
    int has_nan = fire_isnan_f32(max_v);
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, base + a * inner, dtype_code);
        if (fire_isnan_f32(v) != 0) {
            has_nan = 1;
            break;
        }
        if (v > max_v) max_v = v;
    }

    if (has_nan != 0) {
        fire_store_elem(out, slice, dtype_code, fire_qnan_f32());
        return;
    }
    if (fire_isinf_f32(max_v) != 0) {
        fire_store_elem(out, slice, dtype_code, max_v);
        return;
    }

    float sum_exp = 0.0f;
    for (unsigned long long a = 0ULL; a < axis; ++a) {
        float v = fire_load_elem(x, base + a * inner, dtype_code);
        sum_exp += expf(v - max_v);
    }
    fire_store_elem(out, slice, dtype_code, max_v + logf(sum_exp));
}
"#
);

/// 4. Analytical softmax `logsumexp` backward (`fire_hip_wave12_logsumexp_bwd`).
pub const HIP_WAVE12_LOGSUMEXP_BWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_logsumexp_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ lse,
    unsigned char* __restrict__ grad_x,
    unsigned long long g_offset,
    unsigned long long x_offset,
    unsigned long long lse_offset,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * axis * inner;
    if (flat >= total || axis == 0ULL || inner == 0ULL) return;

    unsigned long long i = flat % inner;
    unsigned long long tmp = flat / inner;
    unsigned long long o = tmp / axis;
    unsigned long long slice = o * inner + i;

    float g = fire_load_elem(grad_out, g_offset + slice, dtype_code);
    float xv = fire_load_elem(x, x_offset + flat, dtype_code);
    float lv = fire_load_elem(lse, lse_offset + slice, dtype_code);
    float res;
    if (fire_isnan_f32(g) != 0 || fire_isnan_f32(xv) != 0 || fire_isnan_f32(lv) != 0) {
        res = fire_qnan_f32();
    } else if (fire_isinf_f32(lv) != 0 && lv < 0.0f) {
        res = 0.0f;
    } else {
        res = g * expf(xv - lv);
    }
    fire_store_elem(grad_x, flat, dtype_code, res);
}
"#
);

/// 5. Axis `amax` / `amin` forward reduction with NaN propagation (`fire_hip_wave12_amax_amin_fwd`).
pub const HIP_WAVE12_AMAX_AMIN_FWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_amax_amin_fwd(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int is_max,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * inner;
    if (slice >= total || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = x_offset + o * axis * inner + i;

    if (fire_w12_is_float(dtype_code) != 0) {
        float best = fire_load_elem(x, base, dtype_code);
        for (unsigned long long a = 1ULL; a < axis; ++a) {
            float v = fire_load_elem(x, base + a * inner, dtype_code);
            if (fire_isnan_f32(v) != 0) {
                best = v;
                break;
            }
            if (fire_isnan_f32(best) == 0) {
                if ((is_max != 0 && v > best) || (is_max == 0 && v < best)) {
                    best = v;
                }
            }
        }
        fire_store_elem(out, slice, dtype_code, best);
    } else {
        long long best = fire_w12_load_i64(x, base, dtype_code);
        for (unsigned long long a = 1ULL; a < axis; ++a) {
            long long v = fire_w12_load_i64(x, base + a * inner, dtype_code);
            if ((is_max != 0 && v > best) || (is_max == 0 && v < best)) {
                best = v;
            }
        }
        fire_w12_store_i64(out, slice, dtype_code, best);
    }
}
"#
);

/// 6. Analytical tie-splitting `amax` / `amin` backward (`fire_hip_wave12_amax_amin_bwd`).
pub const HIP_WAVE12_AMAX_AMIN_BWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_amax_amin_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ y,
    unsigned char* __restrict__ grad_x,
    unsigned long long g_offset,
    unsigned long long x_offset,
    unsigned long long y_offset,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * inner;
    if (slice >= total || axis == 0ULL || inner == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base_out = o * axis * inner + i;
    unsigned long long base_x = x_offset + base_out;

    float g = fire_load_elem(grad_out, g_offset + slice, dtype_code);
    float yv = fire_load_elem(y, y_offset + slice, dtype_code);
    if (fire_isnan_f32(yv) != 0) {
        float qnan = fire_qnan_f32();
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            fire_store_elem(grad_x, base_out + a * inner, dtype_code, qnan);
        }
        return;
    }

    unsigned long long ties = 0ULL;
    for (unsigned long long a = 0ULL; a < axis; ++a) {
        float xv = fire_load_elem(x, base_x + a * inner, dtype_code);
        if (xv == yv) ties += 1ULL;
    }

    if (ties == 0ULL) {
        float qnan = fire_qnan_f32();
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            fire_store_elem(grad_x, base_out + a * inner, dtype_code, qnan);
        }
        return;
    }

    float share = g / (float)ties;
    float zero_share = 0.0f * share;
    for (unsigned long long a = 0ULL; a < axis; ++a) {
        float xv = fire_load_elem(x, base_x + a * inner, dtype_code);
        fire_store_elem(grad_x, base_out + a * inner, dtype_code, (xv == yv) ? share : zero_share);
    }
}
"#
);

/// 7. NaN-ignoring axis reduction `nansum` / `nanmean` (`fire_hip_wave12_nan_reduce`).
pub const HIP_WAVE12_NAN_REDUCE_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_nan_reduce(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int is_mean,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * inner;
    if (slice >= total || inner == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = x_offset + o * axis * inner + i;

    if (fire_w12_is_float(dtype_code) != 0) {
        float sum = 0.0f;
        unsigned long long count = 0ULL;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            float v = fire_load_elem(x, base + a * inner, dtype_code);
            if (fire_isnan_f32(v) == 0) {
                sum += v;
                count += 1ULL;
            }
        }
        float res = (is_mean != 0)
            ? ((count == 0ULL) ? fire_qnan_f32() : (sum / (float)count))
            : sum;
        fire_store_elem(out, slice, dtype_code, res);
    } else {
        unsigned long long sum = 0ULL;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            sum += (unsigned long long)fire_w12_load_i64(x, base + a * inner, dtype_code);
        }
        fire_w12_store_i64(out, slice, dtype_code, (long long)sum);
    }
}
"#
);

/// 8. Axis product reduction forward (`fire_hip_wave12_prod_fwd`).
pub const HIP_WAVE12_PROD_FWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_prod_fwd(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * inner;
    if (slice >= total || inner == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = x_offset + o * axis * inner + i;

    if (fire_w12_is_float(dtype_code) != 0) {
        float acc = 1.0f;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            acc *= fire_load_elem(x, base + a * inner, dtype_code);
        }
        fire_store_elem(out, slice, dtype_code, acc);
    } else {
        unsigned long long acc = 1ULL;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            acc *= (unsigned long long)fire_w12_load_i64(x, base + a * inner, dtype_code);
        }
        fire_w12_store_i64(out, slice, dtype_code, (long long)acc);
    }
}
"#
);

/// 9. Zero-safe and overflow-safe analytical `prod` backward (`fire_hip_wave12_prod_bwd`).
pub const HIP_WAVE12_PROD_BWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_prod_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_x,
    unsigned long long g_offset,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * inner;
    if (slice >= total || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base_out = o * axis * inner + i;
    unsigned long long base_x = x_offset + base_out;

    float g = fire_load_elem(grad_out, g_offset + slice, dtype_code);
    unsigned long long zc = 0ULL;
    float nzp = 1.0f;
    for (unsigned long long a = 0ULL; a < axis; ++a) {
        float v = fire_load_elem(x, base_x + a * inner, dtype_code);
        if (v == 0.0f) {
            zc += 1ULL;
        } else {
            nzp *= v;
        }
    }

    for (unsigned long long a = 0ULL; a < axis; ++a) {
        float v = fire_load_elem(x, base_x + a * inner, dtype_code);
        float prod_other;
        if (fire_isfinite_f32(nzp) != 0 && nzp != 0.0f && fire_isfinite_f32(v) != 0) {
            if (v == 0.0f) {
                prod_other = (zc == 1ULL) ? nzp : 0.0f;
            } else {
                prod_other = (zc > 0ULL) ? 0.0f : (nzp / v);
            }
        } else {
            prod_other = 1.0f;
            for (unsigned long long j = 0ULL; j < axis; ++j) {
                if (j == a) continue;
                prod_other *= fire_load_elem(x, base_x + j * inner, dtype_code);
            }
        }
        fire_store_elem(grad_x, base_out + a * inner, dtype_code, g * prod_other);
    }
}
"#
);

/// 10. Disjoint-slice race-free `scatter_reduce` forward (`fire_hip_wave12_scatter_reduce_fwd`).
///
/// Modes: `0=sum`, `1=prod`, `2=mean`, `3=amax`, `4=amin`.
/// Metadata layout: `[dst_dims[rank], idx_dims[rank], dst_strides[rank], idx_strides[rank], src_strides[rank]]`.
pub const HIP_WAVE12_SCATTER_REDUCE_FWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_scatter_reduce_fwd(
    const unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ index,
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ out,
    float* __restrict__ acc_f32,
    long long* __restrict__ acc_i64,
    unsigned int* __restrict__ counts,
    unsigned int* __restrict__ oob_flag,
    const unsigned long long* __restrict__ meta,
    unsigned long long dst_offset,
    unsigned long long idx_offset,
    unsigned long long src_offset,
    unsigned long long slices_dst,
    unsigned int rank,
    unsigned int dim,
    unsigned int mode,
    unsigned int include_self,
    int idx_is_i64,
    int dtype_code,
    int unsigned_div
) {
    unsigned long long sid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= slices_dst) return;

    unsigned long long dst_base = 0ULL;
    unsigned long long idx_base = 0ULL;
    unsigned long long src_base = 0ULL;
    unsigned long long dst_dim_len = 1ULL;
    unsigned long long idx_dim_len = 1ULL;
    unsigned long long dst_dim_stride = 1ULL;
    unsigned long long idx_dim_stride = 1ULL;
    unsigned long long src_dim_stride = 1ULL;
    int in_idx_bounds = 1;

    if (rank > 0u) {
        dst_dim_len = meta[dim];
        idx_dim_len = meta[rank + dim];
        dst_dim_stride = meta[2u * rank + dim];
        idx_dim_stride = meta[3u * rank + dim];
        src_dim_stride = meta[4u * rank + dim];

        unsigned long long rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            unsigned int du = (unsigned int)d;
            if (du == dim) continue;
            unsigned long long d_sz = meta[du];
            unsigned long long i_sz = meta[rank + du];
            unsigned long long coord = (d_sz > 0ULL) ? (rem % d_sz) : 0ULL;
            if (d_sz > 0ULL) rem /= d_sz;
            dst_base += coord * meta[2u * rank + du];
            if (coord < i_sz) {
                idx_base += coord * meta[3u * rank + du];
                src_base += coord * meta[4u * rank + du];
            } else {
                in_idx_bounds = 0;
            }
        }
    }

    int is_flt = fire_w12_is_float(dtype_code);
    for (unsigned long long d = 0ULL; d < dst_dim_len; ++d) {
        unsigned long long pos = dst_base + d * dst_dim_stride;
        counts[pos] = 0u;
        if (is_flt != 0) {
            acc_f32[pos] = fire_load_elem(dst, dst_offset + pos, dtype_code);
        } else {
            acc_i64[pos] = fire_w12_load_i64(dst, dst_offset + pos, dtype_code);
        }
    }

    if (in_idx_bounds != 0 && idx_dim_len > 0ULL) {
        for (unsigned long long k = 0ULL; k < idx_dim_len; ++k) {
            long long raw = fire_w12_load_idx(index, idx_offset + idx_base + k * idx_dim_stride, idx_is_i64);
            if (raw < 0LL || (unsigned long long)raw >= dst_dim_len) {
                atomicOr(oob_flag, 1u);
                return;
            }
            unsigned long long dst_pos = dst_base + (unsigned long long)raw * dst_dim_stride;
            unsigned int c = counts[dst_pos];
            if (is_flt != 0) {
                float sv = fire_load_elem(src, src_offset + src_base + k * src_dim_stride, dtype_code);
                if (c == 0u && include_self == 0u) {
                    acc_f32[dst_pos] = sv;
                } else {
                    float cur = acc_f32[dst_pos];
                    if (mode == 0u || mode == 2u) {
                        acc_f32[dst_pos] = cur + sv;
                    } else if (mode == 1u) {
                        acc_f32[dst_pos] = cur * sv;
                    } else if (mode == 3u) {
                        if (fire_isnan_f32(cur) != 0 || fire_isnan_f32(sv) != 0) acc_f32[dst_pos] = fire_qnan_f32();
                        else if (sv > cur) acc_f32[dst_pos] = sv;
                    } else {
                        if (fire_isnan_f32(cur) != 0 || fire_isnan_f32(sv) != 0) acc_f32[dst_pos] = fire_qnan_f32();
                        else if (sv < cur) acc_f32[dst_pos] = sv;
                    }
                }
            } else {
                long long sv = fire_w12_load_i64(src, src_offset + src_base + k * src_dim_stride, dtype_code);
                if (c == 0u && include_self == 0u) {
                    acc_i64[dst_pos] = sv;
                } else {
                    long long cur = acc_i64[dst_pos];
                    if (mode == 0u || mode == 2u) {
                        acc_i64[dst_pos] = (long long)((unsigned long long)cur + (unsigned long long)sv);
                    } else if (mode == 1u) {
                        acc_i64[dst_pos] = (long long)((unsigned long long)cur * (unsigned long long)sv);
                    } else if (mode == 3u) {
                        if (sv > cur) acc_i64[dst_pos] = sv;
                    } else {
                        if (sv < cur) acc_i64[dst_pos] = sv;
                    }
                }
            }
            counts[dst_pos] = c + 1u;
        }
    }

    for (unsigned long long d = 0ULL; d < dst_dim_len; ++d) {
        unsigned long long pos = dst_base + d * dst_dim_stride;
        if (is_flt != 0) {
            float v = acc_f32[pos];
            if (mode == 2u && counts[pos] > 0u) {
                v /= (float)(counts[pos] + include_self);
            }
            fire_store_elem(out, pos, dtype_code, v);
        } else {
            long long v = acc_i64[pos];
            if (mode == 2u && counts[pos] > 0u) {
                unsigned long long denom =
                    (unsigned long long)counts[pos] + (unsigned long long)include_self;
                if (unsigned_div != 0) {
                    v = (long long)(((unsigned long long)v) / denom);
                } else {
                    v /= (long long)denom;
                }
            }
            fire_w12_store_i64(out, pos, dtype_code, v);
        }
    }
}
"#
);

/// 11. Analytical disjoint-slice `scatter_reduce` backward (`fire_hip_wave12_scatter_reduce_bwd`).
pub const HIP_WAVE12_SCATTER_REDUCE_BWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_scatter_reduce_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ out_val,
    const unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ index,
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ grad_dst,
    unsigned char* __restrict__ grad_src,
    unsigned int* __restrict__ counts,
    unsigned int* __restrict__ aux_cnt,
    float* __restrict__ nz_prod,
    unsigned int* __restrict__ oob_flag,
    const unsigned long long* __restrict__ meta,
    unsigned long long g_offset,
    unsigned long long out_offset,
    unsigned long long dst_offset,
    unsigned long long idx_offset,
    unsigned long long src_offset,
    unsigned long long slices_dst,
    unsigned int rank,
    unsigned int dim,
    unsigned int mode,
    unsigned int include_self,
    int idx_is_i64,
    int dtype_code
) {
    unsigned long long sid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= slices_dst) return;

    unsigned long long dst_base = 0ULL;
    unsigned long long idx_base = 0ULL;
    unsigned long long src_base = 0ULL;
    unsigned long long dst_dim_len = 1ULL;
    unsigned long long idx_dim_len = 1ULL;
    unsigned long long dst_dim_stride = 1ULL;
    unsigned long long idx_dim_stride = 1ULL;
    unsigned long long src_dim_stride = 1ULL;
    int in_idx_bounds = 1;

    if (rank > 0u) {
        dst_dim_len = meta[dim];
        idx_dim_len = meta[rank + dim];
        dst_dim_stride = meta[2u * rank + dim];
        idx_dim_stride = meta[3u * rank + dim];
        src_dim_stride = meta[4u * rank + dim];

        unsigned long long rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            unsigned int du = (unsigned int)d;
            if (du == dim) continue;
            unsigned long long d_sz = meta[du];
            unsigned long long i_sz = meta[rank + du];
            unsigned long long coord = (d_sz > 0ULL) ? (rem % d_sz) : 0ULL;
            if (d_sz > 0ULL) rem /= d_sz;
            dst_base += coord * meta[2u * rank + du];
            if (coord < i_sz) {
                idx_base += coord * meta[3u * rank + du];
                src_base += coord * meta[4u * rank + du];
            } else {
                in_idx_bounds = 0;
            }
        }
    }

    // Initialize untouched dst slots and scratch stats.
    for (unsigned long long d = 0ULL; d < dst_dim_len; ++d) {
        unsigned long long pos = dst_base + d * dst_dim_stride;
        counts[pos] = 0u;
        aux_cnt[pos] = 0u;
        nz_prod[pos] = 1.0f;
        float g = fire_load_elem(grad_out, g_offset + pos, dtype_code);
        if (mode == 3u || mode == 4u) {
            float ov = fire_load_elem(out_val, out_offset + pos, dtype_code);
            fire_store_elem(grad_dst, pos, dtype_code, (fire_isnan_f32(ov) != 0) ? fire_qnan_f32() : g);
        } else {
            fire_store_elem(grad_dst, pos, dtype_code, g);
        }
    }

    if (in_idx_bounds == 0 || idx_dim_len == 0ULL) return;

    // Pass A: validate indices and collect per-dst scatter stats.
    for (unsigned long long k = 0ULL; k < idx_dim_len; ++k) {
        long long raw = fire_w12_load_idx(index, idx_offset + idx_base + k * idx_dim_stride, idx_is_i64);
        if (raw < 0LL || (unsigned long long)raw >= dst_dim_len) {
            atomicOr(oob_flag, 1u);
            return;
        }
        unsigned long long dst_pos = dst_base + (unsigned long long)raw * dst_dim_stride;
        counts[dst_pos] += 1u;

        if (mode == 3u || mode == 4u) {
            float sv = fire_load_elem(src, src_offset + src_base + k * src_dim_stride, dtype_code);
            float ov = fire_load_elem(out_val, out_offset + dst_pos, dtype_code);
            if (sv == ov) aux_cnt[dst_pos] += 1u;
        } else if (mode == 1u) {
            float sv = fire_load_elem(src, src_offset + src_base + k * src_dim_stride, dtype_code);
            if (sv == 0.0f) aux_cnt[dst_pos] += 1u;
            else nz_prod[dst_pos] *= sv;
        }
    }

    // Pass B: finalize grad_dst for touched destination slots.
    for (unsigned long long d = 0ULL; d < dst_dim_len; ++d) {
        unsigned long long dst_pos = dst_base + d * dst_dim_stride;
        unsigned int c = counts[dst_pos];
        if (c == 0u) continue;
        float g = fire_load_elem(grad_out, g_offset + dst_pos, dtype_code);
        float gd = g;
        if (mode == 0u) {
            gd = (include_self != 0u) ? g : 0.0f;
        } else if (mode == 2u) {
            gd = (include_self != 0u) ? (g / (float)(c + 1u)) : 0.0f;
        } else if (mode == 3u || mode == 4u) {
            if (include_self != 0u) {
                float iv = fire_load_elem(dst, dst_offset + dst_pos, dtype_code);
                float ov = fire_load_elem(out_val, out_offset + dst_pos, dtype_code);
                if (fire_isnan_f32(ov) != 0) {
                    gd = fire_qnan_f32();
                } else {
                    if (iv == ov) aux_cnt[dst_pos] += 1u;
                    unsigned int tc = aux_cnt[dst_pos];
                    gd = (iv == ov && tc > 0u) ? (g / (float)tc) : 0.0f;
                }
            } else {
                gd = 0.0f;
            }
        } else {
            if (include_self != 0u) {
                float iv = fire_load_elem(dst, dst_offset + dst_pos, dtype_code);
                if (iv == 0.0f) aux_cnt[dst_pos] += 1u;
                else nz_prod[dst_pos] *= iv;
                float nzp = nz_prod[dst_pos];
                unsigned int zc = aux_cnt[dst_pos];
                float prod_other;
                if (fire_isfinite_f32(nzp) != 0 && nzp != 0.0f && fire_isfinite_f32(iv) != 0) {
                    if (iv == 0.0f) prod_other = (zc == 1u) ? nzp : 0.0f;
                    else prod_other = (zc > 0u) ? 0.0f : (nzp / iv);
                } else {
                    prod_other = 1.0f;
                    for (unsigned long long k = 0ULL; k < idx_dim_len; ++k) {
                        long long r = fire_w12_load_idx(index, idx_offset + idx_base + k * idx_dim_stride, idx_is_i64);
                        if ((unsigned long long)r == d) {
                            prod_other *= fire_load_elem(src, src_offset + src_base + k * src_dim_stride, dtype_code);
                        }
                    }
                }
                gd = g * prod_other;
            } else {
                gd = 0.0f;
            }
        }
        fire_store_elem(grad_dst, dst_pos, dtype_code, gd);
    }

    // Pass C: compute grad_src for every scattered source element.
    for (unsigned long long k = 0ULL; k < idx_dim_len; ++k) {
        long long raw = fire_w12_load_idx(index, idx_offset + idx_base + k * idx_dim_stride, idx_is_i64);
        unsigned long long dst_d = (unsigned long long)raw;
        unsigned long long dst_pos = dst_base + dst_d * dst_dim_stride;
        unsigned long long src_pos = src_base + k * src_dim_stride;
        float g = fire_load_elem(grad_out, g_offset + dst_pos, dtype_code);
        float gs = 0.0f;
        if (mode == 0u) {
            gs = g;
        } else if (mode == 2u) {
            gs = g / (float)(counts[dst_pos] + include_self);
        } else if (mode == 3u || mode == 4u) {
            float sv = fire_load_elem(src, src_offset + src_pos, dtype_code);
            float ov = fire_load_elem(out_val, out_offset + dst_pos, dtype_code);
            if (fire_isnan_f32(ov) != 0) {
                gs = fire_qnan_f32();
            } else {
                unsigned int tc = aux_cnt[dst_pos];
                gs = (sv == ov && tc > 0u) ? (g / (float)tc) : 0.0f;
            }
        } else {
            float sv = fire_load_elem(src, src_offset + src_pos, dtype_code);
            float nzp = nz_prod[dst_pos];
            unsigned int zc = aux_cnt[dst_pos];
            float prod_other;
            if (fire_isfinite_f32(nzp) != 0 && nzp != 0.0f && fire_isfinite_f32(sv) != 0) {
                if (sv == 0.0f) prod_other = (zc == 1u) ? nzp : 0.0f;
                else prod_other = (zc > 0u) ? 0.0f : (nzp / sv);
            } else {
                prod_other = (include_self != 0u)
                    ? fire_load_elem(dst, dst_offset + dst_pos, dtype_code)
                    : 1.0f;
                for (unsigned long long j = 0ULL; j < idx_dim_len; ++j) {
                    if (j == k) continue;
                    long long rj = fire_w12_load_idx(index, idx_offset + idx_base + j * idx_dim_stride, idx_is_i64);
                    if ((unsigned long long)rj == dst_d) {
                        prod_other *= fire_load_elem(src, src_offset + src_base + j * src_dim_stride, dtype_code);
                    }
                }
            }
            gs = g * prod_other;
        }
        fire_store_elem(grad_src, src_pos, dtype_code, gs);
    }
}
"#
);

/// 12. Ragged `segment_reduce` forward along axis 0 (`fire_hip_wave12_segment_reduce_fwd`).
///
/// Modes (matching CUDA): `0=sum`, `1=mean`, `2=max`, `3=min`, `4=prod`.
pub const HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
__device__ __forceinline__ long long fire_w12_int_min(int code) {
    if (code == 6) return (-9223372036854775807LL - 1LL);
    if (code == 5) return -2147483648LL;
    if (code == 7) return -128LL;
    return 0LL;
}

__device__ __forceinline__ long long fire_w12_int_max(int code) {
    if (code == 6) return 9223372036854775807LL;
    if (code == 5) return 2147483647LL;
    if (code == 7) return 127LL;
    if (code == 8) return 255LL;
    return 1LL;
}

extern "C" __global__ void fire_hip_wave12_segment_reduce_fwd(
    const unsigned char* __restrict__ data,
    const unsigned char* __restrict__ lengths,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long d_offset,
    unsigned long long l_offset,
    unsigned long long axis_len,
    unsigned long long num_segs,
    unsigned long long inner,
    unsigned int mode,
    unsigned int has_init,
    float init_f32,
    long long init_i64,
    int len_is_i64,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_segs * inner;
    if (gid >= total || inner == 0ULL) return;

    unsigned long long s = gid / inner;
    unsigned long long i = gid % inner;

    unsigned long long off = 0ULL;
    for (unsigned long long j = 0ULL; j < s; ++j) {
        long long lj = fire_w12_load_idx(lengths, l_offset + j, len_is_i64);
        if (lj < 0LL || (unsigned long long)lj > axis_len - off) {
            atomicOr(err_flag, 1u);
            return;
        }
        off += (unsigned long long)lj;
    }
    long long len_raw = fire_w12_load_idx(lengths, l_offset + s, len_is_i64);
    if (len_raw < 0LL || (unsigned long long)len_raw > axis_len - off) {
        atomicOr(err_flag, 1u);
        return;
    }
    unsigned long long len = (unsigned long long)len_raw;
    if (s + 1ULL == num_segs && off + len != axis_len) {
        atomicOr(err_flag, 1u);
        return;
    }

    if (fire_w12_is_float(dtype_code) != 0) {
        float init_q = fire_w12_quantize_float(init_f32, dtype_code);
        float res;
        if (len == 0ULL) {
            if (has_init != 0u) res = init_q;
            else if (mode == 0u) res = 0.0f;
            else if (mode == 1u) res = fire_qnan_f32();
            else if (mode == 2u) res = fire_neg_inf_f32();
            else if (mode == 3u) res = fire_pos_inf_f32();
            else res = 1.0f;
        } else if (mode == 0u) {
            float acc = (has_init != 0u) ? init_q : 0.0f;
            for (unsigned long long k = 0ULL; k < len; ++k) {
                acc += fire_load_elem(data, d_offset + (off + k) * inner + i, dtype_code);
            }
            res = acc;
        } else if (mode == 1u) {
            float acc = (has_init != 0u) ? init_q : 0.0f;
            for (unsigned long long k = 0ULL; k < len; ++k) {
                acc += fire_load_elem(data, d_offset + (off + k) * inner + i, dtype_code);
            }
            res = acc / (float)len;
        } else if (mode == 2u) {
            float acc = (has_init != 0u) ? init_q : fire_neg_inf_f32();
            for (unsigned long long k = 0ULL; k < len; ++k) {
                float v = fire_load_elem(data, d_offset + (off + k) * inner + i, dtype_code);
                if (fire_isnan_f32(acc) != 0 || fire_isnan_f32(v) != 0) acc = fire_qnan_f32();
                else if (v > acc) acc = v;
            }
            res = acc;
        } else if (mode == 3u) {
            float acc = (has_init != 0u) ? init_q : fire_pos_inf_f32();
            for (unsigned long long k = 0ULL; k < len; ++k) {
                float v = fire_load_elem(data, d_offset + (off + k) * inner + i, dtype_code);
                if (fire_isnan_f32(acc) != 0 || fire_isnan_f32(v) != 0) acc = fire_qnan_f32();
                else if (v < acc) acc = v;
            }
            res = acc;
        } else {
            float acc = (has_init != 0u) ? init_q : 1.0f;
            for (unsigned long long k = 0ULL; k < len; ++k) {
                acc *= fire_load_elem(data, d_offset + (off + k) * inner + i, dtype_code);
            }
            res = acc;
        }
        fire_store_elem(out, gid, dtype_code, res);
    } else {
        long long res;
        if (len == 0ULL) {
            if (has_init != 0u) res = init_i64;
            else if (mode == 0u) res = 0LL;
            else if (mode == 2u) res = fire_w12_int_min(dtype_code);
            else if (mode == 3u) res = fire_w12_int_max(dtype_code);
            else if (mode == 4u) res = 1LL;
            else res = 0LL;
        } else if (mode == 0u) {
            unsigned long long acc = (has_init != 0u) ? (unsigned long long)init_i64 : 0ULL;
            for (unsigned long long k = 0ULL; k < len; ++k) {
                acc += (unsigned long long)fire_w12_load_i64(data, d_offset + (off + k) * inner + i, dtype_code);
            }
            res = (long long)acc;
        } else if (mode == 2u) {
            long long acc = (has_init != 0u) ? init_i64 : fire_w12_int_min(dtype_code);
            for (unsigned long long k = 0ULL; k < len; ++k) {
                long long v = fire_w12_load_i64(data, d_offset + (off + k) * inner + i, dtype_code);
                if (v > acc) acc = v;
            }
            res = acc;
        } else if (mode == 3u) {
            long long acc = (has_init != 0u) ? init_i64 : fire_w12_int_max(dtype_code);
            for (unsigned long long k = 0ULL; k < len; ++k) {
                long long v = fire_w12_load_i64(data, d_offset + (off + k) * inner + i, dtype_code);
                if (v < acc) acc = v;
            }
            res = acc;
        } else {
            unsigned long long acc = (has_init != 0u) ? (unsigned long long)init_i64 : 1ULL;
            for (unsigned long long k = 0ULL; k < len; ++k) {
                acc *= (unsigned long long)fire_w12_load_i64(data, d_offset + (off + k) * inner + i, dtype_code);
            }
            res = (long long)acc;
        }
        fire_w12_store_i64(out, gid, dtype_code, res);
    }
}
"#
);

/// 13. Analytical ragged `segment_reduce` backward along axis 0 (`fire_hip_wave12_segment_reduce_bwd`).
///
/// Modes (matching CUDA): `0=sum`, `1=mean`, `2=max`, `3=min`, `4=prod`.
pub const HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_segment_reduce_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ out_val,
    const unsigned char* __restrict__ data,
    const unsigned char* __restrict__ lengths,
    unsigned char* __restrict__ grad_data,
    unsigned int* __restrict__ err_flag,
    unsigned long long g_offset,
    unsigned long long o_offset,
    unsigned long long d_offset,
    unsigned long long l_offset,
    unsigned long long axis_len,
    unsigned long long num_segs,
    unsigned long long inner,
    unsigned int mode,
    int len_is_i64,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_segs * inner;
    if (gid >= total || inner == 0ULL) return;

    unsigned long long s = gid / inner;
    unsigned long long i = gid % inner;

    unsigned long long off = 0ULL;
    for (unsigned long long j = 0ULL; j < s; ++j) {
        long long lj = fire_w12_load_idx(lengths, l_offset + j, len_is_i64);
        if (lj < 0LL || (unsigned long long)lj > axis_len - off) {
            atomicOr(err_flag, 1u);
            return;
        }
        off += (unsigned long long)lj;
    }
    long long len_raw = fire_w12_load_idx(lengths, l_offset + s, len_is_i64);
    if (len_raw < 0LL || (unsigned long long)len_raw > axis_len - off) {
        atomicOr(err_flag, 1u);
        return;
    }
    unsigned long long len = (unsigned long long)len_raw;
    if (s + 1ULL == num_segs && off + len != axis_len) {
        atomicOr(err_flag, 1u);
        return;
    }
    if (len == 0ULL) return;

    float g = fire_load_elem(grad_out, g_offset + gid, dtype_code);
    float ov = fire_load_elem(out_val, o_offset + gid, dtype_code);

    if (mode == 0u) {
        for (unsigned long long k = 0ULL; k < len; ++k) {
            fire_store_elem(grad_data, (off + k) * inner + i, dtype_code, g);
        }
    } else if (mode == 1u) {
        float g_scaled = g / (float)len;
        for (unsigned long long k = 0ULL; k < len; ++k) {
            fire_store_elem(grad_data, (off + k) * inner + i, dtype_code, g_scaled);
        }
    } else if (mode == 2u || mode == 3u) {
        int ov_nan = fire_isnan_f32(ov);
        unsigned long long ties = 0ULL;
        for (unsigned long long k = 0ULL; k < len; ++k) {
            float v = fire_load_elem(data, d_offset + (off + k) * inner + i, dtype_code);
            if ((ov_nan != 0 && fire_isnan_f32(v) != 0) || (ov_nan == 0 && v == ov)) {
                ties += 1ULL;
            }
        }
        float share = (ties > 0ULL) ? (g / (float)ties) : 0.0f;
        for (unsigned long long k = 0ULL; k < len; ++k) {
            unsigned long long d_pos = (off + k) * inner + i;
            float v = fire_load_elem(data, d_offset + d_pos, dtype_code);
            int matched = (ov_nan != 0 && fire_isnan_f32(v) != 0) || (ov_nan == 0 && v == ov);
            fire_store_elem(grad_data, d_pos, dtype_code, (matched != 0 && ties > 0ULL) ? share : 0.0f);
        }
    } else {
        unsigned long long zc = 0ULL;
        float nzp = 1.0f;
        for (unsigned long long k = 0ULL; k < len; ++k) {
            float v = fire_load_elem(data, d_offset + (off + k) * inner + i, dtype_code);
            if (v == 0.0f) zc += 1ULL;
            else nzp *= v;
        }
        for (unsigned long long k = 0ULL; k < len; ++k) {
            unsigned long long d_pos = (off + k) * inner + i;
            float v = fire_load_elem(data, d_offset + d_pos, dtype_code);
            float prod_other;
            if (fire_isfinite_f32(nzp) != 0 && nzp != 0.0f && fire_isfinite_f32(v) != 0) {
                if (v == 0.0f) prod_other = (zc == 1ULL) ? nzp : 0.0f;
                else prod_other = (zc > 0ULL) ? 0.0f : (nzp / v);
            } else {
                prod_other = 1.0f;
                for (unsigned long long j = 0ULL; j < len; ++j) {
                    if (j == k) continue;
                    prod_other *= fire_load_elem(data, d_offset + (off + j) * inner + i, dtype_code);
                }
            }
            fire_store_elem(grad_data, d_pos, dtype_code, g * prod_other);
        }
    }
}
"#
);

/// 14. Iterative O(n log n) heapsort order statistics (`fire_hip_wave12_order_stats`).
///
/// Modes (matching CUDA): `0=median`, `1=quantile (linear param in [0,1])`,
/// `2=kthvalue (1-indexed param)`, `3=mode`, `4=nanmedian`, `5=nanquantile`.
pub const HIP_WAVE12_ORDER_STATS_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
__device__ __forceinline__ int fire_pair_lt_f32(float va, unsigned int ia, float vb, unsigned int ib) {
    int na = fire_isnan_f32(va);
    int nb = fire_isnan_f32(vb);
    if (na != nb) return nb;
    if (na != 0) return (ia < ib) ? 1 : 0;
    if (va != vb) return (va < vb) ? 1 : 0;
    return (ia < ib) ? 1 : 0;
}

__device__ __forceinline__ void fire_sift_down_f32(
    float* vals,
    unsigned int* idxs,
    unsigned long long base,
    unsigned int start,
    unsigned int end_excl
) {
    unsigned int root = start;
    unsigned int half_end = end_excl >> 1u;
    while (root < half_end) {
        unsigned int child = (root << 1u) + 1u;
        unsigned int swap_idx = root;
        float sv = vals[base + (unsigned long long)swap_idx];
        unsigned int si = idxs[base + (unsigned long long)swap_idx];

        float cv = vals[base + (unsigned long long)child];
        unsigned int ci = idxs[base + (unsigned long long)child];
        if (fire_pair_lt_f32(sv, si, cv, ci) != 0) {
            swap_idx = child;
            sv = cv;
            si = ci;
        }
        unsigned int right = child + 1u;
        if (right < end_excl) {
            float rv = vals[base + (unsigned long long)right];
            unsigned int ri = idxs[base + (unsigned long long)right];
            if (fire_pair_lt_f32(sv, si, rv, ri) != 0) {
                swap_idx = right;
            }
        }
        if (swap_idx == root) break;
        float tv = vals[base + (unsigned long long)root];
        unsigned int ti = idxs[base + (unsigned long long)root];
        vals[base + (unsigned long long)root] = vals[base + (unsigned long long)swap_idx];
        idxs[base + (unsigned long long)root] = idxs[base + (unsigned long long)swap_idx];
        vals[base + (unsigned long long)swap_idx] = tv;
        idxs[base + (unsigned long long)swap_idx] = ti;
        root = swap_idx;
    }
}

__device__ __forceinline__ void fire_heapsort_f32(
    float* vals,
    unsigned int* idxs,
    unsigned long long base,
    unsigned int n
) {
    if (n <= 1u) return;
    for (int i = (int)(n >> 1u) - 1; i >= 0; --i) {
        fire_sift_down_f32(vals, idxs, base, (unsigned int)i, n);
    }
    for (unsigned int end = n - 1u; end > 0u; --end) {
        float tv = vals[base];
        unsigned int ti = idxs[base];
        vals[base] = vals[base + (unsigned long long)end];
        idxs[base] = idxs[base + (unsigned long long)end];
        vals[base + (unsigned long long)end] = tv;
        idxs[base + (unsigned long long)end] = ti;
        fire_sift_down_f32(vals, idxs, base, 0u, end);
    }
}

__device__ __forceinline__ int fire_pair_lt_i64(long long va, unsigned int ia, long long vb, unsigned int ib) {
    if (va != vb) return (va < vb) ? 1 : 0;
    return (ia < ib) ? 1 : 0;
}

__device__ __forceinline__ void fire_sift_down_i64(
    long long* vals,
    unsigned int* idxs,
    unsigned long long base,
    unsigned int start,
    unsigned int end_excl
) {
    unsigned int root = start;
    unsigned int half_end = end_excl >> 1u;
    while (root < half_end) {
        unsigned int child = (root << 1u) + 1u;
        unsigned int swap_idx = root;
        long long sv = vals[base + (unsigned long long)swap_idx];
        unsigned int si = idxs[base + (unsigned long long)swap_idx];

        long long cv = vals[base + (unsigned long long)child];
        unsigned int ci = idxs[base + (unsigned long long)child];
        if (fire_pair_lt_i64(sv, si, cv, ci) != 0) {
            swap_idx = child;
            sv = cv;
            si = ci;
        }
        unsigned int right = child + 1u;
        if (right < end_excl) {
            long long rv = vals[base + (unsigned long long)right];
            unsigned int ri = idxs[base + (unsigned long long)right];
            if (fire_pair_lt_i64(sv, si, rv, ri) != 0) {
                swap_idx = right;
            }
        }
        if (swap_idx == root) break;
        long long tv = vals[base + (unsigned long long)root];
        unsigned int ti = idxs[base + (unsigned long long)root];
        vals[base + (unsigned long long)root] = vals[base + (unsigned long long)swap_idx];
        idxs[base + (unsigned long long)root] = idxs[base + (unsigned long long)swap_idx];
        vals[base + (unsigned long long)swap_idx] = tv;
        idxs[base + (unsigned long long)swap_idx] = ti;
        root = swap_idx;
    }
}

__device__ __forceinline__ void fire_heapsort_i64(
    long long* vals,
    unsigned int* idxs,
    unsigned long long base,
    unsigned int n
) {
    if (n <= 1u) return;
    for (int i = (int)(n >> 1u) - 1; i >= 0; --i) {
        fire_sift_down_i64(vals, idxs, base, (unsigned int)i, n);
    }
    for (unsigned int end = n - 1u; end > 0u; --end) {
        long long tv = vals[base];
        unsigned int ti = idxs[base];
        vals[base] = vals[base + (unsigned long long)end];
        idxs[base] = idxs[base + (unsigned long long)end];
        vals[base + (unsigned long long)end] = tv;
        idxs[base + (unsigned long long)end] = ti;
        fire_sift_down_i64(vals, idxs, base, 0u, end);
    }
}

extern "C" __global__ void fire_hip_wave12_order_stats(
    const unsigned char* __restrict__ x,
    float* __restrict__ scratch_f32,
    long long* __restrict__ scratch_i64,
    unsigned int* __restrict__ scratch_idx,
    unsigned char* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned int axis_len,
    unsigned long long inner,
    unsigned int mode,
    float param,
    int dtype_code
) {
    unsigned long long sid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long slices = outer * inner;
    if (sid >= slices || axis_len == 0u || inner == 0ULL) return;

    unsigned long long o = sid / inner;
    unsigned long long i = sid % inner;
    unsigned long long s_base = sid * (unsigned long long)axis_len;

    if (fire_w12_is_float(dtype_code) != 0) {
        if (mode == 0u || mode == 4u) {
            unsigned int valid = 0u;
            for (unsigned int k = 0u; k < axis_len; ++k) {
                unsigned long long pos = x_offset + (o * (unsigned long long)axis_len + (unsigned long long)k) * inner + i;
                float v = fire_load_elem(x, pos, dtype_code);
                if (fire_isnan_f32(v) != 0) {
                    if (mode == 0u) {
                        fire_store_elem(out_vals, sid, dtype_code, fire_qnan_f32());
                        out_idxs[sid] = (long long)k;
                        return;
                    }
                } else {
                    scratch_f32[s_base + (unsigned long long)valid] = v;
                    scratch_idx[s_base + (unsigned long long)valid] = k;
                    valid += 1u;
                }
            }
            if (valid == 0u) {
                fire_store_elem(out_vals, sid, dtype_code, fire_qnan_f32());
                out_idxs[sid] = 0LL;
                return;
            }
            fire_heapsort_f32(scratch_f32, scratch_idx, s_base, valid);
            unsigned int mid = (valid - 1u) >> 1u;
            fire_store_elem(out_vals, sid, dtype_code, scratch_f32[s_base + (unsigned long long)mid]);
            out_idxs[sid] = (long long)scratch_idx[s_base + (unsigned long long)mid];
        } else if (mode == 1u || mode == 5u) {
            unsigned int valid = 0u;
            int saw_nan = 0;
            for (unsigned int k = 0u; k < axis_len; ++k) {
                unsigned long long pos = x_offset + (o * (unsigned long long)axis_len + (unsigned long long)k) * inner + i;
                float v = fire_load_elem(x, pos, dtype_code);
                if (fire_isnan_f32(v) != 0) {
                    saw_nan = 1;
                    if (mode == 1u) break;
                } else {
                    scratch_f32[s_base + (unsigned long long)valid] = v;
                    scratch_idx[s_base + (unsigned long long)valid] = k;
                    valid += 1u;
                }
            }
            if ((mode == 1u && saw_nan != 0) || valid == 0u) {
                fire_store_elem(out_vals, sid, dtype_code, fire_qnan_f32());
                out_idxs[sid] = 0LL;
                return;
            }
            fire_heapsort_f32(scratch_f32, scratch_idx, s_base, valid);
            float pos_f = param * (float)(valid - 1u);
            unsigned int lo = (unsigned int)floorf(pos_f);
            if (lo >= valid) lo = valid - 1u;
            unsigned int hi = (unsigned int)ceilf(pos_f);
            if (hi >= valid) hi = valid - 1u;
            float frac = pos_f - (float)lo;
            float vlo = scratch_f32[s_base + (unsigned long long)lo];
            float vhi = scratch_f32[s_base + (unsigned long long)hi];
            float res;
            if (lo == hi || frac == 0.0f || vlo == vhi) {
                res = vlo;
            } else if (frac == 1.0f) {
                res = vhi;
            } else {
                float diff = vhi - vlo;
                res = (fire_isinf_f32(diff) != 0) ? ((1.0f - frac) * vlo + frac * vhi) : (vlo + frac * diff);
            }
            fire_store_elem(out_vals, sid, dtype_code, res);
            out_idxs[sid] = (long long)scratch_idx[s_base + (unsigned long long)lo];
        } else if (mode == 2u) {
            for (unsigned int k = 0u; k < axis_len; ++k) {
                unsigned long long pos = x_offset + (o * (unsigned long long)axis_len + (unsigned long long)k) * inner + i;
                scratch_f32[s_base + (unsigned long long)k] = fire_load_elem(x, pos, dtype_code);
                scratch_idx[s_base + (unsigned long long)k] = k;
            }
            fire_heapsort_f32(scratch_f32, scratch_idx, s_base, axis_len);
            unsigned int target = (param >= 1.0f) ? ((unsigned int)param - 1u) : 0u;
            if (target >= axis_len) target = axis_len - 1u;
            fire_store_elem(out_vals, sid, dtype_code, scratch_f32[s_base + (unsigned long long)target]);
            out_idxs[sid] = (long long)scratch_idx[s_base + (unsigned long long)target];
        } else {
            for (unsigned int k = 0u; k < axis_len; ++k) {
                unsigned long long pos = x_offset + (o * (unsigned long long)axis_len + (unsigned long long)k) * inner + i;
                scratch_f32[s_base + (unsigned long long)k] = fire_load_elem(x, pos, dtype_code);
                scratch_idx[s_base + (unsigned long long)k] = k;
            }
            fire_heapsort_f32(scratch_f32, scratch_idx, s_base, axis_len);
            unsigned int best_cnt = 0u;
            float best_val = scratch_f32[s_base];
            unsigned int best_idx = scratch_idx[s_base];
            unsigned int p = 0u;
            while (p < axis_len) {
                float cv = scratch_f32[s_base + (unsigned long long)p];
                unsigned int last_i = scratch_idx[s_base + (unsigned long long)p];
                unsigned int cnt = 1u;
                if (fire_isnan_f32(cv) == 0) {
                    while (p + cnt < axis_len && scratch_f32[s_base + (unsigned long long)(p + cnt)] == cv) {
                        last_i = scratch_idx[s_base + (unsigned long long)(p + cnt)];
                        cnt += 1u;
                    }
                }
                if (cnt > best_cnt) {
                    best_cnt = cnt;
                    best_val = cv;
                    best_idx = last_i;
                }
                p += cnt;
            }
            fire_store_elem(out_vals, sid, dtype_code, best_val);
            out_idxs[sid] = (long long)best_idx;
        }
    } else {
        for (unsigned int k = 0u; k < axis_len; ++k) {
            unsigned long long pos = x_offset + (o * (unsigned long long)axis_len + (unsigned long long)k) * inner + i;
            scratch_i64[s_base + (unsigned long long)k] = fire_w12_load_i64(x, pos, dtype_code);
            scratch_idx[s_base + (unsigned long long)k] = k;
        }
        fire_heapsort_i64(scratch_i64, scratch_idx, s_base, axis_len);
        if (mode == 0u || mode == 4u) {
            unsigned int mid = (axis_len - 1u) >> 1u;
            fire_w12_store_i64(out_vals, sid, dtype_code, scratch_i64[s_base + (unsigned long long)mid]);
            out_idxs[sid] = (long long)scratch_idx[s_base + (unsigned long long)mid];
        } else if (mode == 2u) {
            unsigned int target = (param >= 1.0f) ? ((unsigned int)param - 1u) : 0u;
            if (target >= axis_len) target = axis_len - 1u;
            fire_w12_store_i64(out_vals, sid, dtype_code, scratch_i64[s_base + (unsigned long long)target]);
            out_idxs[sid] = (long long)scratch_idx[s_base + (unsigned long long)target];
        } else {
            unsigned int best_cnt = 0u;
            long long best_val = scratch_i64[s_base];
            unsigned int best_idx = scratch_idx[s_base];
            unsigned int p = 0u;
            while (p < axis_len) {
                long long cv = scratch_i64[s_base + (unsigned long long)p];
                unsigned int last_i = scratch_idx[s_base + (unsigned long long)p];
                unsigned int cnt = 1u;
                while (p + cnt < axis_len && scratch_i64[s_base + (unsigned long long)(p + cnt)] == cv) {
                    last_i = scratch_idx[s_base + (unsigned long long)(p + cnt)];
                    cnt += 1u;
                }
                if (cnt > best_cnt) {
                    best_cnt = cnt;
                    best_val = cv;
                    best_idx = last_i;
                }
                p += cnt;
            }
            fire_w12_store_i64(out_vals, sid, dtype_code, best_val);
            out_idxs[sid] = (long long)best_idx;
        }
    }
}
"#
);
