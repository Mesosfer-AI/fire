//! Wave 12 standalone HIPRTC ROCm C++ kernels (+18 kernels, total 56 standalone kernels).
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

/// 15. 3D grouped dilated convolution forward (`fire_hip_wave12_conv3d_fwd`).
pub const HIP_WAVE12_CONV3D_FWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_conv3d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long w_offset,
    unsigned long long b_offset,
    int has_bias,
    unsigned int batch,
    unsigned int c_in,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int k_d,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int stride_d,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_d,
    unsigned int pad_h,
    unsigned int pad_w,
    unsigned int dil_d,
    unsigned int dil_h,
    unsigned int dil_w,
    unsigned int groups,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * c_out * d_out * h_out * w_out;
    if (idx >= total || groups == 0u || c_out < groups) return;

    unsigned int ow = (unsigned int)(idx % w_out);
    unsigned long long t = idx / w_out;
    unsigned int oh = (unsigned int)(t % h_out);
    t /= h_out;
    unsigned int od = (unsigned int)(t % d_out);
    t /= d_out;
    unsigned int oc = (unsigned int)(t % c_out);
    unsigned int n = (unsigned int)(t / c_out);

    unsigned int c_out_g = c_out / groups;
    unsigned int c_in_g = c_in / groups;
    unsigned int g = oc / c_out_g;
    unsigned int ic_start = g * c_in_g;

    float acc = (has_bias != 0) ? fire_load_elem(bias, b_offset + oc, dtype_code) : 0.0f;
    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long dhw_in = (unsigned long long)d_in * hw_in;
    unsigned long long k_hw = (unsigned long long)k_h * k_w;
    unsigned long long k_dhw = (unsigned long long)k_d * k_hw;
    unsigned long long x_n_base = x_offset + (unsigned long long)n * c_in * dhw_in;
    unsigned long long w_oc_base = w_offset + (unsigned long long)oc * c_in_g * k_dhw;

    for (unsigned int icl = 0u; icl < c_in_g; ++icl) {
        unsigned long long x_c = x_n_base + (unsigned long long)(ic_start + icl) * dhw_in;
        unsigned long long w_c = w_oc_base + (unsigned long long)icl * k_dhw;
        for (unsigned int kd = 0u; kd < k_d; ++kd) {
            long long id = (long long)od * (long long)stride_d + (long long)kd * (long long)dil_d - (long long)pad_d;
            if (id < 0LL || id >= (long long)d_in) continue;
            unsigned long long x_d = x_c + (unsigned long long)id * hw_in;
            unsigned long long w_d = w_c + (unsigned long long)kd * k_hw;
            for (unsigned int kh = 0u; kh < k_h; ++kh) {
                long long ih = (long long)oh * (long long)stride_h + (long long)kh * (long long)dil_h - (long long)pad_h;
                if (ih < 0LL || ih >= (long long)h_in) continue;
                unsigned long long x_h = x_d + (unsigned long long)ih * w_in;
                unsigned long long w_h = w_d + (unsigned long long)kh * k_w;
                for (unsigned int kw = 0u; kw < k_w; ++kw) {
                    long long iw = (long long)ow * (long long)stride_w + (long long)kw * (long long)dil_w - (long long)pad_w;
                    if (iw >= 0LL && iw < (long long)w_in) {
                        acc += fire_load_elem(input, x_h + (unsigned long long)iw, dtype_code)
                             * fire_load_elem(weight, w_h + kw, dtype_code);
                    }
                }
            }
        }
    }
    fire_store_elem(out, idx, dtype_code, acc);
}
"#
);

/// 16. 2D grouped dilated transposed convolution forward (`fire_hip_wave12_conv_transpose2d_fwd`).
pub const HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_conv_transpose2d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long w_offset,
    unsigned long long b_offset,
    int has_bias,
    unsigned int batch,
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
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * c_out * h_out * w_out;
    if (idx >= total || groups == 0u || c_out < groups) return;

    unsigned int ow = (unsigned int)(idx % w_out);
    unsigned long long t = idx / w_out;
    unsigned int oh = (unsigned int)(t % h_out);
    t /= h_out;
    unsigned int oc = (unsigned int)(t % c_out);
    unsigned int n = (unsigned int)(t / c_out);

    unsigned int c_out_g = c_out / groups;
    unsigned int c_in_g = c_in / groups;
    unsigned int g = oc / c_out_g;
    unsigned int ocl = oc % c_out_g;
    unsigned int ic_start = g * c_in_g;

    float acc = (has_bias != 0) ? fire_load_elem(bias, b_offset + oc, dtype_code) : 0.0f;
    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long k_hw = (unsigned long long)k_h * k_w;
    unsigned long long x_n = x_offset + (unsigned long long)n * c_in * hw_in;

    for (unsigned int icl = 0u; icl < c_in_g; ++icl) {
        unsigned int ic = ic_start + icl;
        unsigned long long x_c = x_n + (unsigned long long)ic * hw_in;
        unsigned long long w_c = w_offset + ((unsigned long long)ic * c_out_g + ocl) * k_hw;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            long long nh = (long long)oh + (long long)pad_h - (long long)kh * (long long)dil_h;
            if (nh < 0LL || (nh % (long long)stride_h) != 0LL) continue;
            long long ih = nh / (long long)stride_h;
            if (ih >= (long long)h_in) continue;
            unsigned long long x_row = x_c + (unsigned long long)ih * w_in;
            unsigned long long w_row = w_c + (unsigned long long)kh * k_w;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                long long nw = (long long)ow + (long long)pad_w - (long long)kw * (long long)dil_w;
                if (nw >= 0LL && (nw % (long long)stride_w) == 0LL) {
                    long long iw = nw / (long long)stride_w;
                    if (iw < (long long)w_in) {
                        acc += fire_load_elem(input, x_row + (unsigned long long)iw, dtype_code)
                             * fire_load_elem(weight, w_row + kw, dtype_code);
                    }
                }
            }
        }
    }
    fire_store_elem(out, idx, dtype_code, acc);
}
"#
);

/// 17. 4D/5D `grid_sample` forward & backward and 4D/5D `affine_grid`
///     (`fire_hip_wave12_grid_sample_fwd`, `fire_hip_wave12_grid_sample_bwd`,
///     `fire_hip_wave12_affine_grid`, and `fire_hip_wave12_cast_f32_to_dtype`).
pub const HIP_WAVE12_GRID_SAMPLE_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
__device__ __forceinline__ float fire_gs_unnormalize_grad(
    float coord,
    unsigned int size,
    unsigned int align_corners,
    float* grad_out
) {
    if (align_corners != 0u) {
        float s = (size > 0u) ? (float)(size - 1u) : 0.0f;
        *grad_out = s * 0.5f;
        return ((coord + 1.0f) * 0.5f) * s;
    } else {
        float s = (float)size;
        *grad_out = s * 0.5f;
        return ((coord + 1.0f) * s - 1.0f) * 0.5f;
    }
}

__device__ __forceinline__ float fire_gs_clip_grad(float val, unsigned int size, float* grad_out) {
    if (val <= 0.0f) {
        *grad_out = 0.0f;
        return 0.0f;
    }
    float max_v = (size > 0u) ? (float)(size - 1u) : 0.0f;
    if (val >= max_v) {
        *grad_out = 0.0f;
        return max_v;
    }
    if (fire_isnan_f32(val) != 0 || fire_isinf_f32(val) != 0) {
        *grad_out = 0.0f;
        return val;
    }
    *grad_out = 1.0f;
    return val;
}

__device__ __forceinline__ float fire_gs_reflect_grad(
    float val,
    long long twice_low,
    long long twice_high,
    float* grad_out
) {
    if (twice_low == twice_high) {
        *grad_out = 0.0f;
        return 0.0f;
    }
    float min_v = (float)twice_low * 0.5f;
    float span = (float)(twice_high - twice_low) * 0.5f;
    float v = val - min_v;
    float gm = 1.0f;
    if (v < 0.0f) {
        gm = -1.0f;
        v = -v;
    }
    float extra = fmodf(v, span);
    int odd = (fmodf(floorf(v / span), 2.0f) != 0.0f) ? 1 : 0;
    if (odd == 0) {
        *grad_out = gm;
        return extra + min_v;
    } else {
        *grad_out = -gm;
        return span - extra + min_v;
    }
}

__device__ __forceinline__ float fire_gs_compute_coords(
    float coord,
    unsigned int size,
    unsigned int pad_mode,
    unsigned int align_corners
) {
    float dummy = 0.0f;
    if (pad_mode == 1u) {
        return fire_gs_clip_grad(coord, size, &dummy);
    } else if (pad_mode == 2u) {
        long long tl = (align_corners != 0u) ? 0LL : -1LL;
        long long th = (align_corners != 0u) ? (2LL * ((long long)size - 1LL)) : (2LL * (long long)size - 1LL);
        float r = fire_gs_reflect_grad(coord, tl, th, &dummy);
        return fire_gs_clip_grad(r, size, &dummy);
    }
    return coord;
}

__device__ __forceinline__ float fire_gs_source_index_grad(
    float coord,
    unsigned int size,
    unsigned int pad_mode,
    unsigned int align_corners,
    float* grad_out
) {
    float c = fire_gs_unnormalize_grad(coord, size, align_corners, grad_out);
    if (pad_mode == 1u) {
        float gc = 0.0f;
        c = fire_gs_clip_grad(c, size, &gc);
        *grad_out = (*grad_out) * gc;
    } else if (pad_mode == 2u) {
        long long tl = (align_corners != 0u) ? 0LL : -1LL;
        long long th = (align_corners != 0u) ? (2LL * ((long long)size - 1LL)) : (2LL * (long long)size - 1LL);
        float gr = 0.0f;
        float gc = 0.0f;
        c = fire_gs_reflect_grad(c, tl, th, &gr);
        c = fire_gs_clip_grad(c, size, &gc);
        *grad_out = (*grad_out) * gr * gc;
    }
    return c;
}

__device__ __forceinline__ long long fire_gs_safe_floor(float v, unsigned int size) {
    if (fire_isfinite_f32(v) != 0 && v >= -2.0f && v <= (float)size + 1.0f) {
        return (long long)floorf(v);
    }
    return -10LL;
}

__device__ __forceinline__ long long fire_gs_safe_nearest(float v, unsigned int size) {
    if (fire_isfinite_f32(v) != 0 && v >= -1.0f && v <= (float)size) {
        return (long long)rintf(v);
    }
    return -10LL;
}

__device__ __forceinline__ float fire_gs_cubic_c1(float x) {
    const float A = -0.75f;
    return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
}

__device__ __forceinline__ float fire_gs_cubic_c2(float x) {
    const float A = -0.75f;
    return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
}

__device__ __forceinline__ void fire_gs_cubic_coeffs(float t, float c[4]) {
    float x1 = t;
    float x2 = 1.0f - t;
    c[0] = fire_gs_cubic_c2(x1 + 1.0f);
    c[1] = fire_gs_cubic_c1(x1);
    c[2] = fire_gs_cubic_c1(x2);
    c[3] = fire_gs_cubic_c2(x2 + 1.0f);
}

__device__ __forceinline__ void fire_gs_cubic_coeffs_grad(float t, float cg[4]) {
    const float A = -0.75f;
    float x0 = -1.0f - t;
    float x1 = -t;
    float x2 = 1.0f - t;
    float x3 = 2.0f - t;
    cg[0] = (-3.0f * A * x0 - 10.0f * A) * x0 - 8.0f * A;
    cg[1] = (-3.0f * (A + 2.0f) * x1 - 2.0f * (A + 3.0f)) * x1;
    cg[2] = (3.0f * (A + 2.0f) * x2 - 2.0f * (A + 3.0f)) * x2;
    cg[3] = (3.0f * A * x3 - 10.0f * A) * x3 + 8.0f * A;
}

__device__ __forceinline__ long long fire_gs_resolve_cubic_tap(
    float tap,
    unsigned int size,
    unsigned int pad_mode,
    unsigned int align_corners
) {
    float mapped = fire_gs_compute_coords(tap, size, pad_mode, align_corners);
    if (fire_isfinite_f32(mapped) != 0 && mapped >= 0.0f && mapped < (float)size) {
        long long idx = (long long)mapped;
        return (idx < (long long)size) ? idx : -1LL;
    }
    return -1LL;
}

__device__ __forceinline__ float fire_ag_base_coord(
    unsigned long long idx,
    unsigned int len,
    unsigned int align_corners
) {
    if (len <= 1u) return 0.0f;
    float step = 2.0f / (float)(len - 1u);
    float lin = (idx < (unsigned long long)(len / 2u))
        ? (-1.0f + (float)idx * step)
        : (1.0f - (float)((unsigned long long)(len - 1u) - idx) * step);
    return (align_corners != 0u) ? lin : ((lin * (float)(len - 1u)) / (float)len);
}

extern "C" __global__ void fire_hip_wave12_grid_sample_fwd(
    const unsigned char* __restrict__ inp,
    const unsigned char* __restrict__ grid,
    unsigned char* __restrict__ out,
    unsigned long long inp_offset,
    unsigned long long grid_offset,
    unsigned int batch,
    unsigned int channels,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int is_5d,
    unsigned int mode,
    unsigned int pad_mode,
    unsigned int align_corners,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long out_spatial = (is_5d != 0u)
        ? ((unsigned long long)d_out * h_out * w_out)
        : ((unsigned long long)h_out * w_out);
    unsigned long long total = (unsigned long long)batch * channels * out_spatial;
    if (gid >= total || out_spatial == 0ULL) return;

    unsigned long long spatial = gid % out_spatial;
    unsigned long long tmp = gid / out_spatial;
    unsigned long long c = tmp % channels;
    unsigned long long n = tmp / channels;

    if (is_5d == 0u) {
        unsigned long long g_idx = grid_offset + (n * out_spatial + spatial) * 2ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        unsigned long long in_hw = (unsigned long long)h_in * w_in;
        unsigned long long in_base = inp_offset + (n * channels + c) * in_hw;
        float res = 0.0f;

        if (mode == 0u) {
            float dummy = 0.0f;
            float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &dummy);
            float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &dummy);
            long long ix0 = fire_gs_safe_floor(ix, w_in);
            long long iy0 = fire_gs_safe_floor(iy, h_in);
            long long ix1 = ix0 + 1LL;
            long long iy1 = iy0 + 1LL;
            float nw = ((float)ix1 - ix) * ((float)iy1 - iy);
            float ne = (ix - (float)ix0) * ((float)iy1 - iy);
            float sw = ((float)ix1 - ix) * (iy - (float)iy0);
            float se = (ix - (float)ix0) * (iy - (float)iy0);
            if (iy0 >= 0LL && iy0 < (long long)h_in && ix0 >= 0LL && ix0 < (long long)w_in)
                res += fire_load_elem(inp, in_base + (unsigned long long)iy0 * w_in + (unsigned long long)ix0, dtype_code) * nw;
            if (iy0 >= 0LL && iy0 < (long long)h_in && ix1 >= 0LL && ix1 < (long long)w_in)
                res += fire_load_elem(inp, in_base + (unsigned long long)iy0 * w_in + (unsigned long long)ix1, dtype_code) * ne;
            if (iy1 >= 0LL && iy1 < (long long)h_in && ix0 >= 0LL && ix0 < (long long)w_in)
                res += fire_load_elem(inp, in_base + (unsigned long long)iy1 * w_in + (unsigned long long)ix0, dtype_code) * sw;
            if (iy1 >= 0LL && iy1 < (long long)h_in && ix1 >= 0LL && ix1 < (long long)w_in)
                res += fire_load_elem(inp, in_base + (unsigned long long)iy1 * w_in + (unsigned long long)ix1, dtype_code) * se;
        } else if (mode == 1u) {
            float dummy = 0.0f;
            float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &dummy);
            float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &dummy);
            long long ix_n = fire_gs_safe_nearest(ix, w_in);
            long long iy_n = fire_gs_safe_nearest(iy, h_in);
            if (iy_n >= 0LL && iy_n < (long long)h_in && ix_n >= 0LL && ix_n < (long long)w_in) {
                res = fire_load_elem(inp, in_base + (unsigned long long)iy_n * w_in + (unsigned long long)ix_n, dtype_code);
            }
        } else {
            float dummy = 0.0f;
            float ix = fire_gs_unnormalize_grad(x, w_in, align_corners, &dummy);
            float iy = fire_gs_unnormalize_grad(y, h_in, align_corners, &dummy);
            float ix_nw = floorf(ix);
            float iy_nw = floorf(iy);
            float xc[4];
            float yc[4];
            fire_gs_cubic_coeffs(ix - ix_nw, xc);
            fire_gs_cubic_coeffs(iy - iy_nw, yc);
            for (int j = 0; j < 4; ++j) {
                long long ty = fire_gs_resolve_cubic_tap(iy_nw - 1.0f + (float)j, h_in, pad_mode, align_corners);
                if (ty < 0LL) continue;
                unsigned long long row = in_base + (unsigned long long)ty * w_in;
                for (int i = 0; i < 4; ++i) {
                    long long tx = fire_gs_resolve_cubic_tap(ix_nw - 1.0f + (float)i, w_in, pad_mode, align_corners);
                    if (tx >= 0LL) {
                        res += fire_load_elem(inp, row + (unsigned long long)tx, dtype_code) * xc[i] * yc[j];
                    }
                }
            }
        }
        fire_store_elem(out, gid, dtype_code, res);
    } else {
        unsigned long long g_idx = grid_offset + (n * out_spatial + spatial) * 3ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        float z = fire_load_elem(grid, g_idx + 2ULL, dtype_code);

        float dummy = 0.0f;
        float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &dummy);
        float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &dummy);
        float iz = fire_gs_source_index_grad(z, d_in, pad_mode, align_corners, &dummy);

        unsigned long long in_hw = (unsigned long long)h_in * w_in;
        unsigned long long in_dhw = (unsigned long long)d_in * in_hw;
        unsigned long long in_base = inp_offset + (n * channels + c) * in_dhw;
        float res = 0.0f;

        if (mode == 0u) {
            long long ix0 = fire_gs_safe_floor(ix, w_in);
            long long iy0 = fire_gs_safe_floor(iy, h_in);
            long long iz0 = fire_gs_safe_floor(iz, d_in);
            long long ds[2] = { iz0, iz0 + 1LL };
            long long hs[2] = { iy0, iy0 + 1LL };
            long long ws[2] = { ix0, ix0 + 1LL };
            float wds[2] = { (float)(iz0 + 1LL) - iz, iz - (float)iz0 };
            float whs[2] = { (float)(iy0 + 1LL) - iy, iy - (float)iy0 };
            float wws[2] = { (float)(ix0 + 1LL) - ix, ix - (float)ix0 };
            for (int a = 0; a < 2; ++a) {
                if (ds[a] < 0LL || ds[a] >= (long long)d_in) continue;
                unsigned long long d_off = in_base + (unsigned long long)ds[a] * in_hw;
                for (int b = 0; b < 2; ++b) {
                    if (hs[b] < 0LL || hs[b] >= (long long)h_in) continue;
                    unsigned long long h_off = d_off + (unsigned long long)hs[b] * w_in;
                    float w_dh = wds[a] * whs[b];
                    for (int k = 0; k < 2; ++k) {
                        if (ws[k] >= 0LL && ws[k] < (long long)w_in) {
                            res += fire_load_elem(inp, h_off + (unsigned long long)ws[k], dtype_code) * (w_dh * wws[k]);
                        }
                    }
                }
            }
        } else {
            long long ix_n = fire_gs_safe_nearest(ix, w_in);
            long long iy_n = fire_gs_safe_nearest(iy, h_in);
            long long iz_n = fire_gs_safe_nearest(iz, d_in);
            if (iz_n >= 0LL && iz_n < (long long)d_in && iy_n >= 0LL && iy_n < (long long)h_in && ix_n >= 0LL && ix_n < (long long)w_in) {
                res = fire_load_elem(inp, in_base + (unsigned long long)iz_n * in_hw + (unsigned long long)iy_n * w_in + (unsigned long long)ix_n, dtype_code);
            }
        }
        fire_store_elem(out, gid, dtype_code, res);
    }
}

extern "C" __global__ void fire_hip_wave12_grid_sample_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ inp,
    const unsigned char* __restrict__ grid,
    float* __restrict__ grad_in_f32,
    unsigned char* __restrict__ grad_grid,
    unsigned long long go_offset,
    unsigned long long inp_offset,
    unsigned long long grid_offset,
    unsigned int batch,
    unsigned int channels,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int is_5d,
    unsigned int mode,
    unsigned int pad_mode,
    unsigned int align_corners,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long out_spatial = (is_5d != 0u)
        ? ((unsigned long long)d_out * h_out * w_out)
        : ((unsigned long long)h_out * w_out);
    unsigned long long total = (unsigned long long)batch * out_spatial;
    if (gid >= total || out_spatial == 0ULL) return;

    unsigned long long spatial = gid % out_spatial;
    unsigned long long n = gid / out_spatial;

    if (is_5d == 0u) {
        unsigned long long g_idx = grid_offset + gid * 2ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        unsigned long long in_hw = (unsigned long long)h_in * w_in;

        if (mode == 0u) {
            float gix_mult = 0.0f;
            float giy_mult = 0.0f;
            float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &gix_mult);
            float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &giy_mult);

            long long ix0 = fire_gs_safe_floor(ix, w_in);
            long long iy0 = fire_gs_safe_floor(iy, h_in);
            long long ix1 = ix0 + 1LL;
            long long iy1 = iy0 + 1LL;

            float nw = ((float)ix1 - ix) * ((float)iy1 - iy);
            float ne = (ix - (float)ix0) * ((float)iy1 - iy);
            float sw = ((float)ix1 - ix) * (iy - (float)iy0);
            float se = (ix - (float)ix0) * (iy - (float)iy0);

            int ok_nw = (iy0 >= 0LL && iy0 < (long long)h_in && ix0 >= 0LL && ix0 < (long long)w_in) ? 1 : 0;
            int ok_ne = (iy0 >= 0LL && iy0 < (long long)h_in && ix1 >= 0LL && ix1 < (long long)w_in) ? 1 : 0;
            int ok_sw = (iy1 >= 0LL && iy1 < (long long)h_in && ix0 >= 0LL && ix0 < (long long)w_in) ? 1 : 0;
            int ok_se = (iy1 >= 0LL && iy1 < (long long)h_in && ix1 >= 0LL && ix1 < (long long)w_in) ? 1 : 0;

            float gix = 0.0f;
            float giy = 0.0f;
            for (unsigned long long c = 0ULL; c < (unsigned long long)channels; ++c) {
                float g_out = fire_load_elem(grad_out, go_offset + (n * channels + c) * out_spatial + spatial, dtype_code);
                unsigned long long gi_base = (n * channels + c) * in_hw;
                unsigned long long in_base = inp_offset + gi_base;
                if (ok_nw != 0) {
                    unsigned long long rel = (unsigned long long)iy0 * w_in + (unsigned long long)ix0;
                    atomicAdd(&grad_in_f32[gi_base + rel], nw * g_out);
                    float v = fire_load_elem(inp, in_base + rel, dtype_code);
                    gix -= v * ((float)iy1 - iy) * g_out;
                    giy -= v * ((float)ix1 - ix) * g_out;
                }
                if (ok_ne != 0) {
                    unsigned long long rel = (unsigned long long)iy0 * w_in + (unsigned long long)ix1;
                    atomicAdd(&grad_in_f32[gi_base + rel], ne * g_out);
                    float v = fire_load_elem(inp, in_base + rel, dtype_code);
                    gix += v * ((float)iy1 - iy) * g_out;
                    giy -= v * (ix - (float)ix0) * g_out;
                }
                if (ok_sw != 0) {
                    unsigned long long rel = (unsigned long long)iy1 * w_in + (unsigned long long)ix0;
                    atomicAdd(&grad_in_f32[gi_base + rel], sw * g_out);
                    float v = fire_load_elem(inp, in_base + rel, dtype_code);
                    gix -= v * (iy - (float)iy0) * g_out;
                    giy += v * ((float)ix1 - ix) * g_out;
                }
                if (ok_se != 0) {
                    unsigned long long rel = (unsigned long long)iy1 * w_in + (unsigned long long)ix1;
                    atomicAdd(&grad_in_f32[gi_base + rel], se * g_out);
                    float v = fire_load_elem(inp, in_base + rel, dtype_code);
                    gix += v * (iy - (float)iy0) * g_out;
                    giy += v * (ix - (float)ix0) * g_out;
                }
            }
            fire_store_elem(grad_grid, gid * 2ULL + 0ULL, dtype_code, gix_mult * gix);
            fire_store_elem(grad_grid, gid * 2ULL + 1ULL, dtype_code, giy_mult * giy);
        } else if (mode == 1u) {
            float dummy = 0.0f;
            float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &dummy);
            float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &dummy);
            long long ix_n = fire_gs_safe_nearest(ix, w_in);
            long long iy_n = fire_gs_safe_nearest(iy, h_in);
            if (iy_n >= 0LL && iy_n < (long long)h_in && ix_n >= 0LL && ix_n < (long long)w_in) {
                unsigned long long rel = (unsigned long long)iy_n * w_in + (unsigned long long)ix_n;
                for (unsigned long long c = 0ULL; c < (unsigned long long)channels; ++c) {
                    float g_out = fire_load_elem(grad_out, go_offset + (n * channels + c) * out_spatial + spatial, dtype_code);
                    atomicAdd(&grad_in_f32[(n * channels + c) * in_hw + rel], g_out);
                }
            }
            fire_store_elem(grad_grid, gid * 2ULL + 0ULL, dtype_code, 0.0f);
            fire_store_elem(grad_grid, gid * 2ULL + 1ULL, dtype_code, 0.0f);
        } else {
            float gix_mult = 0.0f;
            float giy_mult = 0.0f;
            float ix = fire_gs_unnormalize_grad(x, w_in, align_corners, &gix_mult);
            float iy = fire_gs_unnormalize_grad(y, h_in, align_corners, &giy_mult);
            float ix_nw = floorf(ix);
            float iy_nw = floorf(iy);
            float xc[4];
            float yc[4];
            float xcg[4];
            float ycg[4];
            fire_gs_cubic_coeffs(ix - ix_nw, xc);
            fire_gs_cubic_coeffs(iy - iy_nw, yc);
            fire_gs_cubic_coeffs_grad(ix - ix_nw, xcg);
            fire_gs_cubic_coeffs_grad(iy - iy_nw, ycg);
            long long xtaps[4];
            long long ytaps[4];
            for (int k = 0; k < 4; ++k) {
                xtaps[k] = fire_gs_resolve_cubic_tap(ix_nw - 1.0f + (float)k, w_in, pad_mode, align_corners);
                ytaps[k] = fire_gs_resolve_cubic_tap(iy_nw - 1.0f + (float)k, h_in, pad_mode, align_corners);
            }
            float gix = 0.0f;
            float giy = 0.0f;
            for (unsigned long long c = 0ULL; c < (unsigned long long)channels; ++c) {
                float g_out = fire_load_elem(grad_out, go_offset + (n * channels + c) * out_spatial + spatial, dtype_code);
                unsigned long long gi_base = (n * channels + c) * in_hw;
                unsigned long long in_base = inp_offset + gi_base;
                for (int j = 0; j < 4; ++j) {
                    if (ytaps[j] < 0LL) continue;
                    unsigned long long row = (unsigned long long)ytaps[j] * w_in;
                    for (int i = 0; i < 4; ++i) {
                        if (xtaps[i] < 0LL) continue;
                        unsigned long long rel = row + (unsigned long long)xtaps[i];
                        atomicAdd(&grad_in_f32[gi_base + rel], g_out * xc[i] * yc[j]);
                        float val = fire_load_elem(inp, in_base + rel, dtype_code);
                        gix -= val * xcg[i] * yc[j] * g_out;
                        giy -= val * ycg[j] * xc[i] * g_out;
                    }
                }
            }
            fire_store_elem(grad_grid, gid * 2ULL + 0ULL, dtype_code, gix_mult * gix);
            fire_store_elem(grad_grid, gid * 2ULL + 1ULL, dtype_code, giy_mult * giy);
        }
    } else {
        unsigned long long g_idx = grid_offset + gid * 3ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        float z = fire_load_elem(grid, g_idx + 2ULL, dtype_code);

        float gix_mult = 0.0f;
        float giy_mult = 0.0f;
        float giz_mult = 0.0f;
        float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &gix_mult);
        float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &giy_mult);
        float iz = fire_gs_source_index_grad(z, d_in, pad_mode, align_corners, &giz_mult);

        unsigned long long in_hw = (unsigned long long)h_in * w_in;
        unsigned long long in_dhw = (unsigned long long)d_in * in_hw;

        if (mode == 0u) {
            long long ix0 = fire_gs_safe_floor(ix, w_in);
            long long iy0 = fire_gs_safe_floor(iy, h_in);
            long long iz0 = fire_gs_safe_floor(iz, d_in);
            long long ds[2] = { iz0, iz0 + 1LL };
            long long hs[2] = { iy0, iy0 + 1LL };
            long long ws[2] = { ix0, ix0 + 1LL };
            float wds[2] = { (float)(iz0 + 1LL) - iz, iz - (float)iz0 };
            float whs[2] = { (float)(iy0 + 1LL) - iy, iy - (float)iy0 };
            float wws[2] = { (float)(ix0 + 1LL) - ix, ix - (float)ix0 };
            float sgn[2] = { -1.0f, 1.0f };

            float gix = 0.0f;
            float giy = 0.0f;
            float giz = 0.0f;
            for (unsigned long long c = 0ULL; c < (unsigned long long)channels; ++c) {
                float g_out = fire_load_elem(grad_out, go_offset + (n * channels + c) * out_spatial + spatial, dtype_code);
                unsigned long long gi_base = (n * channels + c) * in_dhw;
                unsigned long long in_base = inp_offset + gi_base;
                for (int a = 0; a < 2; ++a) {
                    if (ds[a] < 0LL || ds[a] >= (long long)d_in) continue;
                    unsigned long long d_off = (unsigned long long)ds[a] * in_hw;
                    for (int b = 0; b < 2; ++b) {
                        if (hs[b] < 0LL || hs[b] >= (long long)h_in) continue;
                        unsigned long long dh_off = d_off + (unsigned long long)hs[b] * w_in;
                        for (int k = 0; k < 2; ++k) {
                            if (ws[k] < 0LL || ws[k] >= (long long)w_in) continue;
                            unsigned long long rel = dh_off + (unsigned long long)ws[k];
                            atomicAdd(&grad_in_f32[gi_base + rel], wds[a] * whs[b] * wws[k] * g_out);
                            float v = fire_load_elem(inp, in_base + rel, dtype_code);
                            gix += v * (sgn[k] * whs[b] * wds[a]) * g_out;
                            giy += v * (wws[k] * sgn[b] * wds[a]) * g_out;
                            giz += v * (wws[k] * whs[b] * sgn[a]) * g_out;
                        }
                    }
                }
            }
            fire_store_elem(grad_grid, gid * 3ULL + 0ULL, dtype_code, gix_mult * gix);
            fire_store_elem(grad_grid, gid * 3ULL + 1ULL, dtype_code, giy_mult * giy);
            fire_store_elem(grad_grid, gid * 3ULL + 2ULL, dtype_code, giz_mult * giz);
        } else {
            long long ix_n = fire_gs_safe_nearest(ix, w_in);
            long long iy_n = fire_gs_safe_nearest(iy, h_in);
            long long iz_n = fire_gs_safe_nearest(iz, d_in);
            if (iz_n >= 0LL && iz_n < (long long)d_in && iy_n >= 0LL && iy_n < (long long)h_in && ix_n >= 0LL && ix_n < (long long)w_in) {
                unsigned long long rel = (unsigned long long)iz_n * in_hw + (unsigned long long)iy_n * w_in + (unsigned long long)ix_n;
                for (unsigned long long c = 0ULL; c < (unsigned long long)channels; ++c) {
                    float g_out = fire_load_elem(grad_out, go_offset + (n * channels + c) * out_spatial + spatial, dtype_code);
                    atomicAdd(&grad_in_f32[(n * channels + c) * in_dhw + rel], g_out);
                }
            }
            fire_store_elem(grad_grid, gid * 3ULL + 0ULL, dtype_code, 0.0f);
            fire_store_elem(grad_grid, gid * 3ULL + 1ULL, dtype_code, 0.0f);
            fire_store_elem(grad_grid, gid * 3ULL + 2ULL, dtype_code, 0.0f);
        }
    }
}

extern "C" __global__ void fire_hip_wave12_affine_grid(
    const unsigned char* __restrict__ theta,
    unsigned char* __restrict__ out,
    unsigned long long th_offset,
    unsigned int batch,
    unsigned int depth,
    unsigned int height,
    unsigned int width,
    unsigned int is_5d,
    unsigned int align_corners,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (is_5d != 0u)
        ? ((unsigned long long)batch * depth * height * width)
        : ((unsigned long long)batch * height * width);
    if (gid >= total) return;

    if (is_5d == 0u) {
        unsigned long long w = gid % width;
        unsigned long long tmp = gid / width;
        unsigned long long h = tmp % height;
        unsigned long long n = tmp / height;

        float xw = fire_ag_base_coord(w, width, align_corners);
        float yh = fire_ag_base_coord(h, height, align_corners);
        unsigned long long tb = th_offset + n * 6ULL;
        float t00 = fire_load_elem(theta, tb + 0ULL, dtype_code);
        float t01 = fire_load_elem(theta, tb + 1ULL, dtype_code);
        float t02 = fire_load_elem(theta, tb + 2ULL, dtype_code);
        float t10 = fire_load_elem(theta, tb + 3ULL, dtype_code);
        float t11 = fire_load_elem(theta, tb + 4ULL, dtype_code);
        float t12 = fire_load_elem(theta, tb + 5ULL, dtype_code);

        unsigned long long dst = gid * 2ULL;
        fire_store_elem(out, dst + 0ULL, dtype_code, t00 * xw + t01 * yh + t02);
        fire_store_elem(out, dst + 1ULL, dtype_code, t10 * xw + t11 * yh + t12);
    } else {
        unsigned long long w = gid % width;
        unsigned long long tmp = gid / width;
        unsigned long long h = tmp % height;
        tmp /= height;
        unsigned long long d = tmp % depth;
        unsigned long long n = tmp / depth;

        float xw = fire_ag_base_coord(w, width, align_corners);
        float yh = fire_ag_base_coord(h, height, align_corners);
        float zd = fire_ag_base_coord(d, depth, align_corners);
        unsigned long long tb = th_offset + n * 12ULL;
        unsigned long long dst = gid * 3ULL;
        for (unsigned long long r = 0ULL; r < 3ULL; ++r) {
            unsigned long long rb = tb + r * 4ULL;
            float v = fire_load_elem(theta, rb + 0ULL, dtype_code) * xw
                    + fire_load_elem(theta, rb + 1ULL, dtype_code) * yh
                    + fire_load_elem(theta, rb + 2ULL, dtype_code) * zd
                    + fire_load_elem(theta, rb + 3ULL, dtype_code);
            fire_store_elem(out, dst + r, dtype_code, v);
        }
    }
}

extern "C" __global__ void fire_hip_wave12_cast_f32_to_dtype(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long n,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    fire_store_elem(dst, gid, dtype_code, src[gid]);
}
"#
);

/// 18. Arbitrary-length 1D Complex64/real DFT (`fire_hip_wave12_fft1d`) and CSR SpMM
///     (`fire_hip_wave12_csr_spmm`).
pub const HIP_WAVE12_FFT_SPMM_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_fft1d(
    const unsigned char* __restrict__ x,
    float* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    int input_is_complex,
    int inverse,
    float norm_scale,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * axis_len * inner;
    if (gid >= total || axis_len == 0ULL || inner == 0ULL) return;

    unsigned long long i = gid % inner;
    unsigned long long tmp = gid / inner;
    unsigned long long k = tmp % axis_len;
    unsigned long long o = tmp / axis_len;
    unsigned long long base = x_offset + o * axis_len * inner + i;

    const float TWO_PI = 6.2831853071795865f;
    float sign = (inverse != 0) ? 1.0f : -1.0f;
    float inv_n = 1.0f / (float)axis_len;

    float acc_re = 0.0f;
    float acc_im = 0.0f;
    for (unsigned long long j = 0ULL; j < axis_len; ++j) {
        unsigned long long pos = base + j * inner;
        float x_re;
        float x_im;
        if (input_is_complex != 0) {
            const float* xf = (const float*)x;
            x_re = xf[pos * 2ULL + 0ULL];
            x_im = xf[pos * 2ULL + 1ULL];
        } else {
            x_re = fire_load_elem(x, pos, dtype_code);
            x_im = 0.0f;
        }
        unsigned long long rem = (j * k) % axis_len;
        float angle = sign * TWO_PI * ((float)rem * inv_n);
        float c = cosf(angle);
        float s = sinf(angle);
        acc_re += x_re * c - x_im * s;
        acc_im += x_re * s + x_im * c;
    }

    out[gid * 2ULL + 0ULL] = acc_re * norm_scale;
    out[gid * 2ULL + 1ULL] = acc_im * norm_scale;
}

extern "C" __global__ void fire_hip_wave12_csr_spmm(
    const unsigned char* __restrict__ crow,
    const unsigned char* __restrict__ col,
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ rhs,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long crow_offset,
    unsigned long long col_offset,
    unsigned long long val_offset,
    unsigned long long rhs_offset,
    unsigned long long rhs_stride_r,
    unsigned long long rhs_stride_c,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long nnz,
    int crow_is_i64,
    int col_is_i64,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n == 0ULL) {
        if (gid >= m) return;
        unsigned long long row = gid;
        long long start = fire_w12_load_idx(crow, crow_offset + row, crow_is_i64);
        long long end = fire_w12_load_idx(crow, crow_offset + row + 1ULL, crow_is_i64);
        if (start < 0LL || end < start || (unsigned long long)end > nnz
            || (row == 0ULL && start != 0LL)
            || (row + 1ULL == m && (unsigned long long)end != nnz)) {
            atomicOr(err_flag, 1u);
            return;
        }
        for (long long p = start; p < end; ++p) {
            long long c = fire_w12_load_idx(col, col_offset + (unsigned long long)p, col_is_i64);
            if (c < 0LL || (unsigned long long)c >= k) {
                atomicOr(err_flag, 2u);
                return;
            }
        }
        return;
    }

    unsigned long long total = m * n;
    if (gid >= total) return;

    unsigned long long row = gid / n;
    unsigned long long col_j = gid % n;

    long long start = fire_w12_load_idx(crow, crow_offset + row, crow_is_i64);
    long long end = fire_w12_load_idx(crow, crow_offset + row + 1ULL, crow_is_i64);
    if (start < 0LL || end < start || (unsigned long long)end > nnz
        || (row == 0ULL && start != 0LL)
        || (row + 1ULL == m && (unsigned long long)end != nnz)) {
        atomicOr(err_flag, 1u);
        return;
    }

    float acc = 0.0f;
    for (long long p = start; p < end; ++p) {
        long long c = fire_w12_load_idx(col, col_offset + (unsigned long long)p, col_is_i64);
        if (c < 0LL || (unsigned long long)c >= k) {
            atomicOr(err_flag, 2u);
            return;
        }
        float av = fire_load_elem(values, val_offset + (unsigned long long)p, dtype_code);
        unsigned long long b_pos = rhs_offset + (unsigned long long)c * rhs_stride_r + col_j * rhs_stride_c;
        float bv = fire_load_elem(rhs, b_pos, dtype_code);
        acc += av * bv;
    }
    fire_store_elem(out, gid, dtype_code, acc);
}
"#
);

/// Returns all 18 Wave 12 standalone HIPRTC ROCm C++ `(entry_symbol_name, source)` pairs.
pub fn wave12_kernel_catalog() -> [(&'static str, &'static str); 18] {
    [
        ("fire_hip_wave12_unary_pred", HIP_WAVE12_UNARY_PRED_SRC),
        ("fire_hip_wave12_binary_fused", HIP_WAVE12_BINARY_FUSED_SRC),
        (
            "fire_hip_wave12_logsumexp_fwd",
            HIP_WAVE12_LOGSUMEXP_FWD_SRC,
        ),
        (
            "fire_hip_wave12_logsumexp_bwd",
            HIP_WAVE12_LOGSUMEXP_BWD_SRC,
        ),
        (
            "fire_hip_wave12_amax_amin_fwd",
            HIP_WAVE12_AMAX_AMIN_FWD_SRC,
        ),
        (
            "fire_hip_wave12_amax_amin_bwd",
            HIP_WAVE12_AMAX_AMIN_BWD_SRC,
        ),
        ("fire_hip_wave12_nan_reduce", HIP_WAVE12_NAN_REDUCE_SRC),
        ("fire_hip_wave12_prod_fwd", HIP_WAVE12_PROD_FWD_SRC),
        ("fire_hip_wave12_prod_bwd", HIP_WAVE12_PROD_BWD_SRC),
        (
            "fire_hip_wave12_scatter_reduce_fwd",
            HIP_WAVE12_SCATTER_REDUCE_FWD_SRC,
        ),
        (
            "fire_hip_wave12_scatter_reduce_bwd",
            HIP_WAVE12_SCATTER_REDUCE_BWD_SRC,
        ),
        (
            "fire_hip_wave12_segment_reduce_fwd",
            HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC,
        ),
        (
            "fire_hip_wave12_segment_reduce_bwd",
            HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC,
        ),
        ("fire_hip_wave12_order_stats", HIP_WAVE12_ORDER_STATS_SRC),
        ("fire_hip_wave12_conv3d_fwd", HIP_WAVE12_CONV3D_FWD_SRC),
        (
            "fire_hip_wave12_conv_transpose2d_fwd",
            HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC,
        ),
        (
            "fire_hip_wave12_grid_sample_fwd",
            HIP_WAVE12_GRID_SAMPLE_SRC,
        ),
        ("fire_hip_wave12_fft1d", HIP_WAVE12_FFT_SPMM_SRC),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::kernels::{full_kernel_catalog, rocm_kernel_names};
    use std::collections::HashSet;

    fn assert_balanced_delimiters(entry: &str, src: &str) {
        let mut brace_depth: i64 = 0;
        let mut paren_depth: i64 = 0;
        for ch in src.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth -= 1;
                    assert!(
                        brace_depth >= 0,
                        "HIP kernel '{entry}' has unbalanced closing brace"
                    );
                }
                '(' => paren_depth += 1,
                ')' => {
                    paren_depth -= 1;
                    assert!(
                        paren_depth >= 0,
                        "HIP kernel '{entry}' has unbalanced closing paren"
                    );
                }
                _ => {}
            }
        }
        assert_eq!(
            brace_depth, 0,
            "HIP kernel '{entry}' has unclosed braces (depth={brace_depth})"
        );
        assert_eq!(
            paren_depth, 0,
            "HIP kernel '{entry}' has unclosed parens (depth={paren_depth})"
        );
    }

    #[test]
    fn wave12_catalog_has_18_unique_standalone_hiprtc_kernels() {
        let w12 = wave12_kernel_catalog();
        assert_eq!(w12.len(), 18);

        let mut names = HashSet::new();
        for &(entry, src) in &w12 {
            assert!(
                entry.starts_with("fire_hip_wave12_"),
                "Unexpected Wave 12 ROCm kernel entry name '{entry}'"
            );
            assert!(names.insert(entry), "Duplicate Wave 12 kernel '{entry}'");
            assert!(!src.is_empty(), "Empty source for '{entry}'");
            assert!(
                !src.contains("#include"),
                "Wave 12 HIP kernel '{entry}' must have zero #include directives"
            );
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "Wave 12 HIP kernel '{entry}' missing signature '{sig}'"
            );
            assert_balanced_delimiters(entry, src);
        }

        // Verify secondary entry points bundled in multi-kernel Wave 12 sources.
        for &(entry, src) in &[
            (
                "fire_hip_wave12_grid_sample_bwd",
                HIP_WAVE12_GRID_SAMPLE_SRC,
            ),
            ("fire_hip_wave12_affine_grid", HIP_WAVE12_GRID_SAMPLE_SRC),
            (
                "fire_hip_wave12_cast_f32_to_dtype",
                HIP_WAVE12_GRID_SAMPLE_SRC,
            ),
            ("fire_hip_wave12_csr_spmm", HIP_WAVE12_FFT_SPMM_SRC),
        ] {
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "Bundled Wave 12 HIP kernel '{entry}' missing signature '{sig}'"
            );
        }
    }

    #[test]
    fn full_rocm_catalog_has_56_unique_balanced_standalone_kernels() {
        let full = full_kernel_catalog();
        assert_eq!(full.len(), 56);
        let names = rocm_kernel_names();
        assert_eq!(names.len(), 56);

        let mut unique = HashSet::new();
        for &(entry, src) in full {
            assert!(
                unique.insert(entry),
                "Duplicate kernel entry '{entry}' in full_kernel_catalog"
            );
            assert!(
                !src.contains("#include"),
                "Kernel '{entry}' in full_kernel_catalog must not contain #include"
            );
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "Kernel '{entry}' missing expected signature '{sig}'"
            );
            assert_balanced_delimiters(entry, src);
        }
    }
}
