//! Wave 12 standalone NVRTC CUDA C++ kernels (+18 kernels, total 56 standalone kernels).
//!
//! Every kernel source compiles standalone through NVRTC with zero external CUDA SDK `#include`
//! directives and reuses the self-contained F32/F16/BF16/F8E4M3Fn/F8E5M2 conversion preamble
//! from [`crate::cuda::kernels`].

use crate::cuda::kernels::cuda_dtype_header_str;

// ============================================================================
// 1. Unary Predicates & `nan_to_num` / `isclose`
// ============================================================================

/// CUDA C++ standalone unary predicate & `nan_to_num`/`isclose` kernel (`fire_cuda_wave12_unary_pred`).
///
/// `op_code`: `0=isnan`, `1=isinf`, `2=isfinite`, `3=isposinf`, `4=isneginf`, `5=nan_to_num`, `6=isclose`.
/// `dtype_code`: `0=F32, 1=F16, 2=BF16, 3=F8E4M3Fn, 4=F8E5M2, 5=I32, 6=I64, 7=I8, 8=U8, 9=Bool`.
pub const CUDA_WAVE12_UNARY_PRED_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ long long fire_w12_load_int(
    const unsigned char* buf,
    unsigned long long idx,
    int dtype_code
) {
    if (dtype_code == 5) return (long long)(((const int*)buf)[idx]);
    if (dtype_code == 6) return ((const long long*)buf)[idx];
    if (dtype_code == 7) return (long long)(((const signed char*)buf)[idx]);
    if (dtype_code == 8) return (long long)buf[idx];
    return (buf[idx] != (unsigned char)0u) ? 1LL : 0LL;
}

__device__ __forceinline__ void fire_w12_store_int(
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

extern "C" __global__ void fire_cuda_wave12_unary_pred(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ y,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long y_off,
    unsigned long long n,
    unsigned int op_code,
    float param0,
    float param1,
    float param2,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (dtype_code <= 4) {
        float v = fire_load_elem(x, x_off + idx, dtype_code);
        if (op_code == 5u) {
            float r = v;
            if (isnan(v)) {
                r = param0;
            } else if (isinf(v)) {
                r = (v > 0.0f) ? param1 : param2;
            }
            fire_store_elem(out, idx, dtype_code, r);
            return;
        }
        bool res = false;
        if (op_code == 0u) {
            res = isnan(v);
        } else if (op_code == 1u) {
            res = isinf(v);
        } else if (op_code == 2u) {
            res = isfinite(v);
        } else if (op_code == 3u) {
            res = isinf(v) && (v > 0.0f);
        } else if (op_code == 4u) {
            res = isinf(v) && (v < 0.0f);
        } else {
            float w = (y != 0) ? fire_load_elem(y, y_off + idx, dtype_code) : 0.0f;
            bool equal_nan = (param2 != 0.0f);
            if (isnan(v) && isnan(w)) {
                res = equal_nan;
            } else if (isnan(v) || isnan(w)) {
                res = false;
            } else if (v == w) {
                res = true;
            } else if (isinf(v) || isinf(w)) {
                res = false;
            } else {
                res = fabsf(v - w) <= (param1 + param0 * fabsf(w));
            }
        }
        out[idx] = res ? (unsigned char)1u : (unsigned char)0u;
    } else {
        long long iv = fire_w12_load_int(x, x_off + idx, dtype_code);
        if (op_code == 5u) {
            fire_w12_store_int(out, idx, dtype_code, iv);
            return;
        }
        bool res = false;
        if (op_code == 2u) {
            res = true;
        } else if (op_code == 6u) {
            float v = (float)iv;
            float w = (y != 0) ? (float)fire_w12_load_int(y, y_off + idx, dtype_code) : 0.0f;
            res = fabsf(v - w) <= (param1 + param0 * fabsf(w));
        }
        out[idx] = res ? (unsigned char)1u : (unsigned char)0u;
    }
}
"#
);

// ============================================================================
// 2. Ternary Fused Binary (`addcmul` / `addcdiv`)
// ============================================================================

/// CUDA C++ fused ternary `addcmul` (`op_code=0`) / `addcdiv` (`op_code=1`) kernel
/// (`fire_cuda_wave12_binary_fused`) supporting both dense fast path (`rank == 0`) and
/// arbitrary-rank broadcasting via `meta`.
pub const CUDA_WAVE12_BINARY_FUSED_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_wave12_binary_fused(
    const unsigned char* __restrict__ inp,
    const unsigned char* __restrict__ t1,
    const unsigned char* __restrict__ t2,
    unsigned char* __restrict__ out,
    const unsigned long long* __restrict__ meta,
    unsigned long long in_off,
    unsigned long long t1_off,
    unsigned long long t2_off,
    unsigned long long n,
    unsigned int rank,
    unsigned int op_code,
    float value,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long p_in = in_off;
    unsigned long long p_t1 = t1_off;
    unsigned long long p_t2 = t2_off;
    if (rank == 0u) {
        p_in += idx;
        p_t1 += idx;
        p_t2 += idx;
    } else {
        unsigned long long rem = idx;
        for (int d = (int)rank - 1; d >= 0; --d) {
            unsigned int du = (unsigned int)d;
            unsigned long long dim_sz = meta[du];
            unsigned long long coord = (dim_sz > 0ULL) ? (rem % dim_sz) : 0ULL;
            rem = (dim_sz > 0ULL) ? (rem / dim_sz) : 0ULL;
            p_in += coord * meta[rank + du];
            p_t1 += coord * meta[2u * rank + du];
            p_t2 += coord * meta[3u * rank + du];
        }
    }

    float base = fire_load_elem(inp, p_in, dtype_code);
    float v1 = fire_load_elem(t1, p_t1, dtype_code);
    float v2 = fire_load_elem(t2, p_t2, dtype_code);
    float term = (op_code == 0u) ? (v1 * v2) : (v1 / v2);
    float res = base + value * term;
    fire_store_elem(out, idx, dtype_code, res);
}
"#
);

// ============================================================================
// 3 & 4. Numerically Stable `logsumexp` Forward & Backward
// ============================================================================

/// CUDA C++ numerically stable axis `logsumexp` forward kernel (`fire_cuda_wave12_logsumexp_fwd`).
pub const CUDA_WAVE12_LOGSUMEXP_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_wave12_logsumexp_fwd(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || inner == 0ULL) return;

    if (axis_len == 0ULL) {
        fire_store_elem(out, slice, dtype_code, __uint_as_float(0xFF800000u));
        return;
    }

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = x_off + o * axis_len * inner + i;

    float max_v = __uint_as_float(0xFF800000u);
    for (unsigned long long k = 0ULL; k < axis_len; ++k) {
        float v = fire_load_elem(x, base + k * inner, dtype_code);
        if (isnan(v)) {
            fire_store_elem(out, slice, dtype_code, __uint_as_float(0x7FC00000u));
            return;
        }
        if (v > max_v) {
            max_v = v;
        }
    }

    if (isinf(max_v)) {
        fire_store_elem(out, slice, dtype_code, max_v);
        return;
    }

    float sum_exp = 0.0f;
    for (unsigned long long k = 0ULL; k < axis_len; ++k) {
        float v = fire_load_elem(x, base + k * inner, dtype_code);
        sum_exp += expf(v - max_v);
    }
    fire_store_elem(out, slice, dtype_code, max_v + logf(sum_exp));
}
"#
);

/// CUDA C++ axis `logsumexp` backward kernel (`fire_cuda_wave12_logsumexp_bwd`).
pub const CUDA_WAVE12_LOGSUMEXP_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_wave12_logsumexp_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ lse,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long lse_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * axis_len * inner;
    if (gid >= total || inner == 0ULL || axis_len == 0ULL) return;

    unsigned long long i = gid % inner;
    unsigned long long o = gid / (axis_len * inner);
    unsigned long long slice = o * inner + i;

    float g = fire_load_elem(grad_out, go_off + slice, dtype_code);
    float xv = fire_load_elem(x, x_off + gid, dtype_code);
    float lv = fire_load_elem(lse, lse_off + slice, dtype_code);

    float res;
    if (isnan(g) || isnan(xv) || isnan(lv)) {
        res = __uint_as_float(0x7FC00000u);
    } else if (isinf(lv) && lv < 0.0f) {
        res = 0.0f;
    } else {
        res = g * expf(xv - lv);
    }
    fire_store_elem(grad_x, gid, dtype_code, res);
}
"#
);

// ============================================================================
// 5 & 6. NaN-Propagating `amax` / `amin` Forward & Even Tie-Splitting Backward
// ============================================================================

/// CUDA C++ NaN-propagating `amax` (`is_max != 0`) / `amin` (`is_max == 0`) forward kernel
/// (`fire_cuda_wave12_amax_amin_fwd`).
pub const CUDA_WAVE12_AMAX_AMIN_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_wave12_amax_amin_fwd(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    int is_max,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || inner == 0ULL || axis_len == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = x_off + o * axis_len * inner + i;

    float best = fire_load_elem(x, base, dtype_code);
    for (unsigned long long k = 1ULL; k < axis_len; ++k) {
        if (isnan(best)) {
            best = __uint_as_float(0x7FC00000u);
            break;
        }
        float v = fire_load_elem(x, base + k * inner, dtype_code);
        if (isnan(v)) {
            best = __uint_as_float(0x7FC00000u);
            break;
        }
        if (is_max != 0) {
            if (v > best || (__float_as_uint(v) == 0u && __float_as_uint(best) == 0x80000000u)) {
                best = v;
            }
        } else {
            if (v < best || (__float_as_uint(v) == 0x80000000u && __float_as_uint(best) == 0u)) {
                best = v;
            }
        }
    }
    fire_store_elem(out, slice, dtype_code, best);
}
"#
);

/// CUDA C++ `amax` / `amin` backward kernel with even tie-splitting across all matching ties
/// (`fire_cuda_wave12_amax_amin_bwd`).
pub const CUDA_WAVE12_AMAX_AMIN_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_wave12_amax_amin_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ y,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long y_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || inner == 0ULL || axis_len == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long slice_base = o * axis_len * inner + i;

    float g = fire_load_elem(grad_out, go_off + slice, dtype_code);
    float yv = fire_load_elem(y, y_off + slice, dtype_code);
    bool y_nan = isnan(yv);

    unsigned long long ties = 0ULL;
    if (!y_nan) {
        for (unsigned long long k = 0ULL; k < axis_len; ++k) {
            float xv = fire_load_elem(x, x_off + slice_base + k * inner, dtype_code);
            if (xv == yv) {
                ties += 1ULL;
            }
        }
    }

    if (y_nan || ties == 0ULL) {
        float nan_val = __uint_as_float(0x7FC00000u);
        for (unsigned long long k = 0ULL; k < axis_len; ++k) {
            unsigned long long dst_pos = slice_base + k * inner;
            fire_store_elem(grad_x, dst_pos, dtype_code, nan_val);
        }
        return;
    }

    float share = g / (float)ties;
    for (unsigned long long k = 0ULL; k < axis_len; ++k) {
        unsigned long long dst_pos = slice_base + k * inner;
        float xv = fire_load_elem(x, x_off + dst_pos, dtype_code);
        fire_store_elem(grad_x, dst_pos, dtype_code, (xv == yv) ? share : (0.0f * share));
    }
}
"#
);

// ============================================================================
// 7. NaN-Ignoring Axis Reductions (`nansum` / `nanmean`)
// ============================================================================

/// CUDA C++ NaN-ignoring axis reduction (`is_mean == 0` -> `nansum`, `is_mean != 0` -> `nanmean`)
/// kernel (`fire_cuda_wave12_nan_reduce`).
pub const CUDA_WAVE12_NAN_REDUCE_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_wave12_nan_reduce(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    int is_mean,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || inner == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = x_off + o * axis_len * inner + i;

    float sum = 0.0f;
    unsigned long long cnt = 0ULL;
    for (unsigned long long k = 0ULL; k < axis_len; ++k) {
        float v = fire_load_elem(x, base + k * inner, dtype_code);
        if (!isnan(v)) {
            sum += v;
            cnt += 1ULL;
        }
    }

    float res = sum;
    if (is_mean != 0) {
        res = (cnt > 0ULL) ? (sum / (float)cnt) : __uint_as_float(0x7FC00000u);
    }
    fire_store_elem(out, slice, dtype_code, res);
}
"#
);

// ============================================================================
// 8 & 9. Axis Product Forward (`K == 0` -> `1.0f`) & Zero-Safe Backward
// ============================================================================

/// CUDA C++ axis product forward kernel (`fire_cuda_wave12_prod_fwd`); empty axis (`K == 0`) yields `1.0f`.
pub const CUDA_WAVE12_PROD_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_wave12_prod_fwd(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || inner == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = x_off + o * axis_len * inner + i;

    float prod = 1.0f;
    for (unsigned long long k = 0ULL; k < axis_len; ++k) {
        prod *= fire_load_elem(x, base + k * inner, dtype_code);
    }
    fire_store_elem(out, slice, dtype_code, prod);
}
"#
);

/// CUDA C++ zero-safe axis product backward kernel (`fire_cuda_wave12_prod_bwd`) handling 0, 1,
/// and >= 2 zeros as well as non-finite values without division-by-zero artifacts.
pub const CUDA_WAVE12_PROD_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_wave12_prod_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || inner == 0ULL || axis_len == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long slice_base = o * axis_len * inner + i;

    float g = fire_load_elem(grad_out, go_off + slice, dtype_code);
    unsigned long long zero_cnt = 0ULL;
    float nz_prod = 1.0f;
    bool has_nonfinite = false;

    for (unsigned long long k = 0ULL; k < axis_len; ++k) {
        float v = fire_load_elem(x, x_off + slice_base + k * inner, dtype_code);
        if (!isfinite(v)) {
            has_nonfinite = true;
        }
        if (v == 0.0f) {
            zero_cnt += 1ULL;
        } else {
            nz_prod *= v;
        }
    }

    bool fast_ok = (!has_nonfinite) && isfinite(nz_prod) && (nz_prod != 0.0f);
    for (unsigned long long k = 0ULL; k < axis_len; ++k) {
        unsigned long long dst_pos = slice_base + k * inner;
        float v = fire_load_elem(x, x_off + dst_pos, dtype_code);
        float prod_other;
        if (fast_ok) {
            if (zero_cnt == 0ULL) {
                prod_other = nz_prod / v;
            } else if (zero_cnt == 1ULL) {
                prod_other = (v == 0.0f) ? nz_prod : 0.0f;
            } else {
                prod_other = 0.0f;
            }
        } else {
            prod_other = 1.0f;
            for (unsigned long long j = 0ULL; j < axis_len; ++j) {
                if (j != k) {
                    prod_other *= fire_load_elem(x, x_off + slice_base + j * inner, dtype_code);
                }
            }
        }
        fire_store_elem(grad_x, dst_pos, dtype_code, g * prod_other);
    }
}
"#
);

// ============================================================================
// 10 & 11. `scatter_reduce` Forward & Exact Analytical Backward
// ============================================================================

/// CUDA C++ race-free per-slice `scatter_reduce` forward kernel (`fire_cuda_wave12_scatter_reduce_fwd`).
///
/// `mode`: `0=sum, 1=prod, 2=mean, 3=amax, 4=amin`.
pub const CUDA_WAVE12_SCATTER_REDUCE_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ long long fire_w12_scatter_load_idx(
    const unsigned char* buf,
    unsigned long long idx,
    int is_i64
) {
    if (is_i64 != 0) {
        return ((const long long*)buf)[idx];
    }
    return (long long)(((const int*)buf)[idx]);
}

extern "C" __global__ void fire_cuda_wave12_scatter_reduce_fwd(
    const unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ index,
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ out,
    float* __restrict__ acc_f32,
    unsigned int* __restrict__ counts,
    unsigned int* __restrict__ oob_flag,
    const unsigned long long* __restrict__ meta,
    unsigned long long dst_off,
    unsigned long long idx_off,
    unsigned long long src_off,
    unsigned long long dst_slices,
    unsigned int rank,
    unsigned int dim,
    unsigned int mode,
    int include_self,
    int idx_is_i64,
    int dtype_code
) {
    unsigned long long sid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= dst_slices) return;

    unsigned long long dst_base = 0ULL;
    unsigned long long idx_base = 0ULL;
    unsigned long long src_base = 0ULL;
    unsigned long long dst_dim_len = 1ULL;
    unsigned long long idx_dim_len = 1ULL;
    unsigned long long dst_dim_stride = 1ULL;
    unsigned long long idx_dim_stride = 1ULL;
    unsigned long long src_dim_stride = 1ULL;
    bool in_idx_bounds = true;

    if (rank > 0u) {
        dst_dim_len = meta[dim];
        dst_dim_stride = meta[rank + dim];
        idx_dim_len = meta[2u * rank + dim];
        idx_dim_stride = meta[3u * rank + dim];
        src_dim_stride = meta[4u * rank + dim];
        unsigned long long rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            unsigned int du = (unsigned int)d;
            if (du == dim) continue;
            unsigned long long sz = meta[du];
            unsigned long long c = (sz > 0ULL) ? (rem % sz) : 0ULL;
            rem = (sz > 0ULL) ? (rem / sz) : 0ULL;
            dst_base += c * meta[rank + du];
            if (c >= meta[2u * rank + du]) {
                in_idx_bounds = false;
            } else {
                idx_base += c * meta[3u * rank + du];
                src_base += c * meta[4u * rank + du];
            }
        }
    }

    for (unsigned long long j = 0ULL; j < dst_dim_len; ++j) {
        unsigned long long pos = dst_base + j * dst_dim_stride;
        acc_f32[pos] = fire_load_elem(dst, dst_off + pos, dtype_code);
        counts[pos] = 0u;
    }

    if (in_idx_bounds) {
        for (unsigned long long k = 0ULL; k < idx_dim_len; ++k) {
            long long raw = fire_w12_scatter_load_idx(index, idx_off + idx_base + k * idx_dim_stride, idx_is_i64);
            if (raw < 0LL || (unsigned long long)raw >= dst_dim_len) {
                atomicOr(oob_flag, 1u);
                return;
            }
            unsigned long long pos = dst_base + (unsigned long long)raw * dst_dim_stride;
            float sv = fire_load_elem(src, src_off + src_base + k * src_dim_stride, dtype_code);
            unsigned int c = counts[pos];
            if (c == 0u && include_self == 0) {
                acc_f32[pos] = sv;
            } else {
                float cur = acc_f32[pos];
                if (mode == 0u || mode == 2u) {
                    acc_f32[pos] = cur + sv;
                } else if (mode == 1u) {
                    acc_f32[pos] = cur * sv;
                } else if (mode == 3u) {
                    if (isnan(cur) || isnan(sv)) acc_f32[pos] = __uint_as_float(0x7FC00000u);
                    else if (sv > cur || (__float_as_uint(sv) == 0u && __float_as_uint(cur) == 0x80000000u)) acc_f32[pos] = sv;
                } else {
                    if (isnan(cur) || isnan(sv)) acc_f32[pos] = __uint_as_float(0x7FC00000u);
                    else if (sv < cur || (__float_as_uint(sv) == 0x80000000u && __float_as_uint(cur) == 0u)) acc_f32[pos] = sv;
                }
            }
            counts[pos] = c + 1u;
        }
    }

    for (unsigned long long j = 0ULL; j < dst_dim_len; ++j) {
        unsigned long long pos = dst_base + j * dst_dim_stride;
        float v = acc_f32[pos];
        if (mode == 2u) {
            unsigned int c = counts[pos];
            if (c > 0u) {
                v /= (float)(c + ((include_self != 0) ? 1u : 0u));
            }
        }
        fire_store_elem(out, pos, dtype_code, v);
    }
}
"#
);

/// CUDA C++ race-free per-slice `scatter_reduce` analytical backward kernel
/// (`fire_cuda_wave12_scatter_reduce_bwd`) producing both `grad_dst` and `grad_src`.
pub const CUDA_WAVE12_SCATTER_REDUCE_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ long long fire_w12_scatter_bwd_load_idx(
    const unsigned char* buf,
    unsigned long long idx,
    int is_i64
) {
    if (is_i64 != 0) {
        return ((const long long*)buf)[idx];
    }
    return (long long)(((const int*)buf)[idx]);
}

extern "C" __global__ void fire_cuda_wave12_scatter_reduce_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ out,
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
    unsigned long long go_off,
    unsigned long long out_off,
    unsigned long long dst_off,
    unsigned long long idx_off,
    unsigned long long src_off,
    unsigned long long dst_slices,
    unsigned int rank,
    unsigned int dim,
    unsigned int mode,
    int include_self,
    int idx_is_i64,
    int dtype_code
) {
    unsigned long long sid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= dst_slices) return;

    unsigned long long dst_base = 0ULL;
    unsigned long long idx_base = 0ULL;
    unsigned long long src_base = 0ULL;
    unsigned long long dst_dim_len = 1ULL;
    unsigned long long idx_dim_len = 1ULL;
    unsigned long long dst_dim_stride = 1ULL;
    unsigned long long idx_dim_stride = 1ULL;
    unsigned long long src_dim_stride = 1ULL;
    bool in_idx_bounds = true;

    if (rank > 0u) {
        dst_dim_len = meta[dim];
        dst_dim_stride = meta[rank + dim];
        idx_dim_len = meta[2u * rank + dim];
        idx_dim_stride = meta[3u * rank + dim];
        src_dim_stride = meta[4u * rank + dim];
        unsigned long long rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            unsigned int du = (unsigned int)d;
            if (du == dim) continue;
            unsigned long long sz = meta[du];
            unsigned long long c = (sz > 0ULL) ? (rem % sz) : 0ULL;
            rem = (sz > 0ULL) ? (rem / sz) : 0ULL;
            dst_base += c * meta[rank + du];
            if (c >= meta[2u * rank + du]) {
                in_idx_bounds = false;
            } else {
                idx_base += c * meta[3u * rank + du];
                src_base += c * meta[4u * rank + du];
            }
        }
    }

    for (unsigned long long j = 0ULL; j < dst_dim_len; ++j) {
        unsigned long long pos = dst_base + j * dst_dim_stride;
        float g = fire_load_elem(grad_out, go_off + pos, dtype_code);
        float init_gd = ((mode == 3u || mode == 4u) && isnan(fire_load_elem(out, out_off + pos, dtype_code)))
            ? __uint_as_float(0x7FC00000u)
            : g;
        fire_store_elem(grad_dst, pos, dtype_code, init_gd);
        counts[pos] = 0u;
        aux_cnt[pos] = 0u;
        nz_prod[pos] = 1.0f;
    }

    if (!in_idx_bounds) return;

    for (unsigned long long k = 0ULL; k < idx_dim_len; ++k) {
        long long raw = fire_w12_scatter_bwd_load_idx(index, idx_off + idx_base + k * idx_dim_stride, idx_is_i64);
        if (raw < 0LL || (unsigned long long)raw >= dst_dim_len) {
            atomicOr(oob_flag, 1u);
            return;
        }
        unsigned long long dst_pos = dst_base + (unsigned long long)raw * dst_dim_stride;
        unsigned long long src_pos = src_base + k * src_dim_stride;
        counts[dst_pos] += 1u;

        if (mode == 3u || mode == 4u) {
            float sv = fire_load_elem(src, src_off + src_pos, dtype_code);
            float ov = fire_load_elem(out, out_off + dst_pos, dtype_code);
            if (!isnan(ov) && sv == ov) {
                aux_cnt[dst_pos] += 1u;
            }
        } else if (mode == 1u) {
            float sv = fire_load_elem(src, src_off + src_pos, dtype_code);
            if (sv == 0.0f) {
                aux_cnt[dst_pos] += 1u;
            } else {
                nz_prod[dst_pos] *= sv;
            }
        }
    }

    for (unsigned long long j = 0ULL; j < dst_dim_len; ++j) {
        unsigned long long dst_pos = dst_base + j * dst_dim_stride;
        unsigned int c = counts[dst_pos];
        if (c == 0u) continue;
        float g = fire_load_elem(grad_out, go_off + dst_pos, dtype_code);
        if (mode == 0u) {
            if (include_self == 0) {
                fire_store_elem(grad_dst, dst_pos, dtype_code, 0.0f);
            }
        } else if (mode == 2u) {
            float gd = (include_self != 0) ? (g / (float)(c + 1u)) : 0.0f;
            fire_store_elem(grad_dst, dst_pos, dtype_code, gd);
        } else if (mode == 3u || mode == 4u) {
            if (include_self != 0) {
                float iv = fire_load_elem(dst, dst_off + dst_pos, dtype_code);
                float ov = fire_load_elem(out, out_off + dst_pos, dtype_code);
                if (isnan(ov)) {
                    fire_store_elem(grad_dst, dst_pos, dtype_code, __uint_as_float(0x7FC00000u));
                } else {
                    if (iv == ov) {
                        aux_cnt[dst_pos] += 1u;
                    }
                    unsigned int tc = aux_cnt[dst_pos];
                    float gd = (iv == ov && tc > 0u) ? (g / (float)tc) : 0.0f;
                    fire_store_elem(grad_dst, dst_pos, dtype_code, gd);
                }
            } else {
                fire_store_elem(grad_dst, dst_pos, dtype_code, 0.0f);
            }
        } else {
            if (include_self != 0) {
                float iv = fire_load_elem(dst, dst_off + dst_pos, dtype_code);
                if (iv == 0.0f) {
                    aux_cnt[dst_pos] += 1u;
                } else {
                    nz_prod[dst_pos] *= iv;
                }
                float nzp = nz_prod[dst_pos];
                unsigned int zc = aux_cnt[dst_pos];
                float prod_other;
                if (isfinite(nzp) && nzp != 0.0f && isfinite(iv)) {
                    if (iv == 0.0f) {
                        prod_other = (zc == 1u) ? nzp : 0.0f;
                    } else {
                        prod_other = (zc > 0u) ? 0.0f : (nzp / iv);
                    }
                } else {
                    prod_other = 1.0f;
                    for (unsigned long long k = 0ULL; k < idx_dim_len; ++k) {
                        long long rk = fire_w12_scatter_bwd_load_idx(index, idx_off + idx_base + k * idx_dim_stride, idx_is_i64);
                        if ((unsigned long long)rk == j) {
                            prod_other *= fire_load_elem(src, src_off + src_base + k * src_dim_stride, dtype_code);
                        }
                    }
                }
                fire_store_elem(grad_dst, dst_pos, dtype_code, g * prod_other);
            } else {
                fire_store_elem(grad_dst, dst_pos, dtype_code, 0.0f);
            }
        }
    }

    for (unsigned long long k = 0ULL; k < idx_dim_len; ++k) {
        long long raw = fire_w12_scatter_bwd_load_idx(index, idx_off + idx_base + k * idx_dim_stride, idx_is_i64);
        unsigned long long dst_d = (unsigned long long)raw;
        unsigned long long dst_pos = dst_base + dst_d * dst_dim_stride;
        unsigned long long src_pos = src_base + k * src_dim_stride;
        float g = fire_load_elem(grad_out, go_off + dst_pos, dtype_code);
        float gs = 0.0f;
        if (mode == 0u) {
            gs = g;
        } else if (mode == 2u) {
            gs = g / (float)(counts[dst_pos] + ((include_self != 0) ? 1u : 0u));
        } else if (mode == 3u || mode == 4u) {
            float sv = fire_load_elem(src, src_off + src_pos, dtype_code);
            float ov = fire_load_elem(out, out_off + dst_pos, dtype_code);
            if (isnan(ov)) {
                gs = __uint_as_float(0x7FC00000u);
            } else {
                unsigned int tc = aux_cnt[dst_pos];
                gs = (sv == ov && tc > 0u) ? (g / (float)tc) : 0.0f;
            }
        } else {
            float sv = fire_load_elem(src, src_off + src_pos, dtype_code);
            float nzp = nz_prod[dst_pos];
            unsigned int zc = aux_cnt[dst_pos];
            float prod_other;
            if (isfinite(nzp) && nzp != 0.0f && isfinite(sv)) {
                if (sv == 0.0f) {
                    prod_other = (zc == 1u) ? nzp : 0.0f;
                } else {
                    prod_other = (zc > 0u) ? 0.0f : (nzp / sv);
                }
            } else {
                prod_other = (include_self != 0)
                    ? fire_load_elem(dst, dst_off + dst_pos, dtype_code)
                    : 1.0f;
                for (unsigned long long j = 0ULL; j < idx_dim_len; ++j) {
                    if (j == k) continue;
                    long long rj = fire_w12_scatter_bwd_load_idx(index, idx_off + idx_base + j * idx_dim_stride, idx_is_i64);
                    if ((unsigned long long)rj == dst_d) {
                        prod_other *= fire_load_elem(src, src_off + src_base + j * src_dim_stride, dtype_code);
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

// ============================================================================
// 12 & 13. Ragged `segment_reduce` Forward & Exact Analytical Backward
// ============================================================================

/// CUDA C++ ragged `segment_reduce` forward kernel (`fire_cuda_wave12_segment_reduce_fwd`).
///
/// `mode`: `0=sum, 1=mean, 2=max, 3=min, 4=prod`.
pub const CUDA_WAVE12_SEGMENT_REDUCE_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ long long fire_w12_seg_load_len(
    const unsigned char* buf,
    unsigned long long idx,
    int is_i64
) {
    if (is_i64 != 0) {
        return ((const long long*)buf)[idx];
    }
    return (long long)(((const int*)buf)[idx]);
}

extern "C" __global__ void fire_cuda_wave12_segment_reduce_fwd(
    const unsigned char* __restrict__ data,
    const unsigned char* __restrict__ lengths,
    unsigned char* __restrict__ out,
    unsigned long long data_off,
    unsigned long long len_off,
    unsigned long long axis_len,
    unsigned long long num_segs,
    unsigned long long inner,
    unsigned int mode,
    int has_init,
    float init_val,
    int len_is_i64,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_segs * inner;
    if (gid >= total || inner == 0ULL) return;

    unsigned long long s = gid / inner;
    unsigned long long i = gid % inner;

    unsigned long long seg_start = 0ULL;
    for (unsigned long long t = 0ULL; t < s; ++t) {
        long long lt = fire_w12_seg_load_len(lengths, len_off + t, len_is_i64);
        if (lt < 0LL || (unsigned long long)lt > axis_len - seg_start) return;
        seg_start += (unsigned long long)lt;
    }
    long long raw_len = fire_w12_seg_load_len(lengths, len_off + s, len_is_i64);
    if (raw_len < 0LL || (unsigned long long)raw_len > axis_len - seg_start) return;
    unsigned long long seg_len = (unsigned long long)raw_len;

    float res = 0.0f;
    if (seg_len == 0ULL) {
        if (has_init != 0) {
            res = init_val;
        } else if (mode == 0u) {
            res = 0.0f;
        } else if (mode == 1u) {
            res = __uint_as_float(0x7FC00000u);
        } else if (mode == 2u) {
            res = __uint_as_float(0xFF800000u);
        } else if (mode == 3u) {
            res = __uint_as_float(0x7F800000u);
        } else {
            res = 1.0f;
        }
    } else if (mode == 0u) {
        float acc = (has_init != 0) ? init_val : 0.0f;
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            acc += fire_load_elem(data, data_off + row * inner + i, dtype_code);
        }
        res = acc;
    } else if (mode == 1u) {
        float acc = (has_init != 0) ? init_val : 0.0f;
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            acc += fire_load_elem(data, data_off + row * inner + i, dtype_code);
        }
        res = acc / (float)seg_len;
    } else if (mode == 2u) {
        float acc = (has_init != 0) ? init_val : __uint_as_float(0xFF800000u);
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            float v = fire_load_elem(data, data_off + row * inner + i, dtype_code);
            if (isnan(acc) || isnan(v)) acc = __uint_as_float(0x7FC00000u);
            else if (v > acc || (__float_as_uint(v) == 0u && __float_as_uint(acc) == 0x80000000u)) acc = v;
        }
        res = acc;
    } else if (mode == 3u) {
        float acc = (has_init != 0) ? init_val : __uint_as_float(0x7F800000u);
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            float v = fire_load_elem(data, data_off + row * inner + i, dtype_code);
            if (isnan(acc) || isnan(v)) acc = __uint_as_float(0x7FC00000u);
            else if (v < acc || (__float_as_uint(v) == 0x80000000u && __float_as_uint(acc) == 0u)) acc = v;
        }
        res = acc;
    } else {
        float acc = (has_init != 0) ? init_val : 1.0f;
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            acc *= fire_load_elem(data, data_off + row * inner + i, dtype_code);
        }
        res = acc;
    }
    fire_store_elem(out, gid, dtype_code, res);
}
"#
);

/// CUDA C++ ragged `segment_reduce` analytical backward kernel (`fire_cuda_wave12_segment_reduce_bwd`).
///
/// `mode`: `0=sum, 1=mean, 2=max, 3=min, 4=prod`.
pub const CUDA_WAVE12_SEGMENT_REDUCE_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ long long fire_w12_seg_bwd_load_len(
    const unsigned char* buf,
    unsigned long long idx,
    int is_i64
) {
    if (is_i64 != 0) {
        return ((const long long*)buf)[idx];
    }
    return (long long)(((const int*)buf)[idx]);
}

extern "C" __global__ void fire_cuda_wave12_segment_reduce_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ out,
    const unsigned char* __restrict__ data,
    const unsigned char* __restrict__ lengths,
    unsigned char* __restrict__ grad_data,
    unsigned long long go_off,
    unsigned long long out_off,
    unsigned long long data_off,
    unsigned long long len_off,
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

    unsigned long long seg_start = 0ULL;
    for (unsigned long long t = 0ULL; t < s; ++t) {
        long long lt = fire_w12_seg_bwd_load_len(lengths, len_off + t, len_is_i64);
        if (lt < 0LL || (unsigned long long)lt > axis_len - seg_start) return;
        seg_start += (unsigned long long)lt;
    }
    long long raw_len = fire_w12_seg_bwd_load_len(lengths, len_off + s, len_is_i64);
    if (raw_len <= 0LL || (unsigned long long)raw_len > axis_len - seg_start) return;
    unsigned long long seg_len = (unsigned long long)raw_len;

    float g = fire_load_elem(grad_out, go_off + gid, dtype_code);
    float ov = fire_load_elem(out, out_off + gid, dtype_code);

    if (mode == 0u) {
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            fire_store_elem(grad_data, row * inner + i, dtype_code, g);
        }
    } else if (mode == 1u) {
        float g_scaled = g / (float)seg_len;
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            fire_store_elem(grad_data, row * inner + i, dtype_code, g_scaled);
        }
    } else if (mode == 2u || mode == 3u) {
        bool ov_nan = isnan(ov);
        unsigned long long ties = 0ULL;
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            float v = fire_load_elem(data, data_off + row * inner + i, dtype_code);
            if ((ov_nan && isnan(v)) || (!ov_nan && v == ov)) {
                ties += 1ULL;
            }
        }
        float share = (ties > 0ULL) ? (g / (float)ties) : 0.0f;
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            float v = fire_load_elem(data, data_off + row * inner + i, dtype_code);
            bool hit = (ov_nan && isnan(v)) || (!ov_nan && v == ov);
            fire_store_elem(grad_data, row * inner + i, dtype_code, (hit && ties > 0ULL) ? share : 0.0f);
        }
    } else {
        unsigned long long zero_cnt = 0ULL;
        float nz_prod = 1.0f;
        bool has_nonfinite = false;
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            float v = fire_load_elem(data, data_off + row * inner + i, dtype_code);
            if (!isfinite(v)) has_nonfinite = true;
            if (v == 0.0f) zero_cnt += 1ULL;
            else nz_prod *= v;
        }
        bool fast_ok = (!has_nonfinite) && isfinite(nz_prod) && (nz_prod != 0.0f);
        for (unsigned long long k = 0ULL; k < seg_len; ++k) {
            unsigned long long row = seg_start + k;
            if (row >= axis_len) break;
            float v = fire_load_elem(data, data_off + row * inner + i, dtype_code);
            float prod_other;
            if (fast_ok) {
                if (zero_cnt == 0ULL) {
                    prod_other = nz_prod / v;
                } else if (zero_cnt == 1ULL) {
                    prod_other = (v == 0.0f) ? nz_prod : 0.0f;
                } else {
                    prod_other = 0.0f;
                }
            } else {
                prod_other = 1.0f;
                for (unsigned long long j = 0ULL; j < seg_len; ++j) {
                    if (j == k) continue;
                    unsigned long long jrow = seg_start + j;
                    if (jrow >= axis_len) break;
                    prod_other *= fire_load_elem(data, data_off + jrow * inner + i, dtype_code);
                }
            }
            fire_store_elem(grad_data, row * inner + i, dtype_code, g * prod_other);
        }
    }
}
"#
);

// ============================================================================
// 14. Order Statistics (`median` / `quantile` / `kthvalue` / `mode`)
// ============================================================================

/// CUDA C++ order statistics kernel (`fire_cuda_wave12_order_stats`) using insertion sort on small
/// slices and in-place heapsort on larger slices, returning values and optional `I64` indices.
///
/// `mode`: `0=median`, `1=quantile`, `2=kthvalue`, `3=mode`.
pub const CUDA_WAVE12_ORDER_STATS_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ int fire_w12_pair_lt(float va, unsigned int ia, float vb, unsigned int ib) {
    bool na = isnan(va);
    bool nb = isnan(vb);
    if (na != nb) return nb ? 1 : 0;
    if (!na && va != vb) return (va < vb) ? 1 : 0;
    return (ia < ib) ? 1 : 0;
}

__device__ __forceinline__ void fire_w12_sift_down(
    float* vals,
    unsigned int* idxs,
    unsigned long long base,
    unsigned long long start,
    unsigned long long end_excl
) {
    unsigned long long root = start;
    unsigned long long half_end = end_excl >> 1ULL;
    while (root < half_end) {
        unsigned long long child = (root << 1ULL) + 1ULL;
        unsigned long long swap_idx = root;
        float sv = vals[base + swap_idx];
        unsigned int si = idxs[base + swap_idx];

        float cv = vals[base + child];
        unsigned int ci = idxs[base + child];
        if (fire_w12_pair_lt(sv, si, cv, ci) != 0) {
            swap_idx = child;
            sv = cv;
            si = ci;
        }
        unsigned long long right = child + 1ULL;
        if (right < end_excl) {
            float rv = vals[base + right];
            unsigned int ri = idxs[base + right];
            if (fire_w12_pair_lt(sv, si, rv, ri) != 0) {
                swap_idx = right;
            }
        }
        if (swap_idx == root) break;
        float tv = vals[base + root];
        unsigned int ti = idxs[base + root];
        vals[base + root] = vals[base + swap_idx];
        idxs[base + root] = idxs[base + swap_idx];
        vals[base + swap_idx] = tv;
        idxs[base + swap_idx] = ti;
        root = swap_idx;
    }
}

__device__ __forceinline__ void fire_w12_sort_pairs(
    float* vals,
    unsigned int* idxs,
    unsigned long long base,
    unsigned long long n
) {
    if (n <= 1ULL) return;
    if (n <= 32ULL) {
        for (unsigned long long i = 1ULL; i < n; ++i) {
            float kv = vals[base + i];
            unsigned int ki = idxs[base + i];
            unsigned long long j = i;
            while (j > 0ULL && fire_w12_pair_lt(kv, ki, vals[base + j - 1ULL], idxs[base + j - 1ULL]) != 0) {
                vals[base + j] = vals[base + j - 1ULL];
                idxs[base + j] = idxs[base + j - 1ULL];
                j -= 1ULL;
            }
            vals[base + j] = kv;
            idxs[base + j] = ki;
        }
        return;
    }
    for (long long i = (long long)(n >> 1ULL) - 1LL; i >= 0LL; --i) {
        fire_w12_sift_down(vals, idxs, base, (unsigned long long)i, n);
    }
    for (unsigned long long end = n - 1ULL; end > 0ULL; --end) {
        float tv = vals[base];
        unsigned int ti = idxs[base];
        vals[base] = vals[base + end];
        idxs[base] = idxs[base + end];
        vals[base + end] = tv;
        idxs[base + end] = ti;
        fire_w12_sift_down(vals, idxs, base, 0ULL, end);
    }
}

extern "C" __global__ void fire_cuda_wave12_order_stats(
    const unsigned char* __restrict__ x,
    float* __restrict__ scratch_v,
    unsigned int* __restrict__ scratch_i,
    unsigned char* __restrict__ out_vals,
    long long* __restrict__ out_indices,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    unsigned int mode,
    float param,
    unsigned long long k_idx,
    int dtype_code
) {
    unsigned long long sid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (sid >= total_slices || inner == 0ULL || axis_len == 0ULL) return;

    unsigned long long o = sid / inner;
    unsigned long long i = sid % inner;
    unsigned long long x_base = x_off + o * axis_len * inner + i;
    unsigned long long s_base = sid * axis_len;

    if (mode == 0u) {
        bool ignore_nan = (param != 0.0f);
        unsigned long long valid = 0ULL;
        for (unsigned long long k = 0ULL; k < axis_len; ++k) {
            float v = fire_load_elem(x, x_base + k * inner, dtype_code);
            if (isnan(v)) {
                if (!ignore_nan) {
                    fire_store_elem(out_vals, sid, dtype_code, __uint_as_float(0x7FC00000u));
                    if (out_indices != 0) out_indices[sid] = (long long)k;
                    return;
                }
            } else {
                scratch_v[s_base + valid] = v;
                scratch_i[s_base + valid] = (unsigned int)k;
                valid += 1ULL;
            }
        }
        if (valid == 0ULL) {
            fire_store_elem(out_vals, sid, dtype_code, __uint_as_float(0x7FC00000u));
            if (out_indices != 0) out_indices[sid] = 0LL;
            return;
        }
        fire_w12_sort_pairs(scratch_v, scratch_i, s_base, valid);
        unsigned long long mid = (valid - 1ULL) >> 1ULL;
        fire_store_elem(out_vals, sid, dtype_code, scratch_v[s_base + mid]);
        if (out_indices != 0) out_indices[sid] = (long long)scratch_i[s_base + mid];
        return;
    }

    for (unsigned long long k = 0ULL; k < axis_len; ++k) {
        float v = fire_load_elem(x, x_base + k * inner, dtype_code);
        if (mode == 1u && isnan(v)) {
            fire_store_elem(out_vals, sid, dtype_code, __uint_as_float(0x7FC00000u));
            if (out_indices != 0) out_indices[sid] = 0LL;
            return;
        }
        scratch_v[s_base + k] = v;
        scratch_i[s_base + k] = (unsigned int)k;
    }
    fire_w12_sort_pairs(scratch_v, scratch_i, s_base, axis_len);

    if (mode == 1u) {
        float pos = param * (float)(axis_len - 1ULL);
        unsigned long long lo = (unsigned long long)floorf(pos);
        if (lo >= axis_len) lo = axis_len - 1ULL;
        unsigned long long hi = (unsigned long long)ceilf(pos);
        if (hi >= axis_len) hi = axis_len - 1ULL;
        float frac = pos - (float)lo;
        float vlo = scratch_v[s_base + lo];
        float vhi = scratch_v[s_base + hi];
        float res;
        if (lo == hi || frac == 0.0f || vlo == vhi) {
            res = vlo;
        } else if (frac == 1.0f) {
            res = vhi;
        } else {
            float diff = vhi - vlo;
            res = isinf(diff) ? ((1.0f - frac) * vlo + frac * vhi) : (vlo + frac * diff);
        }
        fire_store_elem(out_vals, sid, dtype_code, res);
        if (out_indices != 0) out_indices[sid] = 0LL;
    } else if (mode == 2u) {
        unsigned long long k1 = (k_idx >= 1ULL) ? k_idx : 1ULL;
        unsigned long long target = (k1 <= axis_len) ? (k1 - 1ULL) : (axis_len - 1ULL);
        fire_store_elem(out_vals, sid, dtype_code, scratch_v[s_base + target]);
        if (out_indices != 0) out_indices[sid] = (long long)scratch_i[s_base + target];
    } else {
        unsigned long long best_cnt = 0ULL;
        float best_val = scratch_v[s_base];
        unsigned int best_idx = scratch_i[s_base];
        unsigned long long p = 0ULL;
        while (p < axis_len) {
            float cur_v = scratch_v[s_base + p];
            unsigned int last_idx = scratch_i[s_base + p];
            unsigned long long cnt = 1ULL;
            if (!isnan(cur_v)) {
                while (p + cnt < axis_len && scratch_v[s_base + p + cnt] == cur_v) {
                    last_idx = scratch_i[s_base + p + cnt];
                    cnt += 1ULL;
                }
            }
            if (cnt > best_cnt) {
                best_cnt = cnt;
                best_val = cur_v;
                best_idx = last_idx;
            }
            p += cnt;
        }
        fire_store_elem(out_vals, sid, dtype_code, best_val);
        if (out_indices != 0) out_indices[sid] = (long long)best_idx;
    }
}
"#
);

// ============================================================================
// 15. Direct 3D Convolution (`conv3d`) Forward
// ============================================================================

/// CUDA C++ NCDHW direct 3D convolution forward kernel (`fire_cuda_wave12_conv3d_fwd`)
/// supporting stride, padding, dilation, groups, and optional bias.
pub const CUDA_WAVE12_CONV3D_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_wave12_conv3d_fwd(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long b_off,
    int has_bias,
    unsigned int N,
    unsigned int C_in,
    unsigned int D_in,
    unsigned int H_in,
    unsigned int W_in,
    unsigned int C_out,
    unsigned int K_d,
    unsigned int K_h,
    unsigned int K_w,
    unsigned int D_out,
    unsigned int H_out,
    unsigned int W_out,
    unsigned int sd,
    unsigned int sh,
    unsigned int sw,
    unsigned int pd,
    unsigned int ph,
    unsigned int pw,
    unsigned int dd,
    unsigned int dh,
    unsigned int dw,
    unsigned int groups,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)N * C_out * D_out * H_out * W_out;
    if (gid >= total || W_out == 0u || H_out == 0u || D_out == 0u || C_out == 0u || groups == 0u) return;

    unsigned long long ow = gid % (unsigned long long)W_out;
    unsigned long long tmp = gid / (unsigned long long)W_out;
    unsigned long long oh = tmp % (unsigned long long)H_out;
    tmp /= (unsigned long long)H_out;
    unsigned long long od = tmp % (unsigned long long)D_out;
    tmp /= (unsigned long long)D_out;
    unsigned long long oc = tmp % (unsigned long long)C_out;
    unsigned long long n = tmp / (unsigned long long)C_out;

    unsigned int c_out_g = C_out / groups;
    unsigned int c_in_g = C_in / groups;
    unsigned int g = (unsigned int)oc / c_out_g;
    unsigned int ic_start = g * c_in_g;

    float acc = (has_bias != 0) ? fire_load_elem(bias, b_off + oc, dtype_code) : 0.0f;
    unsigned long long hw_in = (unsigned long long)H_in * W_in;
    unsigned long long dhw_in = (unsigned long long)D_in * hw_in;
    unsigned long long k_hw = (unsigned long long)K_h * K_w;
    unsigned long long k_dhw = (unsigned long long)K_d * k_hw;
    unsigned long long x_n_base = x_off + n * (unsigned long long)C_in * dhw_in;
    unsigned long long w_oc_base = w_off + oc * (unsigned long long)c_in_g * k_dhw;

    for (unsigned int icl = 0u; icl < c_in_g; ++icl) {
        unsigned long long x_c_base = x_n_base + (unsigned long long)(ic_start + icl) * dhw_in;
        unsigned long long w_c_base = w_oc_base + (unsigned long long)icl * k_dhw;
        for (unsigned int kd = 0u; kd < K_d; ++kd) {
            long long id = (long long)od * (long long)sd + (long long)kd * (long long)dd - (long long)pd;
            if (id < 0LL || id >= (long long)D_in) continue;
            unsigned long long x_d = x_c_base + (unsigned long long)id * hw_in;
            unsigned long long w_d = w_c_base + (unsigned long long)kd * k_hw;
            for (unsigned int kh = 0u; kh < K_h; ++kh) {
                long long ih = (long long)oh * (long long)sh + (long long)kh * (long long)dh - (long long)ph;
                if (ih < 0LL || ih >= (long long)H_in) continue;
                unsigned long long x_h = x_d + (unsigned long long)ih * W_in;
                unsigned long long w_h = w_d + (unsigned long long)kh * K_w;
                for (unsigned int kw = 0u; kw < K_w; ++kw) {
                    long long iw = (long long)ow * (long long)sw + (long long)kw * (long long)dw - (long long)pw;
                    if (iw >= 0LL && iw < (long long)W_in) {
                        float xv = fire_load_elem(x, x_h + (unsigned long long)iw, dtype_code);
                        float wv = fire_load_elem(w, w_h + (unsigned long long)kw, dtype_code);
                        acc += xv * wv;
                    }
                }
            }
        }
    }
    fire_store_elem(out, gid, dtype_code, acc);
}
"#
);

// ============================================================================
// 16. Transposed 2D Convolution (`conv_transpose2d`) Forward
// ============================================================================

/// CUDA C++ NCHW transposed 2D convolution forward kernel (`fire_cuda_wave12_conv_transpose2d_fwd`)
/// supporting stride, padding, output_padding, dilation, groups, and optional bias.
pub const CUDA_WAVE12_CONV_TRANSPOSE2D_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_wave12_conv_transpose2d_fwd(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long b_off,
    int has_bias,
    unsigned int N,
    unsigned int C_in,
    unsigned int H_in,
    unsigned int W_in,
    unsigned int C_out,
    unsigned int K_h,
    unsigned int K_w,
    unsigned int H_out,
    unsigned int W_out,
    unsigned int sh,
    unsigned int sw,
    unsigned int ph,
    unsigned int pw,
    unsigned int dh,
    unsigned int dw,
    unsigned int groups,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)N * C_out * H_out * W_out;
    if (gid >= total || W_out == 0u || H_out == 0u || C_out == 0u || groups == 0u || sh == 0u || sw == 0u) return;

    unsigned long long ow = gid % (unsigned long long)W_out;
    unsigned long long tmp = gid / (unsigned long long)W_out;
    unsigned long long oh = tmp % (unsigned long long)H_out;
    tmp /= (unsigned long long)H_out;
    unsigned long long oc = tmp % (unsigned long long)C_out;
    unsigned long long n = tmp / (unsigned long long)C_out;

    unsigned int c_out_g = C_out / groups;
    unsigned int c_in_g = C_in / groups;
    unsigned int g = (unsigned int)oc / c_out_g;
    unsigned int ocl = (unsigned int)oc % c_out_g;
    unsigned int ic_start = g * c_in_g;

    float acc = (has_bias != 0) ? fire_load_elem(bias, b_off + oc, dtype_code) : 0.0f;
    unsigned long long hw_in = (unsigned long long)H_in * W_in;
    unsigned long long k_hw = (unsigned long long)K_h * K_w;
    unsigned long long x_n = x_off + n * (unsigned long long)C_in * hw_in;

    for (unsigned int icl = 0u; icl < c_in_g; ++icl) {
        unsigned int ic = ic_start + icl;
        unsigned long long x_c = x_n + (unsigned long long)ic * hw_in;
        unsigned long long w_c = w_off + ((unsigned long long)ic * c_out_g + ocl) * k_hw;
        for (unsigned int kh = 0u; kh < K_h; ++kh) {
            long long nh = (long long)oh + (long long)ph - (long long)kh * (long long)dh;
            if (nh < 0LL || (nh % (long long)sh) != 0LL) continue;
            long long ih = nh / (long long)sh;
            if (ih >= (long long)H_in) continue;
            unsigned long long x_row = x_c + (unsigned long long)ih * W_in;
            unsigned long long w_row = w_c + (unsigned long long)kh * K_w;
            for (unsigned int kw = 0u; kw < K_w; ++kw) {
                long long nw = (long long)ow + (long long)pw - (long long)kw * (long long)dw;
                if (nw >= 0LL && (nw % (long long)sw) == 0LL) {
                    long long iw = nw / (long long)sw;
                    if (iw < (long long)W_in) {
                        float xv = fire_load_elem(x, x_row + (unsigned long long)iw, dtype_code);
                        float wv = fire_load_elem(w, w_row + (unsigned long long)kw, dtype_code);
                        acc += xv * wv;
                    }
                }
            }
        }
    }
    fire_store_elem(out, gid, dtype_code, acc);
}
"#
);

// ============================================================================
// 17. 4D & 5D `grid_sample` (Fwd + Bwd) and `affine_grid`
// ============================================================================

/// CUDA C++ 4D/5D `grid_sample` forward (`fire_cuda_wave12_grid_sample_fwd`), backward
/// (`fire_cuda_wave12_grid_sample_bwd`), `affine_grid` (`fire_cuda_wave12_affine_grid`),
/// and f32-to-dtype cast helper (`fire_cuda_wave12_cast_f32_to_dtype`) module.
///
/// Supports bilinear/trilinear (`mode=0`), nearest (`mode=1`), and 4D bicubic (`mode=2`)
/// with zeros (`pad_mode=0`), border (`pad_mode=1`), and reflection (`pad_mode=2`) padding.
pub const CUDA_WAVE12_GRID_SAMPLE_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_gs_unnormalize_grad(
    float coord,
    unsigned int size,
    int align_corners,
    float* grad_out
) {
    if (align_corners != 0) {
        float s = (float)(size - 1u);
        *grad_out = s * 0.5f;
        return ((coord + 1.0f) * 0.5f) * s;
    }
    float s = (float)size;
    *grad_out = s * 0.5f;
    return ((coord + 1.0f) * s - 1.0f) * 0.5f;
}

__device__ __forceinline__ float fire_gs_clip_grad(
    float val,
    unsigned int size,
    float* grad_out
) {
    if (val <= 0.0f) {
        *grad_out = 0.0f;
        return 0.0f;
    }
    float max_v = (float)(size - 1u);
    if (val >= max_v) {
        *grad_out = 0.0f;
        return max_v;
    }
    if (isnan(val) || isinf(val)) {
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
    }
    *grad_out = -gm;
    return span - extra + min_v;
}

__device__ __forceinline__ float fire_gs_compute_coords(
    float coord,
    unsigned int size,
    unsigned int pad_mode,
    int align_corners
) {
    float dummy = 0.0f;
    if (pad_mode == 1u) {
        return fire_gs_clip_grad(coord, size, &dummy);
    } else if (pad_mode == 2u) {
        long long tl = (align_corners != 0) ? 0LL : -1LL;
        long long th = (align_corners != 0) ? (2LL * ((long long)size - 1LL)) : (2LL * (long long)size - 1LL);
        float r = fire_gs_reflect_grad(coord, tl, th, &dummy);
        return fire_gs_clip_grad(r, size, &dummy);
    }
    return coord;
}

__device__ __forceinline__ float fire_gs_source_index_grad(
    float coord,
    unsigned int size,
    unsigned int pad_mode,
    int align_corners,
    float* grad_out
) {
    float c = fire_gs_unnormalize_grad(coord, size, align_corners, grad_out);
    if (pad_mode == 1u) {
        float gc = 0.0f;
        c = fire_gs_clip_grad(c, size, &gc);
        *grad_out = (*grad_out) * gc;
    } else if (pad_mode == 2u) {
        long long tl = (align_corners != 0) ? 0LL : -1LL;
        long long th = (align_corners != 0) ? (2LL * ((long long)size - 1LL)) : (2LL * (long long)size - 1LL);
        float gr = 0.0f;
        float gc = 0.0f;
        c = fire_gs_reflect_grad(c, tl, th, &gr);
        c = fire_gs_clip_grad(c, size, &gc);
        *grad_out = (*grad_out) * gr * gc;
    }
    return c;
}

__device__ __forceinline__ long long fire_gs_safe_floor(float v, unsigned int size) {
    if (isfinite(v) && v >= -2.0f && v <= (float)size + 1.0f) {
        return (long long)floorf(v);
    }
    return -10LL;
}

__device__ __forceinline__ long long fire_gs_safe_nearest(float v, unsigned int size) {
    if (isfinite(v) && v >= -1.0f && v <= (float)size) {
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
    int align_corners
) {
    float mapped = fire_gs_compute_coords(tap, size, pad_mode, align_corners);
    if (isfinite(mapped) && mapped >= 0.0f && mapped < (float)size) {
        long long idx = (long long)mapped;
        return (idx < (long long)size) ? idx : -1LL;
    }
    return -1LL;
}

__device__ __forceinline__ float fire_ag_base_coord(
    unsigned long long idx,
    unsigned int len,
    int align_corners
) {
    if (len <= 1u) return 0.0f;
    float step = 2.0f / (float)(len - 1u);
    float lin = (idx < (unsigned long long)(len / 2u))
        ? (-1.0f + (float)idx * step)
        : (1.0f - (float)((unsigned long long)(len - 1u) - idx) * step);
    return (align_corners != 0) ? lin : ((lin * (float)(len - 1u)) / (float)len);
}

extern "C" __global__ void fire_cuda_wave12_grid_sample_fwd(
    const unsigned char* __restrict__ inp,
    const unsigned char* __restrict__ grid,
    unsigned char* __restrict__ out,
    unsigned long long inp_off,
    unsigned long long grid_off,
    unsigned int N,
    unsigned int C,
    unsigned int D_in,
    unsigned int H_in,
    unsigned int W_in,
    unsigned int D_out,
    unsigned int H_out,
    unsigned int W_out,
    unsigned int mode,
    unsigned int pad_mode,
    int align_corners,
    int is_5d,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long out_spatial = (is_5d != 0)
        ? ((unsigned long long)D_out * H_out * W_out)
        : ((unsigned long long)H_out * W_out);
    unsigned long long total = (unsigned long long)N * C * out_spatial;
    if (gid >= total || out_spatial == 0ULL || C == 0u) return;

    unsigned long long spatial = gid % out_spatial;
    unsigned long long tmp = gid / out_spatial;
    unsigned long long c = tmp % (unsigned long long)C;
    unsigned long long n = tmp / (unsigned long long)C;

    unsigned long long in_hw = (unsigned long long)H_in * W_in;
    float res = 0.0f;

    if (is_5d == 0) {
        unsigned long long g_idx = grid_off + (n * out_spatial + spatial) * 2ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        unsigned long long in_base = inp_off + (n * (unsigned long long)C + c) * in_hw;

        if (mode == 0u) {
            float dummy = 0.0f;
            float ix = fire_gs_source_index_grad(x, W_in, pad_mode, align_corners, &dummy);
            float iy = fire_gs_source_index_grad(y, H_in, pad_mode, align_corners, &dummy);
            long long ix_nw = fire_gs_safe_floor(ix, W_in);
            long long iy_nw = fire_gs_safe_floor(iy, H_in);
            long long ix_ne = ix_nw + 1LL;
            long long iy_ne = iy_nw;
            long long ix_sw = ix_nw;
            long long iy_sw = iy_nw + 1LL;
            long long ix_se = ix_nw + 1LL;
            long long iy_se = iy_nw + 1LL;

            float nw = ((float)ix_se - ix) * ((float)iy_se - iy);
            float ne = (ix - (float)ix_sw) * ((float)iy_sw - iy);
            float sw = ((float)ix_ne - ix) * (iy - (float)iy_ne);
            float se = (ix - (float)ix_nw) * (iy - (float)iy_nw);

            if (iy_nw >= 0LL && iy_nw < (long long)H_in && ix_nw >= 0LL && ix_nw < (long long)W_in) {
                res += fire_load_elem(inp, in_base + (unsigned long long)iy_nw * W_in + (unsigned long long)ix_nw, dtype_code) * nw;
            }
            if (iy_ne >= 0LL && iy_ne < (long long)H_in && ix_ne >= 0LL && ix_ne < (long long)W_in) {
                res += fire_load_elem(inp, in_base + (unsigned long long)iy_ne * W_in + (unsigned long long)ix_ne, dtype_code) * ne;
            }
            if (iy_sw >= 0LL && iy_sw < (long long)H_in && ix_sw >= 0LL && ix_sw < (long long)W_in) {
                res += fire_load_elem(inp, in_base + (unsigned long long)iy_sw * W_in + (unsigned long long)ix_sw, dtype_code) * sw;
            }
            if (iy_se >= 0LL && iy_se < (long long)H_in && ix_se >= 0LL && ix_se < (long long)W_in) {
                res += fire_load_elem(inp, in_base + (unsigned long long)iy_se * W_in + (unsigned long long)ix_se, dtype_code) * se;
            }
        } else if (mode == 1u) {
            float dummy = 0.0f;
            float ix = fire_gs_source_index_grad(x, W_in, pad_mode, align_corners, &dummy);
            float iy = fire_gs_source_index_grad(y, H_in, pad_mode, align_corners, &dummy);
            long long ix_n = fire_gs_safe_nearest(ix, W_in);
            long long iy_n = fire_gs_safe_nearest(iy, H_in);
            if (iy_n >= 0LL && iy_n < (long long)H_in && ix_n >= 0LL && ix_n < (long long)W_in) {
                res = fire_load_elem(inp, in_base + (unsigned long long)iy_n * W_in + (unsigned long long)ix_n, dtype_code);
            }
        } else {
            float dummy = 0.0f;
            float ix = fire_gs_unnormalize_grad(x, W_in, align_corners, &dummy);
            float iy = fire_gs_unnormalize_grad(y, H_in, align_corners, &dummy);
            float ix_nw = floorf(ix);
            float iy_nw = floorf(iy);
            float xc[4];
            float yc[4];
            fire_gs_cubic_coeffs(ix - ix_nw, xc);
            fire_gs_cubic_coeffs(iy - iy_nw, yc);
            long long xtaps[4];
            long long ytaps[4];
            for (int k = 0; k < 4; ++k) {
                xtaps[k] = fire_gs_resolve_cubic_tap(ix_nw - 1.0f + (float)k, W_in, pad_mode, align_corners);
                ytaps[k] = fire_gs_resolve_cubic_tap(iy_nw - 1.0f + (float)k, H_in, pad_mode, align_corners);
            }
            for (int j = 0; j < 4; ++j) {
                if (ytaps[j] < 0LL) continue;
                unsigned long long row = in_base + (unsigned long long)ytaps[j] * W_in;
                float row_acc = 0.0f;
                for (int i_k = 0; i_k < 4; ++i_k) {
                    if (xtaps[i_k] >= 0LL) {
                        row_acc += fire_load_elem(inp, row + (unsigned long long)xtaps[i_k], dtype_code) * xc[i_k];
                    }
                }
                res += row_acc * yc[j];
            }
        }
    } else {
        unsigned long long g_idx = grid_off + (n * out_spatial + spatial) * 3ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        float z = fire_load_elem(grid, g_idx + 2ULL, dtype_code);
        float dummy = 0.0f;
        float ix = fire_gs_source_index_grad(x, W_in, pad_mode, align_corners, &dummy);
        float iy = fire_gs_source_index_grad(y, H_in, pad_mode, align_corners, &dummy);
        float iz = fire_gs_source_index_grad(z, D_in, pad_mode, align_corners, &dummy);

        unsigned long long in_dhw = (unsigned long long)D_in * in_hw;
        unsigned long long in_base = inp_off + (n * (unsigned long long)C + c) * in_dhw;
        if (mode == 0u) {
            long long ix0 = fire_gs_safe_floor(ix, W_in);
            long long iy0 = fire_gs_safe_floor(iy, H_in);
            long long iz0 = fire_gs_safe_floor(iz, D_in);
            long long ds[2] = { iz0, iz0 + 1LL };
            long long hs[2] = { iy0, iy0 + 1LL };
            long long ws[2] = { ix0, ix0 + 1LL };
            float wds[2] = { (float)(iz0 + 1LL) - iz, iz - (float)iz0 };
            float whs[2] = { (float)(iy0 + 1LL) - iy, iy - (float)iy0 };
            float wws[2] = { (float)(ix0 + 1LL) - ix, ix - (float)ix0 };
            for (int a = 0; a < 2; ++a) {
                if (ds[a] < 0LL || ds[a] >= (long long)D_in) continue;
                unsigned long long d_off = in_base + (unsigned long long)ds[a] * in_hw;
                for (int b = 0; b < 2; ++b) {
                    if (hs[b] < 0LL || hs[b] >= (long long)H_in) continue;
                    unsigned long long h_off = d_off + (unsigned long long)hs[b] * W_in;
                    float w_dh = wds[a] * whs[b];
                    for (int k = 0; k < 2; ++k) {
                        if (ws[k] >= 0LL && ws[k] < (long long)W_in) {
                            res += fire_load_elem(inp, h_off + (unsigned long long)ws[k], dtype_code) * (w_dh * wws[k]);
                        }
                    }
                }
            }
        } else {
            long long ix_n = fire_gs_safe_nearest(ix, W_in);
            long long iy_n = fire_gs_safe_nearest(iy, H_in);
            long long iz_n = fire_gs_safe_nearest(iz, D_in);
            if (iz_n >= 0LL && iz_n < (long long)D_in && iy_n >= 0LL && iy_n < (long long)H_in && ix_n >= 0LL && ix_n < (long long)W_in) {
                res = fire_load_elem(inp, in_base + (unsigned long long)iz_n * in_hw + (unsigned long long)iy_n * W_in + (unsigned long long)ix_n, dtype_code);
            }
        }
    }

    fire_store_elem(out, gid, dtype_code, res);
}

extern "C" __global__ void fire_cuda_wave12_grid_sample_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ inp,
    const unsigned char* __restrict__ grid,
    float* __restrict__ grad_in_f32,
    unsigned char* __restrict__ grad_grid,
    unsigned long long go_off,
    unsigned long long inp_off,
    unsigned long long grid_off,
    unsigned int N,
    unsigned int C,
    unsigned int D_in,
    unsigned int H_in,
    unsigned int W_in,
    unsigned int D_out,
    unsigned int H_out,
    unsigned int W_out,
    unsigned int mode,
    unsigned int pad_mode,
    int align_corners,
    int is_5d,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long out_spatial = (is_5d != 0)
        ? ((unsigned long long)D_out * H_out * W_out)
        : ((unsigned long long)H_out * W_out);
    unsigned long long total = (unsigned long long)N * out_spatial;
    if (gid >= total || out_spatial == 0ULL) return;

    unsigned long long spatial = gid % out_spatial;
    unsigned long long n = gid / out_spatial;
    unsigned long long in_hw = (unsigned long long)H_in * W_in;

    if (is_5d == 0) {
        unsigned long long g_idx = grid_off + gid * 2ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);

        if (mode == 0u) {
            float gix_mult = 0.0f;
            float giy_mult = 0.0f;
            float ix = fire_gs_source_index_grad(x, W_in, pad_mode, align_corners, &gix_mult);
            float iy = fire_gs_source_index_grad(y, H_in, pad_mode, align_corners, &giy_mult);

            long long ix_nw = fire_gs_safe_floor(ix, W_in);
            long long iy_nw = fire_gs_safe_floor(iy, H_in);
            long long ix_ne = ix_nw + 1LL;
            long long iy_ne = iy_nw;
            long long ix_sw = ix_nw;
            long long iy_sw = iy_nw + 1LL;
            long long ix_se = ix_nw + 1LL;
            long long iy_se = iy_nw + 1LL;

            float nw = ((float)ix_se - ix) * ((float)iy_se - iy);
            float ne = (ix - (float)ix_sw) * ((float)iy_sw - iy);
            float sw = ((float)ix_ne - ix) * (iy - (float)iy_ne);
            float se = (ix - (float)ix_nw) * (iy - (float)iy_nw);

            bool ok_nw = (iy_nw >= 0LL && iy_nw < (long long)H_in && ix_nw >= 0LL && ix_nw < (long long)W_in);
            bool ok_ne = (iy_ne >= 0LL && iy_ne < (long long)H_in && ix_ne >= 0LL && ix_ne < (long long)W_in);
            bool ok_sw = (iy_sw >= 0LL && iy_sw < (long long)H_in && ix_sw >= 0LL && ix_sw < (long long)W_in);
            bool ok_se = (iy_se >= 0LL && iy_se < (long long)H_in && ix_se >= 0LL && ix_se < (long long)W_in);

            float gix = 0.0f;
            float giy = 0.0f;
            for (unsigned long long c = 0ULL; c < (unsigned long long)C; ++c) {
                float g_out = fire_load_elem(grad_out, go_off + (n * (unsigned long long)C + c) * out_spatial + spatial, dtype_code);
                unsigned long long gi_base = (n * (unsigned long long)C + c) * in_hw;
                unsigned long long in_base = inp_off + gi_base;
                if (ok_nw) {
                    unsigned long long p = (unsigned long long)iy_nw * W_in + (unsigned long long)ix_nw;
                    atomicAdd(&grad_in_f32[gi_base + p], nw * g_out);
                    float v = fire_load_elem(inp, in_base + p, dtype_code);
                    gix -= v * ((float)iy_se - iy) * g_out;
                    giy -= v * ((float)ix_se - ix) * g_out;
                }
                if (ok_ne) {
                    unsigned long long p = (unsigned long long)iy_ne * W_in + (unsigned long long)ix_ne;
                    atomicAdd(&grad_in_f32[gi_base + p], ne * g_out);
                    float v = fire_load_elem(inp, in_base + p, dtype_code);
                    gix += v * ((float)iy_sw - iy) * g_out;
                    giy -= v * (ix - (float)ix_sw) * g_out;
                }
                if (ok_sw) {
                    unsigned long long p = (unsigned long long)iy_sw * W_in + (unsigned long long)ix_sw;
                    atomicAdd(&grad_in_f32[gi_base + p], sw * g_out);
                    float v = fire_load_elem(inp, in_base + p, dtype_code);
                    gix -= v * (iy - (float)iy_ne) * g_out;
                    giy += v * ((float)ix_ne - ix) * g_out;
                }
                if (ok_se) {
                    unsigned long long p = (unsigned long long)iy_se * W_in + (unsigned long long)ix_se;
                    atomicAdd(&grad_in_f32[gi_base + p], se * g_out);
                    float v = fire_load_elem(inp, in_base + p, dtype_code);
                    gix += v * (iy - (float)iy_nw) * g_out;
                    giy += v * (ix - (float)ix_nw) * g_out;
                }
            }
            fire_store_elem(grad_grid, gid * 2ULL + 0ULL, dtype_code, gix_mult * gix);
            fire_store_elem(grad_grid, gid * 2ULL + 1ULL, dtype_code, giy_mult * giy);
        } else if (mode == 1u) {
            float dummy = 0.0f;
            float ix = fire_gs_source_index_grad(x, W_in, pad_mode, align_corners, &dummy);
            float iy = fire_gs_source_index_grad(y, H_in, pad_mode, align_corners, &dummy);
            long long ix_n = fire_gs_safe_nearest(ix, W_in);
            long long iy_n = fire_gs_safe_nearest(iy, H_in);
            if (iy_n >= 0LL && iy_n < (long long)H_in && ix_n >= 0LL && ix_n < (long long)W_in) {
                unsigned long long off = (unsigned long long)iy_n * W_in + (unsigned long long)ix_n;
                for (unsigned long long c = 0ULL; c < (unsigned long long)C; ++c) {
                    float g_out = fire_load_elem(grad_out, go_off + (n * (unsigned long long)C + c) * out_spatial + spatial, dtype_code);
                    atomicAdd(&grad_in_f32[(n * (unsigned long long)C + c) * in_hw + off], g_out);
                }
            }
            fire_store_elem(grad_grid, gid * 2ULL + 0ULL, dtype_code, 0.0f);
            fire_store_elem(grad_grid, gid * 2ULL + 1ULL, dtype_code, 0.0f);
        } else {
            float gix_mult = 0.0f;
            float giy_mult = 0.0f;
            float ix = fire_gs_unnormalize_grad(x, W_in, align_corners, &gix_mult);
            float iy = fire_gs_unnormalize_grad(y, H_in, align_corners, &giy_mult);
            float ix_nw = floorf(ix);
            float iy_nw = floorf(iy);
            float tx = ix - ix_nw;
            float ty = iy - iy_nw;
            float xc[4], yc[4], xcg[4], ycg[4];
            fire_gs_cubic_coeffs(tx, xc);
            fire_gs_cubic_coeffs(ty, yc);
            fire_gs_cubic_coeffs_grad(tx, xcg);
            fire_gs_cubic_coeffs_grad(ty, ycg);
            long long xtaps[4], ytaps[4];
            for (int k = 0; k < 4; ++k) {
                xtaps[k] = fire_gs_resolve_cubic_tap(ix_nw - 1.0f + (float)k, W_in, pad_mode, align_corners);
                ytaps[k] = fire_gs_resolve_cubic_tap(iy_nw - 1.0f + (float)k, H_in, pad_mode, align_corners);
            }
            float gix = 0.0f;
            float giy = 0.0f;
            for (unsigned long long c = 0ULL; c < (unsigned long long)C; ++c) {
                float g_out = fire_load_elem(grad_out, go_off + (n * (unsigned long long)C + c) * out_spatial + spatial, dtype_code);
                unsigned long long gi_base = (n * (unsigned long long)C + c) * in_hw;
                unsigned long long in_base = inp_off + gi_base;
                for (int j = 0; j < 4; ++j) {
                    if (ytaps[j] < 0LL) continue;
                    unsigned long long gi_row = gi_base + (unsigned long long)ytaps[j] * W_in;
                    unsigned long long in_row = in_base + (unsigned long long)ytaps[j] * W_in;
                    for (int i_k = 0; i_k < 4; ++i_k) {
                        if (xtaps[i_k] < 0LL) continue;
                        unsigned long long tx_u = (unsigned long long)xtaps[i_k];
                        atomicAdd(&grad_in_f32[gi_row + tx_u], g_out * xc[i_k] * yc[j]);
                        float val = fire_load_elem(inp, in_row + tx_u, dtype_code);
                        gix -= val * xcg[i_k] * yc[j] * g_out;
                        giy -= val * ycg[j] * xc[i_k] * g_out;
                    }
                }
            }
            fire_store_elem(grad_grid, gid * 2ULL + 0ULL, dtype_code, gix_mult * gix);
            fire_store_elem(grad_grid, gid * 2ULL + 1ULL, dtype_code, giy_mult * giy);
        }
    } else {
        unsigned long long g_idx = grid_off + gid * 3ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        float z = fire_load_elem(grid, g_idx + 2ULL, dtype_code);

        float gix_mult = 0.0f;
        float giy_mult = 0.0f;
        float giz_mult = 0.0f;
        float ix = fire_gs_source_index_grad(x, W_in, pad_mode, align_corners, &gix_mult);
        float iy = fire_gs_source_index_grad(y, H_in, pad_mode, align_corners, &giy_mult);
        float iz = fire_gs_source_index_grad(z, D_in, pad_mode, align_corners, &giz_mult);
        unsigned long long in_dhw = (unsigned long long)D_in * in_hw;

        if (mode == 0u) {
            long long ix0 = fire_gs_safe_floor(ix, W_in);
            long long iy0 = fire_gs_safe_floor(iy, H_in);
            long long iz0 = fire_gs_safe_floor(iz, D_in);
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
            for (unsigned long long c = 0ULL; c < (unsigned long long)C; ++c) {
                float g_out = fire_load_elem(grad_out, go_off + (n * (unsigned long long)C + c) * out_spatial + spatial, dtype_code);
                unsigned long long gi_base = (n * (unsigned long long)C + c) * in_dhw;
                unsigned long long in_base = inp_off + gi_base;
                for (int a = 0; a < 2; ++a) {
                    if (ds[a] < 0LL || ds[a] >= (long long)D_in) continue;
                    unsigned long long d_off = (unsigned long long)ds[a] * in_hw;
                    for (int b = 0; b < 2; ++b) {
                        if (hs[b] < 0LL || hs[b] >= (long long)H_in) continue;
                        unsigned long long dh_off = d_off + (unsigned long long)hs[b] * W_in;
                        for (int k = 0; k < 2; ++k) {
                            if (ws[k] < 0LL || ws[k] >= (long long)W_in) continue;
                            unsigned long long p = dh_off + (unsigned long long)ws[k];
                            atomicAdd(&grad_in_f32[gi_base + p], g_out * wds[a] * whs[b] * wws[k]);
                            float val = fire_load_elem(inp, in_base + p, dtype_code);
                            gix += val * g_out * wds[a] * whs[b] * sgn[k];
                            giy += val * g_out * wds[a] * sgn[b] * wws[k];
                            giz += val * g_out * sgn[a] * whs[b] * wws[k];
                        }
                    }
                }
            }
            fire_store_elem(grad_grid, gid * 3ULL + 0ULL, dtype_code, gix_mult * gix);
            fire_store_elem(grad_grid, gid * 3ULL + 1ULL, dtype_code, giy_mult * giy);
            fire_store_elem(grad_grid, gid * 3ULL + 2ULL, dtype_code, giz_mult * giz);
        } else {
            long long ix_n = fire_gs_safe_nearest(ix, W_in);
            long long iy_n = fire_gs_safe_nearest(iy, H_in);
            long long iz_n = fire_gs_safe_nearest(iz, D_in);
            if (iz_n >= 0LL && iz_n < (long long)D_in && iy_n >= 0LL && iy_n < (long long)H_in && ix_n >= 0LL && ix_n < (long long)W_in) {
                unsigned long long off = (unsigned long long)iz_n * in_hw + (unsigned long long)iy_n * W_in + (unsigned long long)ix_n;
                for (unsigned long long c = 0ULL; c < (unsigned long long)C; ++c) {
                    float g_out = fire_load_elem(grad_out, go_off + (n * (unsigned long long)C + c) * out_spatial + spatial, dtype_code);
                    atomicAdd(&grad_in_f32[(n * (unsigned long long)C + c) * in_dhw + off], g_out);
                }
            }
            fire_store_elem(grad_grid, gid * 3ULL + 0ULL, dtype_code, 0.0f);
            fire_store_elem(grad_grid, gid * 3ULL + 1ULL, dtype_code, 0.0f);
            fire_store_elem(grad_grid, gid * 3ULL + 2ULL, dtype_code, 0.0f);
        }
    }
}

extern "C" __global__ void fire_cuda_wave12_affine_grid(
    const unsigned char* __restrict__ theta,
    unsigned char* __restrict__ out,
    unsigned long long th_off,
    unsigned int N,
    unsigned int D,
    unsigned int H,
    unsigned int W,
    int align_corners,
    int is_5d,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (is_5d == 0) {
        unsigned long long total = (unsigned long long)N * H * W;
        if (gid >= total || W == 0u || H == 0u) return;
        unsigned long long w = gid % (unsigned long long)W;
        unsigned long long tmp = gid / (unsigned long long)W;
        unsigned long long h = tmp % (unsigned long long)H;
        unsigned long long n = tmp / (unsigned long long)H;

        float xw = fire_ag_base_coord(w, W, align_corners);
        float yh = fire_ag_base_coord(h, H, align_corners);
        unsigned long long tb = th_off + n * 6ULL;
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
        unsigned long long total = (unsigned long long)N * D * H * W;
        if (gid >= total || W == 0u || H == 0u || D == 0u) return;
        unsigned long long w = gid % (unsigned long long)W;
        unsigned long long tmp = gid / (unsigned long long)W;
        unsigned long long h = tmp % (unsigned long long)H;
        tmp /= (unsigned long long)H;
        unsigned long long d = tmp % (unsigned long long)D;
        unsigned long long n = tmp / (unsigned long long)D;

        float xw = fire_ag_base_coord(w, W, align_corners);
        float yh = fire_ag_base_coord(h, H, align_corners);
        float zd = fire_ag_base_coord(d, D, align_corners);
        unsigned long long tb = th_off + n * 12ULL;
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

extern "C" __global__ void fire_cuda_wave12_cast_f32_to_dtype(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long n,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    fire_store_elem(dst, idx, dtype_code, src[idx]);
}
"#
);

// ============================================================================
// 18. 1D Complex DFT (`fft1d`) & CSR Sparse Matrix-Matrix Multiply (`csr_spmm`)
// ============================================================================

/// CUDA C++ 1D forward/inverse DFT on interleaved complex pairs (`fire_cuda_wave12_fft1d`) and
/// CSR SpMM `Y = A_csr @ B` (`fire_cuda_wave12_csr_spmm`) module.
pub const CUDA_WAVE12_FFT_SPMM_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ long long fire_w12_csr_load_idx(
    const unsigned char* buf,
    unsigned long long idx,
    int is_i64
) {
    if (is_i64 != 0) {
        return ((const long long*)buf)[idx];
    }
    return (long long)(((const int*)buf)[idx]);
}

extern "C" __global__ void fire_cuda_wave12_fft1d(
    const unsigned char* __restrict__ x,
    float* __restrict__ out_c64,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    int inverse,
    float norm_scale,
    int input_is_real,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * axis_len * inner;
    if (gid >= total || inner == 0ULL || axis_len == 0ULL) return;

    unsigned long long i = gid % inner;
    unsigned long long tmp = gid / inner;
    unsigned long long k = tmp % axis_len;
    unsigned long long o = tmp / axis_len;

    unsigned long long slice_base = x_off + o * axis_len * inner + i;
    const float TWO_PI = 6.28318530717958647692f;
    float sign = (inverse != 0) ? 1.0f : -1.0f;
    float inv_n = 1.0f / (float)axis_len;

    float acc_re = 0.0f;
    float acc_im = 0.0f;
    const float* x_c64 = (const float*)x;

    for (unsigned long long n_idx = 0ULL; n_idx < axis_len; ++n_idx) {
        unsigned long long src_elem = slice_base + n_idx * inner;
        float xr;
        float xi;
        if (input_is_real != 0) {
            xr = fire_load_elem(x, src_elem, dtype_code);
            xi = 0.0f;
        } else {
            xr = x_c64[2ULL * src_elem];
            xi = x_c64[2ULL * src_elem + 1ULL];
        }
        unsigned long long kn_mod = (k * n_idx) % axis_len;
        float angle = sign * TWO_PI * ((float)kn_mod * inv_n);
        float wc = cosf(angle);
        float ws = sinf(angle);
        acc_re += xr * wc - xi * ws;
        acc_im += xr * ws + xi * wc;
    }

    out_c64[2ULL * gid] = acc_re * norm_scale;
    out_c64[2ULL * gid + 1ULL] = acc_im * norm_scale;
}

extern "C" __global__ void fire_cuda_wave12_csr_spmm(
    const unsigned char* __restrict__ crow,
    const unsigned char* __restrict__ col,
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ rhs,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long crow_off,
    unsigned long long col_off,
    unsigned long long val_off,
    unsigned long long rhs_off,
    unsigned long long M,
    unsigned long long K,
    unsigned long long N,
    unsigned long long nnz,
    int crow_is_i64,
    int col_is_i64,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = M * N;
    if (gid >= total || N == 0ULL) return;

    if (gid == 0ULL) {
        long long first_c = fire_w12_csr_load_idx(crow, crow_off, crow_is_i64);
        long long last_c = fire_w12_csr_load_idx(crow, crow_off + M, crow_is_i64);
        if (first_c != 0LL || last_c < 0LL || (unsigned long long)last_c != nnz) {
            atomicOr(err_flag, 1u);
        }
    }

    unsigned long long j = gid % N;
    unsigned long long row = gid / N;

    long long start = fire_w12_csr_load_idx(crow, crow_off + row, crow_is_i64);
    long long end = fire_w12_csr_load_idx(crow, crow_off + row + 1ULL, crow_is_i64);
    if (start < 0LL || end < start || (unsigned long long)end > nnz) {
        atomicOr(err_flag, 1u);
        fire_store_elem(out, gid, dtype_code, 0.0f);
        return;
    }

    float acc = 0.0f;
    for (long long p = start; p < end; ++p) {
        long long c = fire_w12_csr_load_idx(col, col_off + (unsigned long long)p, col_is_i64);
        if (c < 0LL || (unsigned long long)c >= K) {
            atomicOr(err_flag, 2u);
            fire_store_elem(out, gid, dtype_code, 0.0f);
            return;
        }
        float av = fire_load_elem(values, val_off + (unsigned long long)p, dtype_code);
        float bv = fire_load_elem(rhs, rhs_off + (unsigned long long)c * N + j, dtype_code);
        acc += av * bv;
    }
    fire_store_elem(out, gid, dtype_code, acc);
}
"#
);

// ============================================================================
// Catalog Export
// ============================================================================

/// Catalog of `(entry_symbol_name, cuda_cpp_source)` pairs for all 18 Wave 12 standalone NVRTC kernels.
pub fn wave12_kernel_catalog() -> [(&'static str, &'static str); 18] {
    [
        ("fire_cuda_wave12_unary_pred", CUDA_WAVE12_UNARY_PRED_SRC),
        (
            "fire_cuda_wave12_binary_fused",
            CUDA_WAVE12_BINARY_FUSED_SRC,
        ),
        (
            "fire_cuda_wave12_logsumexp_fwd",
            CUDA_WAVE12_LOGSUMEXP_FWD_SRC,
        ),
        (
            "fire_cuda_wave12_logsumexp_bwd",
            CUDA_WAVE12_LOGSUMEXP_BWD_SRC,
        ),
        (
            "fire_cuda_wave12_amax_amin_fwd",
            CUDA_WAVE12_AMAX_AMIN_FWD_SRC,
        ),
        (
            "fire_cuda_wave12_amax_amin_bwd",
            CUDA_WAVE12_AMAX_AMIN_BWD_SRC,
        ),
        ("fire_cuda_wave12_nan_reduce", CUDA_WAVE12_NAN_REDUCE_SRC),
        ("fire_cuda_wave12_prod_fwd", CUDA_WAVE12_PROD_FWD_SRC),
        ("fire_cuda_wave12_prod_bwd", CUDA_WAVE12_PROD_BWD_SRC),
        (
            "fire_cuda_wave12_scatter_reduce_fwd",
            CUDA_WAVE12_SCATTER_REDUCE_FWD_SRC,
        ),
        (
            "fire_cuda_wave12_scatter_reduce_bwd",
            CUDA_WAVE12_SCATTER_REDUCE_BWD_SRC,
        ),
        (
            "fire_cuda_wave12_segment_reduce_fwd",
            CUDA_WAVE12_SEGMENT_REDUCE_FWD_SRC,
        ),
        (
            "fire_cuda_wave12_segment_reduce_bwd",
            CUDA_WAVE12_SEGMENT_REDUCE_BWD_SRC,
        ),
        ("fire_cuda_wave12_order_stats", CUDA_WAVE12_ORDER_STATS_SRC),
        ("fire_cuda_wave12_conv3d_fwd", CUDA_WAVE12_CONV3D_FWD_SRC),
        (
            "fire_cuda_wave12_conv_transpose2d_fwd",
            CUDA_WAVE12_CONV_TRANSPOSE2D_FWD_SRC,
        ),
        (
            "fire_cuda_wave12_grid_sample_fwd",
            CUDA_WAVE12_GRID_SAMPLE_SRC,
        ),
        ("fire_cuda_wave12_fft1d", CUDA_WAVE12_FFT_SPMM_SRC),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::kernels_wave10::{cuda_kernel_names, full_kernel_catalog};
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

    fn assert_valid_entry_signature(entry: &str, src: &str) {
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

    #[test]
    fn wave12_kernel_catalog_has_18_unique_standalone_balanced_kernels() {
        let cat = wave12_kernel_catalog();
        assert_eq!(cat.len(), 18);

        let mut seen = HashSet::new();
        for (entry, src) in cat {
            assert!(
                entry.starts_with("fire_cuda_wave12_"),
                "expected wave12 entry prefix, got '{entry}'"
            );
            assert!(
                seen.insert(entry),
                "duplicate Wave 12 kernel entry '{entry}'"
            );
            assert_valid_entry_signature(entry, src);
        }
        assert_eq!(seen.len(), 18);

        // Verify companion entry points inside multi-kernel Wave 12 modules.
        assert_valid_entry_signature(
            "fire_cuda_wave12_grid_sample_bwd",
            CUDA_WAVE12_GRID_SAMPLE_SRC,
        );
        assert_valid_entry_signature("fire_cuda_wave12_affine_grid", CUDA_WAVE12_GRID_SAMPLE_SRC);
        assert_valid_entry_signature(
            "fire_cuda_wave12_cast_f32_to_dtype",
            CUDA_WAVE12_GRID_SAMPLE_SRC,
        );
        assert_valid_entry_signature("fire_cuda_wave12_csr_spmm", CUDA_WAVE12_FFT_SPMM_SRC);
    }

    #[test]
    fn full_kernel_catalog_contains_all_56_standalone_cuda_kernels() {
        let full = full_kernel_catalog();
        let names = cuda_kernel_names();
        assert_eq!(full.len(), 56);
        assert_eq!(names.len(), 56);

        let mut seen = HashSet::new();
        for (entry, src) in full {
            assert!(
                seen.insert(entry),
                "duplicate kernel entry '{entry}' in full_kernel_catalog"
            );
            assert_valid_entry_signature(entry, src);
        }
        assert_eq!(seen.len(), 56);
    }
}
