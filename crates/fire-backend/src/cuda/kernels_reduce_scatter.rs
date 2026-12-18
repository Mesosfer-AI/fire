//! Wave 12 standalone NVRTC CUDA C++ kernels (+18 kernels, total 56 standalone kernels).
//!
//! Every kernel source compiles standalone through NVRTC with zero external CUDA SDK `#include`
//! directives and reuses the self-contained F32/F16/BF16/F8E4M3Fn/F8E5M2 conversion preamble
//! from [`crate::cuda::kernels`].

use crate::cuda::kernels::cuda_dtype_header_str;

// 1. Unary Predicates & `nan_to_num` / `isclose`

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

// 2. Ternary Fused Binary (`addcmul` / `addcdiv`)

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

// 3 & 4. Numerically Stable `logsumexp` Forward & Backward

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

// 5 & 6. NaN-Propagating `amax` / `amin` Forward & Even Tie-Splitting Backward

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

// 7. NaN-Ignoring Axis Reductions (`nansum` / `nanmean`)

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

// 8 & 9. Axis Product Forward (`K == 0` -> `1.0f`) & Zero-Safe Backward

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

// 10 & 11. `scatter_reduce` Forward & Exact Analytical Backward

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

// 12 & 13. Ragged `segment_reduce` Forward & Exact Analytical Backward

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

// 14. Order Statistics (`median` / `quantile` / `kthvalue` / `mode`)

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
