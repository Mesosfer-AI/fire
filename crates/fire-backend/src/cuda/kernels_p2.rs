//! Wave 2 (`P2`) high-performance standalone NVRTC CUDA C++ kernels:
//! 1. By-value `rank <= 8` strided copy & 17-dtype cast (`fire_cuda_strided_to_dense_p2`,
//!    `fire_cuda_cast_strided_p2`) — eliminates per-op `meta_buf` VRAM alloc + HtoD sync.
//! 2. Zero-fallback comparisons, logical ops, float predicates, broadcast `where`, strided
//!    in-place `masked_fill_`, and on-device `arange` (`fire_cuda_compare_broadcast_p2`,
//!    `fire_cuda_compare_scalar_p2`, `fire_cuda_logical_unary_p2`, `fire_cuda_logical_binary_p2`,
//!    `fire_cuda_float_pred_p2`, `fire_cuda_where_broadcast_p2`,
//!    `fire_cuda_masked_fill_strided_p2`, `fire_cuda_arange_p2`).
//! 3. Warp-shuffle parallel block & two-stage multi-block axis reductions
//!    (`fire_cuda_reduce_axis_block_p2`, `fire_cuda_reduce_sum_squares_strided_p2`,
//!    `fire_cuda_reduce_stage1_p2`).
//! 4. Shared-memory tiled FlashAttention-2 forward & atomic-free backward
//!    (`fire_cuda_flash_attn_fwd_p2`, `fire_cuda_flash_attn_bwd_prep_p2`,
//!    `fire_cuda_flash_attn_bwd_dkv_p2`, `fire_cuda_flash_attn_bwd_dq_p2`) with direct
//!    `F32`/`F16`/`BF16` load/store, causal/sliding-window loop pruning, and GQA support.
//!
//! Every kernel compiles standalone through NVIDIA NVRTC with zero `#include` directives and zero
//! external CUDA SDK headers. These internal performance kernels are intentionally kept separate
//! from `cuda_full_kernel_catalog()` so the 80-kernel catalog invariant stays untouched.

use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_nanochat::{
    cuda_broadcast2_meta_str, cuda_broadcast3_meta_str, cuda_strided1_meta_str,
};
use crate::cuda::kernels_wave13::{cuda_wave13_dtype17_helpers_str, cuda_wave13_float_helpers_str};

/// Shared inline helper for copy-by-elem-bytes (`1, 2, 4, 8, 16`) with aligned fast paths.
macro_rules! cuda_p2_copy_elem_str {
    () => {
        r#"
__device__ __forceinline__ void fire_p2_copy_elem(
    const unsigned char* __restrict__ src,
    unsigned long long src_elem,
    unsigned char* __restrict__ dst,
    unsigned long long dst_elem,
    unsigned int elem_bytes
) {
    if (elem_bytes == 4u) {
        ((unsigned int*)dst)[dst_elem] = ((const unsigned int*)src)[src_elem];
    } else if (elem_bytes == 2u) {
        ((unsigned short*)dst)[dst_elem] = ((const unsigned short*)src)[src_elem];
    } else if (elem_bytes == 1u) {
        dst[dst_elem] = src[src_elem];
    } else if (elem_bytes == 8u) {
        ((unsigned long long*)dst)[dst_elem] = ((const unsigned long long*)src)[src_elem];
    } else {
        unsigned long long sb = src_elem * (unsigned long long)elem_bytes;
        unsigned long long db = dst_elem * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            dst[db + k] = src[sb + k];
        }
    }
}

__device__ __forceinline__ void fire_p2_store_pattern(
    unsigned char* __restrict__ dst,
    unsigned long long dst_elem,
    unsigned int elem_bytes,
    unsigned long long pat_lo,
    unsigned long long pat_hi
) {
    if (elem_bytes == 4u) {
        ((unsigned int*)dst)[dst_elem] = (unsigned int)(pat_lo & 0xFFFFFFFFULL);
    } else if (elem_bytes == 2u) {
        ((unsigned short*)dst)[dst_elem] = (unsigned short)(pat_lo & 0xFFFFULL);
    } else if (elem_bytes == 1u) {
        dst[dst_elem] = (unsigned char)(pat_lo & 0xFFULL);
    } else if (elem_bytes == 8u) {
        ((unsigned long long*)dst)[dst_elem] = pat_lo;
    } else {
        unsigned long long db = dst_elem * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            unsigned long long word = (k < 8u) ? pat_lo : pat_hi;
            unsigned int shift = (k & 7u) * 8u;
            dst[db + k] = (unsigned char)((word >> shift) & 0xFFULL);
        }
    }
}
"#
    };
}

/// Shared FlashAttention-2 warp-shuffle & masking helpers (`#include`-free).
macro_rules! cuda_p2_flash_helpers_str {
    () => {
        r#"
__device__ __forceinline__ float fire_p2_neg_inf() {
    return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ float fire_p2_warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ int fire_p2_flash_unmasked(
    unsigned int q_idx,
    unsigned int kv_idx,
    unsigned int score_mod_code,
    unsigned int window_size
) {
    if (score_mod_code == 1u) {
        return (kv_idx <= q_idx) ? 1 : 0;
    }
    if (score_mod_code == 2u) {
        if (kv_idx > q_idx) return 0;
        if (window_size > 0u && (q_idx - kv_idx) >= window_size) return 0;
        return 1;
    }
    return 1;
}
"#
    };
}

// ============================================================================
// 1. By-Value `rank <= 8` Strided-to-Dense Copy & Strided 17-DType Cast
// ============================================================================

/// Standalone NVRTC kernel materializing any `rank <= 8` strided view into a dense buffer
/// without device metadata allocation or host-to-device transfer.
pub const CUDA_P2_STRIDED_TO_DENSE_SRC: &str = concat!(
    cuda_strided1_meta_str!(),
    cuda_p2_copy_elem_str!(),
    r#"
// The launcher has already divided offsets and outer strides by four
// FP16 elements. Each half warp transfers one aligned 128-element head.
extern "C" __global__ void fire_cuda_pack_head128(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,
    unsigned long long src_off, unsigned long long n, Strided1Meta meta,
    unsigned int elem_bytes
) {
    const unsigned int d1 = meta.dims[1], d2 = meta.dims[2];
    const unsigned int step = gridDim.x * blockDim.x;
    for (unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n/2; i += step) {
        unsigned int row = (unsigned int)(i >> 4);
        unsigned int plane = row / d2;
        unsigned long long off = src_off + (plane / d1) * meta.strides[0]
            + (plane % d1) * meta.strides[1] + (row % d2) * meta.strides[2];
        ((uint4*)dst)[i] = ((const uint4*)src)[(off >> 1) + (i & 15)];
    }
}

extern "C" __global__ void fire_cuda_strided_to_dense_p2(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long src_off,
    unsigned long long n,
    Strided1Meta meta,
    unsigned int elem_bytes
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        long long s_idx = (long long)src_off;
        unsigned long long rem = gid;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim_d = meta.dims[d];
            unsigned long long coord = rem % dim_d;
            rem /= dim_d;
            s_idx += (long long)coord * meta.strides[d];
        }
        fire_p2_copy_elem(src, (unsigned long long)s_idx, dst, gid, elem_bytes);
    }
}
"#
);

/// Standalone NVRTC kernel casting any `rank <= 8` strided or contiguous tensor across all
/// `17 x 17` Fire dtypes without device metadata allocation.
pub const CUDA_P2_CAST_STRIDED_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    cuda_strided1_meta_str!(),
    r#"
extern "C" __global__ void fire_cuda_cast_strided_p2(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long src_off,
    unsigned long long n,
    Strided1Meta meta,
    int is_contig,
    int src_dt,
    int dst_dt
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    int src_cplx = fire_dt17_is_complex(src_dt);
    int dst_cplx = fire_dt17_is_complex(dst_dt);
    int src_flt = fire_dt17_is_float(src_dt);
    int src_u = fire_dt17_is_unsigned_int(src_dt);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        unsigned long long s_idx = src_off + gid;
        if (is_contig == 0 && meta.rank > 0u) {
            long long acc = (long long)src_off;
            unsigned long long rem = gid;
            for (int d = (int)meta.rank - 1; d >= 0; --d) {
                unsigned long long dim_d = meta.dims[d];
                unsigned long long coord = rem % dim_d;
                rem /= dim_d;
                acc += (long long)coord * meta.strides[d];
            }
            s_idx = (unsigned long long)acc;
        }
#if defined(__CUDA_ARCH__) && !defined(FIRE_SOFT_FP16)
        // FP16 <-> FP32 needs no double-precision intermediate.
        if (src_dt == 1 && dst_dt == 0) {
            ((float*)dst)[gid] = fire_f16_to_f32(((const unsigned short*)src)[s_idx]);
            continue;
        }
        if (src_dt == 0 && dst_dt == 1) {
            ((unsigned short*)dst)[gid] = fire_f32_to_f16(((const float*)src)[s_idx]);
            continue;
        }
#endif
        if (dst_cplx != 0) {
            double re = fire_dt17_load_real_f64(src, s_idx, src_dt);
            double im = (src_cplx != 0) ? fire_dt17_load_imag_f64(src, s_idx, src_dt) : 0.0;
            fire_dt17_store_complex_f64(dst, gid, dst_dt, re, im);
        } else if (src_cplx != 0 && dst_dt == 6) {
            double re = fire_dt17_load_real_f64(src, s_idx, src_dt);
            double im = fire_dt17_load_imag_f64(src, s_idx, src_dt);
            unsigned long long truthy = (fire_w13_isnan_f64(re) != 0 || fire_w13_isnan_f64(im) != 0 || re != 0.0 || im != 0.0) ? 1ULL : 0ULL;
            fire_dt17_store_from_u64(dst, gid, dst_dt, truthy);
        } else if (src_cplx != 0 || src_flt != 0) {
            double v = fire_dt17_load_real_f64(src, s_idx, src_dt);
            fire_dt17_store_from_f64(dst, gid, dst_dt, v);
        } else if (src_u != 0) {
            unsigned long long v = fire_dt17_load_u64(src, s_idx, src_dt);
            fire_dt17_store_from_u64(dst, gid, dst_dt, v);
        } else {
            long long v = fire_dt17_load_i64(src, s_idx, src_dt);
            fire_dt17_store_from_i64(dst, gid, dst_dt, v);
        }
    }
}
"#
);

// ============================================================================
// 2. Zero-Fallback Comparisons, Logical Ops, Predicates, Where, MaskedFill, Arange
// ============================================================================

/// Standalone NVRTC 2-way broadcast comparison kernel (`rank <= 8`, all 15 non-complex dtypes,
/// `0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`) writing `DType::Bool`.
pub const CUDA_P2_COMPARE_BROADCAST_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    cuda_broadcast2_meta_str!(),
    r#"
extern "C" __global__ void fire_cuda_compare_broadcast_p2(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    Broadcast2Meta meta,
    unsigned int cmp_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    int is_flt = fire_dt17_is_float(dt17);
    int is_u = fire_dt17_is_unsigned_int(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        long long ia = (long long)a_off;
        long long ib = (long long)b_off;
        unsigned long long rem = gid;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim_d = meta.dims[d];
            unsigned long long coord = rem % dim_d;
            rem /= dim_d;
            ia += (long long)coord * meta.sa[d];
            ib += (long long)coord * meta.sb[d];
        }
        int res = 0;
        if (is_flt != 0) {
            double av = fire_dt17_load_real_f64(a, (unsigned long long)ia, dt17);
            double bv = fire_dt17_load_real_f64(b, (unsigned long long)ib, dt17);
            int nan_ab = (fire_w13_isnan_f64(av) != 0 || fire_w13_isnan_f64(bv) != 0) ? 1 : 0;
            if (nan_ab != 0) {
                res = (cmp_code == 1u) ? 1 : 0;
            } else if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
            else res = (av >= bv) ? 1 : 0;
        } else if (is_u != 0 || dt17 == 6) {
            unsigned long long av = fire_dt17_load_u64(a, (unsigned long long)ia, dt17);
            unsigned long long bv = fire_dt17_load_u64(b, (unsigned long long)ib, dt17);
            if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
            else res = (av >= bv) ? 1 : 0;
        } else {
            long long av = fire_dt17_load_i64(a, (unsigned long long)ia, dt17);
            long long bv = fire_dt17_load_i64(b, (unsigned long long)ib, dt17);
            if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
            else res = (av >= bv) ? 1 : 0;
        }
        out[gid] = (res != 0) ? (unsigned char)1u : (unsigned char)0u;
    }
}
"#
);

/// Standalone NVRTC strided scalar comparison kernel (`rank <= 8`, all 15 non-complex dtypes,
/// supporting exact float, signed i64, unsigned u64, and constant-result modes).
pub const CUDA_P2_COMPARE_SCALAR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    cuda_strided1_meta_str!(),
    r#"
extern "C" __global__ void fire_cuda_compare_scalar_p2(
    const unsigned char* __restrict__ a,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long n,
    Strided1Meta meta,
    unsigned int cmp_code,
    unsigned int mode,
    double rhs_f64,
    long long rhs_i64,
    unsigned long long rhs_u64,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        if (mode == 3u) {
            out[gid] = (unsigned char)0u;
            continue;
        }
        if (mode == 4u) {
            out[gid] = (unsigned char)1u;
            continue;
        }
        long long ia = (long long)a_off;
        if (meta.rank == 1u) {
            ia += (long long)gid * meta.strides[0];
        } else {
            unsigned long long rem = gid;
            for (int d = (int)meta.rank - 1; d >= 0; --d) {
                unsigned long long dim_d = meta.dims[d];
                unsigned long long coord = rem % dim_d;
                rem /= dim_d;
                ia += (long long)coord * meta.strides[d];
            }
        }
        int res = 0;
        if (mode == 0u) {
            double av = fire_dt17_load_real_f64(a, (unsigned long long)ia, dt17);
            int nan_ab = (fire_w13_isnan_f64(av) != 0 || fire_w13_isnan_f64(rhs_f64) != 0) ? 1 : 0;
            if (nan_ab != 0) {
                res = (cmp_code == 1u) ? 1 : 0;
            } else if (cmp_code == 0u) res = (av == rhs_f64) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != rhs_f64) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < rhs_f64) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= rhs_f64) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > rhs_f64) ? 1 : 0;
            else res = (av >= rhs_f64) ? 1 : 0;
        } else if (mode == 1u) {
            long long av = fire_dt17_load_i64(a, (unsigned long long)ia, dt17);
            if (cmp_code == 0u) res = (av == rhs_i64) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != rhs_i64) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < rhs_i64) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= rhs_i64) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > rhs_i64) ? 1 : 0;
            else res = (av >= rhs_i64) ? 1 : 0;
        } else if (mode == 2u) {
            unsigned long long av = fire_dt17_load_u64(a, (unsigned long long)ia, dt17);
            if (cmp_code == 0u) res = (av == rhs_u64) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != rhs_u64) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < rhs_u64) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= rhs_u64) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > rhs_u64) ? 1 : 0;
            else res = (av >= rhs_u64) ? 1 : 0;
        } else {
            // mode == 5u: exact real float vs signed i64 comparison (lossless for F64 vs i64::MAX).
            double av = fire_dt17_load_real_f64(a, (unsigned long long)ia, dt17);
            if (fire_w13_isnan_f64(av) != 0) {
                res = (cmp_code == 1u) ? 1 : 0;
            } else {
                int ord = 0; // -1: av < rhs, 0: av == rhs, 1: av > rhs
                if (av < -9223372036854775808.0) {
                    ord = -1;
                } else if (av >= 9223372036854775808.0) {
                    ord = 1;
                } else {
                    double fl = floor(av);
                    long long fi = (long long)fl;
                    if (fi < rhs_i64) ord = -1;
                    else if (fi > rhs_i64) ord = 1;
                    else ord = (av > fl) ? 1 : 0;
                }
                if (cmp_code == 0u) res = (ord == 0) ? 1 : 0;
                else if (cmp_code == 1u) res = (ord != 0) ? 1 : 0;
                else if (cmp_code == 2u) res = (ord < 0) ? 1 : 0;
                else if (cmp_code == 3u) res = (ord <= 0) ? 1 : 0;
                else if (cmp_code == 4u) res = (ord > 0) ? 1 : 0;
                else res = (ord >= 0) ? 1 : 0;
            }
        }
        out[gid] = (res != 0) ? (unsigned char)1u : (unsigned char)0u;
    }
}
"#
);

/// Standalone NVRTC strided `logical_not` kernel (`rank <= 8`, all 17 dtypes, IEEE NaN truthy).
pub const CUDA_P2_LOGICAL_UNARY_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    cuda_strided1_meta_str!(),
    r#"
__device__ __forceinline__ int fire_p2_is_truthy(
    const unsigned char* buf,
    unsigned long long idx,
    int dt17
) {
    if (dt17 == 6) {
        return (buf[idx] != (unsigned char)0u) ? 1 : 0;
    }
    if (fire_dt17_is_complex(dt17) != 0) {
        double re = fire_dt17_load_real_f64(buf, idx, dt17);
        double im = fire_dt17_load_imag_f64(buf, idx, dt17);
        return (fire_w13_isnan_f64(re) != 0 || fire_w13_isnan_f64(im) != 0 || re != 0.0 || im != 0.0) ? 1 : 0;
    }
    if (fire_dt17_is_float(dt17) != 0) {
        double v = fire_dt17_load_real_f64(buf, idx, dt17);
        return (fire_w13_isnan_f64(v) != 0 || v != 0.0) ? 1 : 0;
    }
    if (fire_dt17_is_unsigned_int(dt17) != 0) {
        return (fire_dt17_load_u64(buf, idx, dt17) != 0ULL) ? 1 : 0;
    }
    return (fire_dt17_load_i64(buf, idx, dt17) != 0LL) ? 1 : 0;
}

extern "C" __global__ void fire_cuda_logical_unary_p2(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long n,
    Strided1Meta meta,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        long long ix = (long long)x_off;
        unsigned long long rem = gid;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim_d = meta.dims[d];
            unsigned long long coord = rem % dim_d;
            rem /= dim_d;
            ix += (long long)coord * meta.strides[d];
        }
        int tv = fire_p2_is_truthy(x, (unsigned long long)ix, dt17);
        out[gid] = (tv == 0) ? (unsigned char)1u : (unsigned char)0u;
    }
}
"#
);

/// Standalone NVRTC 2-way broadcast `logical_and` / `logical_or` / `logical_xor` kernel
/// (`rank <= 8`, supports mixed dtypes across all 17 Fire dtypes).
pub const CUDA_P2_LOGICAL_BINARY_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    cuda_broadcast2_meta_str!(),
    r#"
__device__ __forceinline__ int fire_p2_bin_is_truthy(
    const unsigned char* buf,
    unsigned long long idx,
    int dt17
) {
    if (dt17 == 6) {
        return (buf[idx] != (unsigned char)0u) ? 1 : 0;
    }
    if (fire_dt17_is_complex(dt17) != 0) {
        double re = fire_dt17_load_real_f64(buf, idx, dt17);
        double im = fire_dt17_load_imag_f64(buf, idx, dt17);
        return (fire_w13_isnan_f64(re) != 0 || fire_w13_isnan_f64(im) != 0 || re != 0.0 || im != 0.0) ? 1 : 0;
    }
    if (fire_dt17_is_float(dt17) != 0) {
        double v = fire_dt17_load_real_f64(buf, idx, dt17);
        return (fire_w13_isnan_f64(v) != 0 || v != 0.0) ? 1 : 0;
    }
    if (fire_dt17_is_unsigned_int(dt17) != 0) {
        return (fire_dt17_load_u64(buf, idx, dt17) != 0ULL) ? 1 : 0;
    }
    return (fire_dt17_load_i64(buf, idx, dt17) != 0LL) ? 1 : 0;
}

extern "C" __global__ void fire_cuda_logical_binary_p2(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    Broadcast2Meta meta,
    unsigned int op_code,
    int a_dt17,
    int b_dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        long long ia = (long long)a_off;
        long long ib = (long long)b_off;
        unsigned long long rem = gid;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim_d = meta.dims[d];
            unsigned long long coord = rem % dim_d;
            rem /= dim_d;
            ia += (long long)coord * meta.sa[d];
            ib += (long long)coord * meta.sb[d];
        }
        int ta = fire_p2_bin_is_truthy(a, (unsigned long long)ia, a_dt17);
        int tb = fire_p2_bin_is_truthy(b, (unsigned long long)ib, b_dt17);
        int res = 0;
        if (op_code == 0u) res = (ta != 0 && tb != 0) ? 1 : 0;
        else if (op_code == 1u) res = (ta != 0 || tb != 0) ? 1 : 0;
        else res = (ta != tb) ? 1 : 0;
        out[gid] = (res != 0) ? (unsigned char)1u : (unsigned char)0u;
    }
}
"#
);

/// Standalone NVRTC strided float predicate (`0=isnan, 1=isinf`) across all 17 dtypes (`rank <= 8`).
pub const CUDA_P2_FLOAT_PRED_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    cuda_strided1_meta_str!(),
    r#"
extern "C" __global__ void fire_cuda_float_pred_p2(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long n,
    Strided1Meta meta,
    unsigned int pred_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    int is_flt = fire_dt17_is_float(dt17);
    int is_cplx = fire_dt17_is_complex(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        if (is_flt == 0 && is_cplx == 0) {
            out[gid] = (unsigned char)0u;
            continue;
        }
        long long ix = (long long)x_off;
        unsigned long long rem = gid;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim_d = meta.dims[d];
            unsigned long long coord = rem % dim_d;
            rem /= dim_d;
            ix += (long long)coord * meta.strides[d];
        }
        int res = 0;
        if (is_cplx != 0) {
            double re = fire_dt17_load_real_f64(x, (unsigned long long)ix, dt17);
            double im = fire_dt17_load_imag_f64(x, (unsigned long long)ix, dt17);
            if (pred_code == 0u) {
                res = (fire_w13_isnan_f64(re) != 0 || fire_w13_isnan_f64(im) != 0) ? 1 : 0;
            } else {
                res = (fire_w13_isinf_f64(re) != 0 || fire_w13_isinf_f64(im) != 0) ? 1 : 0;
            }
        } else {
            double v = fire_dt17_load_real_f64(x, (unsigned long long)ix, dt17);
            res = (pred_code == 0u) ? fire_w13_isnan_f64(v) : fire_w13_isinf_f64(v);
        }
        out[gid] = (res != 0) ? (unsigned char)1u : (unsigned char)0u;
    }
}
"#
);

/// Standalone NVRTC 3-way broadcast `where(cond, x, y)` kernel (`rank <= 8`, all 17 dtypes).
pub const CUDA_P2_WHERE_BROADCAST_SRC: &str = concat!(
    cuda_broadcast3_meta_str!(),
    cuda_p2_copy_elem_str!(),
    r#"
extern "C" __global__ void fire_cuda_where_broadcast_p2(
    const unsigned char* __restrict__ cond,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ y,
    unsigned char* __restrict__ out,
    unsigned long long c_off,
    unsigned long long x_off,
    unsigned long long y_off,
    unsigned long long n,
    Broadcast3Meta meta,
    unsigned int elem_bytes
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        long long ic = (long long)c_off;
        long long ix = (long long)x_off;
        long long iy = (long long)y_off;
        unsigned long long rem = gid;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim_d = meta.dims[d];
            unsigned long long coord = rem % dim_d;
            rem /= dim_d;
            ic += (long long)coord * meta.sa[d];
            ix += (long long)coord * meta.sb[d];
            iy += (long long)coord * meta.sc[d];
        }
        if (cond[(unsigned long long)ic] != (unsigned char)0u) {
            fire_p2_copy_elem(x, (unsigned long long)ix, out, gid, elem_bytes);
        } else {
            fire_p2_copy_elem(y, (unsigned long long)iy, out, gid, elem_bytes);
        }
    }
}
"#
);

/// Standalone NVRTC strided in-place `masked_fill_(mask, value)` kernel (`rank <= 8`, all 17 dtypes).
pub const CUDA_P2_MASKED_FILL_STRIDED_SRC: &str = concat!(
    cuda_broadcast2_meta_str!(),
    cuda_p2_copy_elem_str!(),
    r#"
extern "C" __global__ void fire_cuda_masked_fill_strided_p2(
    unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ mask,
    unsigned long long dst_off,
    unsigned long long mask_off,
    unsigned long long n,
    Broadcast2Meta meta,
    unsigned int elem_bytes,
    unsigned long long pat_lo,
    unsigned long long pat_hi
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        long long id = (long long)dst_off;
        long long im = (long long)mask_off;
        unsigned long long rem = gid;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim_d = meta.dims[d];
            unsigned long long coord = rem % dim_d;
            rem /= dim_d;
            id += (long long)coord * meta.sa[d];
            im += (long long)coord * meta.sb[d];
        }
        if (mask[(unsigned long long)im] != (unsigned char)0u) {
            fire_p2_store_pattern(dst, (unsigned long long)id, elem_bytes, pat_lo, pat_hi);
        }
    }
}
"#
);

/// Standalone NVRTC on-device `arange` kernel supporting float & signed/unsigned integer dtypes.
pub const CUDA_P2_ARANGE_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_arange_p2(
    unsigned char* __restrict__ out,
    unsigned long long n,
    double start_f64,
    double step_f64,
    long long start_i64,
    long long step_i64,
    int is_int_mode,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    int is_u = fire_dt17_is_unsigned_int(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        if (is_int_mode != 0) {
            long long val = (long long)((unsigned long long)start_i64 + gid * (unsigned long long)step_i64);
            if (is_u != 0) {
                fire_dt17_store_from_u64(out, gid, dt17, (unsigned long long)val);
            } else {
                fire_dt17_store_from_i64(out, gid, dt17, val);
            }
        } else {
            double val = start_f64 + (double)gid * step_f64;
            fire_dt17_store_from_f64(out, gid, dt17, val);
        }
    }
}
"#
);

// ============================================================================
// 3. Parallel Warp-Shuffle Block & Two-Stage Multi-Block Axis Reductions
// ============================================================================

/// Standalone NVRTC block-per-slice warp-shuffle axis reduction kernel (`Sum=0, Mean=1, Max=3,
/// Min=4, SumSquares=5`) for `F32`/`F16`/`BF16`, also reused as Stage-2 combiner (`in_dtype_code = F32`,
/// `div_count = full_axis`).
pub const CUDA_P2_REDUCE_BLOCK_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_p2_red_combine(float a, float b, unsigned int op_code) {
    if (op_code == 3u) {
        if (isnan(a)) return a;
        if (isnan(b)) return b;
        return (b > a) ? b : a;
    }
    if (op_code == 4u) {
        if (isnan(a)) return a;
        if (isnan(b)) return b;
        return (b < a) ? b : a;
    }
    return a + b;
}

extern "C" __global__ void fire_cuda_reduce_axis_block_p2(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned long long div_count,
    unsigned int op_code,
    int in_dtype_code,
    int out_dtype_code
) {
    __shared__ float s_val[8];
    __shared__ int s_has[8];
    unsigned long long total_slices = outer * inner;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    for (unsigned long long slice = (unsigned long long)blockIdx.x;
         slice < total_slices;
         slice += (unsigned long long)gridDim.x) {
        unsigned long long o = slice / inner;
        unsigned long long i = slice - o * inner;
        unsigned long long base = x_off + o * axis * inner + i;

        float acc = 0.0f;
        int has_val = 0;
        for (unsigned long long a = (unsigned long long)tid; a < axis; a += 256ULL) {
            float v = fire_load_elem(x, base + a * inner, in_dtype_code);
            // Match a separate square kernel's F32 rounding before accumulating.
            if (op_code == 5u) v = __fmul_rn(v, v);
            if (has_val == 0) {
                acc = v;
                has_val = 1;
            } else {
                acc = fire_p2_red_combine(acc, v, op_code);
            }
        }

        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, acc, off);
            int oh = __shfl_down_sync(0xffffffffu, has_val, off);
            if (oh != 0) {
                if (has_val == 0) {
                    acc = ov;
                    has_val = 1;
                } else {
                    acc = fire_p2_red_combine(acc, ov, op_code);
                }
            }
        }
        if (lane == 0u) {
            s_val[warp_id] = acc;
            s_has[warp_id] = has_val;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float wv = (lane < 8u) ? s_val[lane] : 0.0f;
            int wh = (lane < 8u) ? s_has[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, wv, off);
                int oh = __shfl_down_sync(0xffffffffu, wh, off);
                if (oh != 0) {
                    if (wh == 0) {
                        wv = ov;
                        wh = 1;
                    } else {
                        wv = fire_p2_red_combine(wv, ov, op_code);
                    }
                }
            }
            if (lane == 0u) {
                float res = wv;
                if (op_code == 1u && div_count > 0ULL) {
                    res = wv / (float)div_count;
                }
                fire_store_elem(out, slice, out_dtype_code, res);
            }
        }
        __syncthreads();
    }
}
"#
);

/// F32 sum of squares across a non-trailing axis. Each warp reads four rows by eight neighboring
/// columns while preserving the block-per-slice kernel's 256 logical lanes and reduction tree.
pub const CUDA_P2_REDUCE_SUM_SQUARES_STRIDED_SRC: &str = r#"
extern "C" __global__ void fire_cuda_reduce_sum_squares_strided_p2(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long x_off,
    unsigned long long axis,
    unsigned long long inner,
    unsigned long long tiles_per_outer,
    unsigned long long total_tiles
) {
    __shared__ float warp_sums[8][8];
    const unsigned int warp = threadIdx.x >> 5u;
    const unsigned int col = threadIdx.x & 7u;
    const unsigned int row = (threadIdx.x & 31u) >> 3u;
    const unsigned int lane_base = warp * 32u + row;

    for (unsigned long long tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const unsigned long long outer_idx = tile / tiles_per_outer;
        const unsigned long long i = (tile % tiles_per_outer) * 8ULL + col;
        float sum[8] = {};
        if (i < inner) {
            const unsigned long long base = x_off + outer_idx * axis * inner + i;
            // Keep each original lane's stride-256 accumulation in its own register.
            #pragma unroll
            for (unsigned int j = 0; j < 8u; ++j) {
                unsigned long long a = lane_base + j * 4u;
                if (a < axis) {
                    float v = x[base + a * inner];
                    sum[j] = __fmul_rn(v, v);
                    for (a += 256ULL; a < axis; a += 256ULL) {
                        v = x[base + a * inner];
                        sum[j] += __fmul_rn(v, v);
                    }
                }
            }

            // The old warp's offsets 16, 8 and 4 pair registers in this layout.
            #pragma unroll
            for (unsigned int j = 0; j < 4u; ++j) {
                if (lane_base + j * 4u + 16u < axis) sum[j] += sum[j + 4u];
            }
            if (lane_base + 8u < axis) sum[0] += sum[2];
            if (lane_base + 12u < axis) sum[1] += sum[3];
            if (lane_base + 4u < axis) sum[0] += sum[1];
        }
        // Logical offsets 2 and 1 move by 16 and 8 physical lanes, respectively.
        float value = sum[0];
        float other = __shfl_down_sync(0xffffffffu, value, 16);
        if (row < 2u && lane_base + 2u < axis) value += other;
        other = __shfl_down_sync(0xffffffffu, value, 8);
        if (row == 0u) {
            if (lane_base + 1u < axis) value += other;
            warp_sums[warp][col] = value;
        }
        __syncthreads();

        if (warp == 0u) {
            // The second level combines old warp sums at offsets 4, 2 and 1.
            value = warp_sums[row][col];
            if ((row + 4u) * 32u < axis) value += warp_sums[row + 4u][col];
            other = __shfl_down_sync(0xffffffffu, value, 16);
            if (row < 2u && (row + 2u) * 32u < axis) value += other;
            other = __shfl_down_sync(0xffffffffu, value, 8);
            if (row == 0u && i < inner) {
                if (32u < axis) value += other;
                out[outer_idx * inner + i] = value;
            }
        }
        __syncthreads();
    }
}
"#;

/// Standalone NVRTC Stage-1 multi-block coalesced axis reduction (`inner == 1`) writing `[slices,
/// chunks]` `F32` partials so large reductions saturate all SMs.
pub const CUDA_P2_REDUCE_STAGE1_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_p2_s1_combine(float a, float b, unsigned int op_code) {
    if (op_code == 3u) {
        if (isnan(a)) return a;
        if (isnan(b)) return b;
        return (b > a) ? b : a;
    }
    if (op_code == 4u) {
        if (isnan(a)) return a;
        if (isnan(b)) return b;
        return (b < a) ? b : a;
    }
    return a + b;
}

extern "C" __global__ void fire_cuda_reduce_stage1_p2(
    const unsigned char* __restrict__ x,
    float* __restrict__ partials,
    unsigned long long x_off,
    unsigned long long slices,
    unsigned long long axis,
    unsigned int chunks,
    unsigned int op_code,
    int dtype_code
) {
    __shared__ float s_val[8];
    __shared__ int s_has[8];
    unsigned long long slice = (unsigned long long)blockIdx.y;
    unsigned int chunk = blockIdx.x;
    if (slice >= slices || chunk >= chunks) return;

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned long long base = x_off + slice * axis;
    unsigned long long stride = (unsigned long long)chunks * 256ULL;

    float acc = 0.0f;
    int has_val = 0;
    for (unsigned long long a = (unsigned long long)chunk * 256ULL + (unsigned long long)tid;
         a < axis;
         a += stride) {
        float v = fire_load_elem(x, base + a, dtype_code);
        if (op_code == 5u) v = __fmul_rn(v, v);
        if (has_val == 0) {
            acc = v;
            has_val = 1;
        } else {
            acc = fire_p2_s1_combine(acc, v, op_code);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, acc, off);
        int oh = __shfl_down_sync(0xffffffffu, has_val, off);
        if (oh != 0) {
            if (has_val == 0) {
                acc = ov;
                has_val = 1;
            } else {
                acc = fire_p2_s1_combine(acc, ov, op_code);
            }
        }
    }
    if (lane == 0u) {
        s_val[warp_id] = acc;
        s_has[warp_id] = has_val;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float wv = (lane < 8u) ? s_val[lane] : 0.0f;
        int wh = (lane < 8u) ? s_has[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, wv, off);
            int oh = __shfl_down_sync(0xffffffffu, wh, off);
            if (oh != 0) {
                if (wh == 0) {
                    wv = ov;
                    wh = 1;
                } else {
                    wv = fire_p2_s1_combine(wv, ov, op_code);
                }
            }
        }
        if (lane == 0u) {
            partials[slice * (unsigned long long)chunks + (unsigned long long)chunk] = wv;
        }
    }
}
"#
);

// ============================================================================
// 4. Shared-Memory Tiled FlashAttention-2 Forward & Atomic-Free Backward
// ============================================================================

/// Standalone NVRTC shared-memory tiled FlashAttention-2 forward kernel (`head_dim <= 128`,
/// direct `F32`/`F16`/`BF16` load/store, `Noop`/`Causal`/`SlidingWindow`/`BiasTensor`, GQA,
/// causal/window loop pruning, and exact all-masked row semantics `out = 0.0`, `lse = -INFINITY`).
pub const CUDA_P2_FLASH_ATTN_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_flash_attn_fwd_p2(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long bias_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    float scale,
    unsigned int score_mod_code,
    unsigned int window_size,
    int has_bias,
    int dtype_code,
    int bias_dtype_code,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride
) {
    const unsigned int BC = 16u;
    const unsigned int D_STRIDE = 132u;
    __shared__ float s_k[16 * 132];
    __shared__ float s_v[16 * 132];

    unsigned int b = blockIdx.z;
    unsigned int h = blockIdx.y;
    if (b >= batch || h >= num_heads || seq_q == 0u || head_dim == 0u || head_dim > 128u || num_kv_heads == 0u) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    unsigned int block_q_min = blockIdx.x * 4u;
    if (block_q_min >= seq_q) return;
    unsigned int block_q_max = (block_q_min + 3u < seq_q) ? (block_q_min + 3u) : (seq_q - 1u);
    unsigned int q_idx = block_q_min + warp_id;
    int q_active = (q_idx < seq_q) ? 1 : 0;

    unsigned int gqa_ratio = num_heads / num_kv_heads;
    unsigned int h_kv = h / gqa_ratio;

    unsigned long long q_head_base = q_off + (((unsigned long long)b * num_heads + h) * seq_q) * head_dim;
    unsigned long long kv_head_base_k = k_off + (((unsigned long long)b * num_kv_heads + h_kv) * seq_k) * head_dim;
    unsigned long long kv_head_base_v = v_off + (((unsigned long long)b * num_kv_heads + h_kv) * seq_k) * head_dim;
    unsigned long long out_head_base = (((unsigned long long)b * num_heads + h) * seq_q) * head_dim;
    unsigned long long lse_head_base = ((unsigned long long)b * num_heads + h) * seq_q;
    unsigned long long bias_bh_base = bias_off + (unsigned long long)b * bias_b_stride + (unsigned long long)h * bias_h_stride;

    float q_reg[4];
    float o_acc[4];
    for (unsigned int c = 0u; c < 4u; ++c) {
        unsigned int d = lane + c * 32u;
        q_reg[c] = (q_active != 0 && d < head_dim)
            ? (fire_load_elem(q, q_head_base + (unsigned long long)q_idx * head_dim + d, dtype_code) * scale)
            : 0.0f;
        o_acc[c] = 0.0f;
    }

    unsigned int kv_start = 0u;
    unsigned int kv_end = seq_k;
    if (score_mod_code == 1u || score_mod_code == 2u) {
        unsigned long long end_u64 = (unsigned long long)block_q_max + 1ULL;
        kv_end = (end_u64 < (unsigned long long)seq_k) ? (unsigned int)end_u64 : seq_k;
        if (score_mod_code == 2u && window_size > 0u) {
            unsigned long long qmin_plus1 = (unsigned long long)block_q_min + 1ULL;
            if (qmin_plus1 > (unsigned long long)window_size) {
                unsigned long long st = qmin_plus1 - (unsigned long long)window_size;
                kv_start = (st < (unsigned long long)kv_end) ? (unsigned int)st : kv_end;
            }
        }
    }

    float m_i = fire_p2_neg_inf();
    float l_i = 0.0f;
    int any_valid = 0;

    for (unsigned int kv_base = kv_start; kv_base < kv_end; kv_base += BC) {
        unsigned int tile_len = (kv_base + BC <= kv_end) ? BC : (kv_end - kv_base);
        unsigned int total_tile = tile_len * head_dim;
        for (unsigned int idx = tid; idx < total_tile; idx += 128u) {
            unsigned int tk = idx / head_dim;
            unsigned int d = idx - tk * head_dim;
            unsigned long long kv_pos = (unsigned long long)(kv_base + tk) * head_dim + d;
            s_k[tk * D_STRIDE + d] = fire_load_elem(k, kv_head_base_k + kv_pos, dtype_code);
            s_v[tk * D_STRIDE + d] = fire_load_elem(v, kv_head_base_v + kv_pos, dtype_code);
        }
        __syncthreads();

        if (q_active != 0) {
            unsigned long long bias_row_base = bias_bh_base + (unsigned long long)q_idx * bias_q_stride;
            for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                unsigned int kv_idx = kv_base + tk;
                if (fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size) == 0) {
                    continue;
                }
                const float* k_row = &s_k[tk * D_STRIDE];
                float partial = 0.0f;
                for (unsigned int c = 0u; c < 4u; ++c) {
                    unsigned int d = lane + c * 32u;
                    if (d < head_dim) {
                        partial += q_reg[c] * k_row[d];
                    }
                }
                float score = fire_p2_warp_sum(partial);
                if (has_bias != 0) {
                    score += fire_load_elem(bias, bias_row_base + (unsigned long long)kv_idx * bias_k_stride, bias_dtype_code);
                }
                if (isinf(score) && score < 0.0f) {
                    continue;
                }
                const float* v_row = &s_v[tk * D_STRIDE];
                if (any_valid == 0) {
                    m_i = score;
                    if (isnan(score)) {
                        l_i = score;
                        for (unsigned int c = 0u; c < 4u; ++c) {
                            unsigned int d = lane + c * 32u;
                            if (d < head_dim) {
                                o_acc[c] = score;
                            }
                        }
                    } else {
                        l_i = 1.0f;
                        for (unsigned int c = 0u; c < 4u; ++c) {
                            unsigned int d = lane + c * 32u;
                            if (d < head_dim) {
                                o_acc[c] = v_row[d];
                            }
                        }
                    }
                    any_valid = 1;
                } else {
                    float m_new = (isnan(m_i) || isnan(score)) ? (m_i + score) : fmaxf(m_i, score);
                    float alpha = expf(m_i - m_new);
                    float p = expf(score - m_new);
                    l_i = l_i * alpha + p;
                    for (unsigned int c = 0u; c < 4u; ++c) {
                        unsigned int d = lane + c * 32u;
                        if (d < head_dim) {
                            o_acc[c] = o_acc[c] * alpha + p * v_row[d];
                        }
                    }
                    m_i = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (q_active != 0) {
        int valid_out = (any_valid != 0 && (l_i > 0.0f || isnan(l_i) || isnan(m_i))) ? 1 : 0;
        float inv_l = (valid_out != 0) ? (1.0f / l_i) : 0.0f;
        for (unsigned int c = 0u; c < 4u; ++c) {
            unsigned int d = lane + c * 32u;
            if (d < head_dim) {
                float ov = (valid_out != 0) ? (o_acc[c] * inv_l) : 0.0f;
                fire_store_elem(out, out_head_base + (unsigned long long)q_idx * head_dim + d, dtype_code, ov);
            }
        }
        if (lane == 0u) {
            lse[lse_head_base + q_idx] = (valid_out != 0) ? (m_i + logf(l_i)) : fire_p2_neg_inf();
        }
    }
}
"#
);

/// Standalone NVRTC FlashAttention-2 backward prepass computing `delta[b, h, q] = dot(dO[q], O[q])`.
pub const CUDA_P2_FLASH_ATTN_BWD_PREP_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_flash_attn_bwd_prep_p2(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ out,
    float* __restrict__ delta,
    unsigned long long go_off,
    unsigned long long o_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int seq_q,
    unsigned int head_dim,
    int dtype_code
) {
    unsigned int b = blockIdx.z;
    unsigned int h = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned int q_idx = blockIdx.x * 4u + warp_id;
    if (b >= batch || h >= num_heads || q_idx >= seq_q || head_dim == 0u || head_dim > 128u) {
        return;
    }

    unsigned long long row_rel = (((unsigned long long)b * num_heads + h) * seq_q + q_idx) * head_dim;
    float acc = 0.0f;
    for (unsigned int c = 0u; c < 4u; ++c) {
        unsigned int d = lane + c * 32u;
        if (d < head_dim) {
            float gv = fire_load_elem(grad_out, go_off + row_rel + d, dtype_code);
            float ov = fire_load_elem(out, o_off + row_rel + d, dtype_code);
            acc += gv * ov;
        }
    }
    float total = fire_p2_warp_sum(acc);
    if (lane == 0u) {
        delta[((unsigned long long)b * num_heads + h) * seq_q + q_idx] = total;
    }
}
"#
);

/// Standalone NVRTC atomic-free KV-centric FlashAttention-2 backward kernel computing `dK` and `dV`
/// directly in `F32`/`F16`/`BF16` with causal/sliding-window pruning and GQA accumulation.
pub const CUDA_P2_FLASH_ATTN_BWD_DKV_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_flash_attn_bwd_dkv_p2(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ delta,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ dk,
    unsigned char* __restrict__ dv,
    unsigned long long go_off,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long lse_off,
    unsigned long long bias_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    float scale,
    unsigned int score_mod_code,
    unsigned int window_size,
    int has_bias,
    int dtype_code,
    int bias_dtype_code,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride
) {
    const unsigned int BR = 16u;
    const unsigned int D_STRIDE = 132u;
    __shared__ float s_q[16 * 132];
    __shared__ float s_do[16 * 132];
    __shared__ float s_lse[16];
    __shared__ float s_delta[16];

    unsigned int b = blockIdx.z;
    unsigned int h_kv = blockIdx.y;
    if (b >= batch || h_kv >= num_kv_heads || seq_k == 0u || head_dim == 0u || head_dim > 128u) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    unsigned int block_kv_min = blockIdx.x * 4u;
    if (block_kv_min >= seq_k) return;
    unsigned int block_kv_max = (block_kv_min + 3u < seq_k) ? (block_kv_min + 3u) : (seq_k - 1u);
    unsigned int kv_idx = block_kv_min + warp_id;
    int kv_active = (kv_idx < seq_k) ? 1 : 0;

    unsigned long long kv_head_rel = ((unsigned long long)b * num_kv_heads + h_kv) * seq_k * head_dim;
    float k_reg[4];
    float v_reg[4];
    float dk_acc[4];
    float dv_acc[4];
    for (unsigned int c = 0u; c < 4u; ++c) {
        unsigned int d = lane + c * 32u;
        if (kv_active != 0 && d < head_dim) {
            unsigned long long pos = kv_head_rel + (unsigned long long)kv_idx * head_dim + d;
            k_reg[c] = fire_load_elem(k, k_off + pos, dtype_code);
            v_reg[c] = fire_load_elem(v, v_off + pos, dtype_code);
        } else {
            k_reg[c] = 0.0f;
            v_reg[c] = 0.0f;
        }
        dk_acc[c] = 0.0f;
        dv_acc[c] = 0.0f;
    }

    unsigned int q_start = 0u;
    unsigned int q_end = seq_q;
    if (score_mod_code == 1u || score_mod_code == 2u) {
        q_start = (block_kv_min < seq_q) ? block_kv_min : seq_q;
        if (score_mod_code == 2u && window_size > 0u) {
            unsigned long long max_q = (unsigned long long)block_kv_max + (unsigned long long)window_size;
            q_end = (max_q < (unsigned long long)seq_q) ? (unsigned int)max_q : seq_q;
        }
    }

    unsigned int gqa_ratio = num_heads / num_kv_heads;
    for (unsigned int g = 0u; g < gqa_ratio; ++g) {
        unsigned int h = h_kv * gqa_ratio + g;
        unsigned long long bh_q_seq = ((unsigned long long)b * num_heads + h) * seq_q;
        unsigned long long q_head_base = q_off + bh_q_seq * head_dim;
        unsigned long long go_head_base = go_off + bh_q_seq * head_dim;
        unsigned long long bias_bh_base = bias_off + (unsigned long long)b * bias_b_stride + (unsigned long long)h * bias_h_stride;

        for (unsigned int q_base = q_start; q_base < q_end; q_base += BR) {
            unsigned int tile_q = (q_base + BR <= q_end) ? BR : (q_end - q_base);
            unsigned int total_tile = tile_q * head_dim;
            for (unsigned int idx = tid; idx < total_tile; idx += 128u) {
                unsigned int tq = idx / head_dim;
                unsigned int d = idx - tq * head_dim;
                unsigned long long rel = (unsigned long long)(q_base + tq) * head_dim + d;
                s_q[tq * D_STRIDE + d] = fire_load_elem(q, q_head_base + rel, dtype_code);
                s_do[tq * D_STRIDE + d] = fire_load_elem(grad_out, go_head_base + rel, dtype_code);
            }
            if (tid < tile_q) {
                s_lse[tid] = lse[lse_off + bh_q_seq + (unsigned long long)(q_base + tid)];
                s_delta[tid] = delta[bh_q_seq + (unsigned long long)(q_base + tid)];
            }
            __syncthreads();

            if (kv_active != 0) {
                unsigned long long bias_k_col = bias_bh_base + (unsigned long long)kv_idx * bias_k_stride;
                for (unsigned int tq = 0u; tq < tile_q; ++tq) {
                    unsigned int q_idx = q_base + tq;
                    if (fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size) == 0) {
                        continue;
                    }
                    float lse_q = s_lse[tq];
                    if (isinf(lse_q) && lse_q < 0.0f) {
                        continue;
                    }
                    const float* q_row = &s_q[tq * D_STRIDE];
                    const float* do_row = &s_do[tq * D_STRIDE];
                    float p_qk = 0.0f;
                    float p_dov = 0.0f;
                    for (unsigned int c = 0u; c < 4u; ++c) {
                        unsigned int d = lane + c * 32u;
                        if (d < head_dim) {
                            p_qk += q_row[d] * k_reg[c];
                            p_dov += do_row[d] * v_reg[c];
                        }
                    }
                    float dot_qk = fire_p2_warp_sum(p_qk);
                    float dot_dov = fire_p2_warp_sum(p_dov);
                    float score = dot_qk * scale;
                    if (has_bias != 0) {
                        score += fire_load_elem(bias, bias_k_col + (unsigned long long)q_idx * bias_q_stride, bias_dtype_code);
                    }
                    if (isinf(score) && score < 0.0f) {
                        continue;
                    }
                    float p = expf(score - lse_q);
                    float ds = p * (dot_dov - s_delta[tq]) * scale;
                    for (unsigned int c = 0u; c < 4u; ++c) {
                        unsigned int d = lane + c * 32u;
                        if (d < head_dim) {
                            dv_acc[c] += p * do_row[d];
                            dk_acc[c] += ds * q_row[d];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (kv_active != 0) {
        for (unsigned int c = 0u; c < 4u; ++c) {
            unsigned int d = lane + c * 32u;
            if (d < head_dim) {
                unsigned long long out_pos = kv_head_rel + (unsigned long long)kv_idx * head_dim + d;
                fire_store_elem(dk, out_pos, dtype_code, dk_acc[c]);
                fire_store_elem(dv, out_pos, dtype_code, dv_acc[c]);
            }
        }
    }
}
"#
);

/// Standalone NVRTC atomic-free Q-centric FlashAttention-2 backward kernel computing `dQ`
/// directly in `F32`/`F16`/`BF16` with causal/sliding-window pruning and GQA support.
pub const CUDA_P2_FLASH_ATTN_BWD_DQ_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_flash_attn_bwd_dq_p2(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ delta,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ dq,
    unsigned long long go_off,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long lse_off,
    unsigned long long bias_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    float scale,
    unsigned int score_mod_code,
    unsigned int window_size,
    int has_bias,
    int dtype_code,
    int bias_dtype_code,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride
) {
    const unsigned int BC = 16u;
    const unsigned int D_STRIDE = 132u;
    __shared__ float s_k[16 * 132];
    __shared__ float s_v[16 * 132];

    unsigned int b = blockIdx.z;
    unsigned int h = blockIdx.y;
    if (b >= batch || h >= num_heads || seq_q == 0u || head_dim == 0u || head_dim > 128u || num_kv_heads == 0u) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    unsigned int block_q_min = blockIdx.x * 4u;
    if (block_q_min >= seq_q) return;
    unsigned int block_q_max = (block_q_min + 3u < seq_q) ? (block_q_min + 3u) : (seq_q - 1u);
    unsigned int q_idx = block_q_min + warp_id;
    int q_active = (q_idx < seq_q) ? 1 : 0;

    unsigned int gqa_ratio = num_heads / num_kv_heads;
    unsigned int h_kv = h / gqa_ratio;

    unsigned long long bh_q_seq = ((unsigned long long)b * num_heads + h) * seq_q;
    unsigned long long q_head_rel = bh_q_seq * head_dim;
    unsigned long long kv_head_base_k = k_off + (((unsigned long long)b * num_kv_heads + h_kv) * seq_k) * head_dim;
    unsigned long long kv_head_base_v = v_off + (((unsigned long long)b * num_kv_heads + h_kv) * seq_k) * head_dim;
    unsigned long long bias_bh_base = bias_off + (unsigned long long)b * bias_b_stride + (unsigned long long)h * bias_h_stride;

    float q_reg[4];
    float do_reg[4];
    float dq_acc[4];
    float lse_q = fire_p2_neg_inf();
    float delta_q = 0.0f;
    int row_valid = 0;
    if (q_active != 0) {
        lse_q = lse[lse_off + bh_q_seq + q_idx];
        delta_q = delta[bh_q_seq + q_idx];
        row_valid = (isinf(lse_q) && lse_q < 0.0f) ? 0 : 1;
    }
    for (unsigned int c = 0u; c < 4u; ++c) {
        unsigned int d = lane + c * 32u;
        if (q_active != 0 && d < head_dim) {
            unsigned long long rel = q_head_rel + (unsigned long long)q_idx * head_dim + d;
            q_reg[c] = fire_load_elem(q, q_off + rel, dtype_code);
            do_reg[c] = fire_load_elem(grad_out, go_off + rel, dtype_code);
        } else {
            q_reg[c] = 0.0f;
            do_reg[c] = 0.0f;
        }
        dq_acc[c] = 0.0f;
    }

    unsigned int kv_start = 0u;
    unsigned int kv_end = seq_k;
    if (score_mod_code == 1u || score_mod_code == 2u) {
        unsigned long long end_u64 = (unsigned long long)block_q_max + 1ULL;
        kv_end = (end_u64 < (unsigned long long)seq_k) ? (unsigned int)end_u64 : seq_k;
        if (score_mod_code == 2u && window_size > 0u) {
            unsigned long long qmin_plus1 = (unsigned long long)block_q_min + 1ULL;
            if (qmin_plus1 > (unsigned long long)window_size) {
                unsigned long long st = qmin_plus1 - (unsigned long long)window_size;
                kv_start = (st < (unsigned long long)kv_end) ? (unsigned int)st : kv_end;
            }
        }
    }

    for (unsigned int kv_base = kv_start; kv_base < kv_end; kv_base += BC) {
        unsigned int tile_len = (kv_base + BC <= kv_end) ? BC : (kv_end - kv_base);
        unsigned int total_tile = tile_len * head_dim;
        for (unsigned int idx = tid; idx < total_tile; idx += 128u) {
            unsigned int tk = idx / head_dim;
            unsigned int d = idx - tk * head_dim;
            unsigned long long kv_pos = (unsigned long long)(kv_base + tk) * head_dim + d;
            s_k[tk * D_STRIDE + d] = fire_load_elem(k, kv_head_base_k + kv_pos, dtype_code);
            s_v[tk * D_STRIDE + d] = fire_load_elem(v, kv_head_base_v + kv_pos, dtype_code);
        }
        __syncthreads();

        if (row_valid != 0) {
            unsigned long long bias_row_base = bias_bh_base + (unsigned long long)q_idx * bias_q_stride;
            for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                unsigned int kv_idx = kv_base + tk;
                if (fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size) == 0) {
                    continue;
                }
                const float* k_row = &s_k[tk * D_STRIDE];
                const float* v_row = &s_v[tk * D_STRIDE];
                float p_qk = 0.0f;
                float p_dov = 0.0f;
                for (unsigned int c = 0u; c < 4u; ++c) {
                    unsigned int d = lane + c * 32u;
                    if (d < head_dim) {
                        p_qk += q_reg[c] * k_row[d];
                        p_dov += do_reg[c] * v_row[d];
                    }
                }
                float dot_qk = fire_p2_warp_sum(p_qk);
                float dot_dov = fire_p2_warp_sum(p_dov);
                float score = dot_qk * scale;
                if (has_bias != 0) {
                    score += fire_load_elem(bias, bias_row_base + (unsigned long long)kv_idx * bias_k_stride, bias_dtype_code);
                }
                if (isinf(score) && score < 0.0f) {
                    continue;
                }
                float p = expf(score - lse_q);
                float ds = p * (dot_dov - delta_q) * scale;
                for (unsigned int c = 0u; c < 4u; ++c) {
                    unsigned int d = lane + c * 32u;
                    if (d < head_dim) {
                        dq_acc[c] += ds * k_row[d];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (q_active != 0) {
        for (unsigned int c = 0u; c < 4u; ++c) {
            unsigned int d = lane + c * 32u;
            if (d < head_dim) {
                fire_store_elem(dq, q_head_rel + (unsigned long long)q_idx * head_dim + d, dtype_code, dq_acc[c]);
            }
        }
    }
}
"#
);

// ============================================================================
// 5. Wave 3 (`P3`) cuBLAS Attention Softmax Fwd/Bwd, Half2 Embedding Bwd, & Async CE Bwd
// ============================================================================

/// Standalone NVRTC single-pass block-per-row masked softmax kernel (`fire_cuda_attn_softmax_fwd_p3`)
/// operating in-place on `S = scale * (Q @ K^T)` from `cuBLAS` (`F32`/`F16`/`BF16`), writing `P`
/// in-place and `LSE` (`F32`), with register caching for `seq_k <= 1024`, mask-first `Inf`/`NaN`
/// isolation, and exact all-masked `-inf` row handling.
pub const CUDA_P3_ATTN_SOFTMAX_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
__device__ __forceinline__ float fire_p3_max_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return (b > a) ? b : a;
}

// Exact D12 specialization. Keep the reference pairing t,t+256 and both
// levels of its FP32 reduction tree. Invalid entries never participate.
extern "C" __global__ void fire_cuda_attn_softmax512(
    const float* __restrict__ scores, unsigned short* __restrict__ probs,
    const unsigned char* __restrict__ bias, float* __restrict__ lse,
    unsigned long long bias_off, unsigned int batch, unsigned int num_heads,
    unsigned int seq_q, unsigned int seq_k, unsigned int mask, unsigned int window_size,
    int has_bias, int scores_dtype_code, int probs_dtype_code, int bias_dtype_code,
    unsigned long long bs, unsigned long long hs, unsigned long long qs,
    unsigned long long ks, unsigned int query_start, unsigned int full_seq_q
) {
    __shared__ float maxima[8], sums[8];
    const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const unsigned row = blockIdx.x, q = row & 511, head = row >> 9;
    const unsigned long long offset = (unsigned long long)row * 512 + t;
    unsigned long long base = 0;
    if (has_bias)
        base = bias_off + (head / num_heads)*bs + (head % num_heads)*hs + q*qs;
    float s[2];
    bool valid[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        unsigned col = t + j*256;
        float v = fire_p2_neg_inf();
        if (fire_p2_flash_unmasked(q, col, mask, window_size)) {
            if (has_bias) {
                float b = fire_load_elem(bias, base + col*ks, bias_dtype_code);
                if (b != fire_p2_neg_inf()) v = scores[offset + j*256] + b;
            } else {
                v = scores[offset + j*256];
            }
        }
        s[j] = v;
        valid[j] = v != fire_p2_neg_inf();
    }
    float mx = fire_p3_max_nan(s[0], s[1]);
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        mx = fire_p3_max_nan(mx, __shfl_down_sync(0xffffffffu, mx, d));
    if (!lane) maxima[warp] = mx;
    __syncthreads();
    if (!warp) {
        mx = lane < 8 ? maxima[lane] : fire_p2_neg_inf();
        #pragma unroll
        for (int d = 4; d; d >>= 1)
            mx = fire_p3_max_nan(mx, __shfl_down_sync(0xffffffffu, mx, d));
        if (!lane) maxima[0] = mx;
    }
    __syncthreads();
    mx = maxima[0];
    float a = valid[0] ? expf(s[0]-mx) : 0.f;
    float b = valid[1] ? expf(s[1]-mx) : 0.f;
    float sum = a+b;
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = lane < 8 ? sums[lane] : 0.f;
        #pragma unroll
        for (int d = 4; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (!lane) sums[0] = sum;
    }
    __syncthreads();
    sum = sums[0];
    const bool empty = mx == fire_p2_neg_inf();
    const float inv = empty ? 0.f : 1.f/sum;
    if (!t) lse[row] = empty ? fire_p2_neg_inf() : mx + logf(sum);
    probs[offset] = fire_f32_to_f16(valid[0] ? a*inv : 0.f);
    probs[offset+256] = fire_f32_to_f16(valid[1] ? b*inv : 0.f);
}

extern "C" __global__ void fire_cuda_attn_softmax_fwd_p3(
    const unsigned char* scores,
    unsigned char* probs,
    const unsigned char* __restrict__ bias,
    float* __restrict__ lse,
    unsigned long long bias_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int score_mod_code,
    unsigned int window_size,
    int has_bias,
    int scores_dtype_code,
    int probs_dtype_code,
    int bias_dtype_code,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride,
    unsigned int query_start,
    unsigned int full_seq_q
) {
    __shared__ float s_val[8];
    __shared__ float s_sum[8];
    __shared__ int s_has[8];

    unsigned long long total_rows =
        (unsigned long long)batch * (unsigned long long)num_heads * (unsigned long long)seq_q;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < total_rows;
         row += (unsigned long long)gridDim.x) {
        // Scores are compact. O, dO and logsumexp retain their full head pitch.
        const unsigned long long full_row = (row / seq_q) * full_seq_q + query_start + row % seq_q;
        unsigned int q_idx = query_start + (unsigned int)(row % (unsigned long long)seq_q);
        unsigned long long tmp = row / (unsigned long long)seq_q;
        unsigned int h = (unsigned int)(tmp % (unsigned long long)num_heads);
        unsigned int b = (unsigned int)(tmp / (unsigned long long)num_heads);
        unsigned long long row_base = row * (unsigned long long)seq_k;
        unsigned long long bias_row_base = (has_bias != 0)
            ? (bias_off
                + (unsigned long long)b * bias_b_stride
                + (unsigned long long)h * bias_h_stride
                + (unsigned long long)q_idx * bias_q_stride)
            : 0ULL;

        float reg_s[4];
        unsigned char reg_ok[4];
        float local_max = fire_p2_neg_inf();
        int has_val = 0;

        unsigned int c_idx = 0u;
        for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
            int ok = fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size);
            float sc = fire_p2_neg_inf();
            if (ok != 0) {
                if (has_bias != 0) {
                    float bv = fire_load_elem(
                        bias,
                        bias_row_base + (unsigned long long)kv_idx * bias_k_stride,
                        bias_dtype_code
                    );
                    if (isinf(bv) && bv < 0.0f) {
                        ok = 0;
                    } else {
                        sc = fire_load_elem(scores, row_base + (unsigned long long)kv_idx, scores_dtype_code) + bv;
                        if (isinf(sc) && sc < 0.0f) {
                            ok = 0;
                        }
                    }
                } else {
                    sc = fire_load_elem(scores, row_base + (unsigned long long)kv_idx, scores_dtype_code);
                    if (isinf(sc) && sc < 0.0f) {
                        ok = 0;
                    }
                }
            }
            if (seq_k <= 1024u) {
                reg_s[c_idx] = sc;
                reg_ok[c_idx] = (unsigned char)ok;
            }
            if (ok != 0) {
                if (has_val == 0) {
                    local_max = sc;
                    has_val = 1;
                } else {
                    local_max = fire_p3_max_nan(local_max, sc);
                }
            }
            c_idx += 1u;
        }

        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, local_max, off);
            int oh = __shfl_down_sync(0xffffffffu, has_val, off);
            if (oh != 0) {
                if (has_val == 0) {
                    local_max = ov;
                    has_val = 1;
                } else {
                    local_max = fire_p3_max_nan(local_max, ov);
                }
            }
        }
        if (lane == 0u) {
            s_val[warp_id] = local_max;
            s_has[warp_id] = has_val;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float wv = (lane < 8u) ? s_val[lane] : fire_p2_neg_inf();
            int wh = (lane < 8u) ? s_has[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, wv, off);
                int oh = __shfl_down_sync(0xffffffffu, wh, off);
                if (oh != 0) {
                    if (wh == 0) {
                        wv = ov;
                        wh = 1;
                    } else {
                        wv = fire_p3_max_nan(wv, ov);
                    }
                }
            }
            if (lane == 0u) {
                s_val[0] = wv;
                s_has[0] = wh;
            }
        }
        __syncthreads();

        int any_valid = s_has[0];
        float row_max = s_val[0];

        if (any_valid == 0) {
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                fire_store_elem(probs, row_base + (unsigned long long)kv_idx, probs_dtype_code, 0.0f);
            }
            if (tid == 0u) {
                lse[full_row] = fire_p2_neg_inf();
            }
            __syncthreads();
            continue;
        }

        float local_sum = 0.0f;
        if (seq_k <= 1024u) {
            c_idx = 0u;
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                if (reg_ok[c_idx] != 0u) {
                    float w = expf(reg_s[c_idx] - row_max);
                    reg_s[c_idx] = w;
                    local_sum += w;
                } else {
                    reg_s[c_idx] = 0.0f;
                }
                c_idx += 1u;
            }
        } else {
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                int ok = fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size);
                if (ok != 0) {
                    float bv = 0.0f;
                    if (has_bias != 0) {
                        bv = fire_load_elem(
                            bias,
                            bias_row_base + (unsigned long long)kv_idx * bias_k_stride,
                            bias_dtype_code
                        );
                        if (isinf(bv) && bv < 0.0f) {
                            ok = 0;
                        }
                    }
                    if (ok != 0) {
                        float sc = fire_load_elem(scores, row_base + (unsigned long long)kv_idx, scores_dtype_code) + bv;
                        if (!(isinf(sc) && sc < 0.0f)) {
                            local_sum += expf(sc - row_max);
                        }
                    }
                }
            }
        }

        for (int off = 16; off > 0; off >>= 1) {
            local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
        }
        if (lane == 0u) {
            s_sum[warp_id] = local_sum;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float ws = (lane < 8u) ? s_sum[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                ws += __shfl_down_sync(0xffffffffu, ws, off);
            }
            if (lane == 0u) {
                s_sum[0] = ws;
            }
        }
        __syncthreads();

        float sum_exp = s_sum[0];
        int valid_out = (sum_exp > 0.0f || isnan(sum_exp) || isnan(row_max)) ? 1 : 0;
        float inv_sum = (valid_out != 0) ? (1.0f / sum_exp) : 0.0f;
        if (tid == 0u) {
            lse[full_row] = (valid_out != 0) ? (row_max + logf(sum_exp)) : fire_p2_neg_inf();
        }

        if (seq_k <= 1024u) {
            c_idx = 0u;
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                float pv = (reg_ok[c_idx] != 0u && valid_out != 0) ? (reg_s[c_idx] * inv_sum) : 0.0f;
                fire_store_elem(probs, row_base + (unsigned long long)kv_idx, probs_dtype_code, pv);
                c_idx += 1u;
            }
        } else {
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                float pv = 0.0f;
                if (valid_out != 0 && fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size) != 0) {
                    int ok = 1;
                    float bv = 0.0f;
                    if (has_bias != 0) {
                        bv = fire_load_elem(
                            bias,
                            bias_row_base + (unsigned long long)kv_idx * bias_k_stride,
                            bias_dtype_code
                        );
                        if (isinf(bv) && bv < 0.0f) {
                            ok = 0;
                        }
                    }
                    if (ok != 0) {
                        float sc = fire_load_elem(scores, row_base + (unsigned long long)kv_idx, scores_dtype_code) + bv;
                        if (!(isinf(sc) && sc < 0.0f)) {
                            pv = expf(sc - row_max) * inv_sum;
                        }
                    }
                }
                fire_store_elem(probs, row_base + (unsigned long long)kv_idx, probs_dtype_code, pv);
            }
        }
        __syncthreads();
    }
}
"#
);

/// Opt-in Turing MMA backward. Built only on a compatible live device.
pub(crate) const CUDA_SM75_ATTN_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    include_str!("attention_sm75.cu")
);

/// Standalone NVRTC fused attention backward softmax kernel (`fire_cuda_attn_softmax_bwd_p3`)
/// computing `delta = dot(dO, O)` per row in registers and overwriting `dP -> P` and
/// `S -> dS_unscaled = P * (dP - delta)` in a single pass (`scale` applied in `cuBLAS` `alpha`).
pub const CUDA_P3_ATTN_SOFTMAX_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_attn_softmax_bwd_p3(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ out,
    const float* __restrict__ lse,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ s_and_ds,
    const unsigned char* dp_in,
    unsigned char* p_out,
    unsigned long long go_off,
    unsigned long long o_off,
    unsigned long long lse_off,
    unsigned long long bias_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int score_mod_code,
    unsigned int window_size,
    int has_bias,
    int q_dtype_code,
    int scores_dtype_code,
    int bias_dtype_code,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride,
    unsigned int query_start,
    unsigned int full_seq_q,
    const unsigned short* q_half, const unsigned short* k_half,
    float* q_float, float* k_float,
    unsigned long long q_off, unsigned long long k_off
) {
    __shared__ float s_delta[8];

    unsigned long long total_rows =
        (unsigned long long)batch * (unsigned long long)num_heads * (unsigned long long)seq_q;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < total_rows;
         row += (unsigned long long)gridDim.x) {
        // Scores are compact. O, dO and logsumexp retain their full head pitch.
        const unsigned long long full_row = (row / seq_q) * full_seq_q + query_start + row % seq_q;
        unsigned long long o_row_base = full_row * (unsigned long long)head_dim;
        // Untiled MHA has one CTA per Q and K row. Pack both FP32 GEMM
        // operands before mask handling, including entirely masked rows.
        if (q_float != nullptr) {
            for (unsigned int d=tid; d<head_dim; d+=256u) {
                unsigned long long i=o_row_base+d;
                q_float[i]=fire_f16_to_f32(q_half[q_off+i]);
                k_float[i]=fire_f16_to_f32(k_half[k_off+i]);
            }
        }
        float local_dot = 0.0f;
        for (unsigned int d = tid; d < head_dim; d += 256u) {
            float g = fire_load_elem(grad_out, go_off + o_row_base + (unsigned long long)d, q_dtype_code);
            float o = fire_load_elem(out, o_off + o_row_base + (unsigned long long)d, q_dtype_code);
            local_dot += g * o;
        }
        for (int off = 16; off > 0; off >>= 1) {
            local_dot += __shfl_down_sync(0xffffffffu, local_dot, off);
        }
        if (lane == 0u) {
            s_delta[warp_id] = local_dot;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float wd = (lane < 8u) ? s_delta[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                wd += __shfl_down_sync(0xffffffffu, wd, off);
            }
            if (lane == 0u) {
                s_delta[0] = wd;
            }
        }
        __syncthreads();

        float delta = s_delta[0];
        float lse_q = lse[lse_off + full_row];
        unsigned long long row_base = row * (unsigned long long)seq_k;
        // Each CTA owns an entire dP row. FP16 P occupies the first half of
        // that FP32 row, so different CTAs never touch the same storage.
        const bool pack = q_dtype_code != scores_dtype_code;
        const unsigned long long p_base = pack ? 2ULL * row_base : row_base;

        if (isinf(lse_q) && lse_q < 0.0f) {
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                fire_store_elem(p_out, p_base + kv_idx, q_dtype_code, 0.0f);
                fire_store_elem(s_and_ds, row_base + (unsigned long long)kv_idx, scores_dtype_code, 0.0f);
            }
            __syncthreads();
            continue;
        }

        unsigned int q_idx = query_start + (unsigned int)(row % (unsigned long long)seq_q);
        unsigned long long tmp = row / (unsigned long long)seq_q;
        unsigned int h = (unsigned int)(tmp % (unsigned long long)num_heads);
        unsigned int b = (unsigned int)(tmp / (unsigned long long)num_heads);
        unsigned long long bias_row_base = (has_bias != 0)
            ? (bias_off
                + (unsigned long long)b * bias_b_stride
                + (unsigned long long)h * bias_h_stride
                + (unsigned long long)q_idx * bias_q_stride)
            : 0ULL;

        for (unsigned long long tile = 0; tile < seq_k; tile += 256ULL) {
            unsigned int kv_idx = (unsigned int)(tile + tid);
            float p = 0.0f;
            float ds = 0.0f;
            if (kv_idx < seq_k && fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size) != 0) {
                int ok = 1;
                float bv = 0.0f;
                if (has_bias != 0) {
                    bv = fire_load_elem(
                        bias,
                        bias_row_base + (unsigned long long)kv_idx * bias_k_stride,
                        bias_dtype_code
                    );
                    if (isinf(bv) && bv < 0.0f) {
                        ok = 0;
                    }
                }
                if (ok != 0) {
                    float sc = fire_load_elem(s_and_ds, row_base + (unsigned long long)kv_idx, scores_dtype_code) + bv;
                    if (!(isinf(sc) && sc < 0.0f)) {
                        float dp = fire_load_elem(dp_in, row_base + (unsigned long long)kv_idx, scores_dtype_code);
                        p = expf(sc - lse_q);
                        ds = p * (dp - delta);
                    }
                }
            }
            // Only tile zero can overwrite dP in its own tile. Every later
            // packed write lands in a previous tile, so fence all reads first.
            if (pack) __syncthreads();
            if (kv_idx >= seq_k) continue;
            fire_store_elem(p_out, p_base + kv_idx, q_dtype_code, p);
            fire_store_elem(s_and_ds, row_base + (unsigned long long)kv_idx, scores_dtype_code, ds);
        }
        __syncthreads();
    }
}
"#
);

/// Standalone NVRTC asynchronous warp-shuffle extended cross-entropy backward kernel
/// (`fire_cuda_ce_ext_bwd_p3`) reading `*valid_count_ptr` directly on device with zero host sync.
pub const CUDA_P3_CE_EXT_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_p3_ce_max_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return (b > a) ? b : a;
}

extern "C" __global__ void fire_cuda_ce_ext_bwd_p3(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ logits,
    const unsigned char* __restrict__ targets,
    const unsigned long long* __restrict__ valid_count_ptr,
    unsigned char* __restrict__ grad_logits,
    unsigned long long go_off,
    unsigned long long l_off,
    unsigned long long t_off,
    unsigned long long rows,
    unsigned long long vocab,
    long long ignore_index,
    float label_smoothing,
    float ext_scale,
    unsigned int red_mode,
    int idx_is_i64,
    int dtype_code
) {
    __shared__ float s_buf[8];
    __shared__ float s_sum[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned long long valid_count =
        (red_mode == 1u && valid_count_ptr != 0) ? valid_count_ptr[0] : 1ULL;

    for (unsigned long long r = (unsigned long long)blockIdx.x;
         r < rows;
         r += (unsigned long long)gridDim.x) {
        long long target = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + r]
            : (long long)(((const int*)targets)[t_off + r]);

        unsigned long long out_base = r * vocab;
        if (target == ignore_index
            || target < 0LL
            || (unsigned long long)target >= vocab
            || (red_mode == 1u && valid_count == 0ULL)) {
            for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
                fire_store_elem(grad_logits, out_base + c, dtype_code, 0.0f);
            }
            __syncthreads();
            continue;
        }

        unsigned long long in_base = l_off + r * vocab;

        // Pass 1: warp-shuffle row max with NaN propagation.
        float local_max = __uint_as_float(0xFF800000u);
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, in_base + c, dtype_code);
            local_max = fire_p3_ce_max_nan(local_max, v);
        }
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fire_p3_ce_max_nan(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
        }
        if (lane == 0u) {
            s_buf[warp_id] = local_max;
        }
        __syncthreads();
        if (warp_id == 0u) {
            float wm = (lane < 8u) ? s_buf[lane] : __uint_as_float(0xFF800000u);
            for (int off = 4; off > 0; off >>= 1) {
                wm = fire_p3_ce_max_nan(wm, __shfl_down_sync(0xffffffffu, wm, off));
            }
            if (lane == 0u) {
                s_buf[0] = wm;
            }
        }
        __syncthreads();
        float row_max = s_buf[0];

        // Pass 2: warp-shuffle sum_exp.
        float local_sum = 0.0f;
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, in_base + c, dtype_code);
            local_sum += expf(v - row_max);
        }
        for (int off = 16; off > 0; off >>= 1) {
            local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
        }
        if (lane == 0u) {
            s_sum[warp_id] = local_sum;
        }
        __syncthreads();
        if (warp_id == 0u) {
            float ws = (lane < 8u) ? s_sum[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                ws += __shfl_down_sync(0xffffffffu, ws, off);
            }
            if (lane == 0u) {
                s_sum[0] = ws;
            }
        }
        __syncthreads();
        float sum_exp = s_sum[0];

        float row_scale = 0.0f;
        if (red_mode == 0u) {
            row_scale = fire_load_elem(grad_out, go_off + r, dtype_code) * ext_scale;
        } else if (red_mode == 1u) {
            row_scale = (fire_load_elem(grad_out, go_off, dtype_code) / (float)valid_count) * ext_scale;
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

/// Returns Wave 2/3 (`P2`/`P3`) standalone NVRTC `(entry_name, source)` pairs (not added to
/// `cuda_full_kernel_catalog()` so the 80-kernel catalog invariant remains unchanged).
pub fn p2_cuda_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "fire_cuda_strided_to_dense_p2",
            CUDA_P2_STRIDED_TO_DENSE_SRC,
        ),
        ("fire_cuda_cast_strided_p2", CUDA_P2_CAST_STRIDED_SRC),
        ("fire_cuda_pack_head128", CUDA_P2_STRIDED_TO_DENSE_SRC),
        ("fire_cuda_attn_softmax512", CUDA_P3_ATTN_SOFTMAX_FWD_SRC),
        (
            "fire_cuda_compare_broadcast_p2",
            CUDA_P2_COMPARE_BROADCAST_SRC,
        ),
        ("fire_cuda_compare_scalar_p2", CUDA_P2_COMPARE_SCALAR_SRC),
        ("fire_cuda_logical_unary_p2", CUDA_P2_LOGICAL_UNARY_SRC),
        ("fire_cuda_logical_binary_p2", CUDA_P2_LOGICAL_BINARY_SRC),
        ("fire_cuda_float_pred_p2", CUDA_P2_FLOAT_PRED_SRC),
        ("fire_cuda_where_broadcast_p2", CUDA_P2_WHERE_BROADCAST_SRC),
        (
            "fire_cuda_masked_fill_strided_p2",
            CUDA_P2_MASKED_FILL_STRIDED_SRC,
        ),
        ("fire_cuda_arange_p2", CUDA_P2_ARANGE_SRC),
        ("fire_cuda_reduce_axis_block_p2", CUDA_P2_REDUCE_BLOCK_SRC),
        (
            "fire_cuda_reduce_sum_squares_strided_p2",
            CUDA_P2_REDUCE_SUM_SQUARES_STRIDED_SRC,
        ),
        ("fire_cuda_reduce_stage1_p2", CUDA_P2_REDUCE_STAGE1_SRC),
        ("fire_cuda_flash_attn_fwd_p2", CUDA_P2_FLASH_ATTN_FWD_SRC),
        (
            "fire_cuda_flash_attn_bwd_prep_p2",
            CUDA_P2_FLASH_ATTN_BWD_PREP_SRC,
        ),
        (
            "fire_cuda_flash_attn_bwd_dkv_p2",
            CUDA_P2_FLASH_ATTN_BWD_DKV_SRC,
        ),
        (
            "fire_cuda_flash_attn_bwd_dq_p2",
            CUDA_P2_FLASH_ATTN_BWD_DQ_SRC,
        ),
        (
            "fire_cuda_attn_softmax_fwd_p3",
            CUDA_P3_ATTN_SOFTMAX_FWD_SRC,
        ),
        (
            "fire_cuda_attn_softmax_bwd_p3",
            CUDA_P3_ATTN_SOFTMAX_BWD_SRC,
        ),
        ("fire_cuda_ce_ext_bwd_p3", CUDA_P3_CE_EXT_BWD_SRC),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn assert_balanced_delimiters(entry: &str, src: &str) {
        let mut stack: Vec<char> = Vec::new();
        let mut in_string = false;
        let mut escape = false;
        let mut chars = src.chars().peekable();
        while let Some(ch) = chars.next() {
            if in_string {
                if escape {
                    escape = false;
                } else if ch == '\\' {
                    escape = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            if ch == '"' {
                in_string = true;
                continue;
            }
            if ch == '/' && chars.peek() == Some(&'/') {
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
                continue;
            }
            match ch {
                '{' | '(' | '[' => stack.push(ch),
                '}' | ')' | ']' => {
                    let expected = match ch {
                        '}' => '{',
                        ')' => '(',
                        ']' => '[',
                        _ => unreachable!(),
                    };
                    assert_eq!(
                        stack.pop(),
                        Some(expected),
                        "unbalanced delimiter '{ch}' in P2 CUDA kernel '{entry}'"
                    );
                }
                _ => {}
            }
        }
        assert!(
            !in_string,
            "unterminated string literal in P2 CUDA kernel '{entry}'"
        );
        assert!(
            stack.is_empty(),
            "unclosed delimiter(s) {stack:?} in P2 CUDA kernel '{entry}'"
        );
    }

    #[test]
    fn p2_cuda_catalog_has_22_unique_standalone_balanced_kernels() {
        let cat = p2_cuda_kernel_catalog();
        assert_eq!(cat.len(), 22);
        let mut seen = HashSet::new();
        for &(entry, src) in &cat {
            assert!(seen.insert(entry), "duplicate P2 kernel '{entry}'");
            assert!(
                !src.contains("#include"),
                "P2 CUDA kernel '{entry}' must have zero #include directives"
            );
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "P2 CUDA kernel '{entry}' missing expected signature '{sig}'"
            );
            assert_balanced_delimiters(entry, src);
        }
    }
}
