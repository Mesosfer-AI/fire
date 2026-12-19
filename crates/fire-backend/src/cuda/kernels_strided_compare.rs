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
use crate::cuda::kernels_moe_dtype17::{
    cuda_wave13_dtype17_helpers_str, cuda_wave13_float_helpers_str,
};
use crate::cuda::kernels_nanochat::{
    cuda_broadcast2_meta_str, cuda_broadcast3_meta_str, cuda_strided1_meta_str,
};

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

// 1. By-Value `rank <= 8` Strided-to-Dense Copy & Strided 17-DType Cast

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

// 2. Zero-Fallback Comparisons, Logical Ops, Predicates, Where, MaskedFill, Arange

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

// 3. Parallel Warp-Shuffle Block & Two-Stage Multi-Block Axis Reductions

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
