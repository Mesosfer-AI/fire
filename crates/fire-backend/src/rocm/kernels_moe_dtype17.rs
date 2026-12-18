//! Standalone HIPRTC ROCm C++ kernels for MoE grouped matmul, Kronecker product,
//! Lp renorm, hardshrink, and 17-dtype cast/copy/integer/compare/reduce/where/gather ops.

use fire_types::DType;

use crate::rocm::kernels::hip_dtype_header_str;
use crate::rocm::kernels_spatial_bwd::{
    hip_wave13_float_helpers_str, HIP_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC,
    HIP_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC, HIP_WAVE13_COL2IM_FOLD2D_SRC,
    HIP_WAVE13_CONV3D_BWD_BIAS_SRC, HIP_WAVE13_CONV3D_BWD_INPUT_SRC,
    HIP_WAVE13_CONV3D_BWD_WEIGHT_SRC, HIP_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC,
    HIP_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC, HIP_WAVE13_IM2COL_UNFOLD2D_SRC,
};

/// Maps any of the 17 Fire [`DType`] variants to its canonical `#[repr(u8)]` code (`0..=16`).
#[inline]
pub const fn wave13_dtype17_code(dtype: DType) -> i32 {
    dtype.to_u8() as i32
}

/// Shared Wave 13 HIP device 17-dtype helpers keyed by exact `DType::to_u8()` discriminants:
/// `0=F32, 1=F16, 2=BF16, 3=I32, 4=I8, 5=U8, 6=Bool, 7=I64, 8=F64, 9=F8E4M3Fn, 10=F8E5M2,
///  11=Complex64, 12=Complex128, 13=I16, 14=U16, 15=U32, 16=U64`.
macro_rules! hip_wave13_dtype17_helpers_str {
    () => {
        r#"
__device__ __forceinline__ int fire_dt17_is_float(int dt) {
    return (dt == 0 || dt == 1 || dt == 2 || dt == 8 || dt == 9 || dt == 10) ? 1 : 0;
}

__device__ __forceinline__ int fire_dt17_is_complex(int dt) {
    return (dt == 11 || dt == 12) ? 1 : 0;
}

__device__ __forceinline__ int fire_dt17_is_unsigned_int(int dt) {
    return (dt == 5 || dt == 14 || dt == 15 || dt == 16) ? 1 : 0;
}

__device__ __forceinline__ double fire_dt17_load_real_f64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt
) {
    switch (dt) {
        case 0: return (double)(((const float*)buf)[idx]);
        case 1: return (double)fire_f16_to_f32(((const unsigned short*)buf)[idx]);
        case 2: return (double)fire_bf16_to_f32(((const unsigned short*)buf)[idx]);
        case 3: return (double)(((const int*)buf)[idx]);
        case 4: return (double)(((const signed char*)buf)[idx]);
        case 5: return (double)buf[idx];
        case 6: return (buf[idx] != 0u) ? 1.0 : 0.0;
        case 7: return (double)(((const long long*)buf)[idx]);
        case 8: return ((const double*)buf)[idx];
        case 9: return (double)fire_f8e4m3fn_to_f32(buf[idx]);
        case 10: return (double)fire_f8e5m2_to_f32(buf[idx]);
        case 11: return (double)(((const float*)buf)[idx * 2ULL]);
        case 12: return ((const double*)buf)[idx * 2ULL];
        case 13: return (double)(((const short*)buf)[idx]);
        case 14: return (double)(((const unsigned short*)buf)[idx]);
        case 15: return (double)(((const unsigned int*)buf)[idx]);
        case 16: return (double)(((const unsigned long long*)buf)[idx]);
        default: return 0.0;
    }
}

__device__ __forceinline__ double fire_dt17_load_imag_f64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt
) {
    if (dt == 11) return (double)(((const float*)buf)[idx * 2ULL + 1ULL]);
    if (dt == 12) return ((const double*)buf)[idx * 2ULL + 1ULL];
    return 0.0;
}

__device__ __forceinline__ int fire_dt17_isnan_f64(double d) {
    union { unsigned long long i; double f; } x;
    x.f = d;
    return (x.i & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
}

__device__ __forceinline__ long long fire_dt17_f64_to_i64_sat(double v) {
    if (fire_dt17_isnan_f64(v) != 0) return 0LL;
    if (v <= -9223372036854775808.0) return (-9223372036854775807LL - 1LL);
    if (v >= 9223372036854775808.0) return 9223372036854775807LL;
    return (long long)v;
}

__device__ __forceinline__ unsigned long long fire_dt17_f64_to_u64_sat(double v) {
    if (fire_dt17_isnan_f64(v) != 0 || v <= 0.0) return 0ULL;
    if (v >= 18446744073709551616.0) return 18446744073709551615ULL;
    return (unsigned long long)v;
}

__device__ __forceinline__ long long fire_dt17_load_i64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt
) {
    switch (dt) {
        case 3: return (long long)(((const int*)buf)[idx]);
        case 4: return (long long)(((const signed char*)buf)[idx]);
        case 5: return (long long)buf[idx];
        case 6: return (buf[idx] != 0u) ? 1LL : 0LL;
        case 7: return ((const long long*)buf)[idx];
        case 13: return (long long)(((const short*)buf)[idx]);
        case 14: return (long long)(((const unsigned short*)buf)[idx]);
        case 15: return (long long)(((const unsigned int*)buf)[idx]);
        case 16: return (long long)(((const unsigned long long*)buf)[idx]);
        default: return fire_dt17_f64_to_i64_sat(fire_dt17_load_real_f64(buf, idx, dt));
    }
}

__device__ __forceinline__ unsigned long long fire_dt17_load_u64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt
) {
    switch (dt) {
        case 3: return (unsigned long long)(long long)(((const int*)buf)[idx]);
        case 4: return (unsigned long long)(long long)(((const signed char*)buf)[idx]);
        case 5: return (unsigned long long)buf[idx];
        case 6: return (buf[idx] != 0u) ? 1ULL : 0ULL;
        case 7: return (unsigned long long)(((const long long*)buf)[idx]);
        case 13: return (unsigned long long)(long long)(((const short*)buf)[idx]);
        case 14: return (unsigned long long)(((const unsigned short*)buf)[idx]);
        case 15: return (unsigned long long)(((const unsigned int*)buf)[idx]);
        case 16: return ((const unsigned long long*)buf)[idx];
        default: return fire_dt17_f64_to_u64_sat(fire_dt17_load_real_f64(buf, idx, dt));
    }
}

__device__ __forceinline__ void fire_dt17_store_from_f64(
    unsigned char* buf,
    unsigned long long idx,
    int dt,
    double re,
    double im
) {
    switch (dt) {
        case 0: ((float*)buf)[idx] = (float)re; break;
        case 1: ((unsigned short*)buf)[idx] = fire_f32_to_f16((float)re); break;
        case 2: ((unsigned short*)buf)[idx] = fire_f32_to_bf16((float)re); break;
        case 3: {
            long long iv = fire_dt17_f64_to_i64_sat(re);
            if (iv < -2147483648LL) iv = -2147483648LL;
            if (iv > 2147483647LL) iv = 2147483647LL;
            ((int*)buf)[idx] = (int)iv;
            break;
        }
        case 4: {
            long long iv = fire_dt17_f64_to_i64_sat(re);
            if (iv < -128LL) iv = -128LL;
            if (iv > 127LL) iv = 127LL;
            ((signed char*)buf)[idx] = (signed char)iv;
            break;
        }
        case 5: {
            unsigned long long uv = fire_dt17_f64_to_u64_sat(re);
            if (uv > 255ULL) uv = 255ULL;
            buf[idx] = (unsigned char)uv;
            break;
        }
        case 6: buf[idx] = (re != 0.0 || im != 0.0) ? (unsigned char)1u : (unsigned char)0u; break;
        case 7: ((long long*)buf)[idx] = fire_dt17_f64_to_i64_sat(re); break;
        case 8: ((double*)buf)[idx] = re; break;
        case 9: buf[idx] = fire_f32_to_f8e4m3fn((float)re); break;
        case 10: buf[idx] = fire_f32_to_f8e5m2((float)re); break;
        case 11:
            ((float*)buf)[idx * 2ULL] = (float)re;
            ((float*)buf)[idx * 2ULL + 1ULL] = (float)im;
            break;
        case 12:
            ((double*)buf)[idx * 2ULL] = re;
            ((double*)buf)[idx * 2ULL + 1ULL] = im;
            break;
        case 13: {
            long long iv = fire_dt17_f64_to_i64_sat(re);
            if (iv < -32768LL) iv = -32768LL;
            if (iv > 32767LL) iv = 32767LL;
            ((short*)buf)[idx] = (short)iv;
            break;
        }
        case 14: {
            unsigned long long uv = fire_dt17_f64_to_u64_sat(re);
            if (uv > 65535ULL) uv = 65535ULL;
            ((unsigned short*)buf)[idx] = (unsigned short)uv;
            break;
        }
        case 15: {
            unsigned long long uv = fire_dt17_f64_to_u64_sat(re);
            if (uv > 4294967295ULL) uv = 4294967295ULL;
            ((unsigned int*)buf)[idx] = (unsigned int)uv;
            break;
        }
        case 16: ((unsigned long long*)buf)[idx] = fire_dt17_f64_to_u64_sat(re); break;
        default: break;
    }
}

__device__ __forceinline__ void fire_dt17_store_from_i64(
    unsigned char* buf,
    unsigned long long idx,
    int dt,
    long long v
) {
    switch (dt) {
        case 0: ((float*)buf)[idx] = (float)v; break;
        case 1: ((unsigned short*)buf)[idx] = fire_f32_to_f16((float)v); break;
        case 2: ((unsigned short*)buf)[idx] = fire_f32_to_bf16((float)v); break;
        case 3: ((int*)buf)[idx] = (int)v; break;
        case 4: ((signed char*)buf)[idx] = (signed char)v; break;
        case 5: buf[idx] = (unsigned char)v; break;
        case 6: buf[idx] = (v != 0LL) ? (unsigned char)1u : (unsigned char)0u; break;
        case 7: ((long long*)buf)[idx] = v; break;
        case 8: ((double*)buf)[idx] = (double)v; break;
        case 9: buf[idx] = fire_f32_to_f8e4m3fn((float)v); break;
        case 10: buf[idx] = fire_f32_to_f8e5m2((float)v); break;
        case 11:
            ((float*)buf)[idx * 2ULL] = (float)v;
            ((float*)buf)[idx * 2ULL + 1ULL] = 0.0f;
            break;
        case 12:
            ((double*)buf)[idx * 2ULL] = (double)v;
            ((double*)buf)[idx * 2ULL + 1ULL] = 0.0;
            break;
        case 13: ((short*)buf)[idx] = (short)v; break;
        case 14: ((unsigned short*)buf)[idx] = (unsigned short)v; break;
        case 15: ((unsigned int*)buf)[idx] = (unsigned int)v; break;
        case 16: ((unsigned long long*)buf)[idx] = (unsigned long long)v; break;
        default: break;
    }
}

__device__ __forceinline__ void fire_dt17_store_from_u64(
    unsigned char* buf,
    unsigned long long idx,
    int dt,
    unsigned long long v
) {
    switch (dt) {
        case 0: ((float*)buf)[idx] = (float)v; break;
        case 1: ((unsigned short*)buf)[idx] = fire_f32_to_f16((float)v); break;
        case 2: ((unsigned short*)buf)[idx] = fire_f32_to_bf16((float)v); break;
        case 3: ((int*)buf)[idx] = (int)v; break;
        case 4: ((signed char*)buf)[idx] = (signed char)v; break;
        case 5: buf[idx] = (unsigned char)v; break;
        case 6: buf[idx] = (v != 0ULL) ? (unsigned char)1u : (unsigned char)0u; break;
        case 7: ((long long*)buf)[idx] = (long long)v; break;
        case 8: ((double*)buf)[idx] = (double)v; break;
        case 9: buf[idx] = fire_f32_to_f8e4m3fn((float)v); break;
        case 10: buf[idx] = fire_f32_to_f8e5m2((float)v); break;
        case 11:
            ((float*)buf)[idx * 2ULL] = (float)v;
            ((float*)buf)[idx * 2ULL + 1ULL] = 0.0f;
            break;
        case 12:
            ((double*)buf)[idx * 2ULL] = (double)v;
            ((double*)buf)[idx * 2ULL + 1ULL] = 0.0;
            break;
        case 13: ((short*)buf)[idx] = (short)v; break;
        case 14: ((unsigned short*)buf)[idx] = (unsigned short)v; break;
        case 15: ((unsigned int*)buf)[idx] = (unsigned int)v; break;
        case 16: ((unsigned long long*)buf)[idx] = v; break;
        default: break;
    }
}
"#
    };
}

// 10. Grouped MatMul (`grouped_mm_kernel`) + Bundled Backward Kernels

/// 10. Unified batched-3D and ragged-2D grouped GEMM (`grouped_mm_kernel`) with optional per-group
///     or per-row/col scaling and bias, plus bundled backward kernels (`grouped_mm_bwd_a_kernel`,
///     `grouped_mm_bwd_b_kernel`, `grouped_mm_bwd_bias_kernel`).
pub const HIP_WAVE13_GROUPED_MM_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
__device__ __forceinline__ unsigned int fire_w13_find_group_i32(
    const int* offs,
    unsigned int num_groups,
    unsigned long long pos
) {
    unsigned int lo = 0u;
    unsigned int hi = num_groups;
    while (lo < hi) {
        unsigned int mid = lo + ((hi - lo) >> 1u);
        if ((long long)pos < (long long)offs[mid]) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

extern "C" __global__ void grouped_mm_kernel(
    const unsigned char* __restrict__ mat_a,
    const unsigned char* __restrict__ mat_b,
    const int* __restrict__ offs,
    const unsigned char* __restrict__ scale_a,
    const unsigned char* __restrict__ scale_b,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long a_offset,
    unsigned long long b_offset,
    unsigned long long sa_offset,
    unsigned long long sb_offset,
    unsigned long long bias_offset,
    unsigned long long sa_g_stride,
    unsigned long long sa_a_stride,
    unsigned long long sb_g_stride,
    unsigned long long sb_a_stride,
    unsigned long long bias_g_stride,
    unsigned long long bias_n_stride,
    unsigned int num_groups,
    unsigned long long dim_m,
    unsigned long long dim_k,
    unsigned long long dim_n,
    int mode_code,
    int has_scales,
    int has_bias,
    int a_dtype,
    int b_dtype,
    int sa_dtype,
    int sb_dtype,
    int bias_dtype,
    int out_dtype
) {
    // mode_code:
    //   0 = Batched3d3d: [G, M, K] @ [G, K, N] -> [G, M, N]
    //   1 = Ragged2d3d:  [TotalM, K] @ [G, K, N] -> [TotalM, N] (dim_m = TotalM)
    //   2 = Ragged3d2d:  [G, M, K] @ [K, TotalN] -> [M, TotalN] (dim_n = TotalN)
    //   3 = Ragged2d2d:  [M, TotalK] @ [TotalK, N] -> [G, M, N] (dim_k = TotalK)
    unsigned long long total_out = (mode_code == 0 || mode_code == 3)
        ? ((unsigned long long)num_groups * dim_m * dim_n)
        : (dim_m * dim_n);
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_out) return;

    unsigned int g = 0u;
    unsigned long long r = 0ULL;
    unsigned long long c = 0ULL;
    double acc = 0.0;

    if (mode_code == 0) {
        c = gid % dim_n;
        unsigned long long t = gid / dim_n;
        r = t % dim_m;
        g = (unsigned int)(t / dim_m);
        unsigned long long a_base = a_offset + ((unsigned long long)g * dim_m + r) * dim_k;
        unsigned long long b_base = b_offset + (unsigned long long)g * dim_k * dim_n;
        for (unsigned long long p = 0ULL; p < dim_k; ++p) {
            acc += fire_w13_load_f64(mat_a, a_base + p, a_dtype)
                * fire_w13_load_f64(mat_b, b_base + p * dim_n + c, b_dtype);
        }
    } else if (mode_code == 1) {
        r = gid / dim_n;
        c = gid % dim_n;
        g = fire_w13_find_group_i32(offs, num_groups, r);
        if (g >= num_groups) {
            fire_w13_store_f64(out, gid, out_dtype, 0.0);
            return;
        }
        unsigned long long a_base = a_offset + r * dim_k;
        unsigned long long b_base = b_offset + (unsigned long long)g * dim_k * dim_n;
        for (unsigned long long p = 0ULL; p < dim_k; ++p) {
            acc += fire_w13_load_f64(mat_a, a_base + p, a_dtype)
                * fire_w13_load_f64(mat_b, b_base + p * dim_n + c, b_dtype);
        }
    } else if (mode_code == 2) {
        r = gid / dim_n;
        c = gid % dim_n;
        g = fire_w13_find_group_i32(offs, num_groups, c);
        if (g >= num_groups) {
            fire_w13_store_f64(out, gid, out_dtype, 0.0);
            return;
        }
        unsigned long long a_base = a_offset + ((unsigned long long)g * dim_m + r) * dim_k;
        for (unsigned long long p = 0ULL; p < dim_k; ++p) {
            acc += fire_w13_load_f64(mat_a, a_base + p, a_dtype)
                * fire_w13_load_f64(mat_b, b_offset + p * dim_n + c, b_dtype);
        }
    } else {
        c = gid % dim_n;
        unsigned long long t = gid / dim_n;
        r = t % dim_m;
        g = (unsigned int)(t / dim_m);
        unsigned long long k_start = (g == 0u) ? 0ULL : (unsigned long long)offs[g - 1u];
        unsigned long long k_end = (unsigned long long)offs[g];
        unsigned long long a_base = a_offset + r * dim_k;
        for (unsigned long long p = k_start; p < k_end; ++p) {
            acc += fire_w13_load_f64(mat_a, a_base + p, a_dtype)
                * fire_w13_load_f64(mat_b, b_offset + p * dim_n + c, b_dtype);
        }
    }

    if (has_scales != 0) {
        double sa = fire_w13_load_f64(
            scale_a,
            sa_offset + (unsigned long long)g * sa_g_stride + r * sa_a_stride,
            sa_dtype
        );
        double sb = fire_w13_load_f64(
            scale_b,
            sb_offset + (unsigned long long)g * sb_g_stride + c * sb_a_stride,
            sb_dtype
        );
        acc *= (sa * sb);
    }
    if (has_bias != 0) {
        acc += fire_w13_load_f64(
            bias,
            bias_offset + (unsigned long long)g * bias_g_stride + c * bias_n_stride,
            bias_dtype
        );
    }
    fire_w13_store_f64(out, gid, out_dtype, acc);
}

extern "C" __global__ void grouped_mm_bwd_a_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ mat_b,
    const int* __restrict__ offs,
    unsigned char* __restrict__ grad_a,
    unsigned long long go_offset,
    unsigned long long b_offset,
    unsigned int num_groups,
    unsigned long long dim_m,
    unsigned long long dim_k,
    unsigned long long dim_n,
    int mode_code,
    int go_dtype,
    int b_dtype,
    int a_dtype
) {
    unsigned long long total = (mode_code == 0 || mode_code == 2)
        ? ((unsigned long long)num_groups * dim_m * dim_k)
        : (dim_m * dim_k);
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    double acc = 0.0;
    if (mode_code == 0) {
        unsigned long long p = gid % dim_k;
        unsigned long long t = gid / dim_k;
        unsigned long long r = t % dim_m;
        unsigned int g = (unsigned int)(t / dim_m);
        unsigned long long go_row = go_offset + ((unsigned long long)g * dim_m + r) * dim_n;
        unsigned long long b_row = b_offset + ((unsigned long long)g * dim_k + p) * dim_n;
        for (unsigned long long j = 0ULL; j < dim_n; ++j) {
            acc += fire_w13_load_f64(grad_out, go_row + j, go_dtype)
                * fire_w13_load_f64(mat_b, b_row + j, b_dtype);
        }
    } else if (mode_code == 1) {
        unsigned long long r = gid / dim_k;
        unsigned long long p = gid % dim_k;
        unsigned int g = fire_w13_find_group_i32(offs, num_groups, r);
        if (g < num_groups) {
            unsigned long long go_row = go_offset + r * dim_n;
            unsigned long long b_row = b_offset + ((unsigned long long)g * dim_k + p) * dim_n;
            for (unsigned long long j = 0ULL; j < dim_n; ++j) {
                acc += fire_w13_load_f64(grad_out, go_row + j, go_dtype)
                    * fire_w13_load_f64(mat_b, b_row + j, b_dtype);
            }
        }
    } else if (mode_code == 2) {
        unsigned long long p = gid % dim_k;
        unsigned long long t = gid / dim_k;
        unsigned long long r = t % dim_m;
        unsigned int g = (unsigned int)(t / dim_m);
        unsigned long long c_start = (g == 0u) ? 0ULL : (unsigned long long)offs[g - 1u];
        unsigned long long c_end = (unsigned long long)offs[g];
        unsigned long long go_row = go_offset + r * dim_n;
        unsigned long long b_row = b_offset + p * dim_n;
        for (unsigned long long c = c_start; c < c_end; ++c) {
            acc += fire_w13_load_f64(grad_out, go_row + c, go_dtype)
                * fire_w13_load_f64(mat_b, b_row + c, b_dtype);
        }
    } else {
        unsigned long long r = gid / dim_k;
        unsigned long long p = gid % dim_k;
        unsigned int g = fire_w13_find_group_i32(offs, num_groups, p);
        if (g < num_groups) {
            unsigned long long go_row = go_offset + ((unsigned long long)g * dim_m + r) * dim_n;
            unsigned long long b_row = b_offset + p * dim_n;
            for (unsigned long long j = 0ULL; j < dim_n; ++j) {
                acc += fire_w13_load_f64(grad_out, go_row + j, go_dtype)
                    * fire_w13_load_f64(mat_b, b_row + j, b_dtype);
            }
        }
    }
    fire_w13_store_f64(grad_a, gid, a_dtype, acc);
}

extern "C" __global__ void grouped_mm_bwd_b_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ mat_a,
    const int* __restrict__ offs,
    unsigned char* __restrict__ grad_b,
    unsigned long long go_offset,
    unsigned long long a_offset,
    unsigned int num_groups,
    unsigned long long dim_m,
    unsigned long long dim_k,
    unsigned long long dim_n,
    int mode_code,
    int go_dtype,
    int a_dtype,
    int b_dtype
) {
    unsigned long long total = (mode_code == 0 || mode_code == 1)
        ? ((unsigned long long)num_groups * dim_k * dim_n)
        : (dim_k * dim_n);
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    double acc = 0.0;
    if (mode_code == 0) {
        unsigned long long kn = dim_k * dim_n;
        unsigned int g = (unsigned int)(gid / kn);
        unsigned long long rem = gid % kn;
        unsigned long long p = rem / dim_n;
        unsigned long long c = rem % dim_n;
        for (unsigned long long r = 0ULL; r < dim_m; ++r) {
            acc += fire_w13_load_f64(mat_a, a_offset + ((unsigned long long)g * dim_m + r) * dim_k + p, a_dtype)
                * fire_w13_load_f64(grad_out, go_offset + ((unsigned long long)g * dim_m + r) * dim_n + c, go_dtype);
        }
    } else if (mode_code == 1) {
        unsigned long long kn = dim_k * dim_n;
        unsigned int g = (unsigned int)(gid / kn);
        unsigned long long rem = gid % kn;
        unsigned long long p = rem / dim_n;
        unsigned long long c = rem % dim_n;
        unsigned long long r_start = (g == 0u) ? 0ULL : (unsigned long long)offs[g - 1u];
        unsigned long long r_end = (unsigned long long)offs[g];
        for (unsigned long long r = r_start; r < r_end; ++r) {
            acc += fire_w13_load_f64(mat_a, a_offset + r * dim_k + p, a_dtype)
                * fire_w13_load_f64(grad_out, go_offset + r * dim_n + c, go_dtype);
        }
    } else if (mode_code == 2) {
        unsigned long long p = gid / dim_n;
        unsigned long long c = gid % dim_n;
        unsigned int g = fire_w13_find_group_i32(offs, num_groups, c);
        if (g < num_groups) {
            for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                acc += fire_w13_load_f64(mat_a, a_offset + ((unsigned long long)g * dim_m + r) * dim_k + p, a_dtype)
                    * fire_w13_load_f64(grad_out, go_offset + r * dim_n + c, go_dtype);
            }
        }
    } else {
        unsigned long long p = gid / dim_n;
        unsigned long long c = gid % dim_n;
        unsigned int g = fire_w13_find_group_i32(offs, num_groups, p);
        if (g < num_groups) {
            for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                acc += fire_w13_load_f64(mat_a, a_offset + r * dim_k + p, a_dtype)
                    * fire_w13_load_f64(grad_out, go_offset + ((unsigned long long)g * dim_m + r) * dim_n + c, go_dtype);
            }
        }
    }
    fire_w13_store_f64(grad_b, gid, b_dtype, acc);
}

extern "C" __global__ void grouped_mm_bwd_bias_kernel(
    const unsigned char* __restrict__ grad_out,
    const int* __restrict__ offs,
    unsigned char* __restrict__ grad_bias,
    unsigned long long go_offset,
    unsigned int num_groups,
    unsigned long long dim_m,
    unsigned long long dim_n,
    int mode_code,
    int dtype_code
) {
    unsigned long long total = (mode_code == 2)
        ? dim_n
        : ((unsigned long long)num_groups * dim_n);
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    double acc = 0.0;
    if (mode_code == 0 || mode_code == 3) {
        unsigned int g = (unsigned int)(gid / dim_n);
        unsigned long long c = gid % dim_n;
        for (unsigned long long r = 0ULL; r < dim_m; ++r) {
            acc += fire_w13_load_f64(
                grad_out,
                go_offset + ((unsigned long long)g * dim_m + r) * dim_n + c,
                dtype_code
            );
        }
    } else if (mode_code == 1) {
        unsigned int g = (unsigned int)(gid / dim_n);
        unsigned long long c = gid % dim_n;
        unsigned long long r_start = (g == 0u) ? 0ULL : (unsigned long long)offs[g - 1u];
        unsigned long long r_end = (unsigned long long)offs[g];
        for (unsigned long long r = r_start; r < r_end; ++r) {
            acc += fire_w13_load_f64(grad_out, go_offset + r * dim_n + c, dtype_code);
        }
    } else {
        unsigned long long c = gid;
        if (num_groups > 0u && c < (unsigned long long)offs[num_groups - 1u]) {
            for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                acc += fire_w13_load_f64(grad_out, go_offset + r * dim_n + c, dtype_code);
            }
        }
    }
    fire_w13_store_f64(grad_bias, gid, dtype_code, acc);
}
"#
);

// 11. N-D Kronecker Product (`kron_nd_kernel`)

/// 11. Arbitrary N-D Kronecker product supporting all 17 Fire dtypes (real, int, bool, complex).
pub const HIP_WAVE13_KRON_ND_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_dtype17_helpers_str!(),
    r#"
extern "C" __global__ void kron_nd_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    const unsigned long long* __restrict__ meta,
    unsigned long long a_offset,
    unsigned long long b_offset,
    unsigned long long total,
    unsigned int rank,
    int a_dt,
    int b_dt,
    int out_dt
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    // meta layout: [out_dims(rank), b_dims(rank), a_strides(rank), b_strides(rank)]
    unsigned long long a_pos = a_offset;
    unsigned long long b_pos = b_offset;
    unsigned long long rem = gid;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long od = meta[(unsigned int)d];
        unsigned long long bd = meta[rank + (unsigned int)d];
        unsigned long long as_d = meta[2u * rank + (unsigned int)d];
        unsigned long long bs_d = meta[3u * rank + (unsigned int)d];
        unsigned long long coord = rem % od;
        rem /= od;
        unsigned long long ia = coord / bd;
        unsigned long long ib = coord % bd;
        a_pos += ia * as_d;
        b_pos += ib * bs_d;
    }

    if (fire_dt17_is_complex(out_dt) != 0) {
        double ar = fire_dt17_load_real_f64(a, a_pos, a_dt);
        double ai = fire_dt17_load_imag_f64(a, a_pos, a_dt);
        double br = fire_dt17_load_real_f64(b, b_pos, b_dt);
        double bi = fire_dt17_load_imag_f64(b, b_pos, b_dt);
        fire_dt17_store_from_f64(out, gid, out_dt, ar * br - ai * bi, ar * bi + ai * br);
    } else if (fire_dt17_is_float(out_dt) != 0) {
        double av = fire_dt17_load_real_f64(a, a_pos, a_dt);
        double bv = fire_dt17_load_real_f64(b, b_pos, b_dt);
        fire_dt17_store_from_f64(out, gid, out_dt, av * bv, 0.0);
    } else if (out_dt == 6) {
        long long av = fire_dt17_load_i64(a, a_pos, a_dt);
        long long bv = fire_dt17_load_i64(b, b_pos, b_dt);
        fire_dt17_store_from_i64(out, gid, out_dt, (av != 0LL && bv != 0LL) ? 1LL : 0LL);
    } else if (fire_dt17_is_unsigned_int(out_dt) != 0) {
        unsigned long long av = fire_dt17_load_u64(a, a_pos, a_dt);
        unsigned long long bv = fire_dt17_load_u64(b, b_pos, b_dt);
        fire_dt17_store_from_u64(out, gid, out_dt, av * bv);
    } else {
        long long av = fire_dt17_load_i64(a, a_pos, a_dt);
        long long bv = fire_dt17_load_i64(b, b_pos, b_dt);
        long long prod = (long long)((unsigned long long)av * (unsigned long long)bv);
        fire_dt17_store_from_i64(out, gid, out_dt, prod);
    }
}
"#
);

// 12. Renorm Lp (`renorm_lp_kernel`) + Bundled Backward & Hardshrink Kernels

/// 12. Exact PyTorch-compatible `renorm(x, p, dim, maxnorm)` kernel (`eps = 1e-7`), plus bundled
///     `renorm_lp_bwd_kernel`, `hardshrink_fwd_kernel`, and `hardshrink_bwd_kernel`.
pub const HIP_WAVE13_RENORM_LP_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
__device__ __forceinline__ double fire_w13_sign_f64(double x) {
    if (fire_w13_isnan_f64(x) != 0) return x;
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return 0.0;
}

__device__ __forceinline__ double fire_w13_slice_norm(
    const unsigned char* x,
    unsigned long long x_offset,
    unsigned long long slice_idx,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner,
    double p_val,
    int p_is_inf,
    int dtype_code
) {
    double max_abs = 0.0;
    for (unsigned long long o = 0ULL; o < outer; ++o) {
        unsigned long long base = x_offset + (o * dim_size + slice_idx) * inner;
        for (unsigned long long i = 0ULL; i < inner; ++i) {
            double v = fire_w13_load_f64(x, base + i, dtype_code);
            if (fire_w13_isnan_f64(v) != 0) return v;
            double av = (v < 0.0) ? -v : v;
            if (av > max_abs) max_abs = av;
        }
    }
    if (p_is_inf != 0 || max_abs == 0.0 || fire_w13_isinf_f64(max_abs) != 0) {
        return max_abs;
    }
    double sum_p = 0.0;
    for (unsigned long long o = 0ULL; o < outer; ++o) {
        unsigned long long base = x_offset + (o * dim_size + slice_idx) * inner;
        for (unsigned long long i = 0ULL; i < inner; ++i) {
            double v = fire_w13_load_f64(x, base + i, dtype_code);
            double av = (v < 0.0) ? -v : v;
            if (av > 0.0) {
                sum_p += pow(av / max_abs, p_val);
            }
        }
    }
    return max_abs * pow(sum_p, 1.0 / p_val);
}

extern "C" __global__ void renorm_lp_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner,
    double p_val,
    int p_is_inf,
    double maxnorm,
    int dtype_code
) {
    unsigned long long slice_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slice_idx >= dim_size) return;

    double norm = fire_w13_slice_norm(
        x, x_offset, slice_idx, outer, dim_size, inner, p_val, p_is_inf, dtype_code
    );
    double scale = (norm > maxnorm) ? (maxnorm / (norm + 1.0e-7)) : 1.0;

    for (unsigned long long o = 0ULL; o < outer; ++o) {
        unsigned long long rel_base = (o * dim_size + slice_idx) * inner;
        for (unsigned long long i = 0ULL; i < inner; ++i) {
            double v = fire_w13_load_f64(x, x_offset + rel_base + i, dtype_code);
            fire_w13_store_f64(out, rel_base + i, dtype_code, v * scale);
        }
    }
}

extern "C" __global__ void renorm_lp_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_offset,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner,
    double p_val,
    int p_is_inf,
    double maxnorm,
    int dtype_code
) {
    unsigned long long slice_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slice_idx >= dim_size) return;

    double norm = fire_w13_slice_norm(
        x, x_offset, slice_idx, outer, dim_size, inner, p_val, p_is_inf, dtype_code
    );
    if (!(norm > maxnorm)) {
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long rel_base = (o * dim_size + slice_idx) * inner;
            for (unsigned long long i = 0ULL; i < inner; ++i) {
                double gv = fire_w13_load_f64(grad_out, go_offset + rel_base + i, dtype_code);
                fire_w13_store_f64(grad_x, rel_base + i, dtype_code, gv);
            }
        }
        return;
    }

    double dot = 0.0;
    unsigned long long max_cnt = 0ULL;
    for (unsigned long long o = 0ULL; o < outer; ++o) {
        unsigned long long rel_base = (o * dim_size + slice_idx) * inner;
        for (unsigned long long i = 0ULL; i < inner; ++i) {
            double xv = fire_w13_load_f64(x, x_offset + rel_base + i, dtype_code);
            double gv = fire_w13_load_f64(grad_out, go_offset + rel_base + i, dtype_code);
            dot += gv * xv;
            if (p_is_inf != 0) {
                double av = (xv < 0.0) ? -xv : xv;
                if (av == norm || fire_w13_isnan_f64(xv) != 0) max_cnt += 1ULL;
            }
        }
    }

    double invnorm = 1.0 / (norm + 1.0e-7);
    double scale = maxnorm * invnorm;
    for (unsigned long long o = 0ULL; o < outer; ++o) {
        unsigned long long rel_base = (o * dim_size + slice_idx) * inner;
        for (unsigned long long i = 0ULL; i < inner; ++i) {
            double xv = fire_w13_load_f64(x, x_offset + rel_base + i, dtype_code);
            double gv = fire_w13_load_f64(grad_out, go_offset + rel_base + i, dtype_code);
            double nb = 0.0;
            if (p_val == 1.0) {
                nb = fire_w13_sign_f64(xv) * dot;
            } else if (p_val == 2.0) {
                nb = (norm == 0.0) ? 0.0 : (dot * (xv / norm));
            } else if (p_is_inf != 0) {
                double av = (xv < 0.0) ? -xv : xv;
                if ((av == norm || fire_w13_isnan_f64(xv) != 0) && max_cnt > 0ULL) {
                    nb = fire_w13_sign_f64(xv) * (dot / (double)max_cnt);
                }
            } else if (xv != 0.0 && norm != 0.0) {
                double av = (xv < 0.0) ? -xv : xv;
                nb = fire_w13_sign_f64(xv) * pow(av / norm, p_val - 1.0) * dot;
            }
            double dx = scale * (gv - invnorm * nb);
            fire_w13_store_f64(grad_x, rel_base + i, dtype_code, dx);
        }
    }
}

extern "C" __global__ void hardshrink_fwd_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long n,
    double lambd,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double v = fire_w13_load_f64(x, x_offset + idx, dtype_code);
    double r = (v > lambd || v < -lambd || fire_w13_isnan_f64(v) != 0) ? v : 0.0;
    fire_w13_store_f64(out, idx, dtype_code, r);
}

extern "C" __global__ void hardshrink_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_offset,
    unsigned long long x_offset,
    unsigned long long n,
    double lambd,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double v = fire_w13_load_f64(x, x_offset + idx, dtype_code);
    double gv = fire_w13_load_f64(grad_out, go_offset + idx, dtype_code);
    double r = (v > lambd || v < -lambd || fire_w13_isnan_f64(v) != 0) ? gv : 0.0;
    fire_w13_store_f64(grad_x, idx, dtype_code, r);
}
"#
);

// Auxiliary 17-DType Cast, Contiguous Copy, and Integer/Bitwise/Compare/Indexing Kernels

/// Standalone HIPRTC kernels for 17x17 dtype casting, N-D strided contiguous copy (all 17 dtypes),
/// and native `I8`/`U8`/`I16`/`U16`/`I32`/`U32`/`I64`/`U64`/`Bool` elementwise/reduce/compare/
/// bitwise/indexing dispatch on ROCm.
pub const HIP_WAVE13_DTYPE17_OPS_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_dtype17_helpers_str!(),
    r#"
__device__ __forceinline__ unsigned long long fire_dt17_strided_offset(
    unsigned long long flat,
    unsigned long long base_offset,
    const unsigned long long* meta,
    unsigned int rank
) {
    // meta layout: [dims(rank), strides(rank)]
    unsigned long long pos = base_offset;
    unsigned long long rem = flat;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long dim = meta[(unsigned int)d];
        unsigned long long stride = meta[rank + (unsigned int)d];
        if (dim > 0ULL) {
            unsigned long long coord = rem % dim;
            rem /= dim;
            pos += coord * stride;
        }
    }
    return pos;
}

extern "C" __global__ void fire_hip_cast_dtype17_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    const unsigned long long* __restrict__ meta,
    unsigned long long src_offset,
    unsigned long long n,
    unsigned int rank,
    int is_contiguous,
    int src_dt,
    int dst_dt
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long pos = (is_contiguous != 0)
        ? (src_offset + idx)
        : fire_dt17_strided_offset(idx, src_offset, meta, rank);

    if (fire_dt17_is_complex(src_dt) != 0) {
        double re = fire_dt17_load_real_f64(src, pos, src_dt);
        double im = fire_dt17_load_imag_f64(src, pos, src_dt);
        fire_dt17_store_from_f64(dst, idx, dst_dt, re, im);
    } else if (fire_dt17_is_float(src_dt) != 0) {
        double v = fire_dt17_load_real_f64(src, pos, src_dt);
        fire_dt17_store_from_f64(dst, idx, dst_dt, v, 0.0);
    } else if (fire_dt17_is_unsigned_int(src_dt) != 0) {
        unsigned long long u = fire_dt17_load_u64(src, pos, src_dt);
        fire_dt17_store_from_u64(dst, idx, dst_dt, u);
    } else {
        long long s = fire_dt17_load_i64(src, pos, src_dt);
        fire_dt17_store_from_i64(dst, idx, dst_dt, s);
    }
}

extern "C" __global__ void fire_hip_contiguous_copy17_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    const unsigned long long* __restrict__ meta,
    unsigned long long src_offset,
    unsigned long long n,
    unsigned int rank,
    unsigned int elem_bytes
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned long long pos = fire_dt17_strided_offset(idx, src_offset, meta, rank);
    unsigned long long src_b = pos * (unsigned long long)elem_bytes;
    unsigned long long dst_b = idx * (unsigned long long)elem_bytes;
    for (unsigned int k = 0u; k < elem_bytes; ++k) {
        dst[dst_b + k] = src[src_b + k];
    }
}

extern "C" __global__ void fire_hip_int_unary17_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long n,
    unsigned int op_code,
    int dt
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned long long pos = x_offset + idx;
    if (fire_dt17_is_unsigned_int(dt) != 0) {
        unsigned long long u = fire_dt17_load_u64(x, pos, dt);
        unsigned long long r = u;
        if (op_code == 0u) r = 0ULL - u;
        else if (op_code == 1u) r = u;
        else if (op_code == 28u) r = (u > 0ULL) ? 1ULL : 0ULL;
        else if (op_code == 13u) r = u * u;
        fire_dt17_store_from_u64(out, idx, dt, r);
    } else {
        long long s = fire_dt17_load_i64(x, pos, dt);
        unsigned long long su = (unsigned long long)s;
        long long r = s;
        if (op_code == 0u) r = (long long)(0ULL - su);
        else if (op_code == 1u) r = (s < 0LL) ? (long long)(0ULL - su) : s;
        else if (op_code == 8u) r = (s > 0LL) ? s : 0LL;
        else if (op_code == 13u) r = (long long)(su * su);
        else if (op_code == 28u) r = (s > 0LL) ? 1LL : ((s < 0LL) ? -1LL : 0LL);
        fire_dt17_store_from_i64(out, idx, dt, r);
    }
}

extern "C" __global__ void fire_hip_int_binary17_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_offset,
    unsigned long long b_offset,
    unsigned long long n,
    unsigned int op_code,
    int dt
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned long long pa = a_offset + idx;
    unsigned long long pb = b_offset + idx;
    if (fire_dt17_is_unsigned_int(dt) != 0) {
        unsigned long long av = fire_dt17_load_u64(a, pa, dt);
        unsigned long long bv = fire_dt17_load_u64(b, pb, dt);
        unsigned long long r = av;
        if (op_code == 0u) r = av + bv;
        else if (op_code == 1u) r = av - bv;
        else if (op_code == 2u) r = av * bv;
        else if (op_code == 3u) r = (bv != 0ULL) ? (av / bv) : 0ULL;
        else if (op_code == 4u) r = (av > bv) ? av : bv;
        else if (op_code == 5u) r = (av < bv) ? av : bv;
        fire_dt17_store_from_u64(out, idx, dt, r);
    } else {
        long long av = fire_dt17_load_i64(a, pa, dt);
        long long bv = fire_dt17_load_i64(b, pb, dt);
        unsigned long long au = (unsigned long long)av;
        unsigned long long bu = (unsigned long long)bv;
        long long r = av;
        if (op_code == 0u) r = (long long)(au + bu);
        else if (op_code == 1u) r = (long long)(au - bu);
        else if (op_code == 2u) r = (long long)(au * bu);
        else if (op_code == 3u) {
            long long i64_min = (-9223372036854775807LL - 1LL);
            if (bv == 0LL) r = 0LL;
            else if (av == i64_min && bv == -1LL) r = av;
            else r = av / bv;
        }
        else if (op_code == 4u) r = (av > bv) ? av : bv;
        else if (op_code == 5u) r = (av < bv) ? av : bv;
        fire_dt17_store_from_i64(out, idx, dt, r);
    }
}

extern "C" __global__ void fire_hip_int_bitwise17_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_offset,
    unsigned long long b_offset,
    unsigned long long n,
    unsigned int op_code,
    int dt
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned long long pa = a_offset + idx;
    unsigned long long pb = b_offset + idx;
    if (dt == 6) {
        unsigned char av = (a[pa] != 0u) ? 1u : 0u;
        unsigned char bv = (b != 0 && b[pb] != 0u) ? 1u : 0u;
        unsigned char r = 0u;
        if (op_code == 0u) r = (av & bv);
        else if (op_code == 1u) r = (av | bv);
        else if (op_code == 2u) r = (av ^ bv);
        else if (op_code == 3u) r = (av == 0u) ? 1u : 0u;
        out[idx] = r;
        return;
    }

    unsigned int bits = (dt == 4 || dt == 5) ? 8u
        : ((dt == 13 || dt == 14) ? 16u
        : ((dt == 3 || dt == 15) ? 32u : 64u));
    if (fire_dt17_is_unsigned_int(dt) != 0) {
        unsigned long long av = fire_dt17_load_u64(a, pa, dt);
        unsigned long long bv = (b != 0) ? fire_dt17_load_u64(b, pb, dt) : 0ULL;
        unsigned long long r = 0ULL;
        if (op_code == 0u) r = av & bv;
        else if (op_code == 1u) r = av | bv;
        else if (op_code == 2u) r = av ^ bv;
        else if (op_code == 3u) r = ~av;
        else if (op_code == 4u) r = (bv < (unsigned long long)bits) ? (av << bv) : 0ULL;
        else if (op_code == 5u || op_code == 6u) r = (bv < (unsigned long long)bits) ? (av >> bv) : 0ULL;
        fire_dt17_store_from_u64(out, idx, dt, r);
    } else {
        long long av = fire_dt17_load_i64(a, pa, dt);
        long long bv = (b != 0) ? fire_dt17_load_i64(b, pb, dt) : 0LL;
        long long r = 0LL;
        if (op_code == 0u) r = av & bv;
        else if (op_code == 1u) r = av | bv;
        else if (op_code == 2u) r = av ^ bv;
        else if (op_code == 3u) r = ~av;
        else if (op_code == 4u) {
            r = (bv >= 0LL && bv < (long long)bits)
                ? (long long)(((unsigned long long)av) << (unsigned long long)bv)
                : 0LL;
        } else if (op_code == 5u) {
            r = (bv >= 0LL && bv < (long long)bits)
                ? (av >> (unsigned long long)bv)
                : ((av < 0LL) ? -1LL : 0LL);
        } else if (op_code == 6u) {
            unsigned long long mask = (bits == 64u) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << bits) - 1ULL);
            r = (bv >= 0LL && bv < (long long)bits)
                ? (long long)((((unsigned long long)av) & mask) >> (unsigned long long)bv)
                : 0LL;
        }
        fire_dt17_store_from_i64(out, idx, dt, r);
    }
}

extern "C" __global__ void fire_hip_int_compare17_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_offset,
    unsigned long long b_offset,
    unsigned long long n,
    unsigned int cmp_code,
    int dt
) {
    // cmp_code: 0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned long long pa = a_offset + idx;
    unsigned long long pb = b_offset + idx;
    int res = 0;
    if (fire_dt17_is_float(dt) != 0) {
        double av = fire_dt17_load_real_f64(a, pa, dt);
        double bv = fire_dt17_load_real_f64(b, pb, dt);
        if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
        else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
        else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
        else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
        else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
        else res = (av >= bv) ? 1 : 0;
    } else if (fire_dt17_is_unsigned_int(dt) != 0) {
        unsigned long long av = fire_dt17_load_u64(a, pa, dt);
        unsigned long long bv = fire_dt17_load_u64(b, pb, dt);
        if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
        else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
        else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
        else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
        else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
        else res = (av >= bv) ? 1 : 0;
    } else {
        long long av = fire_dt17_load_i64(a, pa, dt);
        long long bv = fire_dt17_load_i64(b, pb, dt);
        if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
        else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
        else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
        else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
        else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
        else res = (av >= bv) ? 1 : 0;
    }
    out[idx] = (res != 0) ? (unsigned char)1u : (unsigned char)0u;
}

extern "C" __global__ void fire_hip_int_reduce17_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int op_code,
    int in_dt,
    int out_dt
) {
    // op_code: 0=Sum, 1=Prod, 2=Max, 3=Min
    unsigned long long slices = outer * inner;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= slices) return;
    unsigned long long o = gid / inner;
    unsigned long long inn = gid % inner;
    unsigned long long base = x_offset + o * axis * inner + inn;

    if (fire_dt17_is_unsigned_int(in_dt) != 0) {
        unsigned long long acc = (op_code == 1u) ? 1ULL : 0ULL;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            unsigned long long v = fire_dt17_load_u64(x, base + a * inner, in_dt);
            if (op_code == 0u) acc += v;
            else if (op_code == 1u) acc *= v;
            else if (op_code == 2u) { if (a == 0ULL || v > acc) acc = v; }
            else { if (a == 0ULL || v < acc) acc = v; }
        }
        fire_dt17_store_from_u64(out, gid, out_dt, acc);
    } else {
        long long acc = (op_code == 1u) ? 1LL : 0LL;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            long long v = fire_dt17_load_i64(x, base + a * inner, in_dt);
            if (op_code == 0u) acc = (long long)((unsigned long long)acc + (unsigned long long)v);
            else if (op_code == 1u) acc = (long long)((unsigned long long)acc * (unsigned long long)v);
            else if (op_code == 2u) { if (a == 0ULL || v > acc) acc = v; }
            else { if (a == 0ULL || v < acc) acc = v; }
        }
        fire_dt17_store_from_i64(out, gid, out_dt, acc);
    }
}

extern "C" __global__ void fire_hip_where17_kernel(
    const unsigned char* __restrict__ cond,
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long c_offset,
    unsigned long long a_offset,
    unsigned long long b_offset,
    unsigned long long n,
    unsigned int elem_bytes
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const unsigned char* src = (cond[c_offset + idx] != 0u) ? a : b;
    unsigned long long src_off = (cond[c_offset + idx] != 0u) ? (a_offset + idx) : (b_offset + idx);
    unsigned long long sb = src_off * (unsigned long long)elem_bytes;
    unsigned long long db = idx * (unsigned long long)elem_bytes;
    for (unsigned int k = 0u; k < elem_bytes; ++k) {
        out[db + k] = src[sb + k];
    }
}

extern "C" __global__ void fire_hip_gather17_kernel(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ index,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long x_offset,
    unsigned long long idx_offset,
    unsigned long long outer,
    unsigned long long src_dim,
    unsigned long long idx_dim,
    unsigned long long inner,
    int idx_is_i64,
    unsigned int elem_bytes
) {
    unsigned long long total = outer * idx_dim * inner;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned long long inn = gid % inner;
    unsigned long long t = gid / inner;
    unsigned long long o = t / idx_dim;
    long long raw_idx = (idx_is_i64 != 0)
        ? ((const long long*)index)[idx_offset + gid]
        : (long long)(((const int*)index)[idx_offset + gid]);
    if (raw_idx < 0LL || (unsigned long long)raw_idx >= src_dim) {
        atomicOr(err_flag, 1u);
        return;
    }
    unsigned long long src_elem = x_offset + (o * src_dim + (unsigned long long)raw_idx) * inner + inn;
    unsigned long long sb = src_elem * (unsigned long long)elem_bytes;
    unsigned long long db = gid * (unsigned long long)elem_bytes;
    for (unsigned int k = 0u; k < elem_bytes; ++k) {
        out[db + k] = x[sb + k];
    }
}
"#
);

/// Returns all 12 Wave 13 standalone HIPRTC ROCm C++ `(entry_symbol_name, source)` pairs.
pub fn wave13_rocm_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    vec![
        ("conv3d_bwd_input_kernel", HIP_WAVE13_CONV3D_BWD_INPUT_SRC),
        ("conv3d_bwd_weight_kernel", HIP_WAVE13_CONV3D_BWD_WEIGHT_SRC),
        ("conv3d_bwd_bias_kernel", HIP_WAVE13_CONV3D_BWD_BIAS_SRC),
        (
            "conv_transpose2d_bwd_input_kernel",
            HIP_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC,
        ),
        (
            "conv_transpose2d_bwd_weight_kernel",
            HIP_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC,
        ),
        ("im2col_unfold2d_kernel", HIP_WAVE13_IM2COL_UNFOLD2D_SRC),
        ("col2im_fold2d_kernel", HIP_WAVE13_COL2IM_FOLD2D_SRC),
        (
            "adaptive_avg_pool2d_bwd_kernel",
            HIP_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC,
        ),
        (
            "adaptive_max_pool2d_bwd_kernel",
            HIP_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC,
        ),
        ("grouped_mm_kernel", HIP_WAVE13_GROUPED_MM_SRC),
        ("kron_nd_kernel", HIP_WAVE13_KRON_ND_SRC),
        ("renorm_lp_kernel", HIP_WAVE13_RENORM_LP_SRC),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::{rocm_full_kernel_catalog, rocm_kernel_catalog_count};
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
    fn wave13_rocm_catalog_has_12_unique_standalone_hiprtc_kernels() {
        let cat = wave13_rocm_kernel_catalog();
        assert_eq!(cat.len(), 12);

        let mut names = HashSet::new();
        for &(entry, src) in &cat {
            assert!(
                names.insert(entry),
                "Duplicate Wave 13 ROCm kernel '{entry}'"
            );
            assert!(!src.is_empty(), "Empty source for '{entry}'");
            assert!(
                !src.contains("#include"),
                "Wave 13 HIP kernel '{entry}' must be #include-free"
            );
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "Wave 13 HIP kernel '{entry}' missing expected signature '{sig}'"
            );
            assert_balanced_delimiters(entry, src);
        }

        // Verify bundled secondary & 17-dtype entry points are balanced and #include-free.
        for &(entry, src) in &[
            ("unfold1d_view_bwd_kernel", HIP_WAVE13_COL2IM_FOLD2D_SRC),
            ("grouped_mm_bwd_a_kernel", HIP_WAVE13_GROUPED_MM_SRC),
            ("grouped_mm_bwd_b_kernel", HIP_WAVE13_GROUPED_MM_SRC),
            ("grouped_mm_bwd_bias_kernel", HIP_WAVE13_GROUPED_MM_SRC),
            ("renorm_lp_bwd_kernel", HIP_WAVE13_RENORM_LP_SRC),
            ("hardshrink_fwd_kernel", HIP_WAVE13_RENORM_LP_SRC),
            ("hardshrink_bwd_kernel", HIP_WAVE13_RENORM_LP_SRC),
            ("fire_hip_cast_dtype17_kernel", HIP_WAVE13_DTYPE17_OPS_SRC),
            (
                "fire_hip_contiguous_copy17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
            ),
            ("fire_hip_int_unary17_kernel", HIP_WAVE13_DTYPE17_OPS_SRC),
            ("fire_hip_int_binary17_kernel", HIP_WAVE13_DTYPE17_OPS_SRC),
            ("fire_hip_int_bitwise17_kernel", HIP_WAVE13_DTYPE17_OPS_SRC),
            ("fire_hip_int_compare17_kernel", HIP_WAVE13_DTYPE17_OPS_SRC),
            ("fire_hip_int_reduce17_kernel", HIP_WAVE13_DTYPE17_OPS_SRC),
            ("fire_hip_where17_kernel", HIP_WAVE13_DTYPE17_OPS_SRC),
            ("fire_hip_gather17_kernel", HIP_WAVE13_DTYPE17_OPS_SRC),
        ] {
            assert!(
                !src.contains("#include"),
                "Bundled Wave 13 HIP kernel '{entry}' must be #include-free"
            );
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "Bundled Wave 13 HIP kernel '{entry}' missing expected signature '{sig}'"
            );
            assert_balanced_delimiters(entry, src);
        }
    }

    #[test]
    fn full_rocm_catalog_reaches_80_unique_standalone_kernels() {
        let full = rocm_full_kernel_catalog();
        assert_eq!(full.len(), 80);
        assert_eq!(rocm_kernel_catalog_count(), 80);

        let mut unique = HashSet::new();
        for &(entry, src) in &full {
            assert!(
                unique.insert(entry),
                "Duplicate kernel entry '{entry}' in rocm_full_kernel_catalog"
            );
            assert!(!src.contains("#include"));
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(src.contains(&sig), "Missing signature '{sig}'");
            assert_balanced_delimiters(entry, src);
        }
    }
}
