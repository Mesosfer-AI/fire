//! Wave 13 standalone NVRTC CUDA C++ kernels (+12 catalog kernels, total `56 -> 68`)
//! plus 17-dtype cast, contiguous copy, integer elementwise/reduce/compare/bitwise/predicate,
//! and indexing kernels.
//!
//! Every kernel source compiles standalone through NVIDIA NVRTC with zero `#include`
//! directives and zero external CUDA SDK header dependencies, reusing the self-contained
//! IEEE-754 F32/F16/BF16/F8E4M3Fn/F8E5M2 conversion preamble from [`crate::cuda::kernels`].

use fire_types::{DType, FireError, FireResult};

use crate::cuda::kernels::cuda_dtype_header_str;

/// Maps Wave 13 floating-point [`DType`] (`F32`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, `F64`)
/// to the kernel dtype code (`0..=5`) shared across Wave 13 CUDA C++ kernels.
#[inline]
pub fn cuda_wave13_float_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::F8E4M3Fn => Ok(3),
        DType::F8E5M2 => Ok(4),
        DType::F64 => Ok(5),
        other => Err(FireError::DTypeMismatch(format!(
            "CUDA Wave 13 float kernel does not support dtype {other}"
        ))),
    }
}

/// Maps any of the 17 Fire [`DType`] variants to its canonical `#[repr(u8)]` code (`0..=16`).
#[inline]
pub const fn cuda_wave13_dtype17_code(dtype: DType) -> i32 {
    dtype.to_u8() as i32
}

/// Shared Wave 13 CUDA device float helpers supporting `0=F32, 1=F16, 2=BF16, 3=F8E4M3Fn,
/// 4=F8E5M2, 5=F64` with `#include`-free NaN/Inf bit helpers.
macro_rules! cuda_wave13_float_helpers_str {
    () => {
        r#"
__device__ __forceinline__ unsigned long long fire_w13_f64_to_u64(double d) {
    union { unsigned long long i; double f; } x;
    x.f = d;
    return x.i;
}

__device__ __forceinline__ double fire_w13_u64_to_f64(unsigned long long u) {
    union { unsigned long long i; double f; } x;
    x.i = u;
    return x.f;
}

__device__ __forceinline__ double fire_w13_nan_f64() {
    return fire_w13_u64_to_f64(0x7FF8000000000000ULL);
}

__device__ __forceinline__ int fire_w13_isnan_f64(double d) {
    return (fire_w13_f64_to_u64(d) & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
}

__device__ __forceinline__ int fire_w13_isinf_f64(double d) {
    return (fire_w13_f64_to_u64(d) & 0x7FFFFFFFFFFFFFFFULL) == 0x7FF0000000000000ULL;
}

__device__ __forceinline__ float fire_w13_load_f32(
    const unsigned char* buf,
    unsigned long long idx,
    int dtype_code
) {
    if (dtype_code == 5) return (float)(((const double*)buf)[idx]);
    return fire_load_elem(buf, idx, dtype_code);
}

__device__ __forceinline__ void fire_w13_store_f32(
    unsigned char* buf,
    unsigned long long idx,
    int dtype_code,
    float val
) {
    if (dtype_code == 5) {
        ((double*)buf)[idx] = (double)val;
    } else {
        fire_store_elem(buf, idx, dtype_code, val);
    }
}

__device__ __forceinline__ double fire_w13_load_f64(
    const unsigned char* buf,
    unsigned long long idx,
    int dtype_code
) {
    if (dtype_code == 5) return ((const double*)buf)[idx];
    return (double)fire_load_elem(buf, idx, dtype_code);
}

__device__ __forceinline__ void fire_w13_store_f64(
    unsigned char* buf,
    unsigned long long idx,
    int dtype_code,
    double val
) {
    if (dtype_code == 5) {
        ((double*)buf)[idx] = val;
    } else {
        fire_store_elem(buf, idx, dtype_code, (float)val);
    }
}
"#
    };
}

/// Shared Wave 13 CUDA device 17-dtype helpers keyed by exact `DType::to_u8()` discriminants:
/// `0=F32, 1=F16, 2=BF16, 3=I32, 4=I8, 5=U8, 6=Bool, 7=I64, 8=F64, 9=F8E4M3Fn, 10=F8E5M2,
///  11=Complex64, 12=Complex128, 13=I16, 14=U16, 15=U32, 16=U64`.
macro_rules! cuda_wave13_dtype17_helpers_str {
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
    if (dt == 0) return (double)(((const float*)buf)[idx]);
    if (dt == 1) return (double)fire_f16_to_f32(((const unsigned short*)buf)[idx]);
    if (dt == 2) return (double)fire_bf16_to_f32(((const unsigned short*)buf)[idx]);
    if (dt == 3) return (double)(((const int*)buf)[idx]);
    if (dt == 4) return (double)(((const signed char*)buf)[idx]);
    if (dt == 5) return (double)buf[idx];
    if (dt == 6) return (buf[idx] != (unsigned char)0u) ? 1.0 : 0.0;
    if (dt == 7) return (double)(((const long long*)buf)[idx]);
    if (dt == 8) return ((const double*)buf)[idx];
    if (dt == 9) return (double)fire_f8e4m3fn_to_f32(buf[idx]);
    if (dt == 10) return (double)fire_f8e5m2_to_f32(buf[idx]);
    if (dt == 11) return (double)(((const float*)buf)[idx * 2ULL]);
    if (dt == 12) return ((const double*)buf)[idx * 2ULL];
    if (dt == 13) return (double)(((const short*)buf)[idx]);
    if (dt == 14) return (double)(((const unsigned short*)buf)[idx]);
    if (dt == 15) return (double)(((const unsigned int*)buf)[idx]);
    if (dt == 16) return (double)(((const unsigned long long*)buf)[idx]);
    return 0.0;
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

__device__ __forceinline__ long long fire_dt17_load_i64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt
) {
    if (dt == 3) return (long long)(((const int*)buf)[idx]);
    if (dt == 4) return (long long)(((const signed char*)buf)[idx]);
    if (dt == 5) return (long long)buf[idx];
    if (dt == 6) return (buf[idx] != (unsigned char)0u) ? 1LL : 0LL;
    if (dt == 7) return ((const long long*)buf)[idx];
    if (dt == 13) return (long long)(((const short*)buf)[idx]);
    if (dt == 14) return (long long)(((const unsigned short*)buf)[idx]);
    if (dt == 15) return (long long)(((const unsigned int*)buf)[idx]);
    if (dt == 16) return (long long)(((const unsigned long long*)buf)[idx]);
    return (long long)fire_dt17_load_real_f64(buf, idx, dt);
}

__device__ __forceinline__ unsigned long long fire_dt17_load_u64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt
) {
    if (dt == 3) return (unsigned long long)(long long)(((const int*)buf)[idx]);
    if (dt == 4) return (unsigned long long)(long long)(((const signed char*)buf)[idx]);
    if (dt == 5) return (unsigned long long)buf[idx];
    if (dt == 6) return (buf[idx] != (unsigned char)0u) ? 1ULL : 0ULL;
    if (dt == 7) return (unsigned long long)(((const long long*)buf)[idx]);
    if (dt == 13) return (unsigned long long)(long long)(((const short*)buf)[idx]);
    if (dt == 14) return (unsigned long long)(((const unsigned short*)buf)[idx]);
    if (dt == 15) return (unsigned long long)(((const unsigned int*)buf)[idx]);
    if (dt == 16) return ((const unsigned long long*)buf)[idx];
    return (unsigned long long)fire_dt17_load_real_f64(buf, idx, dt);
}

__device__ __forceinline__ void fire_dt17_store_complex_f64(
    unsigned char* buf,
    unsigned long long idx,
    int dt,
    double re,
    double im
) {
    if (dt == 11) {
        ((float*)buf)[idx * 2ULL] = (float)re;
        ((float*)buf)[idx * 2ULL + 1ULL] = (float)im;
    } else if (dt == 12) {
        ((double*)buf)[idx * 2ULL] = re;
        ((double*)buf)[idx * 2ULL + 1ULL] = im;
    }
}

__device__ __forceinline__ long long fire_dt17_sat_f64_to_i64(double v) {
    if (fire_w13_isnan_f64(v) != 0) return 0LL;
    if (v <= -9223372036854775808.0) return (-9223372036854775807LL - 1LL);
    if (v >= 9223372036854775808.0) return 9223372036854775807LL;
    return (long long)v;
}

__device__ __forceinline__ unsigned long long fire_dt17_sat_f64_to_u64(double v) {
    if (fire_w13_isnan_f64(v) != 0 || v <= 0.0) return 0ULL;
    if (v >= 18446744073709551616.0) return 18446744073709551615ULL;
    return (unsigned long long)v;
}

__device__ __forceinline__ void fire_dt17_store_from_f64(
    unsigned char* buf,
    unsigned long long idx,
    int dt,
    double v
) {
    if (dt == 0) ((float*)buf)[idx] = (float)v;
    else if (dt == 1) ((unsigned short*)buf)[idx] = fire_f32_to_f16((float)v);
    else if (dt == 2) ((unsigned short*)buf)[idx] = fire_f32_to_bf16((float)v);
    else if (dt == 3) {
        double c = (fire_w13_isnan_f64(v) != 0) ? 0.0
            : (v < -2147483648.0 ? -2147483648.0 : (v > 2147483647.0 ? 2147483647.0 : v));
        ((int*)buf)[idx] = (int)c;
    } else if (dt == 4) {
        double c = (fire_w13_isnan_f64(v) != 0) ? 0.0
            : (v < -128.0 ? -128.0 : (v > 127.0 ? 127.0 : v));
        ((signed char*)buf)[idx] = (signed char)c;
    } else if (dt == 5) {
        double c = (fire_w13_isnan_f64(v) != 0 || v < 0.0) ? 0.0
            : (v > 255.0 ? 255.0 : v);
        buf[idx] = (unsigned char)c;
    } else if (dt == 6) buf[idx] = (v != 0.0) ? (unsigned char)1u : (unsigned char)0u;
    else if (dt == 7) ((long long*)buf)[idx] = fire_dt17_sat_f64_to_i64(v);
    else if (dt == 8) ((double*)buf)[idx] = v;
    else if (dt == 9) buf[idx] = fire_f32_to_f8e4m3fn((float)v);
    else if (dt == 10) buf[idx] = fire_f32_to_f8e5m2((float)v);
    else if (dt == 11) {
        ((float*)buf)[idx * 2ULL] = (float)v;
        ((float*)buf)[idx * 2ULL + 1ULL] = 0.0f;
    } else if (dt == 12) {
        ((double*)buf)[idx * 2ULL] = v;
        ((double*)buf)[idx * 2ULL + 1ULL] = 0.0;
    } else if (dt == 13) {
        double c = (fire_w13_isnan_f64(v) != 0) ? 0.0
            : (v < -32768.0 ? -32768.0 : (v > 32767.0 ? 32767.0 : v));
        ((short*)buf)[idx] = (short)c;
    } else if (dt == 14) {
        double c = (fire_w13_isnan_f64(v) != 0 || v < 0.0) ? 0.0
            : (v > 65535.0 ? 65535.0 : v);
        ((unsigned short*)buf)[idx] = (unsigned short)c;
    } else if (dt == 15) {
        double c = (fire_w13_isnan_f64(v) != 0 || v < 0.0) ? 0.0
            : (v > 4294967295.0 ? 4294967295.0 : v);
        ((unsigned int*)buf)[idx] = (unsigned int)c;
    } else if (dt == 16) ((unsigned long long*)buf)[idx] = fire_dt17_sat_f64_to_u64(v);
}

__device__ __forceinline__ void fire_dt17_store_from_i64(
    unsigned char* buf,
    unsigned long long idx,
    int dt,
    long long v
) {
    if (dt == 3) ((int*)buf)[idx] = (int)v;
    else if (dt == 4) ((signed char*)buf)[idx] = (signed char)v;
    else if (dt == 5) buf[idx] = (unsigned char)v;
    else if (dt == 6) buf[idx] = (v != 0LL) ? (unsigned char)1u : (unsigned char)0u;
    else if (dt == 7) ((long long*)buf)[idx] = v;
    else if (dt == 13) ((short*)buf)[idx] = (short)v;
    else if (dt == 14) ((unsigned short*)buf)[idx] = (unsigned short)v;
    else if (dt == 15) ((unsigned int*)buf)[idx] = (unsigned int)v;
    else if (dt == 16) ((unsigned long long*)buf)[idx] = (unsigned long long)v;
    else fire_dt17_store_from_f64(buf, idx, dt, (double)v);
}

__device__ __forceinline__ void fire_dt17_store_from_u64(
    unsigned char* buf,
    unsigned long long idx,
    int dt,
    unsigned long long v
) {
    if (dt == 3) ((int*)buf)[idx] = (int)v;
    else if (dt == 4) ((signed char*)buf)[idx] = (signed char)v;
    else if (dt == 5) buf[idx] = (unsigned char)v;
    else if (dt == 6) buf[idx] = (v != 0ULL) ? (unsigned char)1u : (unsigned char)0u;
    else if (dt == 7) ((long long*)buf)[idx] = (long long)v;
    else if (dt == 13) ((short*)buf)[idx] = (short)v;
    else if (dt == 14) ((unsigned short*)buf)[idx] = (unsigned short)v;
    else if (dt == 15) ((unsigned int*)buf)[idx] = (unsigned int)v;
    else if (dt == 16) ((unsigned long long*)buf)[idx] = v;
    else fire_dt17_store_from_f64(buf, idx, dt, (double)v);
}
"#
    };
}

pub(crate) use cuda_wave13_dtype17_helpers_str;
pub(crate) use cuda_wave13_float_helpers_str;

// ============================================================================
// 1. 3D Convolution Backward Input (`conv3d_bwd_input_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA kernel for 3D convolution input gradient `dx` supporting
/// arbitrary strides, padding, dilation, groups, and `F32/F16/BF16/FP8/F64` (atomic-free).
pub const CUDA_WAVE13_CONV3D_BWD_INPUT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv3d_bwd_input_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long w_off,
    unsigned int n_batch,
    unsigned int c_in,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int kd,
    unsigned int kh,
    unsigned int kw,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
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
    unsigned long long total = (unsigned long long)n_batch * c_in * d_in * h_in * w_in;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long dhw_out = (unsigned long long)d_out * hw_out;
    unsigned long long k_hw = (unsigned long long)kh * kw;
    unsigned long long k_dhw = (unsigned long long)kd * k_hw;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int iw = (unsigned int)(tmp % w_in); tmp /= w_in;
        unsigned int ih = (unsigned int)(tmp % h_in); tmp /= h_in;
        unsigned int id = (unsigned int)(tmp % d_in); tmp /= d_in;
        unsigned int ic = (unsigned int)(tmp % c_in); tmp /= c_in;
        unsigned int batch = (unsigned int)tmp;

        unsigned int g = ic / c_in_g;
        unsigned int icl = ic - g * c_in_g;
        unsigned long long o_n = (unsigned long long)batch * c_out * dhw_out;
        double acc = 0.0;

        for (unsigned int ocl = 0u; ocl < c_out_g; ++ocl) {
            unsigned int oc = g * c_out_g + ocl;
            unsigned long long o_c = o_n + (unsigned long long)oc * dhw_out;
            unsigned long long w_c = ((unsigned long long)oc * c_in_g + icl) * k_dhw;
            for (unsigned int tkd = 0u; tkd < kd; ++tkd) {
                long long num_d = (long long)id + (long long)pd - (long long)(tkd * dd);
                if (num_d < 0LL || (num_d % (long long)sd) != 0LL) continue;
                unsigned long long od = (unsigned long long)(num_d / (long long)sd);
                if (od >= (unsigned long long)d_out) continue;
                unsigned long long o_d = o_c + od * hw_out;
                unsigned long long w_d = w_c + (unsigned long long)tkd * k_hw;
                for (unsigned int tkh = 0u; tkh < kh; ++tkh) {
                    long long num_h = (long long)ih + (long long)ph - (long long)(tkh * dh);
                    if (num_h < 0LL || (num_h % (long long)sh) != 0LL) continue;
                    unsigned long long oh = (unsigned long long)(num_h / (long long)sh);
                    if (oh >= (unsigned long long)h_out) continue;
                    unsigned long long o_h = o_d + oh * w_out;
                    unsigned long long w_h = w_d + (unsigned long long)tkh * kw;
                    for (unsigned int tkw = 0u; tkw < kw; ++tkw) {
                        long long num_w = (long long)iw + (long long)pw - (long long)(tkw * dw);
                        if (num_w < 0LL || (num_w % (long long)sw) != 0LL) continue;
                        unsigned long long ow = (unsigned long long)(num_w / (long long)sw);
                        if (ow >= (unsigned long long)w_out) continue;
                        double gv = fire_w13_load_f64(grad_out, go_off + o_h + ow, dtype_code);
                        double wv = fire_w13_load_f64(weight, w_off + w_h + tkw, dtype_code);
                        acc += gv * wv;
                    }
                }
            }
        }
        fire_w13_store_f64(grad_x, gid, dtype_code, acc);
    }
}
"#
);

// ============================================================================
// 2. 3D Convolution Backward Weight (`conv3d_bwd_weight_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA kernel for 3D convolution weight gradient `dw` (atomic-free).
pub const CUDA_WAVE13_CONV3D_BWD_WEIGHT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv3d_bwd_weight_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_w,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned int n_batch,
    unsigned int c_in,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int kd,
    unsigned int kh,
    unsigned int kw,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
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
    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned long long total = (unsigned long long)c_out * c_in_g * kd * kh * kw;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long dhw_in = (unsigned long long)d_in * hw_in;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long dhw_out = (unsigned long long)d_out * hw_out;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int tkw = (unsigned int)(tmp % kw); tmp /= kw;
        unsigned int tkh = (unsigned int)(tmp % kh); tmp /= kh;
        unsigned int tkd = (unsigned int)(tmp % kd); tmp /= kd;
        unsigned int icl = (unsigned int)(tmp % c_in_g); tmp /= c_in_g;
        unsigned int oc = (unsigned int)tmp;

        unsigned int g = oc / c_out_g;
        unsigned int ic = g * c_in_g + icl;
        double acc = 0.0;

        for (unsigned int batch = 0u; batch < n_batch; ++batch) {
            unsigned long long o_c = ((unsigned long long)batch * c_out + oc) * dhw_out;
            unsigned long long x_c = ((unsigned long long)batch * c_in + ic) * dhw_in;
            for (unsigned int od = 0u; od < d_out; ++od) {
                long long id = (long long)(od * sd + tkd * dd) - (long long)pd;
                if (id < 0LL || id >= (long long)d_in) continue;
                unsigned long long o_d = o_c + (unsigned long long)od * hw_out;
                unsigned long long x_d = x_c + (unsigned long long)id * hw_in;
                for (unsigned int oh = 0u; oh < h_out; ++oh) {
                    long long ih = (long long)(oh * sh + tkh * dh) - (long long)ph;
                    if (ih < 0LL || ih >= (long long)h_in) continue;
                    unsigned long long o_h = o_d + (unsigned long long)oh * w_out;
                    unsigned long long x_h = x_d + (unsigned long long)ih * w_in;
                    for (unsigned int ow = 0u; ow < w_out; ++ow) {
                        long long iw = (long long)(ow * sw + tkw * dw) - (long long)pw;
                        if (iw < 0LL || iw >= (long long)w_in) continue;
                        double gv = fire_w13_load_f64(grad_out, go_off + o_h + ow, dtype_code);
                        double xv = fire_w13_load_f64(x, x_off + x_h + (unsigned long long)iw, dtype_code);
                        acc += gv * xv;
                    }
                }
            }
        }
        fire_w13_store_f64(grad_w, gid, dtype_code, acc);
    }
}
"#
);

// ============================================================================
// 3. Convolution Backward Bias (`conv3d_bwd_bias_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA kernel for 3D/2D convolution bias gradient `db[c_out]`
/// reducing over `(N, spatial)` without atomics.
pub const CUDA_WAVE13_CONV3D_BWD_BIAS_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv3d_bwd_bias_kernel(
    const unsigned char* __restrict__ grad_out,
    unsigned char* __restrict__ grad_b,
    unsigned long long go_off,
    unsigned int n_batch,
    unsigned int c_out,
    unsigned long long spatial_out,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long oc = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         oc < (unsigned long long)c_out;
         oc += step) {
        double acc = 0.0;
        for (unsigned int batch = 0u; batch < n_batch; ++batch) {
            unsigned long long base = ((unsigned long long)batch * c_out + oc) * spatial_out;
            for (unsigned long long s = 0ULL; s < spatial_out; ++s) {
                acc += fire_w13_load_f64(grad_out, go_off + base + s, dtype_code);
            }
        }
        fire_w13_store_f64(grad_b, oc, dtype_code, acc);
    }
}
"#
);

// ============================================================================
// 4. 2D Transposed Convolution Backward Input (`conv_transpose2d_bwd_input_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA kernel for 2D transposed convolution input gradient `dx` (atomic-free).
pub const CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv_transpose2d_bwd_input_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long w_off,
    unsigned int n_batch,
    unsigned int c_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int kh,
    unsigned int kw,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int sh,
    unsigned int sw,
    unsigned int ph,
    unsigned int pw,
    unsigned int dh,
    unsigned int dw,
    unsigned int groups,
    int dtype_code
) {
    unsigned long long total = (unsigned long long)n_batch * c_in * h_in * w_in;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long k_hw = (unsigned long long)kh * kw;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int iw = (unsigned int)(tmp % w_in); tmp /= w_in;
        unsigned int ih = (unsigned int)(tmp % h_in); tmp /= h_in;
        unsigned int ic = (unsigned int)(tmp % c_in); tmp /= c_in;
        unsigned int batch = (unsigned int)tmp;

        unsigned int g = ic / c_in_g;
        unsigned long long o_n = (unsigned long long)batch * c_out * hw_out;
        unsigned long long w_ic = (unsigned long long)ic * c_out_g * k_hw;
        double acc = 0.0;

        for (unsigned int ocl = 0u; ocl < c_out_g; ++ocl) {
            unsigned int oc = g * c_out_g + ocl;
            unsigned long long o_c = o_n + (unsigned long long)oc * hw_out;
            unsigned long long w_c = w_ic + (unsigned long long)ocl * k_hw;
            for (unsigned int tkh = 0u; tkh < kh; ++tkh) {
                long long oh = (long long)(ih * sh + tkh * dh) - (long long)ph;
                if (oh < 0LL || oh >= (long long)h_out) continue;
                unsigned long long o_h = o_c + (unsigned long long)oh * w_out;
                unsigned long long w_h = w_c + (unsigned long long)tkh * kw;
                for (unsigned int tkw = 0u; tkw < kw; ++tkw) {
                    long long ow = (long long)(iw * sw + tkw * dw) - (long long)pw;
                    if (ow < 0LL || ow >= (long long)w_out) continue;
                    double gv = fire_w13_load_f64(grad_out, go_off + o_h + (unsigned long long)ow, dtype_code);
                    double wv = fire_w13_load_f64(weight, w_off + w_h + tkw, dtype_code);
                    acc += gv * wv;
                }
            }
        }
        fire_w13_store_f64(grad_x, gid, dtype_code, acc);
    }
}
"#
);

// ============================================================================
// 5. 2D Transposed Convolution Backward Weight (`conv_transpose2d_bwd_weight_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA kernel for 2D transposed convolution weight gradient `dw` (atomic-free).
pub const CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv_transpose2d_bwd_weight_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_w,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned int n_batch,
    unsigned int c_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int kh,
    unsigned int kw,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int sh,
    unsigned int sw,
    unsigned int ph,
    unsigned int pw,
    unsigned int dh,
    unsigned int dw,
    unsigned int groups,
    int dtype_code
) {
    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned long long total = (unsigned long long)c_in * c_out_g * kh * kw;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int tkw = (unsigned int)(tmp % kw); tmp /= kw;
        unsigned int tkh = (unsigned int)(tmp % kh); tmp /= kh;
        unsigned int ocl = (unsigned int)(tmp % c_out_g); tmp /= c_out_g;
        unsigned int ic = (unsigned int)tmp;

        unsigned int g = ic / c_in_g;
        unsigned int oc = g * c_out_g + ocl;
        double acc = 0.0;

        for (unsigned int batch = 0u; batch < n_batch; ++batch) {
            unsigned long long o_c = ((unsigned long long)batch * c_out + oc) * hw_out;
            unsigned long long x_c = ((unsigned long long)batch * c_in + ic) * hw_in;
            for (unsigned int ih = 0u; ih < h_in; ++ih) {
                long long oh = (long long)(ih * sh + tkh * dh) - (long long)ph;
                if (oh < 0LL || oh >= (long long)h_out) continue;
                unsigned long long o_h = o_c + (unsigned long long)oh * w_out;
                unsigned long long x_h = x_c + (unsigned long long)ih * w_in;
                for (unsigned int iw = 0u; iw < w_in; ++iw) {
                    long long ow = (long long)(iw * sw + tkw * dw) - (long long)pw;
                    if (ow < 0LL || ow >= (long long)w_out) continue;
                    double gv = fire_w13_load_f64(grad_out, go_off + o_h + (unsigned long long)ow, dtype_code);
                    double xv = fire_w13_load_f64(x, x_off + x_h + iw, dtype_code);
                    acc += gv * xv;
                }
            }
        }
        fire_w13_store_f64(grad_w, gid, dtype_code, acc);
    }
}
"#
);

// ============================================================================
// 6. 2D Sliding-Window Unfold / im2col (`im2col_unfold2d_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA kernel for 2D `F.unfold` / `im2col`.
pub const CUDA_WAVE13_IM2COL_UNFOLD2D_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void im2col_unfold2d_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned int n_batch,
    unsigned int channels,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int kh,
    unsigned int kw,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int sh,
    unsigned int sw,
    unsigned int ph,
    unsigned int pw,
    unsigned int dh,
    unsigned int dw,
    int dtype_code
) {
    unsigned long long l_len = (unsigned long long)h_out * w_out;
    unsigned long long col_ch = (unsigned long long)channels * kh * kw;
    unsigned long long total = (unsigned long long)n_batch * col_ch * l_len;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long hw_in = (unsigned long long)h_in * w_in;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned long long l_idx = tmp % l_len; tmp /= l_len;
        unsigned long long col_idx = tmp % col_ch; tmp /= col_ch;
        unsigned int batch = (unsigned int)tmp;

        unsigned int ow = (unsigned int)(l_idx % w_out);
        unsigned int oh = (unsigned int)(l_idx / w_out);
        unsigned int tkw = (unsigned int)(col_idx % kw);
        unsigned long long ctmp = col_idx / kw;
        unsigned int tkh = (unsigned int)(ctmp % kh);
        unsigned int ch = (unsigned int)(ctmp / kh);

        long long ih = (long long)(oh * sh + tkh * dh) - (long long)ph;
        long long iw = (long long)(ow * sw + tkw * dw) - (long long)pw;

        double val = 0.0;
        if (ih >= 0LL && ih < (long long)h_in && iw >= 0LL && iw < (long long)w_in) {
            unsigned long long src_idx =
                ((unsigned long long)batch * channels + ch) * hw_in
                + (unsigned long long)ih * w_in
                + (unsigned long long)iw;
            val = fire_w13_load_f64(x, x_off + src_idx, dtype_code);
        }
        fire_w13_store_f64(out, gid, dtype_code, val);
    }
}
"#
);

// ============================================================================
// 7. 2D Fold / col2im (`col2im_fold2d_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA kernel for 2D `F.fold` / `col2im` using race-free gather-by-output-pixel.
pub const CUDA_WAVE13_COL2IM_FOLD2D_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void col2im_fold2d_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned int n_batch,
    unsigned int channels,
    unsigned int h_out_img,
    unsigned int w_out_img,
    unsigned int kh,
    unsigned int kw,
    unsigned int h_col,
    unsigned int w_col,
    unsigned int sh,
    unsigned int sw,
    unsigned int ph,
    unsigned int pw,
    unsigned int dh,
    unsigned int dw,
    int dtype_code
) {
    unsigned long long total = (unsigned long long)n_batch * channels * h_out_img * w_out_img;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long l_len = (unsigned long long)h_col * w_col;
    unsigned long long col_ch = (unsigned long long)channels * kh * kw;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int iw = (unsigned int)(tmp % w_out_img); tmp /= w_out_img;
        unsigned int ih = (unsigned int)(tmp % h_out_img); tmp /= h_out_img;
        unsigned int ch = (unsigned int)(tmp % channels); tmp /= channels;
        unsigned int batch = (unsigned int)tmp;

        unsigned long long x_n = (unsigned long long)batch * col_ch * l_len;
        double acc = 0.0;

        for (unsigned int tkh = 0u; tkh < kh; ++tkh) {
            long long num_h = (long long)ih + (long long)ph - (long long)(tkh * dh);
            if (num_h < 0LL || (num_h % (long long)sh) != 0LL) continue;
            unsigned long long oh = (unsigned long long)(num_h / (long long)sh);
            if (oh >= (unsigned long long)h_col) continue;
            for (unsigned int tkw = 0u; tkw < kw; ++tkw) {
                long long num_w = (long long)iw + (long long)pw - (long long)(tkw * dw);
                if (num_w < 0LL || (num_w % (long long)sw) != 0LL) continue;
                unsigned long long ow = (unsigned long long)(num_w / (long long)sw);
                if (ow >= (unsigned long long)w_col) continue;
                unsigned long long col_row = ((unsigned long long)ch * kh + tkh) * kw + tkw;
                unsigned long long col_pos = x_n + col_row * l_len + oh * w_col + ow;
                acc += fire_w13_load_f64(x, x_off + col_pos, dtype_code);
            }
        }
        fire_w13_store_f64(out, gid, dtype_code, acc);
    }
}
"#
);

// ============================================================================
// 8. Adaptive Avg Pool 2D Backward (`adaptive_avg_pool2d_bwd_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA kernel for `adaptive_avg_pool2d_backward` (gather-by-input-pixel,
/// zero atomics, exact PyTorch adaptive window bounds).
pub const CUDA_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
__device__ __forceinline__ unsigned long long fire_w13_adapt_start(
    unsigned long long idx,
    unsigned long long in_sz,
    unsigned long long out_sz
) {
    return (idx * in_sz) / out_sz;
}

__device__ __forceinline__ unsigned long long fire_w13_adapt_end(
    unsigned long long idx,
    unsigned long long in_sz,
    unsigned long long out_sz
) {
    return ((idx + 1ULL) * in_sz + out_sz - 1ULL) / out_sz;
}

extern "C" __global__ void adaptive_avg_pool2d_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    unsigned char* __restrict__ grad_in,
    unsigned long long go_off,
    unsigned long long planes,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    int dtype_code
) {
    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long total = planes * hw_in;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long p = gid / hw_in;
        unsigned long long rem = gid - p * hw_in;
        unsigned long long ih = rem / (unsigned long long)w_in;
        unsigned long long iw = rem - ih * (unsigned long long)w_in;

        unsigned long long oh0 = (ih * (unsigned long long)h_out) / (unsigned long long)h_in;
        unsigned long long oh1 = ((ih + 1ULL) * (unsigned long long)h_out + (unsigned long long)h_in - 1ULL) / (unsigned long long)h_in;
        if (oh1 > (unsigned long long)h_out) oh1 = (unsigned long long)h_out;
        unsigned long long ow0 = (iw * (unsigned long long)w_out) / (unsigned long long)w_in;
        unsigned long long ow1 = ((iw + 1ULL) * (unsigned long long)w_out + (unsigned long long)w_in - 1ULL) / (unsigned long long)w_in;
        if (ow1 > (unsigned long long)w_out) ow1 = (unsigned long long)w_out;

        unsigned long long o_base = p * hw_out;
        double acc = 0.0;
        for (unsigned long long oh = oh0; oh < oh1; ++oh) {
            unsigned long long ih_s = fire_w13_adapt_start(oh, h_in, h_out);
            unsigned long long ih_e = fire_w13_adapt_end(oh, h_in, h_out);
            if (ih < ih_s || ih >= ih_e) continue;
            unsigned long long kh = ih_e - ih_s;
            for (unsigned long long ow = ow0; ow < ow1; ++ow) {
                unsigned long long iw_s = fire_w13_adapt_start(ow, w_in, w_out);
                unsigned long long iw_e = fire_w13_adapt_end(ow, w_in, w_out);
                if (iw < iw_s || iw >= iw_e) continue;
                unsigned long long kw = iw_e - iw_s;
                double denom = (double)(kh * kw);
                double gv = fire_w13_load_f64(grad_out, go_off + o_base + oh * w_out + ow, dtype_code);
                acc += gv / denom;
            }
        }
        fire_w13_store_f64(grad_in, gid, dtype_code, acc);
    }
}
"#
);

// ============================================================================
// 9. Adaptive Max Pool 2D Backward (`adaptive_max_pool2d_bwd_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA kernel for `adaptive_max_pool2d_backward` (atomic-free
/// gather-by-input-pixel with bounds-checked index validation via `oob_flag`).
pub const CUDA_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void adaptive_max_pool2d_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    const int* __restrict__ indices,
    unsigned char* __restrict__ grad_in,
    unsigned int* __restrict__ oob_flag,
    unsigned long long go_off,
    unsigned long long idx_off,
    unsigned long long planes,
    unsigned long long in_plane,
    unsigned long long out_plane,
    int dtype_code
) {
    unsigned long long total = planes * in_plane;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long p = gid / in_plane;
        unsigned long long in_pos = gid - p * in_plane;
        unsigned long long o_base = p * out_plane;
        double acc = 0.0;

        for (unsigned long long o = 0ULL; o < out_plane; ++o) {
            int idx = indices[idx_off + o_base + o];
            if (in_pos == 0ULL && (idx < 0 || (unsigned long long)idx >= in_plane)) {
                atomicOr(oob_flag, 1u);
            }
            if ((long long)idx == (long long)in_pos) {
                acc += fire_w13_load_f64(grad_out, go_off + o_base + o, dtype_code);
            }
        }
        fire_w13_store_f64(grad_in, gid, dtype_code, acc);
    }
}
"#
);

// ============================================================================
// 10. MoE Grouped GEMM Forward + Scaled + Backward (`grouped_mm_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA module for MoE grouped GEMM (`grouped_mm_kernel`) supporting all 4
/// PyTorch rank modes (`0=3D×3D`, `1=2D×3D`, `2=3D×2D`, `3=2D×2D`), `I32`/`I64` `offs`,
/// optional `bias`, optional `scale_a`/`scale_b`, plus bundled companion backward entry points
/// (`grouped_mm_bwd_a_kernel`, `grouped_mm_bwd_b_kernel`, `grouped_mm_bwd_bias_kernel`).
pub const CUDA_WAVE13_GROUPED_MM_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
__device__ __forceinline__ unsigned long long fire_gmm_read_off(
    const unsigned char* offs,
    unsigned long long off_base,
    unsigned long long idx,
    int offs_is_i64
) {
    if (offs_is_i64 != 0) {
        long long v = ((const long long*)offs)[off_base + idx];
        return (v > 0LL) ? (unsigned long long)v : 0ULL;
    }
    int v = ((const int*)offs)[off_base + idx];
    return (v > 0) ? (unsigned long long)v : 0ULL;
}

__device__ __forceinline__ unsigned long long fire_gmm_find_group(
    const unsigned char* offs,
    unsigned long long off_base,
    unsigned long long groups,
    int offs_is_i64,
    unsigned long long coord
) {
    unsigned long long lo = 0ULL;
    unsigned long long hi = groups;
    while (lo < hi) {
        unsigned long long mid = lo + ((hi - lo) >> 1ULL);
        unsigned long long end_v = fire_gmm_read_off(offs, off_base, mid, offs_is_i64);
        if (coord < end_v) {
            hi = mid;
        } else {
            lo = mid + 1ULL;
        }
    }
    return lo;
}

__device__ __forceinline__ double fire_gmm_read_scale(
    const unsigned char* buf,
    unsigned long long base_off,
    unsigned int mode,
    unsigned long long g_stride,
    unsigned long long a_stride,
    unsigned long long g_idx,
    unsigned long long axis_idx,
    int dt
) {
    if (mode == 0u || buf == 0) return 1.0;
    unsigned long long idx = base_off;
    if (mode == 2u) idx += g_idx * g_stride;
    else if (mode == 3u) idx += axis_idx * a_stride;
    else if (mode == 4u) idx += g_idx * g_stride + axis_idx * a_stride;
    return fire_w13_load_f64(buf, idx, dt);
}

__device__ __forceinline__ double fire_gmm_read_bias(
    const unsigned char* buf,
    unsigned long long base_off,
    unsigned int mode,
    unsigned long long g_stride,
    unsigned long long n_stride,
    unsigned long long g_idx,
    unsigned long long c_idx,
    int dt
) {
    if (mode == 0u || buf == 0) return 0.0;
    unsigned long long idx = base_off;
    if (mode == 1u) idx += g_idx * g_stride + c_idx * n_stride;
    else if (mode == 2u) idx += c_idx * n_stride;
    else if (mode == 3u) idx += g_idx * g_stride;
    return fire_w13_load_f64(buf, idx, dt);
}

extern "C" __global__ void grouped_mm_kernel(
    const unsigned char* __restrict__ mat_a,
    const unsigned char* __restrict__ mat_b,
    const unsigned char* __restrict__ offs,
    const unsigned char* __restrict__ bias,
    const unsigned char* __restrict__ scale_a,
    const unsigned char* __restrict__ scale_b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long offs_off,
    unsigned long long bias_off,
    unsigned long long sa_off,
    unsigned long long sb_off,
    unsigned int mode,
    unsigned long long groups,
    unsigned long long dim_m,
    unsigned long long dim_k,
    unsigned long long dim_n,
    int offs_is_i64,
    unsigned int bias_mode,
    unsigned long long bias_gs,
    unsigned long long bias_ns,
    unsigned int sa_mode,
    unsigned long long sa_gs,
    unsigned long long sa_as,
    unsigned int sb_mode,
    unsigned long long sb_gs,
    unsigned long long sb_as,
    int a_dt,
    int b_dt,
    int out_dt,
    int bias_dt,
    int sa_dt,
    int sb_dt
) {
    unsigned long long total = (mode == 0u || mode == 3u)
        ? (groups * dim_m * dim_n)
        : (dim_m * dim_n);
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        double acc = 0.0;
        unsigned long long g_idx = 0ULL;
        unsigned long long r_idx = 0ULL;
        unsigned long long c_idx = 0ULL;

        if (mode == 0u) {
            c_idx = gid % dim_n;
            unsigned long long tmp = gid / dim_n;
            r_idx = tmp % dim_m;
            g_idx = tmp / dim_m;
            unsigned long long a_row = (g_idx * dim_m + r_idx) * dim_k;
            unsigned long long b_grp = g_idx * dim_k * dim_n;
            for (unsigned long long p = 0ULL; p < dim_k; ++p) {
                double va = fire_w13_load_f64(mat_a, a_off + a_row + p, a_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + b_grp + p * dim_n + c_idx, b_dt);
                acc += va * vb;
            }
        } else if (mode == 1u) {
            r_idx = gid / dim_n;
            c_idx = gid - r_idx * dim_n;
            g_idx = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, r_idx);
            if (g_idx >= groups) {
                fire_w13_store_f64(out, gid, out_dt, 0.0);
                continue;
            }
            unsigned long long a_row = r_idx * dim_k;
            unsigned long long b_grp = g_idx * dim_k * dim_n;
            for (unsigned long long p = 0ULL; p < dim_k; ++p) {
                double va = fire_w13_load_f64(mat_a, a_off + a_row + p, a_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + b_grp + p * dim_n + c_idx, b_dt);
                acc += va * vb;
            }
        } else if (mode == 2u) {
            r_idx = gid / dim_n;
            c_idx = gid - r_idx * dim_n;
            g_idx = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, c_idx);
            if (g_idx >= groups) {
                fire_w13_store_f64(out, gid, out_dt, 0.0);
                continue;
            }
            unsigned long long a_row = (g_idx * dim_m + r_idx) * dim_k;
            for (unsigned long long p = 0ULL; p < dim_k; ++p) {
                double va = fire_w13_load_f64(mat_a, a_off + a_row + p, a_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + p * dim_n + c_idx, b_dt);
                acc += va * vb;
            }
        } else {
            c_idx = gid % dim_n;
            unsigned long long tmp = gid / dim_n;
            r_idx = tmp % dim_m;
            g_idx = tmp / dim_m;
            unsigned long long k_start = (g_idx == 0ULL)
                ? 0ULL
                : fire_gmm_read_off(offs, offs_off, g_idx - 1ULL, offs_is_i64);
            unsigned long long k_end = fire_gmm_read_off(offs, offs_off, g_idx, offs_is_i64);
            unsigned long long a_row = r_idx * dim_k;
            for (unsigned long long p = k_start; p < k_end; ++p) {
                double va = fire_w13_load_f64(mat_a, a_off + a_row + p, a_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + p * dim_n + c_idx, b_dt);
                acc += va * vb;
            }
        }

        double sc_a = fire_gmm_read_scale(scale_a, sa_off, sa_mode, sa_gs, sa_as, g_idx, r_idx, sa_dt);
        double sc_b = fire_gmm_read_scale(scale_b, sb_off, sb_mode, sb_gs, sb_as, g_idx, c_idx, sb_dt);
        double bv = fire_gmm_read_bias(bias, bias_off, bias_mode, bias_gs, bias_ns, g_idx, c_idx, bias_dt);
        fire_w13_store_f64(out, gid, out_dt, acc * (sc_a * sc_b) + bv);
    }
}

extern "C" __global__ void grouped_mm_bwd_a_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ mat_b,
    const unsigned char* __restrict__ offs,
    unsigned char* __restrict__ grad_a,
    unsigned long long go_off,
    unsigned long long b_off,
    unsigned long long offs_off,
    unsigned int mode,
    unsigned long long groups,
    unsigned long long dim_m,
    unsigned long long dim_k,
    unsigned long long dim_n,
    int offs_is_i64,
    int go_dt,
    int b_dt,
    int out_dt
) {
    unsigned long long total = (mode == 0u || mode == 2u)
        ? (groups * dim_m * dim_k)
        : (dim_m * dim_k);
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        double acc = 0.0;
        if (mode == 0u) {
            unsigned long long p = gid % dim_k;
            unsigned long long tmp = gid / dim_k;
            unsigned long long r = tmp % dim_m;
            unsigned long long g = tmp / dim_m;
            unsigned long long go_row = (g * dim_m + r) * dim_n;
            unsigned long long b_row = (g * dim_k + p) * dim_n;
            for (unsigned long long c = 0ULL; c < dim_n; ++c) {
                double gv = fire_w13_load_f64(grad_out, go_off + go_row + c, go_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + b_row + c, b_dt);
                acc += gv * vb;
            }
        } else if (mode == 1u) {
            unsigned long long r = gid / dim_k;
            unsigned long long p = gid - r * dim_k;
            unsigned long long g = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, r);
            if (g < groups) {
                unsigned long long go_row = r * dim_n;
                unsigned long long b_row = (g * dim_k + p) * dim_n;
                for (unsigned long long c = 0ULL; c < dim_n; ++c) {
                    double gv = fire_w13_load_f64(grad_out, go_off + go_row + c, go_dt);
                    double vb = fire_w13_load_f64(mat_b, b_off + b_row + c, b_dt);
                    acc += gv * vb;
                }
            }
        } else if (mode == 2u) {
            unsigned long long p = gid % dim_k;
            unsigned long long tmp = gid / dim_k;
            unsigned long long r = tmp % dim_m;
            unsigned long long g = tmp / dim_m;
            unsigned long long c_start = (g == 0ULL)
                ? 0ULL
                : fire_gmm_read_off(offs, offs_off, g - 1ULL, offs_is_i64);
            unsigned long long c_end = fire_gmm_read_off(offs, offs_off, g, offs_is_i64);
            unsigned long long go_row = r * dim_n;
            unsigned long long b_row = p * dim_n;
            for (unsigned long long c = c_start; c < c_end; ++c) {
                double gv = fire_w13_load_f64(grad_out, go_off + go_row + c, go_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + b_row + c, b_dt);
                acc += gv * vb;
            }
        } else {
            unsigned long long r = gid / dim_k;
            unsigned long long p = gid - r * dim_k;
            unsigned long long g = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, p);
            if (g < groups) {
                unsigned long long go_row = (g * dim_m + r) * dim_n;
                unsigned long long b_row = p * dim_n;
                for (unsigned long long c = 0ULL; c < dim_n; ++c) {
                    double gv = fire_w13_load_f64(grad_out, go_off + go_row + c, go_dt);
                    double vb = fire_w13_load_f64(mat_b, b_off + b_row + c, b_dt);
                    acc += gv * vb;
                }
            }
        }
        fire_w13_store_f64(grad_a, gid, out_dt, acc);
    }
}

extern "C" __global__ void grouped_mm_bwd_b_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ mat_a,
    const unsigned char* __restrict__ offs,
    unsigned char* __restrict__ grad_b,
    unsigned long long go_off,
    unsigned long long a_off,
    unsigned long long offs_off,
    unsigned int mode,
    unsigned long long groups,
    unsigned long long dim_m,
    unsigned long long dim_k,
    unsigned long long dim_n,
    int offs_is_i64,
    int go_dt,
    int a_dt,
    int out_dt
) {
    unsigned long long total = (mode == 0u || mode == 1u)
        ? (groups * dim_k * dim_n)
        : (dim_k * dim_n);
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        double acc = 0.0;
        if (mode == 0u) {
            unsigned long long c = gid % dim_n;
            unsigned long long tmp = gid / dim_n;
            unsigned long long p = tmp % dim_k;
            unsigned long long g = tmp / dim_k;
            for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                double va = fire_w13_load_f64(mat_a, a_off + (g * dim_m + r) * dim_k + p, a_dt);
                double gv = fire_w13_load_f64(grad_out, go_off + (g * dim_m + r) * dim_n + c, go_dt);
                acc += va * gv;
            }
        } else if (mode == 1u) {
            unsigned long long c = gid % dim_n;
            unsigned long long tmp = gid / dim_n;
            unsigned long long p = tmp % dim_k;
            unsigned long long g = tmp / dim_k;
            unsigned long long r_start = (g == 0ULL)
                ? 0ULL
                : fire_gmm_read_off(offs, offs_off, g - 1ULL, offs_is_i64);
            unsigned long long r_end = fire_gmm_read_off(offs, offs_off, g, offs_is_i64);
            for (unsigned long long r = r_start; r < r_end; ++r) {
                double va = fire_w13_load_f64(mat_a, a_off + r * dim_k + p, a_dt);
                double gv = fire_w13_load_f64(grad_out, go_off + r * dim_n + c, go_dt);
                acc += va * gv;
            }
        } else if (mode == 2u) {
            unsigned long long p = gid / dim_n;
            unsigned long long c = gid - p * dim_n;
            unsigned long long g = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, c);
            if (g < groups) {
                for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                    double va = fire_w13_load_f64(mat_a, a_off + (g * dim_m + r) * dim_k + p, a_dt);
                    double gv = fire_w13_load_f64(grad_out, go_off + r * dim_n + c, go_dt);
                    acc += va * gv;
                }
            }
        } else {
            unsigned long long p = gid / dim_n;
            unsigned long long c = gid - p * dim_n;
            unsigned long long g = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, p);
            if (g < groups) {
                for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                    double va = fire_w13_load_f64(mat_a, a_off + r * dim_k + p, a_dt);
                    double gv = fire_w13_load_f64(grad_out, go_off + (g * dim_m + r) * dim_n + c, go_dt);
                    acc += va * gv;
                }
            }
        }
        fire_w13_store_f64(grad_b, gid, out_dt, acc);
    }
}

extern "C" __global__ void grouped_mm_bwd_bias_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ offs,
    unsigned char* __restrict__ grad_bias,
    unsigned long long go_off,
    unsigned long long offs_off,
    unsigned int mode,
    unsigned long long groups,
    unsigned long long dim_m,
    unsigned long long dim_n,
    int offs_is_i64,
    int go_dt,
    int out_dt
) {
    unsigned long long total = (mode == 2u) ? dim_n : (groups * dim_n);
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        double acc = 0.0;
        if (mode == 0u || mode == 3u) {
            unsigned long long g = gid / dim_n;
            unsigned long long c = gid - g * dim_n;
            for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                acc += fire_w13_load_f64(grad_out, go_off + (g * dim_m + r) * dim_n + c, go_dt);
            }
        } else if (mode == 1u) {
            unsigned long long g = gid / dim_n;
            unsigned long long c = gid - g * dim_n;
            unsigned long long r_start = (g == 0ULL)
                ? 0ULL
                : fire_gmm_read_off(offs, offs_off, g - 1ULL, offs_is_i64);
            unsigned long long r_end = fire_gmm_read_off(offs, offs_off, g, offs_is_i64);
            for (unsigned long long r = r_start; r < r_end; ++r) {
                acc += fire_w13_load_f64(grad_out, go_off + r * dim_n + c, go_dt);
            }
        } else {
            unsigned long long c = gid;
            unsigned long long g = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, c);
            if (g < groups) {
                for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                    acc += fire_w13_load_f64(grad_out, go_off + r * dim_n + c, go_dt);
                }
            }
        }
        fire_w13_store_f64(grad_bias, gid, out_dt, acc);
    }
}
"#
);

// ============================================================================
// 11. N-D Kronecker Product & 1D Unfold View Backward (`kron_nd_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA module for N-D Kronecker product (`kron_nd_kernel`, all 17 dtypes)
/// and race-free gather-by-input-element `unfold1d_view_backward_kernel` (all float + complex dtypes).
pub const CUDA_WAVE13_KRON_ND_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    r#"
extern "C" __global__ void kron_nd_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    const unsigned long long* __restrict__ meta,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long out_numel,
    unsigned int max_rank,
    int a_dt,
    int b_dt,
    int out_dt
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < out_numel;
         gid += step) {
        unsigned long long rem = gid;
        unsigned long long a_idx = a_off;
        unsigned long long b_idx = b_off;
        for (int d = (int)max_rank - 1; d >= 0; --d) {
            unsigned long long od = meta[(unsigned int)d];
            unsigned long long coord = rem % od;
            rem /= od;
            unsigned long long bd = meta[max_rank * 2u + (unsigned int)d];
            unsigned long long a_coord = coord / bd;
            unsigned long long b_coord = coord - a_coord * bd;
            a_idx += a_coord * meta[max_rank + (unsigned int)d];
            b_idx += b_coord * meta[max_rank * 3u + (unsigned int)d];
        }

        if (fire_dt17_is_complex(out_dt) != 0) {
            double ar = fire_dt17_load_real_f64(a, a_idx, a_dt);
            double ai = fire_dt17_load_imag_f64(a, a_idx, a_dt);
            double br = fire_dt17_load_real_f64(b, b_idx, b_dt);
            double bi = fire_dt17_load_imag_f64(b, b_idx, b_dt);
            fire_dt17_store_complex_f64(out, gid, out_dt, ar * br - ai * bi, ar * bi + ai * br);
        } else if (fire_dt17_is_float(out_dt) != 0) {
            double va = fire_dt17_load_real_f64(a, a_idx, a_dt);
            double vb = fire_dt17_load_real_f64(b, b_idx, b_dt);
            fire_dt17_store_from_f64(out, gid, out_dt, va * vb);
        } else if (out_dt == 6) {
            unsigned long long va = fire_dt17_load_u64(a, a_idx, a_dt);
            unsigned long long vb = fire_dt17_load_u64(b, b_idx, b_dt);
            out[gid] = (va != 0ULL && vb != 0ULL) ? (unsigned char)1u : (unsigned char)0u;
        } else {
            unsigned long long va = fire_dt17_load_u64(a, a_idx, a_dt);
            unsigned long long vb = fire_dt17_load_u64(b, b_idx, b_dt);
            fire_dt17_store_from_u64(out, gid, out_dt, va * vb);
        }
    }
}

extern "C" __global__ void unfold1d_view_backward_kernel(
    const unsigned char* __restrict__ grad_out,
    unsigned char* __restrict__ grad_in,
    unsigned long long go_off,
    unsigned long long outer,
    unsigned long long in_dim_len,
    unsigned long long inner,
    unsigned long long num_windows,
    unsigned long long win_size,
    unsigned long long win_step,
    int dt17
) {
    unsigned long long total = outer * in_dim_len * inner;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_cplx = fire_dt17_is_complex(dt17);

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long i = gid % inner;
        unsigned long long tmp = gid / inner;
        unsigned long long d_idx = tmp % in_dim_len;
        unsigned long long o = tmp / in_dim_len;

        double acc_re = 0.0;
        double acc_im = 0.0;
        if (win_size > 0ULL && num_windows > 0ULL) {
            unsigned long long w_start = (d_idx + 1ULL > win_size)
                ? ((d_idx - win_size + win_step) / win_step)
                : 0ULL;
            unsigned long long w_end = d_idx / win_step + 1ULL;
            if (w_end > num_windows) w_end = num_windows;
            for (unsigned long long w = w_start; w < w_end; ++w) {
                unsigned long long base_d = w * win_step;
                if (d_idx < base_d || d_idx >= base_d + win_size) continue;
                unsigned long long k = d_idx - base_d;
                unsigned long long g_idx = (((o * num_windows + w) * inner + i) * win_size) + k;
                acc_re += fire_dt17_load_real_f64(grad_out, go_off + g_idx, dt17);
                if (is_cplx != 0) {
                    acc_im += fire_dt17_load_imag_f64(grad_out, go_off + g_idx, dt17);
                }
            }
        }
        if (is_cplx != 0) {
            fire_dt17_store_complex_f64(grad_in, gid, dt17, acc_re, acc_im);
        } else {
            fire_dt17_store_from_f64(grad_in, gid, dt17, acc_re);
        }
    }
}
"#
);

// ============================================================================
// 12. Renorm Lp + Hardshrink Fwd/Bwd + 17-DType Ops (`renorm_lp_kernel`)
// ============================================================================

/// Standalone NVRTC CUDA module for sub-tensor Lp norm clamping (`renorm_lp_kernel` &
/// `renorm_lp_bwd_kernel`), `hardshrink_fwd_kernel` & `hardshrink_bwd_kernel`, plus the full
/// 17-dtype CUDA primitives (`cast_17dtype_kernel`, `contiguous_copy_17dtype_kernel`,
/// `int17_unary_kernel`, `int17_binary_kernel`, `int17_bitwise_kernel`, `int17_compare_kernel`,
/// `int17_reduce_kernel`, `int17_pred_kernel`, `int17_where_kernel`, `int17_gather_kernel`,
/// `int17_index_select_kernel`).
pub const CUDA_WAVE13_RENORM_LP_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    r#"
__device__ __forceinline__ double fire_w13_sign_f64(double x) {
    if (fire_w13_isnan_f64(x) != 0) return x;
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return 0.0;
}

__device__ __forceinline__ double fire_w13_slice_pnorm(
    const unsigned char* x,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    unsigned long long slice_i,
    double p,
    int dtype_code
) {
    double max_abs = 0.0;
    int has_nan = 0;
    for (unsigned long long o = 0ULL; o < outer; ++o) {
        unsigned long long base = (o * axis_len + slice_i) * inner;
        for (unsigned long long k = 0ULL; k < inner; ++k) {
            double v = fire_w13_load_f64(x, x_off + base + k, dtype_code);
            if (fire_w13_isnan_f64(v) != 0) {
                has_nan = 1;
            } else {
                double a = fabs(v);
                if (a > max_abs) max_abs = a;
            }
        }
    }
    if (has_nan != 0) return fire_w13_nan_f64();
    if (fire_w13_isinf_f64(p) != 0 || max_abs == 0.0 || fire_w13_isinf_f64(max_abs) != 0) {
        return max_abs;
    }
    if (p == 1.0) {
        double sum = 0.0;
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long base = (o * axis_len + slice_i) * inner;
            for (unsigned long long k = 0ULL; k < inner; ++k) {
                sum += fabs(fire_w13_load_f64(x, x_off + base + k, dtype_code));
            }
        }
        return sum;
    }
    if (p == 2.0) {
        double sum_sq = 0.0;
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long base = (o * axis_len + slice_i) * inner;
            for (unsigned long long k = 0ULL; k < inner; ++k) {
                double sc = fabs(fire_w13_load_f64(x, x_off + base + k, dtype_code)) / max_abs;
                sum_sq += sc * sc;
            }
        }
        return max_abs * sqrt(sum_sq);
    }
    double sum_p = 0.0;
    for (unsigned long long o = 0ULL; o < outer; ++o) {
        unsigned long long base = (o * axis_len + slice_i) * inner;
        for (unsigned long long k = 0ULL; k < inner; ++k) {
            double sc = fabs(fire_w13_load_f64(x, x_off + base + k, dtype_code)) / max_abs;
            sum_p += pow(sc, p);
        }
    }
    return max_abs * pow(sum_p, 1.0 / p);
}

extern "C" __global__ void renorm_lp_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    double p,
    double maxnorm,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long slice_i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         slice_i < axis_len;
         slice_i += step) {
        double norm = fire_w13_slice_pnorm(x, x_off, outer, axis_len, inner, slice_i, p, dtype_code);
        double scale = (norm > maxnorm) ? (maxnorm / (norm + 1.0e-7)) : 1.0;
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long base = (o * axis_len + slice_i) * inner;
            for (unsigned long long k = 0ULL; k < inner; ++k) {
                double v = fire_w13_load_f64(x, x_off + base + k, dtype_code);
                fire_w13_store_f64(out, base + k, dtype_code, v * scale);
            }
        }
    }
}

extern "C" __global__ void renorm_lp_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_in,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    double p,
    double maxnorm,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int p_is_inf = fire_w13_isinf_f64(p);
    for (unsigned long long slice_i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         slice_i < axis_len;
         slice_i += step) {
        double norm = fire_w13_slice_pnorm(x, x_off, outer, axis_len, inner, slice_i, p, dtype_code);
        if (fire_w13_isnan_f64(norm) != 0 || norm <= maxnorm) {
            for (unsigned long long o = 0ULL; o < outer; ++o) {
                unsigned long long base = (o * axis_len + slice_i) * inner;
                for (unsigned long long k = 0ULL; k < inner; ++k) {
                    double gv = fire_w13_load_f64(grad_out, go_off + base + k, dtype_code);
                    fire_w13_store_f64(grad_in, base + k, dtype_code, gv);
                }
            }
            continue;
        }
        double dot_gx = 0.0;
        unsigned long long inf_ties = 0ULL;
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long base = (o * axis_len + slice_i) * inner;
            for (unsigned long long k = 0ULL; k < inner; ++k) {
                double gv = fire_w13_load_f64(grad_out, go_off + base + k, dtype_code);
                double xv = fire_w13_load_f64(x, x_off + base + k, dtype_code);
                dot_gx += gv * xv;
                if (p_is_inf != 0 && (fabs(xv) == norm || fire_w13_isnan_f64(xv) != 0)) {
                    inf_ties += 1ULL;
                }
            }
        }
        double invnorm = 1.0 / (norm + 1.0e-7);
        double scale = maxnorm * invnorm;
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long base = (o * axis_len + slice_i) * inner;
            for (unsigned long long k = 0ULL; k < inner; ++k) {
                double gv = fire_w13_load_f64(grad_out, go_off + base + k, dtype_code);
                double xv = fire_w13_load_f64(x, x_off + base + k, dtype_code);
                double nb = 0.0;
                if (p == 1.0) {
                    nb = fire_w13_sign_f64(xv) * dot_gx;
                } else if (p == 2.0) {
                    nb = (norm == 0.0) ? 0.0 : (dot_gx * (xv / norm));
                } else if (p_is_inf != 0) {
                    if ((fabs(xv) == norm || fire_w13_isnan_f64(xv) != 0) && inf_ties > 0ULL) {
                        nb = fire_w13_sign_f64(xv) * (dot_gx / (double)inf_ties);
                    }
                } else if (xv != 0.0 && norm != 0.0) {
                    nb = fire_w13_sign_f64(xv) * pow(fabs(xv) / norm, p - 1.0) * dot_gx;
                }
                double dx = scale * (gv - invnorm * nb);
                fire_w13_store_f64(grad_in, base + k, dtype_code, dx);
            }
        }
    }
}

extern "C" __global__ void hardshrink_fwd_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long n,
    double lambd,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        double v = fire_w13_load_f64(x, x_off + gid, dtype_code);
        double res = (v >= -lambd && v <= lambd) ? 0.0 : v;
        fire_w13_store_f64(out, gid, dtype_code, res);
    }
}

extern "C" __global__ void hardshrink_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_in,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long n,
    double lambd,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        double g = fire_w13_load_f64(grad_out, go_off + gid, dtype_code);
        double v = fire_w13_load_f64(x, x_off + gid, dtype_code);
        double res = (v >= -lambd && v <= lambd) ? 0.0 : g;
        fire_w13_store_f64(grad_in, gid, dtype_code, res);
    }
}

extern "C" __global__ void cast_17dtype_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    const unsigned long long* __restrict__ meta,
    unsigned long long src_off,
    unsigned long long n,
    unsigned int rank,
    int is_contig,
    int src_dt,
    int dst_dt
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        unsigned long long s_idx = src_off + gid;
        if (is_contig == 0 && rank > 0u) {
            unsigned long long rem = gid;
            s_idx = src_off;
            for (int d = (int)rank - 1; d >= 0; --d) {
                unsigned long long dim_d = meta[(unsigned int)d];
                unsigned long long coord = rem % dim_d;
                rem /= dim_d;
                s_idx += coord * meta[rank + (unsigned int)d];
            }
        }
        if (fire_dt17_is_complex(src_dt) != 0) {
            double re = fire_dt17_load_real_f64(src, s_idx, src_dt);
            double im = fire_dt17_load_imag_f64(src, s_idx, src_dt);
            if (fire_dt17_is_complex(dst_dt) != 0) {
                fire_dt17_store_complex_f64(dst, gid, dst_dt, re, im);
            } else if (dst_dt == 6) {
                dst[gid] = (re != 0.0 || im != 0.0) ? (unsigned char)1u : (unsigned char)0u;
            } else {
                fire_dt17_store_from_f64(dst, gid, dst_dt, re);
            }
        } else if (fire_dt17_is_float(src_dt) != 0) {
            double v = fire_dt17_load_real_f64(src, s_idx, src_dt);
            fire_dt17_store_from_f64(dst, gid, dst_dt, v);
        } else if (fire_dt17_is_unsigned_int(src_dt) != 0) {
            unsigned long long v = fire_dt17_load_u64(src, s_idx, src_dt);
            fire_dt17_store_from_u64(dst, gid, dst_dt, v);
        } else {
            long long v = fire_dt17_load_i64(src, s_idx, src_dt);
            fire_dt17_store_from_i64(dst, gid, dst_dt, v);
        }
    }
}

extern "C" __global__ void contiguous_copy_17dtype_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    const unsigned long long* __restrict__ meta,
    unsigned long long src_off,
    unsigned long long n,
    unsigned int rank,
    unsigned int elem_bytes
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        unsigned long long s_idx = src_off;
        if (rank > 0u) {
            unsigned long long rem = gid;
            for (int d = (int)rank - 1; d >= 0; --d) {
                unsigned long long dim_d = meta[(unsigned int)d];
                unsigned long long coord = rem % dim_d;
                rem /= dim_d;
                s_idx += coord * meta[rank + (unsigned int)d];
            }
        }
        unsigned long long sb = s_idx * (unsigned long long)elem_bytes;
        unsigned long long db = gid * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            dst[db + k] = src[sb + k];
        }
    }
}

extern "C" __global__ void int17_unary_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long n,
    unsigned int op_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_u = fire_dt17_is_unsigned_int(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        if (is_u != 0) {
            unsigned long long v = fire_dt17_load_u64(x, x_off + gid, dt17);
            unsigned long long r = v;
            if (op_code == 0u) r = (unsigned long long)(0ULL - v);
            else if (op_code == 1u || op_code == 8u) r = v;
            else if (op_code == 13u) r = v * v;
            else if (op_code == 28u) r = (v > 0ULL) ? 1ULL : 0ULL;
            fire_dt17_store_from_u64(out, gid, dt17, r);
        } else {
            long long v = fire_dt17_load_i64(x, x_off + gid, dt17);
            long long r = v;
            if (op_code == 0u) r = (long long)(0ULL - (unsigned long long)v);
            else if (op_code == 1u) r = (v < 0LL) ? (long long)(0ULL - (unsigned long long)v) : v;
            else if (op_code == 8u) r = (v > 0LL) ? v : 0LL;
            else if (op_code == 13u) r = (long long)((unsigned long long)v * (unsigned long long)v);
            else if (op_code == 28u) r = (v > 0LL) ? 1LL : ((v < 0LL) ? -1LL : 0LL);
            fire_dt17_store_from_i64(out, gid, dt17, r);
        }
    }
}

extern "C" __global__ void int17_binary_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_u = fire_dt17_is_unsigned_int(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        if (is_u != 0) {
            unsigned long long av = fire_dt17_load_u64(a, a_off + gid, dt17);
            unsigned long long bv = fire_dt17_load_u64(b, b_off + gid, dt17);
            unsigned long long r = 0ULL;
            if (op_code == 0u) r = av + bv;
            else if (op_code == 1u) r = av - bv;
            else if (op_code == 2u) r = av * bv;
            else if (op_code == 3u) r = (bv != 0ULL) ? (av / bv) : 0ULL;
            else if (op_code == 4u) r = (av > bv) ? av : bv;
            else r = (av < bv) ? av : bv;
            fire_dt17_store_from_u64(out, gid, dt17, r);
        } else {
            long long av = fire_dt17_load_i64(a, a_off + gid, dt17);
            long long bv = fire_dt17_load_i64(b, b_off + gid, dt17);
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
            fire_dt17_store_from_i64(out, gid, dt17, r);
        }
    }
}

extern "C" __global__ void int17_bitwise_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned int bits = 64u;
    if (dt17 == 4 || dt17 == 5 || dt17 == 6) bits = 8u;
    else if (dt17 == 13 || dt17 == 14) bits = 16u;
    else if (dt17 == 3 || dt17 == 15) bits = 32u;
    unsigned long long mask = (bits == 64u) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << bits) - 1ULL);
    int is_u = fire_dt17_is_unsigned_int(dt17);

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        if (dt17 == 6) {
            unsigned char av = (a[a_off + gid] != 0u) ? 1u : 0u;
            unsigned char bv = (b != 0 && b[b_off + gid] != 0u) ? 1u : 0u;
            unsigned char r = 0u;
            if (op_code == 0u) r = (unsigned char)(av & bv);
            else if (op_code == 1u) r = (unsigned char)(av | bv);
            else if (op_code == 2u) r = (unsigned char)(av ^ bv);
            else if (op_code == 3u) r = (av == 0u) ? 1u : 0u;
            out[gid] = r;
            continue;
        }
        unsigned long long au = fire_dt17_load_u64(a, a_off + gid, dt17) & mask;
        unsigned long long bu = (b != 0) ? (fire_dt17_load_u64(b, b_off + gid, dt17) & mask) : 0ULL;
        if (op_code == 0u) {
            fire_dt17_store_from_u64(out, gid, dt17, (au & bu) & mask);
        } else if (op_code == 1u) {
            fire_dt17_store_from_u64(out, gid, dt17, (au | bu) & mask);
        } else if (op_code == 2u) {
            fire_dt17_store_from_u64(out, gid, dt17, (au ^ bu) & mask);
        } else if (op_code == 3u) {
            fire_dt17_store_from_u64(out, gid, dt17, (~au) & mask);
        } else if (op_code == 4u) {
            unsigned long long res = (bu < (unsigned long long)bits) ? ((au << bu) & mask) : 0ULL;
            fire_dt17_store_from_u64(out, gid, dt17, res);
        } else if (op_code == 6u || is_u != 0) {
            unsigned long long res = (bu < (unsigned long long)bits) ? (au >> bu) : 0ULL;
            fire_dt17_store_from_u64(out, gid, dt17, res);
        } else {
            long long ai = fire_dt17_load_i64(a, a_off + gid, dt17);
            long long bi = (b != 0) ? fire_dt17_load_i64(b, b_off + gid, dt17) : 0LL;
            long long res = 0LL;
            if (bi >= 0LL && bi < (long long)bits) {
                res = ai >> (unsigned int)bi;
            } else if (ai < 0LL) {
                res = -1LL;
            }
            fire_dt17_store_from_i64(out, gid, dt17, res);
        }
    }
}

extern "C" __global__ void int17_compare_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int cmp_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_flt = fire_dt17_is_float(dt17);
    int is_u = fire_dt17_is_unsigned_int(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        int res = 0;
        if (is_flt != 0) {
            double av = fire_dt17_load_real_f64(a, a_off + gid, dt17);
            double bv = fire_dt17_load_real_f64(b, b_off + gid, dt17);
            if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
            else res = (av >= bv) ? 1 : 0;
        } else if (is_u != 0 || dt17 == 6) {
            unsigned long long av = fire_dt17_load_u64(a, a_off + gid, dt17);
            unsigned long long bv = fire_dt17_load_u64(b, b_off + gid, dt17);
            if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
            else res = (av >= bv) ? 1 : 0;
        } else {
            long long av = fire_dt17_load_i64(a, a_off + gid, dt17);
            long long bv = fire_dt17_load_i64(b, b_off + gid, dt17);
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

extern "C" __global__ void int17_reduce_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int op_code,
    int in_dt17,
    int out_dt17
) {
    unsigned long long total = outer * inner;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_u = fire_dt17_is_unsigned_int(in_dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long o = gid / inner;
        unsigned long long inn = gid - o * inner;
        unsigned long long base = x_off + o * axis * inner + inn;
        if (is_u != 0) {
            unsigned long long acc = (op_code == 1u) ? 1ULL : 0ULL;
            if ((op_code == 2u || op_code == 3u) && axis > 0ULL) {
                acc = fire_dt17_load_u64(x, base, in_dt17);
            }
            for (unsigned long long k = 0ULL; k < axis; ++k) {
                unsigned long long v = fire_dt17_load_u64(x, base + k * inner, in_dt17);
                if (op_code == 0u) acc += v;
                else if (op_code == 1u) acc *= v;
                else if (op_code == 2u) { if (v > acc) acc = v; }
                else { if (v < acc) acc = v; }
            }
            fire_dt17_store_from_u64(out, gid, out_dt17, acc);
        } else {
            long long acc = (op_code == 1u) ? 1LL : 0LL;
            if ((op_code == 2u || op_code == 3u) && axis > 0ULL) {
                acc = fire_dt17_load_i64(x, base, in_dt17);
            }
            for (unsigned long long k = 0ULL; k < axis; ++k) {
                long long v = fire_dt17_load_i64(x, base + k * inner, in_dt17);
                if (op_code == 0u) acc = (long long)((unsigned long long)acc + (unsigned long long)v);
                else if (op_code == 1u) acc = (long long)((unsigned long long)acc * (unsigned long long)v);
                else if (op_code == 2u) { if (v > acc) acc = v; }
                else { if (v < acc) acc = v; }
            }
            fire_dt17_store_from_i64(out, gid, out_dt17, acc);
        }
    }
}

extern "C" __global__ void int17_pred_kernel(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ y,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long y_off,
    unsigned long long n,
    unsigned int op_code,
    double param0,
    double param1,
    double param2,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_flt = fire_dt17_is_float(dt17);
    int is_u = fire_dt17_is_unsigned_int(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        if (is_flt != 0) {
            double v = fire_dt17_load_real_f64(x, x_off + gid, dt17);
            if (op_code == 5u) {
                double r = v;
                if (fire_w13_isnan_f64(v) != 0) r = param0;
                else if (fire_w13_isinf_f64(v) != 0) r = (v > 0.0) ? param1 : param2;
                fire_dt17_store_from_f64(out, gid, dt17, r);
                continue;
            }
            int res = 0;
            if (op_code == 0u) res = fire_w13_isnan_f64(v);
            else if (op_code == 1u) res = fire_w13_isinf_f64(v);
            else if (op_code == 2u) res = (fire_w13_isnan_f64(v) == 0 && fire_w13_isinf_f64(v) == 0) ? 1 : 0;
            else if (op_code == 3u) res = (fire_w13_isinf_f64(v) != 0 && v > 0.0) ? 1 : 0;
            else if (op_code == 4u) res = (fire_w13_isinf_f64(v) != 0 && v < 0.0) ? 1 : 0;
            else {
                double w = (y != 0) ? fire_dt17_load_real_f64(y, y_off + gid, dt17) : 0.0;
                int equal_nan = (param2 != 0.0) ? 1 : 0;
                if (fire_w13_isnan_f64(v) != 0 && fire_w13_isnan_f64(w) != 0) res = equal_nan;
                else if (fire_w13_isnan_f64(v) != 0 || fire_w13_isnan_f64(w) != 0) res = 0;
                else if (v == w) res = 1;
                else if (fire_w13_isinf_f64(v) != 0 || fire_w13_isinf_f64(w) != 0) res = 0;
                else res = (fabs(v - w) <= (param1 + param0 * fabs(w))) ? 1 : 0;
            }
            out[gid] = (res != 0) ? (unsigned char)1u : (unsigned char)0u;
        } else {
            if (op_code == 5u) {
                if (is_u != 0) {
                    fire_dt17_store_from_u64(out, gid, dt17, fire_dt17_load_u64(x, x_off + gid, dt17));
                } else {
                    fire_dt17_store_from_i64(out, gid, dt17, fire_dt17_load_i64(x, x_off + gid, dt17));
                }
                continue;
            }
            int res = 0;
            if (op_code == 2u) {
                res = 1;
            } else if (op_code == 6u) {
                double v = fire_dt17_load_real_f64(x, x_off + gid, dt17);
                double w = (y != 0) ? fire_dt17_load_real_f64(y, y_off + gid, dt17) : 0.0;
                res = (fabs(v - w) <= (param1 + param0 * fabs(w))) ? 1 : 0;
            }
            out[gid] = (res != 0) ? (unsigned char)1u : (unsigned char)0u;
        }
    }
}

extern "C" __global__ void int17_where_kernel(
    const unsigned char* __restrict__ cond,
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long c_off,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int elem_bytes
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        int take_a = (cond[c_off + gid] != (unsigned char)0u) ? 1 : 0;
        const unsigned char* src = (take_a != 0) ? a : b;
        unsigned long long s_elem = (take_a != 0) ? (a_off + gid) : (b_off + gid);
        unsigned long long sb = s_elem * (unsigned long long)elem_bytes;
        unsigned long long db = gid * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            out[db + k] = src[sb + k];
        }
    }
}

extern "C" __global__ void int17_gather_kernel(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ index,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long x_off,
    unsigned long long idx_off,
    unsigned long long outer,
    unsigned long long src_dim,
    unsigned long long idx_dim,
    unsigned long long inner,
    int idx_is_i64,
    unsigned int elem_bytes
) {
    unsigned long long total = outer * idx_dim * inner;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long inn = gid % inner;
        unsigned long long tmp = gid / inner;
        unsigned long long o = tmp / idx_dim;
        long long raw_idx = (idx_is_i64 != 0)
            ? ((const long long*)index)[idx_off + gid]
            : (long long)(((const int*)index)[idx_off + gid]);
        if (raw_idx < 0LL || (unsigned long long)raw_idx >= src_dim) {
            atomicOr(err_flag, 1u);
            continue;
        }
        unsigned long long src_elem = x_off + (o * src_dim + (unsigned long long)raw_idx) * inner + inn;
        unsigned long long sb = src_elem * (unsigned long long)elem_bytes;
        unsigned long long db = gid * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            out[db + k] = x[sb + k];
        }
    }
}

extern "C" __global__ void int17_index_select_kernel(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ index,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long x_off,
    unsigned long long idx_off,
    unsigned long long outer,
    unsigned long long src_dim,
    unsigned long long idx_len,
    unsigned long long inner,
    int idx_is_i64,
    unsigned int elem_bytes
) {
    unsigned long long total = outer * idx_len * inner;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long inn = gid % inner;
        unsigned long long tmp = gid / inner;
        unsigned long long pos = tmp % idx_len;
        unsigned long long o = tmp / idx_len;
        long long raw_idx = (idx_is_i64 != 0)
            ? ((const long long*)index)[idx_off + pos]
            : (long long)(((const int*)index)[idx_off + pos]);
        if (raw_idx < 0LL || (unsigned long long)raw_idx >= src_dim) {
            atomicOr(err_flag, 1u);
            continue;
        }
        unsigned long long src_elem = x_off + (o * src_dim + (unsigned long long)raw_idx) * inner + inn;
        unsigned long long sb = src_elem * (unsigned long long)elem_bytes;
        unsigned long long db = gid * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            out[db + k] = x[sb + k];
        }
    }
}
"#
);

/// Returns all 12 Wave 13 standalone NVRTC CUDA C++ `(entry_symbol_name, source)` pairs.
pub fn wave13_cuda_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    vec![
        ("conv3d_bwd_input_kernel", CUDA_WAVE13_CONV3D_BWD_INPUT_SRC),
        (
            "conv3d_bwd_weight_kernel",
            CUDA_WAVE13_CONV3D_BWD_WEIGHT_SRC,
        ),
        ("conv3d_bwd_bias_kernel", CUDA_WAVE13_CONV3D_BWD_BIAS_SRC),
        (
            "conv_transpose2d_bwd_input_kernel",
            CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC,
        ),
        (
            "conv_transpose2d_bwd_weight_kernel",
            CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC,
        ),
        ("im2col_unfold2d_kernel", CUDA_WAVE13_IM2COL_UNFOLD2D_SRC),
        ("col2im_fold2d_kernel", CUDA_WAVE13_COL2IM_FOLD2D_SRC),
        (
            "adaptive_avg_pool2d_bwd_kernel",
            CUDA_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC,
        ),
        (
            "adaptive_max_pool2d_bwd_kernel",
            CUDA_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC,
        ),
        ("grouped_mm_kernel", CUDA_WAVE13_GROUPED_MM_SRC),
        ("kron_nd_kernel", CUDA_WAVE13_KRON_ND_SRC),
        ("renorm_lp_kernel", CUDA_WAVE13_RENORM_LP_SRC),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::{cuda_full_kernel_catalog, cuda_kernel_catalog_count};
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
                    let top = stack.pop();
                    assert_eq!(
                        top,
                        Some(expected),
                        "unbalanced delimiter '{ch}' in Wave 13 CUDA kernel '{entry}'"
                    );
                }
                _ => {}
            }
        }
        assert!(
            !in_string,
            "unterminated string literal in Wave 13 CUDA kernel '{entry}'"
        );
        assert!(
            stack.is_empty(),
            "unclosed delimiter(s) {stack:?} in Wave 13 CUDA kernel '{entry}'"
        );
    }

    fn assert_valid_entry_signature(entry: &str, src: &str) {
        assert!(!src.is_empty(), "empty CUDA source for '{entry}'");
        assert!(
            !src.contains("#include"),
            "Wave 13 CUDA kernel '{entry}' must compile standalone via NVRTC with zero #include directives"
        );
        let sig = format!(r#"extern "C" __global__ void {entry}("#);
        let sig_pos = src
            .find(&sig)
            .unwrap_or_else(|| panic!("Wave 13 CUDA kernel '{entry}' missing signature '{sig}'"));
        let after_sig = &src[sig_pos + sig.len()..];
        let close_paren = after_sig
            .find(')')
            .unwrap_or_else(|| panic!("Wave 13 CUDA kernel '{entry}' parameter list missing ')'"));
        let params = after_sig[..close_paren].trim();
        assert!(
            !params.is_empty(),
            "Wave 13 CUDA kernel '{entry}' must declare typed parameters"
        );
        let after_params = after_sig[close_paren + 1..].trim_start();
        assert!(
            after_params.starts_with('{'),
            "Wave 13 CUDA kernel '{entry}' signature must be followed by a function body"
        );
        assert_balanced_delimiters(entry, src);
    }

    #[test]
    fn wave13_cuda_catalog_has_12_unique_standalone_balanced_kernels() {
        let cat = wave13_cuda_kernel_catalog();
        assert_eq!(cat.len(), 12);

        let mut seen = HashSet::new();
        for &(entry, src) in &cat {
            assert!(
                seen.insert(entry),
                "duplicate Wave 13 CUDA kernel entry '{entry}'"
            );
            assert_valid_entry_signature(entry, src);
        }
        assert_eq!(seen.len(), 12);

        // Verify all bundled companion and 17-dtype entry points.
        for &(entry, src) in &[
            ("grouped_mm_bwd_a_kernel", CUDA_WAVE13_GROUPED_MM_SRC),
            ("grouped_mm_bwd_b_kernel", CUDA_WAVE13_GROUPED_MM_SRC),
            ("grouped_mm_bwd_bias_kernel", CUDA_WAVE13_GROUPED_MM_SRC),
            ("unfold1d_view_backward_kernel", CUDA_WAVE13_KRON_ND_SRC),
            ("renorm_lp_bwd_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("hardshrink_fwd_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("hardshrink_bwd_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("cast_17dtype_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("contiguous_copy_17dtype_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("int17_unary_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("int17_binary_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("int17_bitwise_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("int17_compare_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("int17_reduce_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("int17_pred_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("int17_where_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("int17_gather_kernel", CUDA_WAVE13_RENORM_LP_SRC),
            ("int17_index_select_kernel", CUDA_WAVE13_RENORM_LP_SRC),
        ] {
            assert_valid_entry_signature(entry, src);
        }
    }

    #[test]
    fn cuda_full_kernel_catalog_reaches_80_unique_standalone_kernels() {
        let full = cuda_full_kernel_catalog();
        assert_eq!(full.len(), 80);
        assert_eq!(cuda_kernel_catalog_count(), 80);

        let mut seen = HashSet::new();
        for &(entry, src) in &full {
            assert!(
                seen.insert(entry),
                "duplicate kernel entry '{entry}' in cuda_full_kernel_catalog"
            );
            assert_valid_entry_signature(entry, src);
        }
        assert_eq!(seen.len(), 80);
    }
}
