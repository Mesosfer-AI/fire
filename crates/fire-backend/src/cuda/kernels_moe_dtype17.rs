//! Wave 13 standalone NVRTC CUDA C++ kernels (+12 catalog kernels, total `56 -> 68`)
//! plus 17-dtype cast, contiguous copy, integer elementwise/reduce/compare/bitwise/predicate,
//! and indexing kernels.
//!
//! Every kernel source compiles standalone through NVIDIA NVRTC with zero `#include`
//! directives and zero external CUDA SDK header dependencies, reusing the self-contained
//! IEEE-754 F32/F16/BF16/F8E4M3Fn/F8E5M2 conversion preamble from [`crate::cuda::kernels`].

mod dtype17_longtail_src;
mod moe_grouped_src;

pub use dtype17_longtail_src::{CUDA_WAVE13_KRON_ND_SRC, CUDA_WAVE13_RENORM_LP_SRC};
pub use moe_grouped_src::CUDA_WAVE13_GROUPED_MM_SRC;

use fire_types::{DType, FireError, FireResult};

use crate::cuda::kernels_spatial_bwd::{
    CUDA_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC, CUDA_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC,
    CUDA_WAVE13_COL2IM_FOLD2D_SRC, CUDA_WAVE13_CONV3D_BWD_BIAS_SRC,
    CUDA_WAVE13_CONV3D_BWD_INPUT_SRC, CUDA_WAVE13_CONV3D_BWD_WEIGHT_SRC,
    CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC, CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC,
    CUDA_WAVE13_IM2COL_UNFOLD2D_SRC,
};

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
