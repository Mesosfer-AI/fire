//! Standalone NVRTC-compilable CUDA C++ kernel sources for NanoChat zero-fallback hot paths:
//! 1. Broadcast binary (`fire_cuda_binary_broadcast`) across `F32`/`F16`/`BF16` and all 8 integer
//!    dtypes (`I8..U64`) up to rank 8.
//! 2. Broadcast linear interpolation (`fire_cuda_lerp_scalar`, `fire_cuda_lerp_tensor`) up to rank 8.
//! 3. Elementwise clamp forward & backward (`fire_cuda_clamp`, `fire_cuda_clamp_bwd`).
//! 4. Fused extended cross-entropy forward, reduction finalize, backward, and valid-target counter
//!    (`fire_cuda_ce_ext_fwd`, `fire_cuda_ce_reduce_finalize`, `fire_cuda_ce_ext_bwd`,
//!    `fire_cuda_count_valid_targets`).
//! 5. Fused shared-memory `RMSNorm` backward (`fire_cuda_rms_norm_bwd`).
//! 6. Analytical unary backward (`fire_cuda_unary_bwd`) covering all 32 [`crate::UnaryOp`] variants.
//! 7. Native bounds-checked embedding forward & atomic backward (`fire_cuda_embedding_fwd`,
//!    `fire_cuda_embedding_bwd`).
//! 8. Half-split RoPE forward & backward (`fire_cuda_apply_rope_fwd`, `fire_cuda_apply_rope_bwd`).
//! 9. Strided in-place mutators (`fire_cuda_fill_strided`, `fire_cuda_copy_into_strided`,
//!    `fire_cuda_axpy_strided`) supporting all 17 dtypes / `F32`/`F16`/`BF16`.
//!
//! Every kernel compiles standalone via NVRTC with zero `#include` directives and zero external
//! CUDA SDK headers, reusing [`crate::cuda::kernels::cuda_dtype_header_str`].

pub mod broadcast_clamp_ce_src;
pub mod norm_unary_embed_optim_src;

pub use broadcast_clamp_ce_src::*;
pub use norm_unary_embed_optim_src::*;

use fire_types::{DType, FireError, FireResult};

/// By-value 2-operand broadcast descriptor passed to NVRTC kernels (`rank <= 8`).
///
/// Exact C ABI layout: `200` bytes, `8`-byte aligned. The last word selects a scale layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Broadcast2Meta {
    pub dims: [u64; 8],
    pub sa: [i64; 8],
    pub sb: [i64; 8],
    pub rank: u32,
    pub scale_layout: u32,
}

/// By-value 3-operand broadcast descriptor passed to NVRTC kernels (`rank <= 8`).
///
/// Exact C ABI layout: `264` bytes, `8`-byte aligned (`dims[8]`, `sa[8]`, `sb[8]`, `sc[8]`, `rank`, `_pad`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Broadcast3Meta {
    pub dims: [u64; 8],
    pub sa: [i64; 8],
    pub sb: [i64; 8],
    pub sc: [i64; 8],
    pub rank: u32,
    pub _pad: u32,
}

/// By-value 1-operand strided view descriptor passed to NVRTC kernels (`rank <= 8`).
///
/// Exact C ABI layout: `136` bytes, `8`-byte aligned (`dims[8]`, `strides[8]`, `rank`, `_pad`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Strided1Meta {
    pub dims: [u64; 8],
    pub strides: [i64; 8],
    pub rank: u32,
    pub _pad: u32,
}

/// Maximum number of parameter quadruples dispatched in one `fire_cuda_adamw_f32_multi_step` launch.
pub const ADAMW_MULTI_MAX_BATCH: usize = 16;

/// By-value multi-tensor AdamW batch descriptor passed to `fire_cuda_adamw_f32_multi_step`.
///
/// Exact C ABI layout: `1216` bytes, `8`-byte aligned with zero padding.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FireAdamwBatch {
    pub param: [u64; ADAMW_MULTI_MAX_BATCH],
    pub grad: [u64; ADAMW_MULTI_MAX_BATCH],
    pub first: [u64; ADAMW_MULTI_MAX_BATCH],
    pub second: [u64; ADAMW_MULTI_MAX_BATCH],
    pub n: [u64; ADAMW_MULTI_MAX_BATCH],
    pub coeffs: [[f32; 7]; ADAMW_MULTI_MAX_BATCH],
    pub first_block: [u32; ADAMW_MULTI_MAX_BATCH],
    pub dtypes: [[u8; 4]; ADAMW_MULTI_MAX_BATCH],
}

/// Maps NanoChat native floating-point [`DType`] (`F32`, `F16`, `BF16`) to the core kernel
/// dtype code (`0=F32, 1=F16, 2=BF16`).
#[inline]
pub fn cuda_nanochat_float_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        other => Err(FireError::DTypeMismatch(format!(
            "CUDA NanoChat float kernel supports F32/F16/BF16, got {other}"
        ))),
    }
}

/// Maps supported broadcast binary [`DType`] (`F32`, `F16`, `BF16`, and all 8 integer dtypes
/// `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`) to its canonical `DType::to_u8()` code.
#[inline]
pub fn cuda_nanochat_binary_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32
        | DType::F16
        | DType::BF16
        | DType::I8
        | DType::U8
        | DType::I16
        | DType::U16
        | DType::I32
        | DType::U32
        | DType::I64
        | DType::U64 => Ok(i32::from(dtype.to_u8())),
        other => Err(FireError::DTypeMismatch(format!(
            "CUDA binary broadcast kernel does not support dtype {other}"
        ))),
    }
}

/// Encodes a scalar `f64` value into its little-endian raw byte pattern (up to 16 bytes) for
/// any of the 17 Fire [`DType`] variants, matching `encode_scalar_raw_bits` / CPU cast semantics.
#[inline]
pub fn encode_fill_pattern_16(dtype: DType, val: f64) -> [u8; 16] {
    let mut pat = [0u8; 16];
    match dtype {
        DType::F32 => pat[..4].copy_from_slice(&(val as f32).to_le_bytes()),
        DType::F16 => pat[..2].copy_from_slice(&DType::f32_to_f16_bits(val as f32).to_le_bytes()),
        DType::BF16 => pat[..2].copy_from_slice(&DType::f32_to_bf16_bits(val as f32).to_le_bytes()),
        DType::F8E4M3Fn => pat[0] = DType::f32_to_f8e4m3fn_bits(val as f32),
        DType::F8E5M2 => pat[0] = DType::f32_to_f8e5m2_bits(val as f32),
        DType::F64 => pat[..8].copy_from_slice(&val.to_le_bytes()),
        DType::I8 => pat[0] = (val as i8) as u8,
        DType::U8 => pat[0] = val as u8,
        DType::Bool => pat[0] = u8::from(val != 0.0),
        DType::I16 => pat[..2].copy_from_slice(&(val as i16).to_le_bytes()),
        DType::U16 => pat[..2].copy_from_slice(&(val as u16).to_le_bytes()),
        DType::I32 => pat[..4].copy_from_slice(&(val as i32).to_le_bytes()),
        DType::U32 => pat[..4].copy_from_slice(&(val as u32).to_le_bytes()),
        DType::I64 => pat[..8].copy_from_slice(&(val as i64).to_le_bytes()),
        DType::U64 => pat[..8].copy_from_slice(&(val as u64).to_le_bytes()),
        DType::Complex64 => {
            pat[..4].copy_from_slice(&(val as f32).to_le_bytes());
            pat[4..8].copy_from_slice(&0.0f32.to_le_bytes());
        }
        DType::Complex128 => {
            pat[..8].copy_from_slice(&val.to_le_bytes());
            pat[8..16].copy_from_slice(&0.0f64.to_le_bytes());
        }
    }
    pat
}

macro_rules! cuda_broadcast2_meta_str {
    () => {
        r#"
struct Broadcast2Meta {
    unsigned long long dims[8];
    long long sa[8];
    long long sb[8];
    unsigned int rank;
    unsigned int scale_layout;
};
"#
    };
}

macro_rules! cuda_broadcast3_meta_str {
    () => {
        r#"
struct Broadcast3Meta {
    unsigned long long dims[8];
    long long sa[8];
    long long sb[8];
    long long sc[8];
    unsigned int rank;
    unsigned int _pad;
};
"#
    };
}

macro_rules! cuda_strided1_meta_str {
    () => {
        r#"
struct Strided1Meta {
    unsigned long long dims[8];
    long long strides[8];
    unsigned int rank;
    unsigned int _pad;
};
"#
    };
}

pub(crate) use cuda_broadcast2_meta_str;
pub(crate) use cuda_broadcast3_meta_str;
pub(crate) use cuda_strided1_meta_str;

pub use crate::cuda::kernels_adamw_vec::{
    CUDA_NANOCHAT_ADAMW_F32_MULTI_SRC, CUDA_NANOCHAT_ADAMW_F32_SRC,
};

/// Catalog of standalone NanoChat NVRTC `(entry_symbol_name, cuda_cpp_source)` pairs.
pub fn nanochat_cuda_kernel_catalog() -> &'static [(&'static str, &'static str)] {
    &[
        (
            "fire_cuda_binary_broadcast",
            CUDA_NANOCHAT_BINARY_BROADCAST_SRC,
        ),
        ("fire_cuda_lerp_scalar", CUDA_NANOCHAT_LERP_SCALAR_SRC),
        (
            "fire_cuda_lerp_scalar_inplace",
            CUDA_NANOCHAT_LERP_SCALAR_SRC,
        ),
        ("fire_cuda_lerp_tensor", CUDA_NANOCHAT_LERP_TENSOR_SRC),
        ("fire_cuda_clamp", CUDA_NANOCHAT_CLAMP_SRC),
        ("fire_cuda_clamp_bwd", CUDA_NANOCHAT_CLAMP_BWD_SRC),
        ("fire_cuda_ce_ext_fwd", CUDA_NANOCHAT_CE_EXT_FWD_SRC),
        (
            "fire_cuda_ce_reduce_finalize",
            CUDA_NANOCHAT_CE_REDUCE_FINALIZE_SRC,
        ),
        ("fire_cuda_ce_ext_bwd", CUDA_NANOCHAT_CE_EXT_BWD_SRC),
        (
            "fire_cuda_count_valid_targets",
            CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC,
        ),
        ("fire_cuda_rms_norm_bwd", CUDA_NANOCHAT_RMS_NORM_BWD_SRC),
        ("fire_cuda_rms_norm_bwd128", CUDA_NANOCHAT_RMS_NORM_BWD_SRC),
        ("fire_cuda_unary_bwd", CUDA_NANOCHAT_UNARY_BWD_SRC),
        (
            "fire_cuda_tanh_bwd_from_output_f32",
            CUDA_NANOCHAT_TANH_BWD_SRC,
        ),
        ("fire_cuda_embedding_fwd", CUDA_NANOCHAT_EMBEDDING_FWD_SRC),
        ("fire_cuda_embedding_bwd", CUDA_NANOCHAT_EMBEDDING_BWD_SRC),
        (
            "fire_cuda_embedding_bwd_sort",
            CUDA_NANOCHAT_EMBEDDING_BWD_SORT_SRC,
        ),
        (
            "fire_cuda_embedding_bwd_det",
            CUDA_NANOCHAT_EMBEDDING_BWD_DET_SRC,
        ),
        ("fire_cuda_apply_rope_fwd", CUDA_NANOCHAT_APPLY_ROPE_FWD_SRC),
        ("fire_cuda_apply_rope_bwd", CUDA_NANOCHAT_APPLY_ROPE_BWD_SRC),
        ("fire_cuda_fill_strided", CUDA_NANOCHAT_FILL_STRIDED_SRC),
        (
            "fire_cuda_copy_into_strided",
            CUDA_NANOCHAT_COPY_INTO_STRIDED_SRC,
        ),
        ("fire_cuda_axpy_strided", CUDA_NANOCHAT_AXPY_STRIDED_SRC),
        ("fire_cuda_adamw_f32_step", CUDA_NANOCHAT_ADAMW_F32_SRC),
        (
            "fire_cuda_adamw_f32_multi_step",
            CUDA_NANOCHAT_ADAMW_F32_MULTI_SRC,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::mem::{align_of, size_of};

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
                        "unbalanced delimiter '{ch}' in NanoChat CUDA kernel '{entry}'"
                    );
                }
                _ => {}
            }
        }
        assert!(!in_string, "unterminated string in '{entry}'");
        assert!(
            stack.is_empty(),
            "unclosed delimiters {stack:?} in '{entry}'"
        );
    }

    #[test]
    fn nanochat_cuda_catalog_has_standalone_balanced_kernels() {
        let catalog = nanochat_cuda_kernel_catalog();
        assert_eq!(catalog.len(), 25);
        let mut seen = HashSet::new();
        for &(entry, src) in catalog {
            assert!(seen.insert(entry), "duplicate kernel '{entry}'");
            assert!(!src.is_empty(), "empty kernel source for '{entry}'");
            assert!(
                !src.contains("#include"),
                "kernel '{entry}' must compile standalone via NVRTC with zero #include directives"
            );
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            let pos = src
                .find(&sig)
                .unwrap_or_else(|| panic!("kernel '{entry}' missing signature '{sig}'"));
            let after = &src[pos + sig.len()..];
            let close = after
                .find(')')
                .unwrap_or_else(|| panic!("kernel '{entry}' missing ')' in signature"));
            assert!(
                after[close + 1..].trim_start().starts_with('{'),
                "kernel '{entry}' signature must be followed by function body"
            );
            assert_balanced_delimiters(entry, src);
        }
    }

    #[test]
    fn nanochat_meta_structs_match_cuda_c_abi_layout() {
        assert_eq!(size_of::<Broadcast2Meta>(), 200);
        assert_eq!(align_of::<Broadcast2Meta>(), 8);
        assert_eq!(size_of::<Broadcast3Meta>(), 264);
        assert_eq!(align_of::<Broadcast3Meta>(), 8);
        assert_eq!(size_of::<Strided1Meta>(), 136);
        assert_eq!(align_of::<Strided1Meta>(), 8);
        assert_eq!(size_of::<FireAdamwBatch>(), 1216);
        assert_eq!(align_of::<FireAdamwBatch>(), 8);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, param), 0);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, grad), 128);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, first), 256);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, second), 384);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, n), 512);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, coeffs), 640);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, first_block), 1088);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, dtypes), 1152);
    }

    #[test]
    fn nanochat_dtype_codes_and_fill_pattern_cover_all_dtypes() {
        assert_eq!(cuda_nanochat_float_dtype_code(DType::F32).ok(), Some(0));
        assert_eq!(cuda_nanochat_float_dtype_code(DType::F16).ok(), Some(1));
        assert_eq!(cuda_nanochat_float_dtype_code(DType::BF16).ok(), Some(2));
        assert!(cuda_nanochat_float_dtype_code(DType::F64).is_err());
        assert!(cuda_nanochat_float_dtype_code(DType::I32).is_err());

        for &dt in &[
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::I8,
            DType::U8,
            DType::I16,
            DType::U16,
            DType::I32,
            DType::U32,
            DType::I64,
            DType::U64,
        ] {
            assert_eq!(
                cuda_nanochat_binary_dtype_code(dt).ok(),
                Some(i32::from(dt.to_u8()))
            );
        }
        assert!(cuda_nanochat_binary_dtype_code(DType::Bool).is_err());
        assert!(cuda_nanochat_binary_dtype_code(DType::F64).is_err());

        // Verify all 17 dtypes encode cleanly into 16-byte fill patterns.
        for &dt in &DType::ALL {
            let pat = encode_fill_pattern_16(dt, 3.0);
            assert!(dt.byte_size() <= 16);
            if dt == DType::Bool {
                assert_eq!(pat[0], 1);
            }
            if dt == DType::Complex128 {
                assert_eq!(&pat[..8], &3.0f64.to_le_bytes());
                assert_eq!(&pat[8..16], &0.0f64.to_le_bytes());
            }
        }
    }
}
