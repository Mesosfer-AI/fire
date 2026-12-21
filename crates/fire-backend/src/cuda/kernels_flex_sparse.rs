//! Wave 14 standalone NVRTC CUDA C++ kernels (+12 catalog kernels, total `68 -> 80`).
//!
//! Every kernel source compiles standalone through NVIDIA NVRTC with zero `#include`
//! directives, zero external CUDA SDK header dependencies, 64-bit `unsigned long long`
//! element indexing, and explicit division/bounds guards.

mod flex_attn_src;
mod pool_sparse_src;

pub use flex_attn_src::{
    CUDA_WAVE14_AS_STRIDED_SCATTER_SRC, CUDA_WAVE14_CHANNELS_LAST_2D_PERMUTE_SRC,
    CUDA_WAVE14_CHANNELS_LAST_3D_PERMUTE_SRC, CUDA_WAVE14_FLEX_ATTENTION_BWD_F32_SRC,
    CUDA_WAVE14_FLEX_ATTENTION_FWD_F32_SRC,
};
pub use pool_sparse_src::{
    CUDA_WAVE14_BSR_SPMM_F32_SRC, CUDA_WAVE14_CONV_TBC_BWD_F32_SRC,
    CUDA_WAVE14_CONV_TBC_FWD_F32_SRC, CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC,
    CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC, CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
    CUDA_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
};

/// FlexAttention `score_mod_code` modes supported by [`CUDA_WAVE14_FLEX_ATTENTION_FWD_F32_SRC`]
/// and [`CUDA_WAVE14_FLEX_ATTENTION_BWD_F32_SRC`], matching `dispatch_flex_sparse::FlexScoreModKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum CudaFlexScoreMod {
    /// No-op score modification (`score_out = score + optional_bias`).
    #[default]
    Noop = 0,
    /// Lower-triangular causal mask (`kv_idx <= q_idx`).
    Causal = 1,
    /// Causal sliding-window mask (`kv_idx <= q_idx && (q_idx - kv_idx) < window_size`).
    SlidingWindow = 2,
    /// ALiBi linear distance bias (`score + slope * (kv_idx - q_idx) + optional_bias`).
    Alibi = 3,
    /// Logit softcapping (`softcap * tanh(score / softcap) + optional_bias`), analytical `sech^2` backward.
    Softcap = 4,
    /// Causal mask combined with logit softcapping (`softcap * tanh(score / softcap) + optional_bias`).
    SoftcapCausal = 5,
    /// Packed-sequence document mask (`doc_ids[b, q_idx] == doc_ids[b, kv_idx]`).
    DocumentMask = 6,
    /// Additive bias tensor (`score + bias`).
    BiasTensor = 7,
}

impl CudaFlexScoreMod {
    /// Returns the integer `score_mod_code` passed to the FlexAttention CUDA kernels.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }

    /// Converts a raw `u32` code (`0..=7`) back into a [`CudaFlexScoreMod`].
    #[inline]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Noop),
            1 => Some(Self::Causal),
            2 => Some(Self::SlidingWindow),
            3 => Some(Self::Alibi),
            4 => Some(Self::Softcap),
            5 => Some(Self::SoftcapCausal),
            6 => Some(Self::DocumentMask),
            7 => Some(Self::BiasTensor),
            _ => None,
        }
    }
}

/// Operation mode for [`CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CudaRreluThresholdMode {
    /// `out[i] = (x[i] > threshold) ? x[i] : value`.
    ThresholdFwd = 0,
    /// `grad_in[i] = (x[i] > threshold) ? grad_out[i] : 0.0f`.
    ThresholdBwd = 1,
    /// Randomized Leaky ReLU forward (training uniform `[lower, upper)` or eval midpoint slope).
    RreluFwd = 2,
    /// Randomized Leaky ReLU backward using saved noise (or midpoint slope in eval mode).
    RreluBwd = 3,
    /// Stream-safe FP32 zero-fill helper used during CUDA Graph capture without host sync.
    ZeroF32 = 4,
}

impl CudaRreluThresholdMode {
    /// Returns the integer opcode passed to `fire_cuda_rrelu_threshold_f32`.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// Canonical fixed-size array of all 12 Wave 14 standalone NVRTC CUDA C++
/// `(entry_symbol_name, source)` kernel pairs.
pub const WAVE14_CUDA_KERNELS: [(&str, &str); 12] = [
    (
        "fire_cuda_flex_attention_fwd_f32",
        CUDA_WAVE14_FLEX_ATTENTION_FWD_F32_SRC,
    ),
    (
        "fire_cuda_flex_attention_bwd_f32",
        CUDA_WAVE14_FLEX_ATTENTION_BWD_F32_SRC,
    ),
    (
        "fire_cuda_channels_last_2d_permute",
        CUDA_WAVE14_CHANNELS_LAST_2D_PERMUTE_SRC,
    ),
    (
        "fire_cuda_channels_last_3d_permute",
        CUDA_WAVE14_CHANNELS_LAST_3D_PERMUTE_SRC,
    ),
    (
        "fire_cuda_as_strided_scatter",
        CUDA_WAVE14_AS_STRIDED_SCATTER_SRC,
    ),
    (
        "fire_cuda_conv_tbc_fwd_f32",
        CUDA_WAVE14_CONV_TBC_FWD_F32_SRC,
    ),
    (
        "fire_cuda_conv_tbc_bwd_f32",
        CUDA_WAVE14_CONV_TBC_BWD_F32_SRC,
    ),
    (
        "fire_cuda_fractional_max_pool2d_fwd_f32",
        CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
    ),
    (
        "fire_cuda_fractional_max_pool2d_bwd_f32",
        CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC,
    ),
    ("fire_cuda_bsr_spmm_f32", CUDA_WAVE14_BSR_SPMM_F32_SRC),
    (
        "fire_cuda_sampled_addmm_csr_f32",
        CUDA_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
    ),
    (
        "fire_cuda_rrelu_threshold_f32",
        CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
    ),
];

/// Returns all 12 Wave 14 standalone NVRTC CUDA C++ `(entry_symbol_name, source)` pairs.
pub fn wave14_cuda_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    WAVE14_CUDA_KERNELS.to_vec()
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
                        "unbalanced delimiter '{ch}' in Wave 14 CUDA kernel '{entry}'"
                    );
                }
                _ => {}
            }
        }
        assert!(
            !in_string,
            "unterminated string literal in Wave 14 CUDA kernel '{entry}'"
        );
        assert!(
            stack.is_empty(),
            "unclosed delimiter(s) {stack:?} in Wave 14 CUDA kernel '{entry}'"
        );
    }

    fn assert_valid_entry_signature(entry: &str, src: &str) {
        assert!(!src.is_empty(), "empty CUDA source for '{entry}'");
        assert!(
            !src.contains("#include"),
            "Wave 14 CUDA kernel '{entry}' must compile standalone via NVRTC with zero #include directives"
        );
        assert!(
            !src.contains("int64_t") && !src.contains("INFINITY"),
            "Wave 14 CUDA kernel '{entry}' must avoid stdint/math header macros in standalone NVRTC source"
        );
        let sig = format!(r#"extern "C" __global__ void {entry}("#);
        let sig_pos = src
            .find(&sig)
            .unwrap_or_else(|| panic!("Wave 14 CUDA kernel '{entry}' missing signature '{sig}'"));
        let after_sig = &src[sig_pos + sig.len()..];
        let close_paren = after_sig
            .find(')')
            .unwrap_or_else(|| panic!("Wave 14 CUDA kernel '{entry}' parameter list missing ')'"));
        let params = after_sig[..close_paren].trim();
        assert!(
            !params.is_empty(),
            "Wave 14 CUDA kernel '{entry}' must declare typed parameters"
        );
        let after_params = after_sig[close_paren + 1..].trim_start();
        assert!(
            after_params.starts_with('{'),
            "Wave 14 CUDA kernel '{entry}' signature must be followed by a function body"
        );
        assert_balanced_delimiters(entry, src);
    }

    #[test]
    fn wave14_cuda_catalog_has_12_unique_standalone_balanced_kernels() {
        assert_eq!(WAVE14_CUDA_KERNELS.len(), 12);
        let cat = wave14_cuda_kernel_catalog();
        assert_eq!(cat.len(), 12);

        let mut seen = HashSet::new();
        for &(entry, src) in &cat {
            assert!(
                seen.insert(entry),
                "duplicate Wave 14 CUDA kernel entry '{entry}'"
            );
            assert_valid_entry_signature(entry, src);
        }
        assert_eq!(seen.len(), 12);

        // Verify companion 3D fractional max pool entry point bundled in kernel #8.
        assert_valid_entry_signature(
            "fire_cuda_fractional_max_pool3d_fwd_f32",
            CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
        );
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

    #[test]
    fn flex_score_mod_and_rrelu_mode_codes_roundtrip_all_variants() {
        let all_mods = [
            CudaFlexScoreMod::Noop,
            CudaFlexScoreMod::Causal,
            CudaFlexScoreMod::SlidingWindow,
            CudaFlexScoreMod::Alibi,
            CudaFlexScoreMod::Softcap,
            CudaFlexScoreMod::SoftcapCausal,
            CudaFlexScoreMod::DocumentMask,
            CudaFlexScoreMod::BiasTensor,
        ];
        for (i, m) in all_mods.iter().enumerate() {
            assert_eq!(m.code(), i as u32);
            assert_eq!(CudaFlexScoreMod::from_code(i as u32), Some(*m));
        }
        assert_eq!(CudaFlexScoreMod::from_code(8), None);

        assert_eq!(CudaRreluThresholdMode::ThresholdFwd.code(), 0);
        assert_eq!(CudaRreluThresholdMode::ThresholdBwd.code(), 1);
        assert_eq!(CudaRreluThresholdMode::RreluFwd.code(), 2);
        assert_eq!(CudaRreluThresholdMode::RreluBwd.code(), 3);
        assert_eq!(CudaRreluThresholdMode::ZeroF32.code(), 4);
    }
}
