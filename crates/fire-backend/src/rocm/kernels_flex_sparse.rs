//! Wave 14 standalone HIPRTC ROCm C++ kernels (+12 catalog kernels, total `68 -> 80`),
//! mirroring CUDA Wave 14 1-to-1 in standalone `#include`-free AMD HIP C++.
//!
//! Every kernel source compiles standalone through AMD HIPRTC with zero `#include` directives,
//! zero external ROCm/HIP SDK header dependencies, 64-bit `unsigned long long` element indexing,
//! and explicit division/bounds guards.

mod flex_attn_src;
mod pool_sparse_src;

pub use flex_attn_src::{
    HIP_WAVE14_AS_STRIDED_SCATTER_SRC, HIP_WAVE14_CHANNELS_LAST_2D_PERMUTE_SRC,
    HIP_WAVE14_CHANNELS_LAST_3D_PERMUTE_SRC, HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC,
    HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC,
};
pub use pool_sparse_src::{
    HIP_WAVE14_BSR_SPMM_F32_SRC, HIP_WAVE14_CONV_TBC_BWD_F32_SRC, HIP_WAVE14_CONV_TBC_FWD_F32_SRC,
    HIP_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC, HIP_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
    HIP_WAVE14_RRELU_THRESHOLD_F32_SRC, HIP_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
};

/// FlexAttention `score_mod_code` modes supported by [`HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC`]
/// and [`HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum RocmFlexScoreMod {
    /// Identity score modification (`score_out = score + optional_bias`).
    #[default]
    Identity = 0,
    /// Lower-triangular causal mask (`kv_idx <= q_idx`).
    Causal = 1,
    /// Causal sliding-window mask (`kv_idx <= q_idx && (q_idx - kv_idx) < window_size`).
    SlidingWindow = 2,
    /// ALiBi linear distance bias (`score + slopes[h] * (kv_idx - q_idx)`).
    Alibi = 3,
    /// Logit softcapping (`softcap * tanh(score / softcap)`), analytical `sech^2` backward.
    Softcap = 4,
    /// Causal mask combined with logit softcapping (`softcap * tanh(score / softcap)`).
    CausalSoftcap = 5,
    /// Packed-sequence document mask (`doc_ids[b, q_idx] == doc_ids[b, kv_idx]`).
    DocumentMask = 6,
    /// Prefix-LM mask (`kv_idx <= q_idx || kv_idx < prefix_len`).
    PrefixLm = 7,
}

impl RocmFlexScoreMod {
    /// Returns the integer `score_mod_code` passed to the FlexAttention HIP kernels.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }

    /// Converts a raw `u32` code (`0..=7`) back into a [`RocmFlexScoreMod`].
    #[inline]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Identity),
            1 => Some(Self::Causal),
            2 => Some(Self::SlidingWindow),
            3 => Some(Self::Alibi),
            4 => Some(Self::Softcap),
            5 => Some(Self::CausalSoftcap),
            6 => Some(Self::DocumentMask),
            7 => Some(Self::PrefixLm),
            _ => None,
        }
    }
}

/// Operation mode for [`HIP_WAVE14_RRELU_THRESHOLD_F32_SRC`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RocmRreluThresholdMode {
    /// `out[i] = (x[i] > threshold) ? x[i] : value`.
    ThresholdFwd = 0,
    /// `grad_in[i] = (x[i] > threshold) ? grad_out[i] : 0.0f`.
    ThresholdBwd = 1,
    /// Randomized Leaky ReLU forward (training uniform `[lower, upper)` or eval midpoint slope).
    RreluFwd = 2,
    /// Randomized Leaky ReLU backward using saved noise (or midpoint slope in eval mode).
    RreluBwd = 3,
    /// Stream-safe FP32 zero-fill helper used during HIP Graph capture without host sync.
    ZeroF32 = 4,
}

impl RocmRreluThresholdMode {
    /// Returns the integer opcode passed to `fire_rocm_rrelu_threshold_f32`.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// Canonical fixed-size array of all 12 Wave 14 standalone HIPRTC ROCm C++
/// `(entry_symbol_name, source)` kernel pairs expanding the ROCm catalog from `68 -> 80`.
pub const WAVE14_ROCM_KERNELS: [(&str, &str); 12] = [
    (
        "fire_rocm_flex_attention_fwd_f32",
        HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC,
    ),
    (
        "fire_rocm_flex_attention_bwd_f32",
        HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC,
    ),
    (
        "fire_rocm_channels_last_2d_permute",
        HIP_WAVE14_CHANNELS_LAST_2D_PERMUTE_SRC,
    ),
    (
        "fire_rocm_channels_last_3d_permute",
        HIP_WAVE14_CHANNELS_LAST_3D_PERMUTE_SRC,
    ),
    (
        "fire_rocm_as_strided_scatter",
        HIP_WAVE14_AS_STRIDED_SCATTER_SRC,
    ),
    (
        "fire_rocm_conv_tbc_fwd_f32",
        HIP_WAVE14_CONV_TBC_FWD_F32_SRC,
    ),
    (
        "fire_rocm_conv_tbc_bwd_f32",
        HIP_WAVE14_CONV_TBC_BWD_F32_SRC,
    ),
    (
        "fire_rocm_fractional_max_pool2d_fwd_f32",
        HIP_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
    ),
    (
        "fire_rocm_fractional_max_pool2d_bwd_f32",
        HIP_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC,
    ),
    ("fire_rocm_bsr_spmm_f32", HIP_WAVE14_BSR_SPMM_F32_SRC),
    (
        "fire_rocm_sampled_addmm_csr_f32",
        HIP_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
    ),
    (
        "fire_rocm_rrelu_threshold_f32",
        HIP_WAVE14_RRELU_THRESHOLD_F32_SRC,
    ),
];

/// Returns all 12 Wave 14 standalone HIPRTC ROCm C++ `(entry_symbol_name, source)` pairs.
pub fn wave14_rocm_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    WAVE14_ROCM_KERNELS.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::{rocm_full_kernel_catalog, rocm_kernel_catalog_count};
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
                        "unbalanced delimiter '{ch}' in Wave 14 ROCm kernel '{entry}'"
                    );
                }
                _ => {}
            }
        }
        assert!(
            !in_string,
            "unterminated string literal in Wave 14 ROCm kernel '{entry}'"
        );
        assert!(
            stack.is_empty(),
            "unclosed delimiter(s) {stack:?} in Wave 14 ROCm kernel '{entry}'"
        );
    }

    fn assert_valid_entry_signature(entry: &str, src: &str) {
        assert!(!src.is_empty(), "empty HIP source for '{entry}'");
        assert!(
            !src.contains("#include"),
            "Wave 14 ROCm kernel '{entry}' must compile standalone via HIPRTC with zero #include directives"
        );
        assert!(
            !src.contains("int64_t") && !src.contains("INFINITY"),
            "Wave 14 ROCm kernel '{entry}' must avoid stdint/math header macros in standalone HIPRTC source"
        );
        assert!(
            !src.contains("TODO") && !src.contains("FIXME"),
            "Wave 14 ROCm kernel '{entry}' must not contain placeholders"
        );
        let sig = format!(r#"extern "C" __global__ void {entry}("#);
        let sig_pos = src
            .find(&sig)
            .unwrap_or_else(|| panic!("Wave 14 ROCm kernel '{entry}' missing signature '{sig}'"));
        let after_sig = &src[sig_pos + sig.len()..];
        let close_paren = after_sig
            .find(')')
            .unwrap_or_else(|| panic!("Wave 14 ROCm kernel '{entry}' parameter list missing ')'"));
        let params = after_sig[..close_paren].trim();
        assert!(
            !params.is_empty(),
            "Wave 14 ROCm kernel '{entry}' must declare typed parameters"
        );
        let after_params = after_sig[close_paren + 1..].trim_start();
        assert!(
            after_params.starts_with('{'),
            "Wave 14 ROCm kernel '{entry}' signature must be followed by a function body"
        );
        assert_balanced_delimiters(entry, src);
    }

    #[test]
    fn wave14_rocm_catalog_has_12_unique_standalone_balanced_kernels() {
        assert_eq!(WAVE14_ROCM_KERNELS.len(), 12);
        let cat = wave14_rocm_kernel_catalog();
        assert_eq!(cat.len(), 12);

        let mut seen = HashSet::new();
        for &(entry, src) in &cat {
            assert!(
                seen.insert(entry),
                "duplicate Wave 14 ROCm kernel entry '{entry}'"
            );
            assert_valid_entry_signature(entry, src);
        }

        // Verify companion 3D fractional max pool entry point is also standalone and valid.
        assert_valid_entry_signature(
            "fire_rocm_fractional_max_pool3d_fwd_f32",
            HIP_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
        );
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
                "duplicate kernel entry '{entry}' in rocm_full_kernel_catalog"
            );
            assert!(!src.contains("#include"));
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(src.contains(&sig), "missing signature '{sig}'");
            assert_balanced_delimiters(entry, src);
        }
    }
}
