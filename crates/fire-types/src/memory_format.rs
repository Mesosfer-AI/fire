//! PyTorch-compatible memory format metadata (`Contiguous`, `Preserve`, `ChannelsLast`,
//! `ChannelsLast3d`), stride generation, and contiguity/layout queries.
//!
//! Matches `c10/core/MemoryFormat.h` and `c10/core/Contiguity.h` semantics for rank validation,
//! `C == 1` / `H == 1` / `W == 1` singleton dimensions, `N111` / `N1111` ambiguity handling,
//! and zero-sized dimensions.

use std::fmt;

use smallvec::SmallVec;

use crate::error::{FireError, FireResult};
use crate::shape::Shape;
use crate::stride::Strides;

/// Tensor memory layout format mirroring `torch.memory_format`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum MemoryFormat {
    #[default]
    Contiguous = 0,
    Preserve = 1,
    ChannelsLast = 2,
    ChannelsLast3d = 3,
}

impl MemoryFormat {
    /// Converts this memory format to its stable integer code (`0..=3`).
    #[inline]
    pub const fn as_code(self) -> i32 {
        self as i32
    }

    /// Reconstructs a `MemoryFormat` from its integer code (`0..=3`).
    #[inline]
    pub fn from_code(code: i32) -> FireResult<Self> {
        match code {
            0 => Ok(Self::Contiguous),
            1 => Ok(Self::Preserve),
            2 => Ok(Self::ChannelsLast),
            3 => Ok(Self::ChannelsLast3d),
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown MemoryFormat code: {code} (expected 0=Contiguous, 1=Preserve, 2=ChannelsLast, 3=ChannelsLast3d)"
            ))),
        }
    }

    /// Returns the canonical PyTorch string identifier for this memory format.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Contiguous => "contiguous_format",
            Self::Preserve => "preserve_format",
            Self::ChannelsLast => "channels_last",
            Self::ChannelsLast3d => "channels_last_3d",
        }
    }

    /// Parses a memory format string (accepting canonical PyTorch names and common aliases).
    pub fn parse(s: &str) -> FireResult<Self> {
        let normalized = s.trim().to_ascii_lowercase();
        let stripped = normalized.strip_prefix("torch.").unwrap_or(&normalized);
        match stripped {
            "contiguous_format" | "contiguous" | "nchw" | "ncdhw" => Ok(Self::Contiguous),
            "preserve_format" | "preserve" => Ok(Self::Preserve),
            "channels_last" | "channelslast" | "nhwc" => Ok(Self::ChannelsLast),
            "channels_last_3d" | "channelslast3d" | "ndhwc" => Ok(Self::ChannelsLast3d),
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown MemoryFormat '{s}' (expected 'contiguous_format', 'preserve_format', 'channels_last', or 'channels_last_3d')"
            ))),
        }
    }
}

impl fmt::Display for MemoryFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Computes canonical strides for `dims` under `fmt`.
///
/// - `Contiguous` / `Preserve`: standard row-major C-contiguous strides (preserving outer strides
///   across zero-sized dims via `max(dim, 1)`).
/// - `ChannelsLast`: requires rank 4 `[N, C, H, W]` and produces PyTorch
///   `c10::get_channels_last_strides_2d` strides `[C*H*W, 1, W*C, C]`.
/// - `ChannelsLast3d`: requires rank 5 `[N, C, D, H, W]` and produces PyTorch
///   `c10::get_channels_last_strides_3d` strides `[C*D*H*W, 1, H*W*C, W*C, C]`.
pub fn compute_strides_for_memory_format(dims: &[usize], fmt: MemoryFormat) -> FireResult<Strides> {
    let _ = Shape::try_new(dims)?;
    match fmt {
        MemoryFormat::Contiguous | MemoryFormat::Preserve => {
            let mut strides: SmallVec<[usize; 6]> = SmallVec::from_elem(1, dims.len());
            let mut acc = 1usize;
            for i in (0..dims.len()).rev() {
                strides[i] = acc;
                acc = acc.checked_mul(dims[i].max(1)).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "Stride calculation overflowed for dims {dims:?}"
                    ))
                })?;
            }
            Ok(Strides::new(&strides))
        }
        MemoryFormat::ChannelsLast => {
            if dims.len() != 4 {
                return Err(FireError::InvalidArgument(format!(
                    "ChannelsLast memory format requires a 4D tensor [N, C, H, W], got rank {} ({dims:?})",
                    dims.len()
                )));
            }
            let s1 = 1usize;
            let s3 = dims[1];
            let s2 = s3.checked_mul(dims[3]).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "ChannelsLast stride calculation overflowed for dims {dims:?}"
                ))
            })?;
            let s0 = s2.checked_mul(dims[2]).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "ChannelsLast stride calculation overflowed for dims {dims:?}"
                ))
            })?;
            Ok(Strides::new(&[s0, s1, s2, s3]))
        }
        MemoryFormat::ChannelsLast3d => {
            if dims.len() != 5 {
                return Err(FireError::InvalidArgument(format!(
                    "ChannelsLast3d memory format requires a 5D tensor [N, C, D, H, W], got rank {} ({dims:?})",
                    dims.len()
                )));
            }
            let s1 = 1usize;
            let s4 = dims[1];
            let s3 = s4.checked_mul(dims[4]).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "ChannelsLast3d stride calculation overflowed for dims {dims:?}"
                ))
            })?;
            let s2 = s3.checked_mul(dims[3]).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "ChannelsLast3d stride calculation overflowed for dims {dims:?}"
                ))
            })?;
            let s0 = s2.checked_mul(dims[2]).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "ChannelsLast3d stride calculation overflowed for dims {dims:?}"
                ))
            })?;
            Ok(Strides::new(&[s0, s1, s2, s3, s4]))
        }
    }
}

/// Checks whether `(dims, strides)` has channels-last 2D stride ordering, matching PyTorch
/// `c10::is_channels_last_strides_2d` (used by `suggest_memory_format()`).
pub fn is_channels_last_strides_2d(dims: &[usize], strides: &Strides) -> bool {
    let st = strides.as_slice();
    if dims.len() != 4 || st.len() != 4 {
        return false;
    }
    if st[1] == 0 {
        return false;
    }
    let mut min = 0usize;
    for d in [1usize, 3, 2, 0] {
        if dims[d] == 0 {
            return false;
        }
        if st[d] < min {
            return false;
        }
        // Fallback to NCHW as default layout for ambiguous N111 tensors.
        if d == 0 && min == st[1] {
            return false;
        }
        min = st[d];
        if dims[d] > 1 {
            let Some(next_min) = min.checked_mul(dims[d]) else {
                return false;
            };
            min = next_min;
        }
    }
    true
}

/// Checks whether `(dims, strides)` has channels-last 3D stride ordering, matching PyTorch
/// `c10::is_channels_last_strides_3d` (used by `suggest_memory_format()`).
pub fn is_channels_last_strides_3d(dims: &[usize], strides: &Strides) -> bool {
    let st = strides.as_slice();
    if dims.len() != 5 || st.len() != 5 {
        return false;
    }
    if st[1] == 0 {
        return false;
    }
    let mut min = 0usize;
    for d in [1usize, 4, 3, 2, 0] {
        if dims[d] == 0 {
            return false;
        }
        if st[d] < min {
            return false;
        }
        // Fallback to NCDHW as default layout for ambiguous N1111 tensors.
        if d == 0 && min == st[1] {
            return false;
        }
        min = st[d];
        if dims[d] > 1 {
            let Some(next_min) = min.checked_mul(dims[d]) else {
                return false;
            };
            min = next_min;
        }
    }
    true
}

/// Infers the suggested memory format of `(dims, strides)` matching PyTorch
/// `TensorBase::suggest_memory_format()`.
#[inline]
pub fn suggest_memory_format(dims: &[usize], strides: &Strides) -> MemoryFormat {
    if is_channels_last_strides_2d(dims, strides) {
        MemoryFormat::ChannelsLast
    } else if is_channels_last_strides_3d(dims, strides) {
        MemoryFormat::ChannelsLast3d
    } else {
        MemoryFormat::Contiguous
    }
}

/// Returns `true` if `(dims, strides)` is contiguous under `fmt`, matching PyTorch
/// `TensorImpl::is_contiguous(memory_format)` (`_compute_contiguous` /
/// `_compute_channels_last_contiguous_2d` / `_compute_channels_last_contiguous_3d`).
pub fn is_contiguous_for_format(dims: &[usize], strides: &Strides, fmt: MemoryFormat) -> bool {
    let st = strides.as_slice();
    if dims.len() != st.len() {
        return false;
    }
    match fmt {
        MemoryFormat::Preserve => {
            is_contiguous_for_format(dims, strides, suggest_memory_format(dims, strides))
        }
        MemoryFormat::Contiguous => {
            if dims.contains(&0) {
                return true;
            }
            let mut expected = 1usize;
            for d in (0..dims.len()).rev() {
                if dims[d] == 1 {
                    continue;
                }
                if st[d] != expected {
                    return false;
                }
                let Some(next_expected) = expected.checked_mul(dims[d]) else {
                    return false;
                };
                expected = next_expected;
            }
            true
        }
        MemoryFormat::ChannelsLast => {
            if dims.len() != 4 {
                return false;
            }
            let mut expected = 1usize;
            for d in [1usize, 3, 2, 0] {
                let size_d = dims[d];
                if size_d != 1 {
                    if st[d] != expected {
                        return false;
                    }
                    let Some(next_expected) = expected.checked_mul(size_d) else {
                        return false;
                    };
                    expected = next_expected;
                }
            }
            true
        }
        MemoryFormat::ChannelsLast3d => {
            if dims.len() != 5 {
                return false;
            }
            let mut expected = 1usize;
            for d in [1usize, 4, 3, 2, 0] {
                let size_d = dims[d];
                if size_d != 1 {
                    if st[d] != expected {
                        return false;
                    }
                    let Some(next_expected) = expected.checked_mul(size_d) else {
                        return false;
                    };
                    expected = next_expected;
                }
            }
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_format_codes_and_parsing() -> FireResult<()> {
        let cases = [
            (MemoryFormat::Contiguous, 0, "contiguous_format"),
            (MemoryFormat::Preserve, 1, "preserve_format"),
            (MemoryFormat::ChannelsLast, 2, "channels_last"),
            (MemoryFormat::ChannelsLast3d, 3, "channels_last_3d"),
        ];
        for (fmt, code, name) in cases {
            assert_eq!(fmt.as_code(), code);
            assert_eq!(MemoryFormat::from_code(code)?, fmt);
            assert_eq!(fmt.as_str(), name);
            assert_eq!(fmt.to_string(), name);
            assert_eq!(MemoryFormat::parse(name)?, fmt);
        }
        assert_eq!(MemoryFormat::parse("NHWC")?, MemoryFormat::ChannelsLast);
        assert_eq!(
            MemoryFormat::parse("torch.channels_last_3d")?,
            MemoryFormat::ChannelsLast3d
        );
        assert_eq!(MemoryFormat::parse("contiguous")?, MemoryFormat::Contiguous);
        assert_eq!(MemoryFormat::parse("preserve")?, MemoryFormat::Preserve);
        assert!(matches!(
            MemoryFormat::from_code(-1),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            MemoryFormat::from_code(4),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            MemoryFormat::parse("unknown_fmt"),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn channels_last_2d_and_3d_strides_and_contiguity_edge_cases() -> FireResult<()> {
        // Standard 4D [N=2, C=3, H=4, W=5]
        let dims4 = [2, 3, 4, 5];
        let c_st = compute_strides_for_memory_format(&dims4, MemoryFormat::Contiguous)?;
        let cl_st = compute_strides_for_memory_format(&dims4, MemoryFormat::ChannelsLast)?;
        assert_eq!(c_st.as_slice(), &[60, 20, 5, 1]);
        assert_eq!(cl_st.as_slice(), &[60, 1, 15, 3]);
        assert!(is_contiguous_for_format(
            &dims4,
            &c_st,
            MemoryFormat::Contiguous
        ));
        assert!(!is_contiguous_for_format(
            &dims4,
            &c_st,
            MemoryFormat::ChannelsLast
        ));
        assert!(!is_contiguous_for_format(
            &dims4,
            &cl_st,
            MemoryFormat::Contiguous
        ));
        assert!(is_contiguous_for_format(
            &dims4,
            &cl_st,
            MemoryFormat::ChannelsLast
        ));
        assert_eq!(
            suggest_memory_format(&dims4, &c_st),
            MemoryFormat::Contiguous
        );
        assert_eq!(
            suggest_memory_format(&dims4, &cl_st),
            MemoryFormat::ChannelsLast
        );

        // C == 1 edge case: [2, 1, 4, 5]
        let c1_dims = [2, 1, 4, 5];
        let c1_nchw = compute_strides_for_memory_format(&c1_dims, MemoryFormat::Contiguous)?;
        let c1_nhwc = compute_strides_for_memory_format(&c1_dims, MemoryFormat::ChannelsLast)?;
        assert_eq!(c1_nchw.as_slice(), &[20, 20, 5, 1]);
        assert_eq!(c1_nhwc.as_slice(), &[20, 1, 5, 1]);
        assert!(is_contiguous_for_format(
            &c1_dims,
            &c1_nchw,
            MemoryFormat::ChannelsLast
        ));
        assert!(is_contiguous_for_format(
            &c1_dims,
            &c1_nhwc,
            MemoryFormat::ChannelsLast
        ));
        assert!(is_contiguous_for_format(
            &c1_dims,
            &c1_nhwc,
            MemoryFormat::Contiguous
        ));
        assert!(!is_channels_last_strides_2d(&c1_dims, &c1_nchw));
        assert!(is_channels_last_strides_2d(&c1_dims, &c1_nhwc));

        // H == 1, W == 1 edge case: [4, 3, 1, 1]
        let hw1_dims = [4, 3, 1, 1];
        let hw1_nchw = compute_strides_for_memory_format(&hw1_dims, MemoryFormat::Contiguous)?;
        let hw1_nhwc = compute_strides_for_memory_format(&hw1_dims, MemoryFormat::ChannelsLast)?;
        assert_eq!(hw1_nchw.as_slice(), &[3, 1, 1, 1]);
        assert_eq!(hw1_nhwc.as_slice(), &[3, 1, 3, 3]);
        assert!(is_contiguous_for_format(
            &hw1_dims,
            &hw1_nhwc,
            MemoryFormat::ChannelsLast
        ));
        assert!(is_contiguous_for_format(
            &hw1_dims,
            &hw1_nhwc,
            MemoryFormat::Contiguous
        ));
        assert!(!is_channels_last_strides_2d(&hw1_dims, &hw1_nchw));
        assert!(is_channels_last_strides_2d(&hw1_dims, &hw1_nhwc));

        // Ambiguous N111 falls back to Contiguous in suggest_memory_format (PyTorch MemoryFormat.h)
        let n111 = [4, 1, 1, 1];
        let n111_cl = compute_strides_for_memory_format(&n111, MemoryFormat::ChannelsLast)?;
        assert_eq!(n111_cl.as_slice(), &[1, 1, 1, 1]);
        assert!(is_contiguous_for_format(
            &n111,
            &n111_cl,
            MemoryFormat::ChannelsLast
        ));
        assert!(!is_channels_last_strides_2d(&n111, &n111_cl));
        assert_eq!(
            suggest_memory_format(&n111, &n111_cl),
            MemoryFormat::Contiguous
        );

        // Zero-sized dims in ChannelsLast
        let zc = [2, 0, 4, 5];
        let zc_cl = compute_strides_for_memory_format(&zc, MemoryFormat::ChannelsLast)?;
        assert_eq!(zc_cl.as_slice(), &[0, 1, 0, 0]);
        assert!(is_contiguous_for_format(
            &zc,
            &zc_cl,
            MemoryFormat::ChannelsLast
        ));
        assert!(!is_channels_last_strides_2d(&zc, &zc_cl));

        let zn = [0, 3, 4, 5];
        let zn_cl = compute_strides_for_memory_format(&zn, MemoryFormat::ChannelsLast)?;
        assert_eq!(zn_cl.as_slice(), &[60, 1, 15, 3]);
        assert!(is_contiguous_for_format(
            &zn,
            &zn_cl,
            MemoryFormat::ChannelsLast
        ));
        assert!(!is_channels_last_strides_2d(&zn, &zn_cl));

        // Standard 5D [N=2, C=3, D=4, H=5, W=6] and C == 1 / N1111
        let dims5 = [2, 3, 4, 5, 6];
        let cl3d = compute_strides_for_memory_format(&dims5, MemoryFormat::ChannelsLast3d)?;
        assert_eq!(cl3d.as_slice(), &[360, 1, 90, 18, 3]);
        assert!(is_contiguous_for_format(
            &dims5,
            &cl3d,
            MemoryFormat::ChannelsLast3d
        ));
        assert!(!is_contiguous_for_format(
            &dims5,
            &cl3d,
            MemoryFormat::Contiguous
        ));
        assert!(is_channels_last_strides_3d(&dims5, &cl3d));

        let c1_5d = [2, 1, 3, 4, 5];
        let c1_5d_n = compute_strides_for_memory_format(&c1_5d, MemoryFormat::Contiguous)?;
        let c1_5d_cl = compute_strides_for_memory_format(&c1_5d, MemoryFormat::ChannelsLast3d)?;
        assert_eq!(c1_5d_cl.as_slice(), &[60, 1, 20, 5, 1]);
        assert!(is_contiguous_for_format(
            &c1_5d,
            &c1_5d_cl,
            MemoryFormat::ChannelsLast3d
        ));
        assert!(!is_channels_last_strides_3d(&c1_5d, &c1_5d_n));
        assert!(is_channels_last_strides_3d(&c1_5d, &c1_5d_cl));

        let n1111 = [3, 1, 1, 1, 1];
        let n1111_cl = compute_strides_for_memory_format(&n1111, MemoryFormat::ChannelsLast3d)?;
        assert_eq!(n1111_cl.as_slice(), &[1, 1, 1, 1, 1]);
        assert!(!is_channels_last_strides_3d(&n1111, &n1111_cl));

        // Rank mismatches
        assert!(matches!(
            compute_strides_for_memory_format(&[2, 3, 4], MemoryFormat::ChannelsLast),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            compute_strides_for_memory_format(&[2, 3, 4, 5], MemoryFormat::ChannelsLast3d),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(!is_contiguous_for_format(
            &[2, 3, 4],
            &Strides::new(&[12, 4, 1]),
            MemoryFormat::ChannelsLast
        ));
        assert!(!is_contiguous_for_format(
            &[2, 3, 4, 5],
            &cl_st,
            MemoryFormat::ChannelsLast3d
        ));
        Ok(())
    }

    #[test]
    fn is_contiguous_for_format_preserve_dispatches_to_suggested_format() -> FireResult<()> {
        let dims4 = [2, 3, 4, 5];
        let c4 = compute_strides_for_memory_format(&dims4, MemoryFormat::Contiguous)?;
        let cl4 = compute_strides_for_memory_format(&dims4, MemoryFormat::ChannelsLast)?;
        assert!(is_contiguous_for_format(
            &dims4,
            &c4,
            MemoryFormat::Preserve
        ));
        assert!(is_contiguous_for_format(
            &dims4,
            &cl4,
            MemoryFormat::Preserve
        ));

        // Non-contiguous ChannelsLast-ordered strides (gap in N stride) must return false
        let cl4_gapped = Strides::new(&[120, 1, 15, 3]);
        assert_eq!(
            suggest_memory_format(&dims4, &cl4_gapped),
            MemoryFormat::ChannelsLast
        );
        assert!(!is_contiguous_for_format(
            &dims4,
            &cl4_gapped,
            MemoryFormat::Preserve
        ));

        let dims5 = [2, 3, 4, 5, 6];
        let cl5 = compute_strides_for_memory_format(&dims5, MemoryFormat::ChannelsLast3d)?;
        assert!(is_contiguous_for_format(
            &dims5,
            &cl5,
            MemoryFormat::Preserve
        ));

        let cl5_gapped = Strides::new(&[720, 1, 90, 18, 3]);
        assert_eq!(
            suggest_memory_format(&dims5, &cl5_gapped),
            MemoryFormat::ChannelsLast3d
        );
        assert!(!is_contiguous_for_format(
            &dims5,
            &cl5_gapped,
            MemoryFormat::Preserve
        ));

        // Non-contiguous 2D transpose falls back to Contiguous suggestion -> false
        assert!(!is_contiguous_for_format(
            &[2, 3],
            &Strides::new(&[1, 2]),
            MemoryFormat::Preserve
        ));

        // Zero-sized 4D tensor remains contiguous under Preserve
        let z4 = [2, 0, 4, 5];
        let z4_cl = compute_strides_for_memory_format(&z4, MemoryFormat::ChannelsLast)?;
        assert!(is_contiguous_for_format(
            &z4,
            &z4_cl,
            MemoryFormat::Preserve
        ));
        Ok(())
    }
}
