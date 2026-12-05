//! Compact scalar data types and zero-dependency IEEE-754 half/bfloat16 conversions.

use std::fmt;

use crate::error::{FireError, FireResult};

/// Supported scalar element types.
///
/// Uses compact native `I32` indexing by default (50% less memory than PyTorch `int64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I32 = 3,
    I8 = 4,
    U8 = 5,
    Bool = 6,
    I64 = 7,
    F64 = 8,
}

impl DType {
    /// Size of one scalar element in bytes.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    /// Returns true if this dtype is a floating-point representation.
    #[inline]
    pub const fn is_floating_point(self) -> bool {
        matches!(self, Self::F64 | Self::F32 | Self::F16 | Self::BF16)
    }

    /// Returns true if this dtype is a signed or unsigned integer representation.
    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(self, Self::I64 | Self::I32 | Self::I8 | Self::U8)
    }

    /// Canonical Safetensors dtype identifier string.
    #[inline]
    pub const fn safetensors_name(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
        }
    }

    /// Parses a dtype string (`"f64"`, `"f32"`, `"bf16"`, `"i64"`, `"i32"`, `"bool"`, etc.).
    pub fn parse(name: &str) -> FireResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "f64" | "float64" | "double" => Ok(Self::F64),
            "f32" | "float32" | "float" => Ok(Self::F32),
            "f16" | "float16" | "half" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::BF16),
            "i64" | "int64" | "long" => Ok(Self::I64),
            "i32" | "int32" | "int" => Ok(Self::I32),
            "i8" | "int8" => Ok(Self::I8),
            "u8" | "uint8" => Ok(Self::U8),
            "bool" => Ok(Self::Bool),
            _ => Err(FireError::DTypeMismatch(format!("Unknown dtype '{name}'"))),
        }
    }

    /// Promotes two dtypes for mixed binary operations (float > int > bool, wider wins).
    pub const fn promote(a: Self, b: Self) -> Self {
        if a as u8 == b as u8 {
            return a;
        }
        match (a, b) {
            (Self::F64, _) | (_, Self::F64) => Self::F64,
            (Self::F32, _) | (_, Self::F32) => Self::F32,
            (Self::BF16, Self::F16) | (Self::F16, Self::BF16) => Self::F32,
            (Self::BF16, _) | (_, Self::BF16) => Self::BF16,
            (Self::F16, _) | (_, Self::F16) => Self::F16,
            (Self::I64, _) | (_, Self::I64) => Self::I64,
            (Self::I32, _) | (_, Self::I32) => Self::I32,
            (Self::I8, Self::U8) | (Self::U8, Self::I8) => Self::I32,
            (Self::I8, _) | (_, Self::I8) => Self::I8,
            (Self::U8, _) | (_, Self::U8) => Self::U8,
            (Self::Bool, Self::Bool) => Self::Bool,
        }
    }

    /// Converts an `f32` value to raw IEEE-754 binary16 (`f16`) bits (round-to-nearest-even).
    #[inline]
    pub fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;

        if exp == 0xFF {
            // Inf or NaN
            if frac == 0 {
                return sign | 0x7C00;
            }
            return sign | 0x7E00 | ((frac >> 13) as u16);
        }

        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let shift = (1 - new_exp) as u32;
            let full = frac | 0x0080_0000;
            let sticky = u32::from((full & ((1u32 << shift) - 1)) != 0);
            let mant = (full >> shift) | sticky;
            let round = 0x0FFF + ((mant >> 13) & 1);
            return sign | ((mant + round) >> 13) as u16;
        }
        let round = 0x0FFF + ((frac >> 13) & 1);
        let rounded = frac + round;
        if (rounded & 0x0080_0000) != 0 {
            let bumped = new_exp + 1;
            if bumped >= 31 {
                sign | 0x7C00
            } else {
                sign | ((bumped as u16) << 10)
            }
        } else {
            sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
        }
    }

    /// Converts raw IEEE-754 binary16 (`f16`) bits to `f32`.
    #[inline]
    pub fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let frac = (bits & 0x03FF) as u32;

        let out_bits = if exp == 0 {
            if frac == 0 {
                sign
            } else {
                let mut m = frac;
                let mut e: i32 = -14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            if frac == 0 {
                sign | 0x7F80_0000
            } else {
                sign | 0x7FC0_0000 | (frac << 13)
            }
        } else {
            sign | ((exp + 112) << 23) | (frac << 13)
        };
        f32::from_bits(out_bits)
    }

    /// Converts an `f32` value to raw bfloat16 bits (round-to-nearest-even).
    #[inline]
    pub fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        if v.is_nan() {
            return ((bits >> 16) as u16) | 0x0040;
        }
        let rounding = 0x7FFF + ((bits >> 16) & 1);
        (bits.wrapping_add(rounding) >> 16) as u16
    }

    /// Converts raw bfloat16 bits to `f32`.
    #[inline]
    pub fn bf16_bits_to_f32(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.safetensors_name())
    }
}

#[cfg(test)]
mod tests {
    use super::DType;

    #[test]
    fn bf16_and_f16_roundtrip() {
        for &x in &[0.0f32, -0.0, 1.0, -2.5, 0.125, 65504.0] {
            let b16 = DType::f32_to_bf16_bits(x);
            assert!((DType::bf16_bits_to_f32(b16) - x).abs() <= 1e-2 * x.abs().max(1.0));
            let h16 = DType::f32_to_f16_bits(x);
            assert!((DType::f16_bits_to_f32(h16) - x).abs() <= 1e-3 * x.abs().max(1.0));
        }
        assert!(DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(f32::NAN)).is_nan());
        assert!(DType::f16_bits_to_f32(DType::f32_to_f16_bits(f32::INFINITY)).is_infinite());
    }

    #[test]
    fn i64_and_f64_metadata_and_promotion() {
        assert_eq!(DType::I64.byte_size(), 8);
        assert_eq!(DType::F64.byte_size(), 8);
        assert!(DType::F64.is_floating_point());
        assert!(DType::I64.is_integer());
        assert!(!DType::Bool.is_integer());
        assert_eq!(DType::parse("long").unwrap(), DType::I64);
        assert_eq!(DType::parse("double").unwrap(), DType::F64);
        assert_eq!(DType::promote(DType::F32, DType::F64), DType::F64);
        assert_eq!(DType::promote(DType::I32, DType::I64), DType::I64);
        assert_eq!(DType::promote(DType::I64, DType::F32), DType::F32);
        assert_eq!(DType::promote(DType::I8, DType::U8), DType::I32);
        assert_eq!(DType::promote(DType::U8, DType::I8), DType::I32);
    }

    #[test]
    fn f16_subnormal_round_to_nearest_even() {
        // Exact halfway tie 2^-25 (between 0 and min subnormal 2^-24) rounds to even (0x0000).
        assert_eq!(DType::f32_to_f16_bits(2.0f32.powi(-25)), 0x0000);
        assert_eq!(DType::f32_to_f16_bits(-2.0f32.powi(-25)), 0x8000);
        // Strictly above 2^-25 (sticky bit set) rounds up to min subnormal (0x0001).
        assert_eq!(DType::f32_to_f16_bits(f32::from_bits(0x3300_0001)), 0x0001);
        assert_eq!(DType::f32_to_f16_bits(f32::from_bits(0xB300_0001)), 0x8001);
        // Largest subnormal boundary carries cleanly into minimum normal (2^-14 -> 0x0400).
        assert_eq!(DType::f32_to_f16_bits(f32::from_bits(0x387F_FFFF)), 0x0400);
    }
}
