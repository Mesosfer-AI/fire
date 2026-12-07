//! Compact scalar data types and zero-dependency IEEE-754 half/bfloat16/fp8 conversions.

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
    F8E4M3Fn = 9,
    F8E5M2 = 10,
    Complex64 = 11,
    Complex128 = 12,
    I16 = 13,
    U16 = 14,
    U32 = 15,
    U64 = 16,
}

impl DType {
    /// All 17 supported scalar dtypes in discriminant order (`0..=16`).
    pub const ALL: [Self; 17] = [
        Self::F32,
        Self::F16,
        Self::BF16,
        Self::I32,
        Self::I8,
        Self::U8,
        Self::Bool,
        Self::I64,
        Self::F64,
        Self::F8E4M3Fn,
        Self::F8E5M2,
        Self::Complex64,
        Self::Complex128,
        Self::I16,
        Self::U16,
        Self::U32,
        Self::U64,
    ];

    /// Converts this dtype to its stable `#[repr(u8)]` discriminant (`0..=16`).
    #[inline]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    /// Reconstructs a `DType` from its stable `#[repr(u8)]` discriminant (`0..=16`).
    #[inline]
    pub const fn from_u8(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::BF16),
            3 => Some(Self::I32),
            4 => Some(Self::I8),
            5 => Some(Self::U8),
            6 => Some(Self::Bool),
            7 => Some(Self::I64),
            8 => Some(Self::F64),
            9 => Some(Self::F8E4M3Fn),
            10 => Some(Self::F8E5M2),
            11 => Some(Self::Complex64),
            12 => Some(Self::Complex128),
            13 => Some(Self::I16),
            14 => Some(Self::U16),
            15 => Some(Self::U32),
            16 => Some(Self::U64),
            _ => None,
        }
    }

    /// Canonical lowercase short identifier string for this dtype.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::I32 => "i32",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::Bool => "bool",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::F8E4M3Fn => "f8e4m3fn",
            Self::F8E5M2 => "f8e5m2",
            Self::Complex64 => "c64",
            Self::Complex128 => "c128",
            Self::I16 => "i16",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
        }
    }

    /// Size of one scalar element in bytes.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Complex128 => 16,
            Self::F64 | Self::I64 | Self::U64 | Self::Complex64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool | Self::F8E4M3Fn | Self::F8E5M2 => 1,
        }
    }

    /// Returns true if this dtype is a real floating-point representation (matching PyTorch:
    /// `Complex64` and `Complex128` return `false`).
    #[inline]
    pub const fn is_floating_point(self) -> bool {
        matches!(
            self,
            Self::F64 | Self::F32 | Self::F16 | Self::BF16 | Self::F8E4M3Fn | Self::F8E5M2
        )
    }

    /// Returns true if this dtype is a complex floating-point representation (`Complex64` or `Complex128`).
    #[inline]
    pub const fn is_complex(self) -> bool {
        matches!(self, Self::Complex64 | Self::Complex128)
    }

    /// Returns true if tensors of this dtype can track gradients (real floating-point or complex).
    #[inline]
    pub const fn supports_autograd(self) -> bool {
        self.is_floating_point() || self.is_complex()
    }

    /// Returns the underlying real scalar dtype for complex dtypes, or `self` otherwise.
    #[inline]
    pub const fn real_dtype(self) -> Self {
        match self {
            Self::Complex64 => Self::F32,
            Self::Complex128 => Self::F64,
            other => other,
        }
    }

    /// Returns the corresponding complex dtype for a real floating-point dtype.
    #[inline]
    pub fn complex_from_real(self) -> FireResult<Self> {
        match self {
            Self::F64 | Self::Complex128 => Ok(Self::Complex128),
            Self::F32 | Self::F16 | Self::BF16 | Self::Complex64 => Ok(Self::Complex64),
            other => Err(FireError::DTypeMismatch(format!(
                "Cannot form complex dtype from {other}"
            ))),
        }
    }

    /// Returns true if this dtype is a signed or unsigned integer representation.
    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::I64
                | Self::I32
                | Self::I16
                | Self::I8
                | Self::U64
                | Self::U32
                | Self::U16
                | Self::U8
        )
    }

    /// Returns true if this dtype can represent negative values (matching PyTorch `dtype.is_signed`).
    #[inline]
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F64
                | Self::F16
                | Self::BF16
                | Self::F8E4M3Fn
                | Self::F8E5M2
                | Self::Complex64
                | Self::Complex128
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
        )
    }

    /// Canonical Safetensors / display dtype identifier string.
    #[inline]
    pub const fn safetensors_name(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F8E4M3Fn => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U64 => "U64",
            Self::U32 => "U32",
            Self::U16 => "U16",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
            Self::Complex64 => "C64",
            Self::Complex128 => "C128",
        }
    }

    /// Parses a dtype string (`"f64"`, `"f32"`, `"bf16"`, `"f8e4m3fn"`, `"f8e5m2"`, `"c64"`, `"c128"`, `"i64"`, `"i32"`, `"i16"`, `"u64"`, `"u32"`, `"u16"`, `"bool"`, etc.).
    pub fn parse(name: &str) -> FireResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "f64" | "float64" | "double" => Ok(Self::F64),
            "f32" | "float32" | "float" => Ok(Self::F32),
            "f16" | "float16" | "half" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::BF16),
            "f8e4m3fn" | "float8_e4m3fn" | "f8_e4m3" | "f8_e4m3fn" => Ok(Self::F8E4M3Fn),
            "f8e5m2" | "float8_e5m2" | "f8_e5m2" => Ok(Self::F8E5M2),
            "c64" | "complex64" | "cfloat" => Ok(Self::Complex64),
            "c128" | "complex128" | "cdouble" => Ok(Self::Complex128),
            "i64" | "int64" | "long" => Ok(Self::I64),
            "i32" | "int32" | "int" => Ok(Self::I32),
            "i16" | "int16" | "short" => Ok(Self::I16),
            "i8" | "int8" => Ok(Self::I8),
            "u64" | "uint64" => Ok(Self::U64),
            "u32" | "uint32" => Ok(Self::U32),
            "u16" | "uint16" => Ok(Self::U16),
            "u8" | "uint8" => Ok(Self::U8),
            "bool" => Ok(Self::Bool),
            _ => Err(FireError::DTypeMismatch(format!("Unknown dtype '{name}'"))),
        }
    }

    /// Promotes two dtypes for mixed binary operations (complex > float > int > bool, matching PyTorch).
    pub const fn promote(a: Self, b: Self) -> Self {
        if a as u8 == b as u8 {
            return a;
        }
        match (a, b) {
            (Self::Complex128, _) | (_, Self::Complex128) => Self::Complex128,
            (Self::Complex64, Self::F64) | (Self::F64, Self::Complex64) => Self::Complex128,
            (Self::Complex64, _) | (_, Self::Complex64) => Self::Complex64,
            (Self::F64, _) | (_, Self::F64) => Self::F64,
            (Self::F32, _) | (_, Self::F32) => Self::F32,
            (Self::BF16, Self::F16) | (Self::F16, Self::BF16) => Self::F32,
            (Self::BF16, _) | (_, Self::BF16) => Self::BF16,
            (Self::F16, _) | (_, Self::F16) => Self::F16,
            (Self::F8E4M3Fn, Self::F8E5M2) | (Self::F8E5M2, Self::F8E4M3Fn) => Self::F32,
            (Self::F8E4M3Fn, _) | (_, Self::F8E4M3Fn) => Self::F8E4M3Fn,
            (Self::F8E5M2, _) | (_, Self::F8E5M2) => Self::F8E5M2,
            (Self::I64, _) | (_, Self::I64) => Self::I64,
            (Self::U64, Self::I32 | Self::I16 | Self::I8)
            | (Self::I32 | Self::I16 | Self::I8, Self::U64) => Self::I64,
            (Self::U64, _) | (_, Self::U64) => Self::U64,
            (Self::U32, Self::I32 | Self::I16 | Self::I8)
            | (Self::I32 | Self::I16 | Self::I8, Self::U32) => Self::I64,
            (Self::U32, _) | (_, Self::U32) => Self::U32,
            (Self::I32, _) | (_, Self::I32) => Self::I32,
            (Self::U16, Self::I16 | Self::I8) | (Self::I16 | Self::I8, Self::U16) => Self::I32,
            (Self::U16, _) | (_, Self::U16) => Self::U16,
            (Self::I16, _) | (_, Self::I16) => Self::I16,
            (Self::I8, Self::U8) | (Self::U8, Self::I8) => Self::I16,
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

    /// Converts an `f32` value to raw `float8_e4m3fn` bits (PyTorch `Float8_e4m3fn.h` semantics).
    #[inline]
    pub fn f32_to_f8e4m3fn_bits(v: f32) -> u8 {
        const FP8_MAX: u32 = 1087 << 20;
        const DENORM_MASK: u32 = 141 << 23;
        let fbits = v.to_bits();
        let sign = (fbits & 0x8000_0000) >> 24;
        let abs = fbits & 0x7FFF_FFFF;
        let result: u8 = if abs >= FP8_MAX {
            if abs > 0x7F80_0000 {
                0x7F
            } else {
                0x7E
            }
        } else if abs < (121 << 23) {
            let shifted = f32::from_bits(abs) + f32::from_bits(DENORM_MASK);
            shifted.to_bits().saturating_sub(DENORM_MASK) as u8
        } else {
            let mant_odd = (abs >> 20) & 1;
            let rounded = abs
                .wrapping_add(((7u32.wrapping_sub(127)) << 23).wrapping_add(0x7_FFFF))
                .wrapping_add(mant_odd);
            ((rounded >> 20) as u8).min(0x7E)
        };
        (sign as u8) | result
    }

    /// Converts raw `float8_e4m3fn` bits to `f32` (bit-exact with PyTorch `Float8_e4m3fn.h`).
    #[inline]
    pub fn f8e4m3fn_bits_to_f32(bits: u8) -> f32 {
        let sign = ((bits & 0x80) as u32) << 24;
        let exp = ((bits >> 3) & 0x0F) as u32;
        let mant = (bits & 0x07) as u32;
        if exp == 0x0F && mant == 0x07 {
            // Matches `fp8e4m3fn_to_fp32_value`: all 3 mantissa bits remain set in the quiet NaN payload.
            return f32::from_bits(sign | 0x7FF0_0000);
        }
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut e: i32 = -6;
            while (m & 0x08) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x07;
            return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 20));
        }
        f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
    }

    /// Converts an `f32` value to raw `float8_e5m2` bits (PyTorch `Float8_e5m2.h` semantics).
    #[inline]
    pub fn f32_to_f8e5m2_bits(v: f32) -> u8 {
        const FP8_MAX: u32 = 143 << 23;
        const DENORM_MASK: u32 = 134 << 23;
        let fbits = v.to_bits();
        let sign = (fbits & 0x8000_0000) >> 24;
        let abs = fbits & 0x7FFF_FFFF;
        let result: u8 = if abs >= FP8_MAX {
            if abs > 0x7F80_0000 {
                0x7F
            } else {
                0x7C
            }
        } else if abs < (113 << 23) {
            let shifted = f32::from_bits(abs) + f32::from_bits(DENORM_MASK);
            shifted.to_bits().saturating_sub(DENORM_MASK) as u8
        } else {
            let mant_odd = (abs >> 21) & 1;
            let rounded = abs
                .wrapping_add(((15u32.wrapping_sub(127)) << 23).wrapping_add(0xF_FFFF))
                .wrapping_add(mant_odd);
            (rounded >> 21) as u8
        };
        (sign as u8) | result
    }

    /// Converts raw `float8_e5m2` bits to `f32`.
    #[inline]
    pub fn f8e5m2_bits_to_f32(bits: u8) -> f32 {
        Self::f16_bits_to_f32((bits as u16) << 8)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.safetensors_name())
    }
}

impl std::str::FromStr for DType {
    type Err = FireError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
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
        assert_eq!(DType::promote(DType::I8, DType::U8), DType::I16);
        assert_eq!(DType::promote(DType::U8, DType::I8), DType::I16);
    }

    #[test]
    fn all_17_dtypes_metadata_roundtrip_and_promotion_commutativity() {
        assert_eq!(DType::ALL.len(), 17);
        for (idx, &dt) in DType::ALL.iter().enumerate() {
            assert_eq!(dt.to_u8() as usize, idx);
            assert_eq!(DType::from_u8(dt.to_u8()), Some(dt));
            assert_eq!(DType::parse(dt.as_str()).expect("parse as_str"), dt);
            assert_eq!(
                DType::parse(dt.safetensors_name()).expect("parse safetensors_name"),
                dt
            );
            assert_eq!(dt.as_str().parse::<DType>().expect("FromStr as_str"), dt);
            assert_eq!(format!("{dt}"), dt.safetensors_name());
            assert_eq!(DType::promote(dt, dt), dt);
        }
        assert_eq!(DType::from_u8(17), None);
        assert_eq!(DType::from_u8(u8::MAX), None);

        // New integer variants metadata and parsing aliases.
        assert_eq!(DType::I16.to_u8(), 13);
        assert_eq!(DType::I16.as_str(), "i16");
        assert_eq!(DType::I16.safetensors_name(), "I16");
        assert_eq!(DType::I16.byte_size(), 2);
        assert!(DType::I16.is_integer());
        assert!(!DType::I16.is_floating_point());
        assert!(!DType::I16.is_complex());
        assert!(DType::I16.is_signed());
        for alias in ["i16", "int16", "short", "I16"] {
            assert_eq!(DType::parse(alias).expect(alias), DType::I16);
        }

        assert_eq!(DType::U16.to_u8(), 14);
        assert_eq!(DType::U16.as_str(), "u16");
        assert_eq!(DType::U16.safetensors_name(), "U16");
        assert_eq!(DType::U16.byte_size(), 2);
        assert!(DType::U16.is_integer());
        assert!(!DType::U16.is_floating_point());
        assert!(!DType::U16.is_complex());
        assert!(!DType::U16.is_signed());
        for alias in ["u16", "uint16", "U16"] {
            assert_eq!(DType::parse(alias).expect(alias), DType::U16);
        }

        assert_eq!(DType::U32.to_u8(), 15);
        assert_eq!(DType::U32.as_str(), "u32");
        assert_eq!(DType::U32.safetensors_name(), "U32");
        assert_eq!(DType::U32.byte_size(), 4);
        assert!(DType::U32.is_integer());
        assert!(!DType::U32.is_floating_point());
        assert!(!DType::U32.is_complex());
        assert!(!DType::U32.is_signed());
        for alias in ["u32", "uint32", "U32"] {
            assert_eq!(DType::parse(alias).expect(alias), DType::U32);
        }

        assert_eq!(DType::U64.to_u8(), 16);
        assert_eq!(DType::U64.as_str(), "u64");
        assert_eq!(DType::U64.safetensors_name(), "U64");
        assert_eq!(DType::U64.byte_size(), 8);
        assert!(DType::U64.is_integer());
        assert!(!DType::U64.is_floating_point());
        assert!(!DType::U64.is_complex());
        assert!(!DType::U64.is_signed());
        for alias in ["u64", "uint64", "U64"] {
            assert_eq!(DType::parse(alias).expect(alias), DType::U64);
        }

        // Verify `is_signed` matches PyTorch across all 17 dtypes.
        for &dt in &DType::ALL {
            let expected_signed = !matches!(
                dt,
                DType::U8 | DType::U16 | DType::U32 | DType::U64 | DType::Bool
            );
            assert_eq!(
                dt.is_signed(),
                expected_signed,
                "is_signed mismatch for {dt}"
            );
        }

        // Verify exact promotion rules for all 17x17 pairs (commutativity + key cases).
        for &a in &DType::ALL {
            for &b in &DType::ALL {
                assert_eq!(
                    DType::promote(a, b),
                    DType::promote(b, a),
                    "promote must be commutative for ({a}, {b})"
                );
            }
        }

        assert_eq!(DType::promote(DType::I8, DType::U8), DType::I16);
        assert_eq!(DType::promote(DType::I16, DType::U8), DType::I16);
        assert_eq!(DType::promote(DType::I16, DType::I8), DType::I16);
        assert_eq!(DType::promote(DType::I16, DType::Bool), DType::I16);
        assert_eq!(DType::promote(DType::I16, DType::I32), DType::I32);
        assert_eq!(DType::promote(DType::I16, DType::I64), DType::I64);

        assert_eq!(DType::promote(DType::U16, DType::Bool), DType::U16);
        assert_eq!(DType::promote(DType::U16, DType::U8), DType::U16);
        assert_eq!(DType::promote(DType::U16, DType::I8), DType::I32);
        assert_eq!(DType::promote(DType::U16, DType::I16), DType::I32);
        assert_eq!(DType::promote(DType::U16, DType::I32), DType::I32);
        assert_eq!(DType::promote(DType::U16, DType::I64), DType::I64);

        assert_eq!(DType::promote(DType::U32, DType::Bool), DType::U32);
        assert_eq!(DType::promote(DType::U32, DType::U8), DType::U32);
        assert_eq!(DType::promote(DType::U32, DType::U16), DType::U32);
        assert_eq!(DType::promote(DType::U32, DType::I8), DType::I64);
        assert_eq!(DType::promote(DType::U32, DType::I16), DType::I64);
        assert_eq!(DType::promote(DType::U32, DType::I32), DType::I64);
        assert_eq!(DType::promote(DType::U32, DType::I64), DType::I64);

        assert_eq!(DType::promote(DType::U64, DType::Bool), DType::U64);
        assert_eq!(DType::promote(DType::U64, DType::U8), DType::U64);
        assert_eq!(DType::promote(DType::U64, DType::U16), DType::U64);
        assert_eq!(DType::promote(DType::U64, DType::U32), DType::U64);
        assert_eq!(DType::promote(DType::U64, DType::I8), DType::I64);
        assert_eq!(DType::promote(DType::U64, DType::I16), DType::I64);
        assert_eq!(DType::promote(DType::U64, DType::I32), DType::I64);
        assert_eq!(DType::promote(DType::U64, DType::I64), DType::I64);

        for &u in &[DType::I16, DType::U16, DType::U32, DType::U64] {
            assert_eq!(DType::promote(u, DType::F32), DType::F32);
            assert_eq!(DType::promote(u, DType::F64), DType::F64);
            assert_eq!(DType::promote(u, DType::F16), DType::F16);
            assert_eq!(DType::promote(u, DType::BF16), DType::BF16);
            assert_eq!(DType::promote(u, DType::Complex64), DType::Complex64);
            assert_eq!(DType::promote(u, DType::Complex128), DType::Complex128);
        }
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

    #[test]
    fn fp8_e4m3fn_all_256_bit_patterns_exact_pytorch_parity() {
        // Exact decoded IEEE-754 f32 bit patterns from PyTorch 2.14.1 (`Float8_e4m3fn.h`) for 0x00..=0xFF.
        const PYTORCH_E4M3FN_TO_F32_BITS: [u32; 256] = [
            0x00000000, 0x3B000000, 0x3B800000, 0x3BC00000, 0x3C000000, 0x3C200000, 0x3C400000,
            0x3C600000, 0x3C800000, 0x3C900000, 0x3CA00000, 0x3CB00000, 0x3CC00000, 0x3CD00000,
            0x3CE00000, 0x3CF00000, 0x3D000000, 0x3D100000, 0x3D200000, 0x3D300000, 0x3D400000,
            0x3D500000, 0x3D600000, 0x3D700000, 0x3D800000, 0x3D900000, 0x3DA00000, 0x3DB00000,
            0x3DC00000, 0x3DD00000, 0x3DE00000, 0x3DF00000, 0x3E000000, 0x3E100000, 0x3E200000,
            0x3E300000, 0x3E400000, 0x3E500000, 0x3E600000, 0x3E700000, 0x3E800000, 0x3E900000,
            0x3EA00000, 0x3EB00000, 0x3EC00000, 0x3ED00000, 0x3EE00000, 0x3EF00000, 0x3F000000,
            0x3F100000, 0x3F200000, 0x3F300000, 0x3F400000, 0x3F500000, 0x3F600000, 0x3F700000,
            0x3F800000, 0x3F900000, 0x3FA00000, 0x3FB00000, 0x3FC00000, 0x3FD00000, 0x3FE00000,
            0x3FF00000, 0x40000000, 0x40100000, 0x40200000, 0x40300000, 0x40400000, 0x40500000,
            0x40600000, 0x40700000, 0x40800000, 0x40900000, 0x40A00000, 0x40B00000, 0x40C00000,
            0x40D00000, 0x40E00000, 0x40F00000, 0x41000000, 0x41100000, 0x41200000, 0x41300000,
            0x41400000, 0x41500000, 0x41600000, 0x41700000, 0x41800000, 0x41900000, 0x41A00000,
            0x41B00000, 0x41C00000, 0x41D00000, 0x41E00000, 0x41F00000, 0x42000000, 0x42100000,
            0x42200000, 0x42300000, 0x42400000, 0x42500000, 0x42600000, 0x42700000, 0x42800000,
            0x42900000, 0x42A00000, 0x42B00000, 0x42C00000, 0x42D00000, 0x42E00000, 0x42F00000,
            0x43000000, 0x43100000, 0x43200000, 0x43300000, 0x43400000, 0x43500000, 0x43600000,
            0x43700000, 0x43800000, 0x43900000, 0x43A00000, 0x43B00000, 0x43C00000, 0x43D00000,
            0x43E00000, 0x7FF00000, 0x80000000, 0xBB000000, 0xBB800000, 0xBBC00000, 0xBC000000,
            0xBC200000, 0xBC400000, 0xBC600000, 0xBC800000, 0xBC900000, 0xBCA00000, 0xBCB00000,
            0xBCC00000, 0xBCD00000, 0xBCE00000, 0xBCF00000, 0xBD000000, 0xBD100000, 0xBD200000,
            0xBD300000, 0xBD400000, 0xBD500000, 0xBD600000, 0xBD700000, 0xBD800000, 0xBD900000,
            0xBDA00000, 0xBDB00000, 0xBDC00000, 0xBDD00000, 0xBDE00000, 0xBDF00000, 0xBE000000,
            0xBE100000, 0xBE200000, 0xBE300000, 0xBE400000, 0xBE500000, 0xBE600000, 0xBE700000,
            0xBE800000, 0xBE900000, 0xBEA00000, 0xBEB00000, 0xBEC00000, 0xBED00000, 0xBEE00000,
            0xBEF00000, 0xBF000000, 0xBF100000, 0xBF200000, 0xBF300000, 0xBF400000, 0xBF500000,
            0xBF600000, 0xBF700000, 0xBF800000, 0xBF900000, 0xBFA00000, 0xBFB00000, 0xBFC00000,
            0xBFD00000, 0xBFE00000, 0xBFF00000, 0xC0000000, 0xC0100000, 0xC0200000, 0xC0300000,
            0xC0400000, 0xC0500000, 0xC0600000, 0xC0700000, 0xC0800000, 0xC0900000, 0xC0A00000,
            0xC0B00000, 0xC0C00000, 0xC0D00000, 0xC0E00000, 0xC0F00000, 0xC1000000, 0xC1100000,
            0xC1200000, 0xC1300000, 0xC1400000, 0xC1500000, 0xC1600000, 0xC1700000, 0xC1800000,
            0xC1900000, 0xC1A00000, 0xC1B00000, 0xC1C00000, 0xC1D00000, 0xC1E00000, 0xC1F00000,
            0xC2000000, 0xC2100000, 0xC2200000, 0xC2300000, 0xC2400000, 0xC2500000, 0xC2600000,
            0xC2700000, 0xC2800000, 0xC2900000, 0xC2A00000, 0xC2B00000, 0xC2C00000, 0xC2D00000,
            0xC2E00000, 0xC2F00000, 0xC3000000, 0xC3100000, 0xC3200000, 0xC3300000, 0xC3400000,
            0xC3500000, 0xC3600000, 0xC3700000, 0xC3800000, 0xC3900000, 0xC3A00000, 0xC3B00000,
            0xC3C00000, 0xC3D00000, 0xC3E00000, 0xFFF00000,
        ];

        for (raw, &expected_f32_bits) in PYTORCH_E4M3FN_TO_F32_BITS.iter().enumerate() {
            let b = raw as u8;
            let decoded = DType::f8e4m3fn_bits_to_f32(b);
            assert_eq!(
                decoded.to_bits(),
                expected_f32_bits,
                "e4m3fn decode mismatch for 0x{b:02X}"
            );
            let reencoded = DType::f32_to_f8e4m3fn_bits(decoded);
            assert_eq!(
                reencoded,
                b,
                "e4m3fn roundtrip mismatch for 0x{b:02X} (decoded 0x{:08X})",
                decoded.to_bits()
            );
        }

        // Key values, saturation, inf, and NaN matching PyTorch 2.14.1.
        let special_cases: &[(f32, u8)] = &[
            (0.0, 0x00),
            (-0.0, 0x80),
            (1.0, 0x38),
            (-1.5, 0xBC),
            (0.001_953_125, 0x01),
            (0.015_625, 0x08),
            (448.0, 0x7E),
            (1000.0, 0x7E),
            (-1000.0, 0xFE),
            (f32::INFINITY, 0x7E),
            (f32::NEG_INFINITY, 0xFE),
            (f32::NAN, 0x7F),
            (f32::from_bits(0xFFC0_0000), 0xFF), // negative qNaN
            (f32::from_bits(0x7F80_0001), 0x7F), // positive sNaN
            (f32::from_bits(0xFF80_0001), 0xFF), // negative sNaN
        ];
        for &(val, expected_byte) in special_cases {
            assert_eq!(
                DType::f32_to_f8e4m3fn_bits(val),
                expected_byte,
                "e4m3fn encode mismatch for {val:?} (0x{:08X})",
                val.to_bits()
            );
        }

        // Subnormal, normal, and overflow RNE halfway ties matching PyTorch 2.14.1.
        let rne_ties: &[(u32, u8)] = &[
            (2.0f32.powi(-10).to_bits(), 0x00),        // tie 0..1 -> even 0
            (2.0f32.powi(-10).to_bits() + 1, 0x01),    // just above tie -> 1
            ((1.5 * 2.0f32.powi(-9)).to_bits(), 0x02), // tie 1..2 -> even 2
            ((2.5 * 2.0f32.powi(-9)).to_bits(), 0x02), // tie 2..3 -> even 2
            ((7.5 * 2.0f32.powi(-9)).to_bits(), 0x08), // tie max subnorm..min norm -> 0x08
            (1.0625f32.to_bits(), 0x38),               // tie 1.0 (even)..1.125 (odd) -> 0x38
            (1.1875f32.to_bits(), 0x3A),               // tie 1.125 (odd)..1.25 (even) -> 0x3A
            (0x43E7_FFFF, 0x7E),                       // below 464.0 -> 448.0
            (464.0f32.to_bits(), 0x7E),                // tie 448..480 -> saturates to 0x7E
            (0x43E8_0001, 0x7E),                       // rounds toward 0x7F -> saturates to 0x7E
            (0x43EF_FFFF, 0x7E),                       // just below 480.0 -> saturates to 0x7E
            (480.0f32.to_bits(), 0x7E),                // >= FP8_MAX -> saturates to 0x7E
            ((-464.0f32).to_bits(), 0xFE),
            ((-480.0f32).to_bits(), 0xFE),
        ];
        for &(in_bits, expected_byte) in rne_ties {
            assert_eq!(
                DType::f32_to_f8e4m3fn_bits(f32::from_bits(in_bits)),
                expected_byte,
                "e4m3fn RNE mismatch for 0x{in_bits:08X}"
            );
        }
    }

    #[test]
    fn fp8_e5m2_all_256_bit_patterns_exact_pytorch_parity() {
        // Exact decoded IEEE-754 f32 bit patterns from PyTorch 2.14.1 (`Float8_e5m2.h`) for 0x00..=0xFF.
        const PYTORCH_E5M2_TO_F32_BITS: [u32; 256] = [
            0x00000000, 0x37800000, 0x38000000, 0x38400000, 0x38800000, 0x38A00000, 0x38C00000,
            0x38E00000, 0x39000000, 0x39200000, 0x39400000, 0x39600000, 0x39800000, 0x39A00000,
            0x39C00000, 0x39E00000, 0x3A000000, 0x3A200000, 0x3A400000, 0x3A600000, 0x3A800000,
            0x3AA00000, 0x3AC00000, 0x3AE00000, 0x3B000000, 0x3B200000, 0x3B400000, 0x3B600000,
            0x3B800000, 0x3BA00000, 0x3BC00000, 0x3BE00000, 0x3C000000, 0x3C200000, 0x3C400000,
            0x3C600000, 0x3C800000, 0x3CA00000, 0x3CC00000, 0x3CE00000, 0x3D000000, 0x3D200000,
            0x3D400000, 0x3D600000, 0x3D800000, 0x3DA00000, 0x3DC00000, 0x3DE00000, 0x3E000000,
            0x3E200000, 0x3E400000, 0x3E600000, 0x3E800000, 0x3EA00000, 0x3EC00000, 0x3EE00000,
            0x3F000000, 0x3F200000, 0x3F400000, 0x3F600000, 0x3F800000, 0x3FA00000, 0x3FC00000,
            0x3FE00000, 0x40000000, 0x40200000, 0x40400000, 0x40600000, 0x40800000, 0x40A00000,
            0x40C00000, 0x40E00000, 0x41000000, 0x41200000, 0x41400000, 0x41600000, 0x41800000,
            0x41A00000, 0x41C00000, 0x41E00000, 0x42000000, 0x42200000, 0x42400000, 0x42600000,
            0x42800000, 0x42A00000, 0x42C00000, 0x42E00000, 0x43000000, 0x43200000, 0x43400000,
            0x43600000, 0x43800000, 0x43A00000, 0x43C00000, 0x43E00000, 0x44000000, 0x44200000,
            0x44400000, 0x44600000, 0x44800000, 0x44A00000, 0x44C00000, 0x44E00000, 0x45000000,
            0x45200000, 0x45400000, 0x45600000, 0x45800000, 0x45A00000, 0x45C00000, 0x45E00000,
            0x46000000, 0x46200000, 0x46400000, 0x46600000, 0x46800000, 0x46A00000, 0x46C00000,
            0x46E00000, 0x47000000, 0x47200000, 0x47400000, 0x47600000, 0x7F800000, 0x7FE00000,
            0x7FC00000, 0x7FE00000, 0x80000000, 0xB7800000, 0xB8000000, 0xB8400000, 0xB8800000,
            0xB8A00000, 0xB8C00000, 0xB8E00000, 0xB9000000, 0xB9200000, 0xB9400000, 0xB9600000,
            0xB9800000, 0xB9A00000, 0xB9C00000, 0xB9E00000, 0xBA000000, 0xBA200000, 0xBA400000,
            0xBA600000, 0xBA800000, 0xBAA00000, 0xBAC00000, 0xBAE00000, 0xBB000000, 0xBB200000,
            0xBB400000, 0xBB600000, 0xBB800000, 0xBBA00000, 0xBBC00000, 0xBBE00000, 0xBC000000,
            0xBC200000, 0xBC400000, 0xBC600000, 0xBC800000, 0xBCA00000, 0xBCC00000, 0xBCE00000,
            0xBD000000, 0xBD200000, 0xBD400000, 0xBD600000, 0xBD800000, 0xBDA00000, 0xBDC00000,
            0xBDE00000, 0xBE000000, 0xBE200000, 0xBE400000, 0xBE600000, 0xBE800000, 0xBEA00000,
            0xBEC00000, 0xBEE00000, 0xBF000000, 0xBF200000, 0xBF400000, 0xBF600000, 0xBF800000,
            0xBFA00000, 0xBFC00000, 0xBFE00000, 0xC0000000, 0xC0200000, 0xC0400000, 0xC0600000,
            0xC0800000, 0xC0A00000, 0xC0C00000, 0xC0E00000, 0xC1000000, 0xC1200000, 0xC1400000,
            0xC1600000, 0xC1800000, 0xC1A00000, 0xC1C00000, 0xC1E00000, 0xC2000000, 0xC2200000,
            0xC2400000, 0xC2600000, 0xC2800000, 0xC2A00000, 0xC2C00000, 0xC2E00000, 0xC3000000,
            0xC3200000, 0xC3400000, 0xC3600000, 0xC3800000, 0xC3A00000, 0xC3C00000, 0xC3E00000,
            0xC4000000, 0xC4200000, 0xC4400000, 0xC4600000, 0xC4800000, 0xC4A00000, 0xC4C00000,
            0xC4E00000, 0xC5000000, 0xC5200000, 0xC5400000, 0xC5600000, 0xC5800000, 0xC5A00000,
            0xC5C00000, 0xC5E00000, 0xC6000000, 0xC6200000, 0xC6400000, 0xC6600000, 0xC6800000,
            0xC6A00000, 0xC6C00000, 0xC6E00000, 0xC7000000, 0xC7200000, 0xC7400000, 0xC7600000,
            0xFF800000, 0xFFE00000, 0xFFC00000, 0xFFE00000,
        ];

        for (raw, &expected_f32_bits) in PYTORCH_E5M2_TO_F32_BITS.iter().enumerate() {
            let b = raw as u8;
            let decoded = DType::f8e5m2_bits_to_f32(b);
            assert_eq!(
                decoded.to_bits(),
                expected_f32_bits,
                "e5m2 decode mismatch for 0x{b:02X}"
            );
            let reencoded = DType::f32_to_f8e5m2_bits(decoded);
            // All three NaN payloads (0x7D..=0x7F and 0xFD..=0xFF) canonicalize to 0x7F / 0xFF.
            let expected_rt = if (b & 0x7F) > 0x7C {
                (b & 0x80) | 0x7F
            } else {
                b
            };
            assert_eq!(
                reencoded,
                expected_rt,
                "e5m2 roundtrip mismatch for 0x{b:02X} (decoded 0x{:08X})",
                decoded.to_bits()
            );
        }

        // Key values, IEEE +/-inf overflow, and NaN matching PyTorch 2.14.1.
        let special_cases: &[(f32, u8)] = &[
            (0.0, 0x00),
            (-0.0, 0x80),
            (1.0, 0x3C),
            (-1.25, 0xBD),
            (2.0f32.powi(-14), 0x04),
            (57_344.0, 0x7B),
            (100_000.0, 0x7C),
            (-100_000.0, 0xFC),
            (f32::INFINITY, 0x7C),
            (f32::NEG_INFINITY, 0xFC),
            (f32::NAN, 0x7F),
            (f32::from_bits(0xFFC0_0000), 0xFF), // negative qNaN
            (f32::from_bits(0x7F80_0001), 0x7F), // positive sNaN
            (f32::from_bits(0xFF80_0001), 0xFF), // negative sNaN
        ];
        for &(val, expected_byte) in special_cases {
            assert_eq!(
                DType::f32_to_f8e5m2_bits(val),
                expected_byte,
                "e5m2 encode mismatch for {val:?} (0x{:08X})",
                val.to_bits()
            );
        }

        // Subnormal, normal, and IEEE-inf overflow RNE halfway ties matching PyTorch 2.14.1.
        let rne_ties: &[(u32, u8)] = &[
            (2.0f32.powi(-17).to_bits(), 0x00),         // tie 0..1 -> even 0
            (2.0f32.powi(-17).to_bits() + 1, 0x01),     // just above tie -> 1
            ((1.5 * 2.0f32.powi(-16)).to_bits(), 0x02), // tie 1..2 -> even 2
            ((2.5 * 2.0f32.powi(-16)).to_bits(), 0x02), // tie 2..3 -> even 2
            ((3.5 * 2.0f32.powi(-16)).to_bits(), 0x04), // tie max subnorm..min norm -> 0x04
            (1.125f32.to_bits(), 0x3C),                 // tie 1.0 (even)..1.25 (odd) -> 0x3C
            (1.375f32.to_bits(), 0x3E),                 // tie 1.25 (odd)..1.5 (even) -> 0x3E
            (0x476F_FFFF, 0x7B),                        // below 61440.0 -> 57344.0
            (61_440.0f32.to_bits(), 0x7C),              // tie 0x7B (odd)..0x7C (inf) -> +inf
            (0x4770_0001, 0x7C),                        // above tie -> +inf
            (65_536.0f32.to_bits(), 0x7C),              // >= FP8_MAX -> +inf
            ((-61_440.0f32).to_bits(), 0xFC),           // negative tie -> -inf
            ((-65_536.0f32).to_bits(), 0xFC),           // <= -FP8_MAX -> -inf
        ];
        for &(in_bits, expected_byte) in rne_ties {
            assert_eq!(
                DType::f32_to_f8e5m2_bits(f32::from_bits(in_bits)),
                expected_byte,
                "e5m2 RNE mismatch for 0x{in_bits:08X}"
            );
        }
    }
}
