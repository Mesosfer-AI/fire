//! Floating-point and integer dtype numerical limit descriptors (`finfo` / `iinfo`).

use crate::{DType, FireError, FireResult};

/// Floating-point numeric limits matching PyTorch `torch.finfo`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FInfo {
    pub bits: u8,
    pub eps: f64,
    pub max: f64,
    pub min: f64,
    pub tiny: f64,
    pub smallest_normal: f64,
    pub resolution: f64,
}

/// Integer numeric limits matching PyTorch `torch.iinfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IInfo {
    pub bits: u8,
    pub min: i128,
    pub max: i128,
}

/// Returns `FInfo` for a floating-point or complex `DType` (matching PyTorch `torch.finfo`).
pub fn finfo(dtype: DType) -> FireResult<FInfo> {
    match dtype {
        DType::F64 | DType::Complex128 => Ok(FInfo {
            bits: 64,
            eps: f64::EPSILON,
            max: f64::MAX,
            min: f64::MIN,
            tiny: f64::MIN_POSITIVE,
            smallest_normal: f64::MIN_POSITIVE,
            resolution: 1e-15,
        }),
        DType::F32 | DType::Complex64 => Ok(FInfo {
            bits: 32,
            eps: f32::EPSILON as f64,
            max: f32::MAX as f64,
            min: f32::MIN as f64,
            tiny: f32::MIN_POSITIVE as f64,
            smallest_normal: f32::MIN_POSITIVE as f64,
            resolution: 1e-6,
        }),
        DType::F16 => Ok(FInfo {
            bits: 16,
            eps: 0.000_976_562_5,
            max: 65_504.0,
            min: -65_504.0,
            tiny: 6.103_515_625e-5,
            smallest_normal: 6.103_515_625e-5,
            resolution: 0.001,
        }),
        DType::BF16 => Ok(FInfo {
            bits: 16,
            eps: 0.007_812_5,
            max: 3.389_531_389_251_535_5e38,
            min: -3.389_531_389_251_535_5e38,
            tiny: f32::MIN_POSITIVE as f64,
            smallest_normal: f32::MIN_POSITIVE as f64,
            resolution: 0.01,
        }),
        DType::F8E4M3Fn => Ok(FInfo {
            bits: 8,
            eps: 0.125,
            max: 448.0,
            min: -448.0,
            tiny: 0.015_625,
            smallest_normal: 0.015_625,
            resolution: 1.0,
        }),
        DType::F8E5M2 => Ok(FInfo {
            bits: 8,
            eps: 0.25,
            max: 57_344.0,
            min: -57_344.0,
            tiny: 6.103_515_625e-5,
            smallest_normal: 6.103_515_625e-5,
            resolution: 1.0,
        }),
        _ => Err(FireError::DTypeMismatch(format!(
            "finfo requires floating-point dtype, got {dtype}"
        ))),
    }
}

/// Returns `IInfo` for an integer `DType`.
pub fn iinfo(dtype: DType) -> FireResult<IInfo> {
    match dtype {
        DType::I64 => Ok(IInfo {
            bits: 64,
            min: i64::MIN as i128,
            max: i64::MAX as i128,
        }),
        DType::I32 => Ok(IInfo {
            bits: 32,
            min: i32::MIN as i128,
            max: i32::MAX as i128,
        }),
        DType::I16 => Ok(IInfo {
            bits: 16,
            min: i16::MIN as i128,
            max: i16::MAX as i128,
        }),
        DType::I8 => Ok(IInfo {
            bits: 8,
            min: i8::MIN as i128,
            max: i8::MAX as i128,
        }),
        DType::U64 => Ok(IInfo {
            bits: 64,
            min: 0,
            max: u64::MAX as i128,
        }),
        DType::U32 => Ok(IInfo {
            bits: 32,
            min: 0,
            max: u32::MAX as i128,
        }),
        DType::U16 => Ok(IInfo {
            bits: 16,
            min: 0,
            max: u16::MAX as i128,
        }),
        DType::U8 => Ok(IInfo {
            bits: 8,
            min: u8::MIN as i128,
            max: u8::MAX as i128,
        }),
        _ => Err(FireError::DTypeMismatch(format!(
            "iinfo requires integer dtype, got {dtype}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finfo_exact_pytorch_parity() {
        let f64_info = finfo(DType::F64).expect("finfo(F64)");
        assert_eq!(f64_info.bits, 64);
        assert_eq!(f64_info.eps.to_bits(), 0x3CB0_0000_0000_0000);
        assert_eq!(f64_info.max.to_bits(), 0x7FEF_FFFF_FFFF_FFFF);
        assert_eq!(f64_info.min.to_bits(), 0xFFEF_FFFF_FFFF_FFFF);
        assert_eq!(f64_info.tiny.to_bits(), 0x0010_0000_0000_0000);
        assert_eq!(f64_info.smallest_normal.to_bits(), 0x0010_0000_0000_0000);
        assert_eq!(f64_info.resolution.to_bits(), 0x3CD2_03AF_9EE7_5616);

        let f32_info = finfo(DType::F32).expect("finfo(F32)");
        assert_eq!(f32_info.bits, 32);
        assert_eq!(f32_info.eps.to_bits(), 0x3E80_0000_0000_0000);
        assert_eq!(f32_info.max.to_bits(), 0x47EF_FFFF_E000_0000);
        assert_eq!(f32_info.min.to_bits(), 0xC7EF_FFFF_E000_0000);
        assert_eq!(f32_info.tiny.to_bits(), 0x3810_0000_0000_0000);
        assert_eq!(f32_info.smallest_normal.to_bits(), 0x3810_0000_0000_0000);
        assert_eq!(f32_info.resolution.to_bits(), 0x3EB0_C6F7_A0B5_ED8D);

        let f16_info = finfo(DType::F16).expect("finfo(F16)");
        assert_eq!(f16_info.bits, 16);
        assert_eq!(f16_info.eps.to_bits(), 0x3F50_0000_0000_0000);
        assert_eq!(f16_info.max.to_bits(), 0x40EF_FC00_0000_0000);
        assert_eq!(f16_info.min.to_bits(), 0xC0EF_FC00_0000_0000);
        assert_eq!(f16_info.tiny.to_bits(), 0x3F10_0000_0000_0000);
        assert_eq!(f16_info.smallest_normal.to_bits(), 0x3F10_0000_0000_0000);
        assert_eq!(f16_info.resolution.to_bits(), 0x3F50_624D_D2F1_A9FC);

        let bf16_info = finfo(DType::BF16).expect("finfo(BF16)");
        assert_eq!(bf16_info.bits, 16);
        assert_eq!(bf16_info.eps.to_bits(), 0x3F80_0000_0000_0000);
        assert_eq!(bf16_info.max.to_bits(), 0x47EF_E000_0000_0000);
        assert_eq!(bf16_info.min.to_bits(), 0xC7EF_E000_0000_0000);
        assert_eq!(bf16_info.tiny.to_bits(), 0x3810_0000_0000_0000);
        assert_eq!(bf16_info.smallest_normal.to_bits(), 0x3810_0000_0000_0000);
        assert_eq!(bf16_info.resolution.to_bits(), 0x3F84_7AE1_47AE_147B);

        let e4_info = finfo(DType::F8E4M3Fn).expect("finfo(F8E4M3Fn)");
        assert_eq!(e4_info.bits, 8);
        assert_eq!(e4_info.eps.to_bits(), 0x3FC0_0000_0000_0000);
        assert_eq!(e4_info.max.to_bits(), 0x407C_0000_0000_0000);
        assert_eq!(e4_info.min.to_bits(), 0xC07C_0000_0000_0000);
        assert_eq!(e4_info.tiny.to_bits(), 0x3F90_0000_0000_0000);
        assert_eq!(e4_info.smallest_normal.to_bits(), 0x3F90_0000_0000_0000);
        assert_eq!(e4_info.resolution.to_bits(), 0x3FF0_0000_0000_0000);

        let e5_info = finfo(DType::F8E5M2).expect("finfo(F8E5M2)");
        assert_eq!(e5_info.bits, 8);
        assert_eq!(e5_info.eps.to_bits(), 0x3FD0_0000_0000_0000);
        assert_eq!(e5_info.max.to_bits(), 0x40EC_0000_0000_0000);
        assert_eq!(e5_info.min.to_bits(), 0xC0EC_0000_0000_0000);
        assert_eq!(e5_info.tiny.to_bits(), 0x3F10_0000_0000_0000);
        assert_eq!(e5_info.smallest_normal.to_bits(), 0x3F10_0000_0000_0000);
        assert_eq!(e5_info.resolution.to_bits(), 0x3FF0_0000_0000_0000);
    }

    #[test]
    fn iinfo_exact_pytorch_parity() {
        assert_eq!(
            iinfo(DType::I64).expect("iinfo(I64)"),
            IInfo {
                bits: 64,
                min: i64::MIN as i128,
                max: i64::MAX as i128,
            }
        );
        assert_eq!(
            iinfo(DType::I32).expect("iinfo(I32)"),
            IInfo {
                bits: 32,
                min: i32::MIN as i128,
                max: i32::MAX as i128,
            }
        );
        assert_eq!(
            iinfo(DType::I16).expect("iinfo(I16)"),
            IInfo {
                bits: 16,
                min: i16::MIN as i128,
                max: i16::MAX as i128,
            }
        );
        assert_eq!(
            iinfo(DType::I8).expect("iinfo(I8)"),
            IInfo {
                bits: 8,
                min: -128,
                max: 127,
            }
        );
        assert_eq!(
            iinfo(DType::U64).expect("iinfo(U64)"),
            IInfo {
                bits: 64,
                min: 0,
                max: u64::MAX as i128,
            }
        );
        assert_eq!(
            iinfo(DType::U32).expect("iinfo(U32)"),
            IInfo {
                bits: 32,
                min: 0,
                max: u32::MAX as i128,
            }
        );
        assert_eq!(
            iinfo(DType::U16).expect("iinfo(U16)"),
            IInfo {
                bits: 16,
                min: 0,
                max: u16::MAX as i128,
            }
        );
        assert_eq!(
            iinfo(DType::U8).expect("iinfo(U8)"),
            IInfo {
                bits: 8,
                min: 0,
                max: 255,
            }
        );
    }

    #[test]
    fn unsupported_dtypes_return_dtype_mismatch() {
        for dt in [
            DType::I64,
            DType::I32,
            DType::I16,
            DType::I8,
            DType::U64,
            DType::U32,
            DType::U16,
            DType::U8,
            DType::Bool,
        ] {
            let err = finfo(dt).expect_err("finfo should reject non-float dtype");
            assert!(
                matches!(err, FireError::DTypeMismatch(_)),
                "expected DTypeMismatch for finfo({dt}), got {err:?}"
            );
        }

        for dt in [
            DType::F64,
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::F8E4M3Fn,
            DType::F8E5M2,
            DType::Bool,
        ] {
            let err = iinfo(dt).expect_err("iinfo should reject non-integer dtype");
            assert!(
                matches!(err, FireError::DTypeMismatch(_)),
                "expected DTypeMismatch for iinfo({dt}), got {err:?}"
            );
        }
    }
}
