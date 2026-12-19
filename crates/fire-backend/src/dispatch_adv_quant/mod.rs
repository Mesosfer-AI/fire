#![forbid(unsafe_code)]
//! Backend dispatchers for low-bit INT4/NF4 quantization and FakeQuantize STE ops.

mod fake_quantize;
mod lowbit_linear;
#[cfg(test)]
mod tests;

pub use crate::cpu::quant_adv::NF4_CODEBOOK;
pub use fake_quantize::*;
pub use lowbit_linear::*;

use fire_types::DType;
#[inline]
fn is_igpu_native_zp_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::I32 | DType::I64
    )
}

#[inline]
fn is_igpu_f32_scale_valid(scale: f64) -> bool {
    let s32 = scale as f32;
    s32.is_finite() && s32 > 0.0
}
