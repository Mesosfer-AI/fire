//! Shared host-RAM mock kernel math shared by CUDA and ROCm non-hardware test runtimes.

mod elem_gemm_norm;
mod spatial_quant_scan;

pub(crate) use elem_gemm_norm::*;
pub(crate) use spatial_quant_scan::*;

use fire_types::DType;

use crate::{BinaryOp, UnaryOp};

#[inline]
pub(crate) fn elem_bytes_for_float_code(dtype_code: i32) -> usize {
    match dtype_code {
        0 => 4,
        1 | 2 => 2,
        3 | 4 => 1,
        _ => 4,
    }
}

#[inline]
pub(crate) fn load_float_elem(buf: &[u8], idx: usize, dtype_code: i32) -> f32 {
    match dtype_code {
        0 => {
            let s = idx.saturating_mul(4);
            buf.get(s..s + 4)
                .map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        1 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2).map_or(0.0, |b| {
                DType::f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))
            })
        }
        2 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2).map_or(0.0, |b| {
                DType::bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))
            })
        }
        3 => buf
            .get(idx)
            .map_or(0.0, |&b| DType::f8e4m3fn_bits_to_f32(b)),
        4 => buf.get(idx).map_or(0.0, |&b| DType::f8e5m2_bits_to_f32(b)),
        _ => 0.0,
    }
}

#[inline]
pub(crate) fn store_float_elem(buf: &mut [u8], idx: usize, dtype_code: i32, val: f32) {
    match dtype_code {
        0 => {
            let s = idx.saturating_mul(4);
            if let Some(dst) = buf.get_mut(s..s + 4) {
                dst.copy_from_slice(&val.to_le_bytes());
            }
        }
        1 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&DType::f32_to_f16_bits(val).to_le_bytes());
            }
        }
        2 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&DType::f32_to_bf16_bits(val).to_le_bytes());
            }
        }
        3 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = DType::f32_to_f8e4m3fn_bits(val);
            }
        }
        4 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = DType::f32_to_f8e5m2_bits(val);
            }
        }
        _ => {}
    }
}

#[inline]
pub(crate) fn read_f32_le(buf: &[u8], idx: usize) -> f32 {
    let s = idx.saturating_mul(4);
    buf.get(s..s + 4)
        .map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
pub(crate) fn write_f32_le(buf: &mut [u8], idx: usize, val: f32) {
    let s = idx.saturating_mul(4);
    if let Some(dst) = buf.get_mut(s..s + 4) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[inline]
pub(crate) fn write_i32_le(buf: &mut [u8], idx: usize, val: i32) {
    let s = idx.saturating_mul(4);
    if let Some(dst) = buf.get_mut(s..s + 4) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[inline]
pub(crate) fn unary_from_code(code: u32) -> Option<UnaryOp> {
    match code {
        0 => Some(UnaryOp::Neg),
        1 => Some(UnaryOp::Abs),
        2 => Some(UnaryOp::Exp),
        3 => Some(UnaryOp::Log),
        4 => Some(UnaryOp::Sqrt),
        5 => Some(UnaryOp::Rsqrt),
        6 => Some(UnaryOp::Silu),
        7 => Some(UnaryOp::Gelu),
        8 => Some(UnaryOp::Relu),
        9 => Some(UnaryOp::Tanh),
        10 => Some(UnaryOp::Sigmoid),
        11 => Some(UnaryOp::Sin),
        12 => Some(UnaryOp::Cos),
        13 => Some(UnaryOp::Square),
        14 => Some(UnaryOp::Reciprocal),
        15 => Some(UnaryOp::Asin),
        16 => Some(UnaryOp::Acos),
        17 => Some(UnaryOp::Atan),
        18 => Some(UnaryOp::Sinh),
        19 => Some(UnaryOp::Cosh),
        20 => Some(UnaryOp::Erf),
        21 => Some(UnaryOp::Erfc),
        22 => Some(UnaryOp::Expm1),
        23 => Some(UnaryOp::Log1p),
        24 => Some(UnaryOp::Floor),
        25 => Some(UnaryOp::Ceil),
        26 => Some(UnaryOp::Round),
        27 => Some(UnaryOp::Trunc),
        28 => Some(UnaryOp::Sign),
        29 => Some(UnaryOp::Acosh),
        30 => Some(UnaryOp::Asinh),
        31 => Some(UnaryOp::Atanh),
        _ => None,
    }
}

#[inline]
pub(crate) fn binary_from_code(code: u32) -> Option<BinaryOp> {
    match code {
        0 => Some(BinaryOp::Add),
        1 => Some(BinaryOp::Sub),
        2 => Some(BinaryOp::Mul),
        3 => Some(BinaryOp::Div),
        4 => Some(BinaryOp::Maximum),
        5 => Some(BinaryOp::Minimum),
        _ => None,
    }
}
