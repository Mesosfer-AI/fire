//! Host-RAM mock CUDA evaluator for NanoChat training kernels (`try_eval_mock_nanochat_kernel`).

mod attn_optim_fp8_mock;
mod ce_norm_rope_mock;

use std::ffi::c_void;
use std::ptr;

use super::MAX_RANK;
use crate::cpu::elementwise::erf_f64;
use crate::cuda::kernels_nanochat::{Broadcast2Meta, Broadcast3Meta, Strided1Meta};
use crate::UnaryOp;

/// Reads a typed argument from CUDA `kernel_params[index]`.
///
/// # Safety
/// `params` must point to an array of at least `index + 1` valid argument pointers matching `T`.
unsafe fn read_arg<T: Copy>(params: *mut *mut c_void, index: usize) -> Option<T> {
    if params.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `params` has at least `index + 1` slots.
    let slot = unsafe { *params.add(index) };
    if slot.is_null() {
        return None;
    }
    // SAFETY: `slot` is non-null and points to an initialized value of type `T`.
    Some(unsafe { ptr::read_unaligned(slot.cast::<T>()) })
}

#[inline]
fn nc_dt17_elem_bytes(dt17: i32) -> usize {
    match dt17 {
        0 | 3 | 15 => 4,
        1 | 2 | 13 | 14 => 2,
        4 | 5 | 6 | 9 | 10 => 1,
        7 | 8 | 11 | 16 => 8,
        12 => 16,
        _ => 4,
    }
}

#[inline]
fn nc_is_unsigned_int(dt17: i32) -> bool {
    matches!(dt17, 5 | 14 | 15 | 16)
}

#[inline]
fn nc_load_i64(buf: &[u8], idx: usize, dt17: i32) -> i64 {
    match dt17 {
        3 => {
            let s = idx.saturating_mul(4);
            buf.get(s..s + 4).map_or(0, |b| {
                i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
        }
        4 => buf.get(idx).map_or(0, |&b| i64::from(b as i8)),
        7 => {
            let s = idx.saturating_mul(8);
            buf.get(s..s + 8).map_or(0, |b| {
                i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })
        }
        13 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2)
                .map_or(0, |b| i64::from(i16::from_le_bytes([b[0], b[1]])))
        }
        _ => 0,
    }
}

#[inline]
fn nc_load_u64(buf: &[u8], idx: usize, dt17: i32) -> u64 {
    match dt17 {
        5 => buf.get(idx).map_or(0, |&b| u64::from(b)),
        14 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2)
                .map_or(0, |b| u64::from(u16::from_le_bytes([b[0], b[1]])))
        }
        15 => {
            let s = idx.saturating_mul(4);
            buf.get(s..s + 4).map_or(0, |b| {
                u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
        }
        16 => {
            let s = idx.saturating_mul(8);
            buf.get(s..s + 8).map_or(0, |b| {
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })
        }
        _ => 0,
    }
}

#[inline]
fn nc_store_i64(buf: &mut [u8], idx: usize, dt17: i32, v: i64) {
    match dt17 {
        3 => {
            let s = idx.saturating_mul(4);
            if let Some(dst) = buf.get_mut(s..s + 4) {
                dst.copy_from_slice(&(v as i32).to_le_bytes());
            }
        }
        4 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = (v as i8) as u8;
            }
        }
        7 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        }
        13 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&(v as i16).to_le_bytes());
            }
        }
        _ => {}
    }
}

#[inline]
fn nc_store_u64(buf: &mut [u8], idx: usize, dt17: i32, v: u64) {
    match dt17 {
        5 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = v as u8;
            }
        }
        14 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            let s = idx.saturating_mul(4);
            if let Some(dst) = buf.get_mut(s..s + 4) {
                dst.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        }
        _ => {}
    }
}

#[inline]
fn nc_read_index(buf: &[u8], idx: usize, idx_is_i64: bool) -> i64 {
    if idx_is_i64 {
        let s = idx.saturating_mul(8);
        buf.get(s..s + 8).map_or(0, |b| {
            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        })
    } else {
        let s = idx.saturating_mul(4);
        buf.get(s..s + 4).map_or(0, |b| {
            i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        })
    }
}

#[inline]
fn nc_read_u32_le(buf: &[u8], idx: usize) -> u32 {
    let s = idx.saturating_mul(4);
    buf.get(s..s + 4)
        .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn nc_write_u32_le(buf: &mut [u8], idx: usize, val: u32) {
    let s = idx.saturating_mul(4);
    if let Some(dst) = buf.get_mut(s..s + 4) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[inline]
fn nc_read_u64_le(buf: &[u8], idx: usize) -> u64 {
    let s = idx.saturating_mul(8);
    buf.get(s..s + 8).map_or(0, |b| {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    })
}

#[inline]
fn nc_write_u64_le(buf: &mut [u8], idx: usize, val: u64) {
    let s = idx.saturating_mul(8);
    if let Some(dst) = buf.get_mut(s..s + 8) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[inline]
fn eval_broadcast2_coords(
    meta: &Broadcast2Meta,
    a_off: u64,
    b_off: u64,
    flat: usize,
) -> (usize, usize) {
    let mut rem = flat as u64;
    let mut ai = a_off as i64;
    let mut bi = b_off as i64;
    let rank = (meta.rank as usize).min(MAX_RANK);
    for d in (0..rank).rev() {
        let dim = meta.dims[d].max(1);
        let coord = rem % dim;
        rem /= dim;
        ai = ai.wrapping_add((coord as i64).wrapping_mul(meta.sa[d]));
        bi = bi.wrapping_add((coord as i64).wrapping_mul(meta.sb[d]));
    }
    (ai as usize, bi as usize)
}

#[inline]
fn eval_broadcast3_coords(
    meta: &Broadcast3Meta,
    a_off: u64,
    b_off: u64,
    c_off: u64,
    flat: usize,
) -> (usize, usize, usize) {
    let mut rem = flat as u64;
    let mut ai = a_off as i64;
    let mut bi = b_off as i64;
    let mut ci = c_off as i64;
    let rank = (meta.rank as usize).min(MAX_RANK);
    for d in (0..rank).rev() {
        let dim = meta.dims[d].max(1);
        let coord = rem % dim;
        rem /= dim;
        ai = ai.wrapping_add((coord as i64).wrapping_mul(meta.sa[d]));
        bi = bi.wrapping_add((coord as i64).wrapping_mul(meta.sb[d]));
        ci = ci.wrapping_add((coord as i64).wrapping_mul(meta.sc[d]));
    }
    (ai as usize, bi as usize, ci as usize)
}

#[inline]
fn eval_strided1_coord(meta: &Strided1Meta, off: u64, flat: usize) -> usize {
    let mut rem = flat as u64;
    let mut di = off as i64;
    let rank = (meta.rank as usize).min(MAX_RANK);
    for d in (0..rank).rev() {
        let dim = meta.dims[d].max(1);
        let coord = rem % dim;
        rem /= dim;
        di = di.wrapping_add((coord as i64).wrapping_mul(meta.strides[d]));
    }
    di as usize
}

#[inline]
fn lerp_f32_mock(start: f32, end: f32, weight: f32) -> f32 {
    if weight.abs() < 0.5 {
        start + weight * (end - start)
    } else {
        end - (end - start) * (1.0 - weight)
    }
}

#[inline]
fn eval_unary_bwd_f32(op: UnaryOp, gv: f32, xv: f32) -> f32 {
    const INV_SQRT_2PI: f32 = 0.398_942_280_401_432_7_f64 as f32;
    const FRAC_2_SQRT_PI: f32 = std::f32::consts::FRAC_2_SQRT_PI;
    match op {
        UnaryOp::Neg => -gv,
        UnaryOp::Abs => {
            if xv.is_nan() {
                f32::NAN
            } else if xv > 0.0 {
                gv
            } else if xv < 0.0 {
                -gv
            } else {
                0.0
            }
        }
        UnaryOp::Exp => gv * xv.exp(),
        UnaryOp::Log => gv / xv,
        UnaryOp::Sqrt => gv / (2.0 * xv.sqrt()),
        UnaryOp::Rsqrt => -0.5 * gv / (xv * xv.sqrt()),
        UnaryOp::Silu => {
            if xv.is_infinite() {
                if xv > 0.0 {
                    gv
                } else {
                    gv * 0.0
                }
            } else {
                let sig = 1.0 / (1.0 + (-xv).exp());
                gv * sig * (1.0 + xv * (1.0 - sig))
            }
        }
        UnaryOp::Gelu => {
            let cdf = 0.5 * (1.0 + erf_f64(f64::from(xv) * std::f64::consts::FRAC_1_SQRT_2) as f32);
            let x_pdf = if xv.is_infinite() {
                0.0
            } else {
                xv * (-0.5 * xv * xv).exp() * INV_SQRT_2PI
            };
            gv * (cdf + x_pdf)
        }
        UnaryOp::Relu => {
            if xv <= 0.0 {
                0.0
            } else {
                gv
            }
        }
        UnaryOp::Tanh => {
            let t = xv.tanh();
            gv * (1.0 - t * t)
        }
        UnaryOp::Sigmoid => {
            let s = 1.0 / (1.0 + (-xv).exp());
            gv * s * (1.0 - s)
        }
        UnaryOp::Sin => gv * xv.cos(),
        UnaryOp::Cos => -gv * xv.sin(),
        UnaryOp::Square => 2.0 * xv * gv,
        UnaryOp::Reciprocal => -gv / (xv * xv),
        UnaryOp::Asin => gv / (1.0 - xv * xv).sqrt(),
        UnaryOp::Acos => -gv / (1.0 - xv * xv).sqrt(),
        UnaryOp::Atan => gv / (1.0 + xv * xv),
        UnaryOp::Sinh => gv * xv.cosh(),
        UnaryOp::Cosh => gv * xv.sinh(),
        UnaryOp::Erf => gv * FRAC_2_SQRT_PI * (-(xv * xv)).exp(),
        UnaryOp::Erfc => -gv * FRAC_2_SQRT_PI * (-(xv * xv)).exp(),
        UnaryOp::Expm1 => gv * xv.exp(),
        UnaryOp::Log1p => gv / (1.0 + xv),
        UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::Sign => 0.0,
        UnaryOp::Acosh => gv / ((xv - 1.0) * (xv + 1.0) + 0.0).sqrt(),
        UnaryOp::Asinh => gv / (xv * xv + 1.0).sqrt(),
        UnaryOp::Atanh => gv / (1.0 - xv * xv),
    }
}

/// Evaluates any NanoChat CUDA kernel launched on the built-in host-RAM mock CUDA runtime.
///
/// Hook directly inside `mock_cuda_runtime::simulate_cuda_kernel`'s fallback arm in
/// `ops_dispatch.rs`:
/// ```ignore
/// _ => {
///     let _ = unsafe {
///         crate::cuda::ops_dispatch::training_mock::try_eval_mock_nanochat_kernel(
///             kernel_name,
///             params,
///             clone_vram,
///             write_vram,
///         )
///     };
/// }
/// ```
///
/// Returns `true` if `name` matched one of the 18 NanoChat CUDA kernels, or `false` otherwise.
///
/// # Safety
/// `params` must be null or point to a valid CUDA `kernelParams` array adhering to `name`'s ABI.
pub(super) unsafe fn try_eval_mock_nanochat_kernel(
    name: &str,
    params: *mut *mut c_void,
    clone_vram: fn(u64) -> Option<Vec<u8>>,
    write_vram: fn(u64, &[u8]),
) -> bool {
    if params.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees `params` matches the kernel ABI for `name`.
    if unsafe {
        ce_norm_rope_mock::try_eval_ce_norm_rope_kernel(name, params, clone_vram, write_vram)
    } {
        return true;
    }
    // SAFETY: Caller guarantees `params` matches the kernel ABI for `name`.
    unsafe {
        attn_optim_fp8_mock::try_eval_attn_optim_fp8_kernel(name, params, clone_vram, write_vram)
    }
}
