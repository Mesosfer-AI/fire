//! Host-RAM mock CUDA evaluator for NanoChat training kernels (`try_eval_mock_nanochat_kernel`).

use std::ffi::c_void;
use std::ptr;

use super::grad_scaler::{FireUnscaleBatch, UNSCALE_MULTI_MAX_BATCH};
use super::mock_math::{
    binary_from_code, elem_bytes_for_float_code, load_float_elem, read_f32_le, store_float_elem,
    unary_from_code, write_f32_le,
};
use super::training_norm_embed::EMBED_DET_MAX_INDICES;
use super::MAX_RANK;
use crate::cpu::elementwise::{apply_binary_f32, erf_f64};
use crate::cuda::kernels_nanochat::{
    Broadcast2Meta, Broadcast3Meta, FireAdamwBatch, Strided1Meta, ADAMW_MULTI_MAX_BATCH,
};
use crate::{BinaryOp, UnaryOp};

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
    match name {
        "fire_cuda_binary_broadcast" => {
            // SAFETY: Matches `CudaContext::launch_binary_broadcast` 9-arg ABI.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(meta),
                Some(op_code),
                Some(dt17),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<Broadcast2Meta>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(nc_dt17_elem_bytes(dt17))];
                let is_flt = matches!(dt17, 0..=2);
                let is_u = nc_is_unsigned_int(dt17);
                let op = binary_from_code(op_code).unwrap_or(BinaryOp::Add);
                for flat in 0..n_u {
                    let (ai, bi) = eval_broadcast2_coords(&meta, a_off, b_off, flat);
                    if is_flt {
                        let av = load_float_elem(&a, ai, dt17);
                        let bv = load_float_elem(&b, bi, dt17);
                        store_float_elem(&mut out, flat, dt17, apply_binary_f32(op, av, bv));
                    } else if is_u {
                        let av = nc_load_u64(&a, ai, dt17);
                        let bv = nc_load_u64(&b, bi, dt17);
                        let r = match op_code {
                            0 => av.wrapping_add(bv),
                            1 => av.wrapping_sub(bv),
                            2 => av.wrapping_mul(bv),
                            3 => av.checked_div(bv).unwrap_or(0),
                            4 => av.max(bv),
                            _ => av.min(bv),
                        };
                        nc_store_u64(&mut out, flat, dt17, r);
                    } else {
                        let av = nc_load_i64(&a, ai, dt17);
                        let bv = nc_load_i64(&b, bi, dt17);
                        let r = match op_code {
                            0 => av.wrapping_add(bv),
                            1 => av.wrapping_sub(bv),
                            2 => av.wrapping_mul(bv),
                            3 => {
                                if bv == 0 {
                                    0
                                } else {
                                    av.wrapping_div(bv)
                                }
                            }
                            4 => av.max(bv),
                            _ => av.min(bv),
                        };
                        nc_store_i64(&mut out, flat, dt17, r);
                    }
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_lerp_scalar" => {
            // SAFETY: Matches `CudaContext::launch_lerp_scalar` 9-arg ABI.
            let (
                Some(s_ptr),
                Some(e_ptr),
                Some(out_ptr),
                Some(s_off),
                Some(e_off),
                Some(n),
                Some(meta),
                Some(weight),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<Broadcast2Meta>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let (Some(s), Some(e)) = (clone_vram(s_ptr), clone_vram(e_ptr)) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for flat in 0..n_u {
                    let (si, ei) = eval_broadcast2_coords(&meta, s_off, e_off, flat);
                    let sv = load_float_elem(&s, si, dt);
                    let ev = load_float_elem(&e, ei, dt);
                    store_float_elem(&mut out, flat, dt, lerp_f32_mock(sv, ev, weight));
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_lerp_scalar_inplace" => {
            // SAFETY: Matches `CudaContext::launch_lerp_scalar_inplace` 7-arg ABI.
            let (Some(dst), Some(end), Some(dst_off), Some(end_off), Some(n), Some(w), Some(dt)) =
                (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<f32>(params, 5),
                        read_arg::<i32>(params, 6),
                    )
                })
            else {
                return true;
            };
            if let (Some(mut dst_buf), Some(end_buf)) = (clone_vram(dst), clone_vram(end)) {
                for i in 0..n as usize {
                    let di = dst_off as usize + i;
                    let ei = end_off as usize + i;
                    let a = load_float_elem(&dst_buf, di, dt);
                    let b = load_float_elem(&end_buf, ei, dt);
                    store_float_elem(&mut dst_buf, di, dt, lerp_f32_mock(a, b, w));
                }
                write_vram(dst, &dst_buf);
            }
            true
        }
        "fire_cuda_lerp_tensor" => {
            // SAFETY: Matches `CudaContext::launch_lerp_tensor` 10-arg ABI.
            let (
                Some(s_ptr),
                Some(e_ptr),
                Some(w_ptr),
                Some(out_ptr),
                Some(s_off),
                Some(e_off),
                Some(w_off),
                Some(n),
                Some(meta),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<Broadcast3Meta>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return true;
            };
            if let (Some(s), Some(e), Some(w)) =
                (clone_vram(s_ptr), clone_vram(e_ptr), clone_vram(w_ptr))
            {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for flat in 0..n_u {
                    let (si, ei, wi) = eval_broadcast3_coords(&meta, s_off, e_off, w_off, flat);
                    let sv = load_float_elem(&s, si, dt);
                    let ev = load_float_elem(&e, ei, dt);
                    let wv = load_float_elem(&w, wi, dt);
                    store_float_elem(&mut out, flat, dt, lerp_f32_mock(sv, ev, wv));
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_clamp" => {
            // SAFETY: Matches `CudaContext::run_clamp` 9-arg ABI.
            let (
                Some(x_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(n),
                Some(has_min),
                Some(min_val),
                Some(has_max),
                Some(max_val),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u32>(params, 4),
                    read_arg::<f32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for idx in 0..n_u {
                    let v = load_float_elem(&x, (x_off as usize).saturating_add(idx), dt);
                    let mut r = v;
                    if !v.is_nan() {
                        if has_min != 0 {
                            if min_val.is_nan() {
                                r = f32::NAN;
                            } else if r < min_val {
                                r = min_val;
                            }
                        }
                        if !r.is_nan() && has_max != 0 {
                            if max_val.is_nan() {
                                r = f32::NAN;
                            } else if r > max_val {
                                r = max_val;
                            }
                        }
                    }
                    store_float_elem(&mut out, idx, dt, r);
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_clamp_bwd" => {
            // SAFETY: Matches `CudaContext::run_clamp_backward` 11-arg ABI.
            let (
                Some(go_ptr),
                Some(x_ptr),
                Some(out_ptr),
                Some(go_off),
                Some(x_off),
                Some(n),
                Some(has_min),
                Some(min_val),
                Some(has_max),
                Some(max_val),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<u32>(params, 8),
                    read_arg::<f32>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(x)) = (clone_vram(go_ptr), clone_vram(x_ptr)) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for idx in 0..n_u {
                    let xv = load_float_elem(&x, (x_off as usize).saturating_add(idx), dt);
                    let gv = load_float_elem(&go, (go_off as usize).saturating_add(idx), dt);
                    let ok_min = has_min == 0 || xv > min_val;
                    let ok_max = has_max == 0 || xv < max_val;
                    store_float_elem(&mut out, idx, dt, if ok_min && ok_max { gv } else { 0.0 });
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_ce_ext_fwd" => {
            // SAFETY: Matches `CudaContext::run_cross_entropy_ext` 13-arg ABI.
            let (
                Some(l_ptr),
                Some(t_ptr),
                Some(rl_ptr),
                Some(rv_ptr),
                Some(err_ptr),
                Some(l_off),
                Some(t_off),
                Some(rows),
                Some(vocab),
                Some(ignore_index),
                Some(label_smoothing),
                Some(idx_is_i64),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<i64>(params, 9),
                    read_arg::<f32>(params, 10),
                    read_arg::<i32>(params, 11),
                    read_arg::<i32>(params, 12),
                )
            })
            else {
                return true;
            };
            if let (Some(logits), Some(targets)) = (clone_vram(l_ptr), clone_vram(t_ptr)) {
                let n = rows as usize;
                let v = vocab as usize;
                let is_i64 = idx_is_i64 != 0;
                let mut rl = vec![0u8; n.saturating_mul(4)];
                let mut rv = vec![0u8; n.saturating_mul(4)];
                let mut oob = false;
                for r in 0..n {
                    let target =
                        nc_read_index(&targets, (t_off as usize).saturating_add(r), is_i64);
                    if target == ignore_index {
                        write_f32_le(&mut rl, r, 0.0);
                        nc_write_u32_le(&mut rv, r, 0);
                        continue;
                    }
                    if target < 0 || (target as usize) >= v {
                        oob = true;
                        write_f32_le(&mut rl, r, 0.0);
                        nc_write_u32_le(&mut rv, r, 0);
                        continue;
                    }
                    let base = (l_off as usize).saturating_add(r.saturating_mul(v));
                    let mut row_max = f32::NEG_INFINITY;
                    for c in 0..v {
                        let z = load_float_elem(&logits, base + c, dt);
                        if z.is_nan() || (!row_max.is_nan() && z > row_max) {
                            row_max = z;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    let mut sum_diff = 0.0f32;
                    for c in 0..v {
                        let z = load_float_elem(&logits, base + c, dt);
                        sum_exp += (z - row_max).exp();
                        if label_smoothing > 0.0 {
                            sum_diff += row_max - z;
                        }
                    }
                    let log_sum = sum_exp.ln();
                    let lse = row_max + log_sum;
                    let nll_part = if label_smoothing < 1.0 {
                        let tz = load_float_elem(&logits, base + (target as usize), dt);
                        (1.0 - label_smoothing) * (lse - tz)
                    } else {
                        0.0
                    };
                    let smooth_part = if label_smoothing > 0.0 {
                        label_smoothing * (log_sum + sum_diff / (v as f32))
                    } else {
                        0.0
                    };
                    write_f32_le(&mut rl, r, nll_part + smooth_part);
                    nc_write_u32_le(&mut rv, r, 1);
                }
                write_vram(rl_ptr, &rl);
                write_vram(rv_ptr, &rv);
                if oob && err_ptr != 0 {
                    write_vram(err_ptr, &1u32.to_le_bytes());
                }
            }
            true
        }
        "fire_cuda_ce_reduce_finalize" => {
            // SAFETY: Matches `fire_cuda_ce_reduce_finalize` 6-arg ABI.
            let (Some(rl_ptr), Some(rv_ptr), Some(out_ptr), Some(rows), Some(is_mean), Some(dt)) =
                (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u32>(params, 4),
                        read_arg::<i32>(params, 5),
                    )
                })
            else {
                return true;
            };
            if let (Some(rl), Some(rv)) = (clone_vram(rl_ptr), clone_vram(rv_ptr)) {
                let n = rows as usize;
                let mut total = 0.0f64;
                let mut valid = 0u64;
                for i in 0..n {
                    if nc_read_u32_le(&rv, i) != 0 {
                        total += f64::from(read_f32_le(&rl, i));
                        valid += 1;
                    }
                }
                let val = if is_mean != 0 {
                    if valid == 0 {
                        f32::NAN
                    } else {
                        (total / (valid as f64)) as f32
                    }
                } else {
                    total as f32
                };
                let mut out = vec![0u8; elem_bytes_for_float_code(dt)];
                store_float_elem(&mut out, 0, dt, val);
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_ce_ext_bwd" => {
            // SAFETY: Matches `CudaContext::run_cross_entropy_ext_backward_scaled` 17-arg ABI.
            let (
                Some(go_ptr),
                Some(l_ptr),
                Some(t_ptr),
                Some(gl_ptr),
                Some(err_ptr),
                Some(go_off),
                Some(l_off),
                Some(t_off),
                Some(rows),
                Some(vocab),
                Some(valid_count),
                Some(ignore_index),
                Some(label_smoothing),
                Some(ext_scale),
                Some(red_mode),
                Some(idx_is_i64),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<u64>(params, 10),
                    read_arg::<i64>(params, 11),
                    read_arg::<f32>(params, 12),
                    read_arg::<f32>(params, 13),
                    read_arg::<u32>(params, 14),
                    read_arg::<i32>(params, 15),
                    read_arg::<i32>(params, 16),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(logits), Some(targets)) =
                (clone_vram(go_ptr), clone_vram(l_ptr), clone_vram(t_ptr))
            {
                let n = rows as usize;
                let v = vocab as usize;
                let is_i64 = idx_is_i64 != 0;
                let mut out = vec![
                    0u8;
                    n.saturating_mul(v)
                        .saturating_mul(elem_bytes_for_float_code(dt))
                ];
                let mut oob = false;
                let smooth_w = label_smoothing / (v as f32);
                let target_w = 1.0f32 - label_smoothing;

                for r in 0..n {
                    let target =
                        nc_read_index(&targets, (t_off as usize).saturating_add(r), is_i64);
                    let out_base = r.saturating_mul(v);
                    if target == ignore_index {
                        for c in 0..v {
                            store_float_elem(&mut out, out_base + c, dt, 0.0);
                        }
                        continue;
                    }
                    if target < 0 || (target as usize) >= v {
                        oob = true;
                        for c in 0..v {
                            store_float_elem(&mut out, out_base + c, dt, 0.0);
                        }
                        continue;
                    }
                    let in_base = (l_off as usize).saturating_add(out_base);
                    let mut row_max = f32::NEG_INFINITY;
                    for c in 0..v {
                        let z = load_float_elem(&logits, in_base + c, dt);
                        if z.is_nan() || (!row_max.is_nan() && z > row_max) {
                            row_max = z;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for c in 0..v {
                        let z = load_float_elem(&logits, in_base + c, dt);
                        sum_exp += (z - row_max).exp();
                    }
                    let inv_sum = 1.0f32 / sum_exp;
                    let row_scale = match red_mode {
                        0 => {
                            load_float_elem(&go, (go_off as usize).saturating_add(r), dt)
                                * ext_scale
                        }
                        1 => {
                            if valid_count > 0 {
                                (load_float_elem(&go, go_off as usize, dt) / (valid_count as f32))
                                    * ext_scale
                            } else {
                                0.0
                            }
                        }
                        _ => load_float_elem(&go, go_off as usize, dt) * ext_scale,
                    };
                    let target_u = target as usize;
                    for c in 0..v {
                        let z = load_float_elem(&logits, in_base + c, dt);
                        let p = (z - row_max).exp() * inv_sum;
                        let q = if c == target_u {
                            smooth_w + target_w
                        } else {
                            smooth_w
                        };
                        store_float_elem(&mut out, out_base + c, dt, row_scale * (p - q));
                    }
                }
                write_vram(gl_ptr, &out);
                if oob && err_ptr != 0 {
                    write_vram(err_ptr, &1u32.to_le_bytes());
                }
            }
            true
        }
        "fire_cuda_count_valid_targets" => {
            // SAFETY: Matches `fire_cuda_count_valid_targets` 7-arg ABI.
            let (
                Some(t_ptr),
                Some(out_ptr),
                Some(t_off),
                Some(n),
                Some(vocab),
                Some(ignore_index),
                Some(idx_is_i64),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<i64>(params, 5),
                    read_arg::<i32>(params, 6),
                )
            })
            else {
                return true;
            };
            if let (Some(targets), Some(mut cnt_buf)) = (clone_vram(t_ptr), clone_vram(out_ptr)) {
                let is_i64 = idx_is_i64 != 0;
                let mut valid = 0u64;
                for i in 0..(n as usize) {
                    let t = nc_read_index(&targets, (t_off as usize).saturating_add(i), is_i64);
                    if t != ignore_index && (vocab == 0 || (t >= 0 && (t as u64) < vocab)) {
                        valid += 1;
                    }
                }
                let prev = nc_read_u64_le(&cnt_buf, 0);
                nc_write_u64_le(&mut cnt_buf, 0, prev.wrapping_add(valid));
                write_vram(out_ptr, &cnt_buf);
            }
            true
        }
        "fire_cuda_rms_norm_bwd" | "fire_cuda_rms_norm_bwd128" => {
            // SAFETY: Matches `CudaContext::run_rms_norm_backward` 13-arg ABI.
            let (
                Some(go_ptr),
                Some(x_ptr),
                Some(w_ptr),
                Some(gx_ptr),
                Some(gw_ptr),
                Some(go_off),
                Some(x_off),
                Some(w_off),
                Some(rows),
                Some(dim),
                Some(eps),
                Some(has_weight),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<f32>(params, 10),
                    read_arg::<i32>(params, 11),
                    read_arg::<i32>(params, 12),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(x)) = (clone_vram(go_ptr), clone_vram(x_ptr)) {
                let w = if has_weight != 0 {
                    clone_vram(w_ptr)
                } else {
                    None
                };
                let mut gw = if has_weight != 0 {
                    clone_vram(gw_ptr)
                } else {
                    None
                };
                let r_n = rows as usize;
                let d_n = dim as usize;
                let mut gx = vec![
                    0u8;
                    r_n.saturating_mul(d_n)
                        .saturating_mul(elem_bytes_for_float_code(dt))
                ];
                for r in 0..r_n {
                    let row_base = r.saturating_mul(d_n);
                    let mut sum_sq = 0.0f32;
                    let mut dot = 0.0f32;
                    for j in 0..d_n {
                        let xv = load_float_elem(&x, (x_off as usize) + row_base + j, dt);
                        let dy = load_float_elem(&go, (go_off as usize) + row_base + j, dt);
                        let wv = w
                            .as_deref()
                            .map_or(1.0f32, |wb| load_float_elem(wb, (w_off as usize) + j, dt));
                        sum_sq += xv * xv;
                        dot += dy * wv * xv;
                    }
                    let rstd = 1.0f32 / (sum_sq / (d_n as f32) + eps).sqrt();
                    let c = dot * rstd * rstd / (d_n as f32);
                    for j in 0..d_n {
                        let xv = load_float_elem(&x, (x_off as usize) + row_base + j, dt);
                        let dy = load_float_elem(&go, (go_off as usize) + row_base + j, dt);
                        let wv = w
                            .as_deref()
                            .map_or(1.0f32, |wb| load_float_elem(wb, (w_off as usize) + j, dt));
                        let dx = rstd * (dy * wv - xv * c);
                        store_float_elem(&mut gx, row_base + j, dt, dx);
                        if let Some(gw_buf) = gw.as_mut() {
                            let prev = read_f32_le(gw_buf, j);
                            write_f32_le(gw_buf, j, prev + dy * xv * rstd);
                        }
                    }
                }
                write_vram(gx_ptr, &gx);
                if let Some(gw_buf) = gw {
                    write_vram(gw_ptr, &gw_buf);
                }
            }
            true
        }
        "fire_cuda_unary_bwd" => {
            // SAFETY: Matches `CudaContext::launch_unary_bwd` 8-arg ABI.
            let (
                Some(go_ptr),
                Some(x_ptr),
                Some(out_ptr),
                Some(go_off),
                Some(x_off),
                Some(n),
                Some(op_code),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(x), Some(op)) = (
                clone_vram(go_ptr),
                clone_vram(x_ptr),
                unary_from_code(op_code),
            ) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for idx in 0..n_u {
                    let gv = load_float_elem(&go, (go_off as usize).saturating_add(idx), dt);
                    let xv = load_float_elem(&x, (x_off as usize).saturating_add(idx), dt);
                    store_float_elem(&mut out, idx, dt, eval_unary_bwd_f32(op, gv, xv));
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_tanh_bwd_from_output_f32" => {
            // SAFETY: Matches the six-argument saved-output tanh backward ABI.
            let (
                Some(grad_ptr),
                Some(output_ptr),
                Some(grad_in_ptr),
                Some(grad_offset),
                Some(output_offset),
                Some(n),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                )
            })
            else {
                return true;
            };
            if let (Some(grad), Some(output)) = (clone_vram(grad_ptr), clone_vram(output_ptr)) {
                let mut grad_in = Vec::with_capacity((n as usize).saturating_mul(4));
                for index in 0..n as usize {
                    let upstream = load_float_elem(&grad, grad_offset as usize + index, 0);
                    let y = load_float_elem(&output, output_offset as usize + index, 0);
                    grad_in.extend_from_slice(&(upstream * (1.0 - y * y)).to_le_bytes());
                }
                write_vram(grad_in_ptr, &grad_in);
            }
            true
        }
        "fire_cuda_embedding_fwd" => {
            // SAFETY: Matches `CudaContext::run_embedding` 11-arg ABI.
            let (
                Some(w_ptr),
                Some(i_ptr),
                Some(out_ptr),
                Some(err_ptr),
                Some(w_off),
                Some(idx_off),
                Some(num_indices),
                Some(vocab_size),
                Some(embed_dim),
                Some(idx_is_i64),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<i32>(params, 9),
                    read_arg::<u32>(params, 10),
                )
            })
            else {
                return true;
            };
            if let (Some(w), Some(indices)) = (clone_vram(w_ptr), clone_vram(i_ptr)) {
                let n_idx = num_indices as usize;
                let vocab = vocab_size as usize;
                let dim = embed_dim as usize;
                let eb = elem_bytes as usize;
                let is_i64 = idx_is_i64 != 0;
                let mut out = vec![0u8; n_idx.saturating_mul(dim).saturating_mul(eb)];
                let mut oob = false;
                for row in 0..n_idx {
                    let raw =
                        nc_read_index(&indices, (idx_off as usize).saturating_add(row), is_i64);
                    if raw < 0 || (raw as usize) >= vocab {
                        oob = true;
                        continue;
                    }
                    let tok = raw as usize;
                    for col in 0..dim {
                        let s_elem = (w_off as usize).saturating_add(tok * dim + col);
                        let d_elem = row * dim + col;
                        let sb = s_elem.saturating_mul(eb);
                        let db = d_elem.saturating_mul(eb);
                        if let (Some(s_sl), Some(d_sl)) =
                            (w.get(sb..sb + eb), out.get_mut(db..db + eb))
                        {
                            d_sl.copy_from_slice(s_sl);
                        }
                    }
                }
                if !out.is_empty() {
                    write_vram(out_ptr, &out);
                }
                if oob && err_ptr != 0 {
                    write_vram(err_ptr, &1u32.to_le_bytes());
                }
            }
            true
        }
        "fire_cuda_embedding_bwd" => {
            // SAFETY: Matches `CudaContext::run_embedding_backward` 11-arg ABI.
            let (
                Some(go_ptr),
                Some(i_ptr),
                Some(gw_ptr),
                Some(err_ptr),
                Some(go_off),
                Some(idx_off),
                Some(num_indices),
                Some(vocab_size),
                Some(embed_dim),
                Some(idx_is_i64),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<i32>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(indices)) = (clone_vram(go_ptr), clone_vram(i_ptr)) {
                let n_idx = num_indices as usize;
                let vocab = vocab_size as usize;
                let dim = embed_dim as usize;
                let is_i64 = idx_is_i64 != 0;
                let mut gw = clone_vram(gw_ptr).unwrap_or_default();
                let mut oob = false;
                for row in 0..n_idx {
                    let raw =
                        nc_read_index(&indices, (idx_off as usize).saturating_add(row), is_i64);
                    if raw < 0 || (raw as usize) >= vocab {
                        oob = true;
                        continue;
                    }
                    let tok = raw as usize;
                    for col in 0..dim {
                        let g = load_float_elem(&go, (go_off as usize) + row * dim + col, dt);
                        let dst_idx = tok * dim + col;
                        let prev = read_f32_le(&gw, dst_idx);
                        write_f32_le(&mut gw, dst_idx, prev + g);
                    }
                }
                if !gw.is_empty() {
                    write_vram(gw_ptr, &gw);
                }
                if oob && err_ptr != 0 {
                    write_vram(err_ptr, &1u32.to_le_bytes());
                }
            }
            true
        }
        "fire_cuda_embedding_bwd_sort" => {
            // SAFETY: Matches `fire_cuda_embedding_bwd_sort` 7-arg ABI.
            let (
                Some(i_ptr),
                Some(idx_off),
                Some(num_indices),
                Some(p2),
                Some(vocab_size),
                Some(idx_is_i64),
                Some(kv_ptr),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u32>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<i32>(params, 5),
                    read_arg::<u64>(params, 6),
                )
            })
            else {
                return true;
            };
            if let Some(indices) = clone_vram(i_ptr) {
                let n_idx = num_indices as usize;
                let p2_len = (p2 as usize).min(EMBED_DET_MAX_INDICES);
                let is_i64 = idx_is_i64 != 0;
                let mut kv = vec![u64::MAX; p2_len];
                for (i, slot) in kv.iter_mut().enumerate().take(n_idx.min(p2_len)) {
                    let raw = nc_read_index(&indices, (idx_off as usize).saturating_add(i), is_i64);
                    if raw >= 0 && (raw as u64) < vocab_size {
                        *slot = ((raw as u32 as u64) << 32) | (i as u32 as u64);
                    }
                }
                let mut k = 2usize;
                while k <= p2_len {
                    let mut j = k >> 1;
                    while j > 0 {
                        for i in 0..p2_len {
                            let ixj = i ^ j;
                            if ixj > i {
                                let a = kv[i];
                                let b = kv[ixj];
                                let asc = (i & k) == 0;
                                if (asc && a > b) || (!asc && a < b) {
                                    kv[i] = b;
                                    kv[ixj] = a;
                                }
                            }
                        }
                        j >>= 1;
                    }
                    k <<= 1;
                }
                let mut out = vec![0u8; n_idx.saturating_mul(8)];
                for (i, &val) in kv.iter().take(n_idx).enumerate() {
                    nc_write_u64_le(&mut out, i, val);
                }
                if !out.is_empty() {
                    write_vram(kv_ptr, &out);
                }
            }
            true
        }
        "fire_cuda_embedding_bwd_det" => {
            // SAFETY: Matches `fire_cuda_embedding_bwd_det` 7-arg ABI.
            let (
                Some(go_ptr),
                Some(kv_ptr),
                Some(gw_ptr),
                Some(go_off),
                Some(num_indices),
                Some(embed_dim),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<i32>(params, 6),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(kv)) = (clone_vram(go_ptr), clone_vram(kv_ptr)) {
                let n_idx = num_indices as usize;
                let dim = embed_dim as usize;
                let mut gw = clone_vram(gw_ptr).unwrap_or_default();
                for s in 0..n_idx {
                    let tok = nc_read_u64_le(&kv, s) >> 32;
                    if tok == 0xFFFF_FFFF {
                        continue;
                    }
                    if s > 0 && (nc_read_u64_le(&kv, s - 1) >> 32) == tok {
                        continue;
                    }
                    for col in 0..dim {
                        let mut acc = 0.0f32;
                        for k in s..n_idx {
                            let entry = nc_read_u64_le(&kv, k);
                            if (entry >> 32) != tok {
                                break;
                            }
                            let row = (entry & 0xFFFF_FFFF) as usize;
                            acc += load_float_elem(&go, (go_off as usize) + row * dim + col, dt);
                        }
                        write_f32_le(&mut gw, (tok as usize) * dim + col, acc);
                    }
                }
                if !gw.is_empty() {
                    write_vram(gw_ptr, &gw);
                }
            }
            true
        }
        "fire_cuda_apply_rope_fwd" | "fire_cuda_apply_rope_bwd" => {
            // SAFETY: Matches `run_apply_rope` / `run_apply_rope_backward` 9-arg ABI.
            let (
                Some(in_ptr),
                Some(out_ptr),
                Some(in_off),
                Some(bh_total),
                Some(seq_len),
                Some(head_dim),
                Some(pos_offset),
                Some(theta),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let Some(inp) = clone_vram(in_ptr) {
                let bh_n = bh_total as usize;
                let t_n = seq_len as usize;
                let d_n = head_dim as usize;
                let half = d_n / 2;
                let total = bh_n.saturating_mul(t_n).saturating_mul(d_n);
                let mut out = vec![0u8; total.saturating_mul(elem_bytes_for_float_code(dt))];
                let is_bwd = name == "fire_cuda_apply_rope_bwd";
                for bh in 0..bh_n {
                    for t in 0..t_n {
                        let base = (bh * t_n + t) * d_n;
                        let pos = (pos_offset as usize + t) as f32;
                        for k in 0..half {
                            let inv_freq = 1.0f32 / theta.powf((2 * k) as f32 / (d_n as f32));
                            let (s, c) = (pos * inv_freq).sin_cos();
                            let idx1 = base + k;
                            let idx2 = idx1 + half;
                            let v1 = load_float_elem(&inp, (in_off as usize) + idx1, dt);
                            let v2 = load_float_elem(&inp, (in_off as usize) + idx2, dt);
                            if is_bwd {
                                store_float_elem(&mut out, idx1, dt, v1 * c + v2 * s);
                                store_float_elem(&mut out, idx2, dt, v2 * c - v1 * s);
                            } else {
                                store_float_elem(&mut out, idx1, dt, v1 * c - v2 * s);
                                store_float_elem(&mut out, idx2, dt, v2 * c + v1 * s);
                            }
                        }
                    }
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_fill_strided" => {
            // SAFETY: Matches `CudaContext::launch_fill_strided` 7-arg ABI.
            let (
                Some(dst_ptr),
                Some(dst_off),
                Some(n),
                Some(meta),
                Some(elem_bytes),
                Some(pat_lo),
                Some(pat_hi),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<Strided1Meta>(params, 3),
                    read_arg::<u32>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                )
            })
            else {
                return true;
            };
            if let Some(mut dst) = clone_vram(dst_ptr) {
                let mut pat = [0u8; 16];
                pat[..8].copy_from_slice(&pat_lo.to_le_bytes());
                pat[8..16].copy_from_slice(&pat_hi.to_le_bytes());
                let eb = (elem_bytes as usize).min(16);
                for flat in 0..(n as usize) {
                    let di = eval_strided1_coord(&meta, dst_off, flat);
                    let db = di.saturating_mul(eb);
                    if let Some(dst_sl) = dst.get_mut(db..db + eb) {
                        dst_sl.copy_from_slice(&pat[..eb]);
                    }
                }
                write_vram(dst_ptr, &dst);
            }
            true
        }
        "fire_cuda_copy_into_strided" => {
            // SAFETY: Matches `CudaContext::launch_copy_into_strided` 7-arg ABI.
            let (
                Some(src_ptr),
                Some(dst_ptr),
                Some(src_off),
                Some(dst_off),
                Some(n),
                Some(meta),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<Strided1Meta>(params, 5),
                    read_arg::<u32>(params, 6),
                )
            })
            else {
                return true;
            };
            if let (Some(src), Some(mut dst)) = (clone_vram(src_ptr), clone_vram(dst_ptr)) {
                let eb = elem_bytes as usize;
                for flat in 0..(n as usize) {
                    let di = eval_strided1_coord(&meta, dst_off, flat);
                    let sb = (src_off as usize).saturating_add(flat).saturating_mul(eb);
                    let db = di.saturating_mul(eb);
                    if let (Some(src_sl), Some(dst_sl)) =
                        (src.get(sb..sb + eb), dst.get_mut(db..db + eb))
                    {
                        dst_sl.copy_from_slice(src_sl);
                    }
                }
                write_vram(dst_ptr, &dst);
            }
            true
        }
        "fire_cuda_adamw_f32_step" => {
            // SAFETY: Matches the 4 pointers, count, 6 FP32 scalars, and 4 dtype codes in the ABI.
            let [Some(param), Some(grad), Some(first), Some(second), Some(n)] =
                [0, 1, 2, 3, 4].map(|i| unsafe { read_arg::<u64>(params, i) })
            else {
                return true;
            };
            let [Some(decay), Some(m_weight), Some(v_weight), Some(bias2), Some(eps), Some(step)] =
                [5, 6, 7, 8, 9, 10].map(|i| unsafe { read_arg::<f32>(params, i) })
            else {
                return true;
            };
            let [Some(p_dt), Some(g_dt), Some(m_dt), Some(v_dt)] =
                [11, 12, 13, 14].map(|i| unsafe { read_arg::<i32>(params, i) })
            else {
                return true;
            };
            if let (Some(mut p), Some(g), Some(mut m), Some(mut v)) = (
                clone_vram(param),
                clone_vram(grad),
                clone_vram(first),
                clone_vram(second),
            ) {
                let lerp = |start: f32, end: f32, weight: f32| {
                    let delta = end - start;
                    if weight.abs() < 0.5 {
                        weight.mul_add(delta, start)
                    } else {
                        (weight - 1.0).mul_add(delta, end)
                    }
                };
                for i in 0..n as usize {
                    let g = load_float_elem(&g, i, g_dt);
                    let decayed = load_float_elem(&p, i, p_dt) * decay;
                    let m_new = lerp(load_float_elem(&m, i, m_dt), g, m_weight);
                    let v_new = lerp(load_float_elem(&v, i, v_dt), g * g, v_weight);
                    let denom = (v_new / bias2).sqrt() + eps;
                    let update = step * (m_new / denom);
                    store_float_elem(&mut p, i, p_dt, decayed + update);
                    store_float_elem(&mut m, i, m_dt, m_new);
                    store_float_elem(&mut v, i, v_dt, v_new);
                }
                write_vram(param, &p);
                write_vram(first, &m);
                write_vram(second, &v);
            }
            true
        }
        "fire_cuda_adamw_f32_multi_step" => {
            // SAFETY: Matches `FireAdamwBatch` by-value and `i32` count ABI.
            let (Some(batch), Some(count)) = (unsafe {
                (
                    read_arg::<FireAdamwBatch>(params, 0),
                    read_arg::<i32>(params, 1),
                )
            }) else {
                return true;
            };
            let lerp = |start: f32, end: f32, weight: f32| {
                let delta = end - start;
                if weight.abs() < 0.5 {
                    weight.mul_add(delta, start)
                } else {
                    (weight - 1.0).mul_add(delta, end)
                }
            };
            let n_items = (count.max(0) as usize).min(ADAMW_MULTI_MAX_BATCH);
            for s in 0..n_items {
                let param = batch.param[s];
                let grad = batch.grad[s];
                let first = batch.first[s];
                let second = batch.second[s];
                let n = batch.n[s] as usize;
                let [decay, m_weight, v_weight, bias2, eps, step, grad_scale] = batch.coeffs[s];
                let [p_dt, g_dt, m_dt, v_dt] = batch.dtypes[s].map(i32::from);
                if let (Some(mut p), Some(g), Some(mut m), Some(mut v)) = (
                    clone_vram(param),
                    clone_vram(grad),
                    clone_vram(first),
                    clone_vram(second),
                ) {
                    for i in 0..n {
                        let raw_g = load_float_elem(&g, i, g_dt);
                        let gv = if grad_scale == 1.0 {
                            raw_g
                        } else {
                            raw_g * grad_scale
                        };
                        let decayed = load_float_elem(&p, i, p_dt) * decay;
                        let m_new = lerp(load_float_elem(&m, i, m_dt), gv, m_weight);
                        let v_new = lerp(load_float_elem(&v, i, v_dt), gv * gv, v_weight);
                        let denom = (v_new / bias2).sqrt() + eps;
                        let update = step * (m_new / denom);
                        store_float_elem(&mut p, i, p_dt, decayed + update);
                        store_float_elem(&mut m, i, m_dt, m_new);
                        store_float_elem(&mut v, i, v_dt, v_new);
                    }
                    write_vram(param, &p);
                    write_vram(first, &m);
                    write_vram(second, &v);
                }
            }
            true
        }
        "fire_cuda_unscale_check_inf_batch" => {
            // SAFETY: Matches `CudaContext::launch_unscale_check_inf` 4-arg ABI.
            let (Some(batch), Some(count), Some(inv_scale), Some(overflow_ptr)) = (unsafe {
                (
                    read_arg::<FireUnscaleBatch>(params, 0),
                    read_arg::<i32>(params, 1),
                    read_arg::<f32>(params, 2),
                    read_arg::<u64>(params, 3),
                )
            }) else {
                return true;
            };
            let n_items = (count.max(0) as usize).min(UNSCALE_MULTI_MAX_BATCH);
            let mut found_inf = false;
            for s in 0..n_items {
                let ptr = batch.ptr[s];
                let off = batch.offset[s] as usize;
                let n = batch.count[s] as usize;
                let fl = batch.flags[s];
                let dt_code = (fl & 3u32) as i32;
                let read_only = (fl & 4u32) != 0;
                if let Some(mut buf) = clone_vram(ptr) {
                    for i in 0..n {
                        let idx = off.saturating_add(i);
                        let v = load_float_elem(&buf, idx, dt_code) * inv_scale;
                        let checked = match dt_code {
                            1 => {
                                let bits = fire_types::DType::f32_to_f16_bits(v);
                                if !read_only {
                                    let b = idx.saturating_mul(2);
                                    if let Some(dst) = buf.get_mut(b..b + 2) {
                                        dst.copy_from_slice(&bits.to_le_bytes());
                                    }
                                }
                                fire_types::DType::f16_bits_to_f32(bits)
                            }
                            2 => {
                                let bits = fire_types::DType::f32_to_bf16_bits(v);
                                if !read_only {
                                    let b = idx.saturating_mul(2);
                                    if let Some(dst) = buf.get_mut(b..b + 2) {
                                        dst.copy_from_slice(&bits.to_le_bytes());
                                    }
                                }
                                fire_types::DType::bf16_bits_to_f32(bits)
                            }
                            _ => {
                                if !read_only {
                                    write_f32_le(&mut buf, idx, v);
                                }
                                v
                            }
                        };
                        if !checked.is_finite() {
                            found_inf = true;
                        }
                    }
                    if !read_only {
                        write_vram(ptr, &buf);
                    }
                }
            }
            if found_inf && overflow_ptr != 0 {
                write_vram(overflow_ptr, &1u32.to_le_bytes());
            }
            true
        }
        "fire_cuda_axpy_strided" => {
            // SAFETY: Matches `CudaContext::launch_axpy_strided` 8-arg ABI.
            let (
                Some(dst_ptr),
                Some(rhs_ptr),
                Some(dst_off),
                Some(rhs_off),
                Some(n),
                Some(meta),
                Some(alpha),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<Broadcast2Meta>(params, 5),
                    read_arg::<f32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return true;
            };
            if let (Some(mut dst), Some(rhs)) = (clone_vram(dst_ptr), clone_vram(rhs_ptr)) {
                for flat in 0..(n as usize) {
                    let (di, ri) = eval_broadcast2_coords(&meta, dst_off, rhs_off, flat);
                    let dv = load_float_elem(&dst, di, dt);
                    let rv = load_float_elem(&rhs, ri, dt);
                    store_float_elem(&mut dst, di, dt, dv + alpha * rv);
                }
                write_vram(dst_ptr, &dst);
            }
            true
        }
        "fire_residual_rms768" | "fire_residual_rms_norm" => {
            let is_768 = name == "fire_residual_rms768";
            let shift = usize::from(!is_768);
            // SAFETY: Matches `run_residual_rms768` 17-arg (`dim==768`) and 18-arg ABIs.
            let (
                Some(x_ptr),
                Some(b_ptr),
                Some(res_ptr),
                Some(norm_ptr),
                Some(xo),
                Some(bo),
                Some(rows),
                Some(dim),
                Some(x_dt),
                Some(b_dt),
                Some(norm_dt),
                Some(eps),
                Some(sx_ptr),
                Some(sx_off),
                Some(sx_dt),
                Some(sb_ptr),
                Some(sb_off),
                Some(sb_dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    if is_768 {
                        Some(768u64)
                    } else {
                        read_arg::<u64>(params, 7)
                    },
                    read_arg::<i32>(params, 7 + shift),
                    read_arg::<i32>(params, 8 + shift),
                    read_arg::<i32>(params, 9 + shift),
                    read_arg::<f32>(params, 10 + shift),
                    read_arg::<u64>(params, 11 + shift),
                    read_arg::<u64>(params, 12 + shift),
                    read_arg::<i32>(params, 13 + shift),
                    read_arg::<u64>(params, 14 + shift),
                    read_arg::<u64>(params, 15 + shift),
                    read_arg::<i32>(params, 16 + shift),
                )
            })
            else {
                return true;
            };
            if let (Some(x), Some(b)) = (clone_vram(x_ptr), clone_vram(b_ptr)) {
                let s_a = if sx_ptr != 0 {
                    clone_vram(sx_ptr)
                        .map_or(1.0f32, |v| load_float_elem(&v, sx_off as usize, sx_dt))
                } else {
                    1.0f32
                };
                let s_b = if sb_ptr != 0 {
                    clone_vram(sb_ptr)
                        .map_or(1.0f32, |v| load_float_elem(&v, sb_off as usize, sb_dt))
                } else {
                    1.0f32
                };
                let rows_u = rows as usize;
                let dim_u = dim as usize;
                let total = rows_u.saturating_mul(dim_u);
                let mut residual = vec![0u8; total.saturating_mul(elem_bytes_for_float_code(x_dt))];
                let mut normalized =
                    vec![0u8; total.saturating_mul(elem_bytes_for_float_code(norm_dt))];
                let mut row_vals = if is_768 {
                    Vec::with_capacity(dim_u)
                } else {
                    Vec::new()
                };
                for r in 0..rows_u {
                    let base = r.saturating_mul(dim_u);
                    let mut ss = 0.0f32;
                    row_vals.clear();
                    for col in 0..dim_u {
                        let i = base + col;
                        let av = load_float_elem(&x, (xo as usize).saturating_add(i), x_dt);
                        let bv = load_float_elem(&b, (bo as usize).saturating_add(i), b_dt);
                        let val = if sx_ptr != 0 {
                            av * s_a + bv * s_b
                        } else {
                            av + bv
                        };
                        store_float_elem(&mut residual, i, x_dt, val);
                        ss += val * val;
                        if is_768 {
                            row_vals.push(val);
                        }
                    }
                    let inv = 1.0f32 / (ss / (dim_u as f32) + eps).sqrt();
                    if is_768 {
                        for (col, &v) in row_vals.iter().enumerate() {
                            store_float_elem(&mut normalized, base + col, norm_dt, v * inv);
                        }
                    } else {
                        for col in 0..dim_u {
                            let i = base + col;
                            let v = load_float_elem(&residual, i, x_dt);
                            store_float_elem(&mut normalized, i, norm_dt, v * inv);
                        }
                    }
                }
                write_vram(res_ptr, &residual);
                write_vram(norm_ptr, &normalized);
            }
            true
        }
        "fire_weighted_residual_bwd" => {
            // SAFETY: Matches `run_weighted_residual_bwd` 20-arg ABI.
            let [Some(grad_ptr), Some(x_ptr), Some(b_ptr), Some(sx_ptr), Some(sb_ptr), Some(dx_ptr), Some(db_ptr), Some(dsx_ptr), Some(dsb_ptr), Some(go), Some(xo), Some(bo), Some(sx_off), Some(sb_off), Some(n)] =
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
                    .map(|i| unsafe { read_arg::<u64>(params, i) })
            else {
                return true;
            };
            let [Some(grad_dt), Some(x_dt), Some(b_dt), Some(sx_dt), Some(sb_dt)] =
                [15, 16, 17, 18, 19].map(|i| unsafe { read_arg::<i32>(params, i) })
            else {
                return true;
            };
            if let Some(grad) = clone_vram(grad_ptr) {
                let x = if x_ptr != 0 { clone_vram(x_ptr) } else { None };
                let branch = if b_ptr != 0 { clone_vram(b_ptr) } else { None };
                let sa = if sx_ptr != 0 {
                    clone_vram(sx_ptr)
                        .map_or(1.0f32, |v| load_float_elem(&v, sx_off as usize, sx_dt))
                } else {
                    1.0f32
                };
                let s_b = if sb_ptr != 0 {
                    clone_vram(sb_ptr)
                        .map_or(1.0f32, |v| load_float_elem(&v, sb_off as usize, sb_dt))
                } else {
                    1.0f32
                };
                let n_u = n as usize;
                let mut dx = (dx_ptr != 0)
                    .then(|| vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(x_dt))]);
                let mut db = (db_ptr != 0)
                    .then(|| vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(b_dt))]);
                let mut acc_sx = if dsx_ptr != 0 {
                    clone_vram(dsx_ptr).map_or(0.0f32, |v| read_f32_le(&v, 0))
                } else {
                    0.0f32
                };
                let mut acc_sb = if dsb_ptr != 0 {
                    clone_vram(dsb_ptr).map_or(0.0f32, |v| read_f32_le(&v, 0))
                } else {
                    0.0f32
                };
                for i in 0..n_u {
                    let g = load_float_elem(&grad, (go as usize).saturating_add(i), grad_dt);
                    if let Some(ref mut buf) = dx {
                        store_float_elem(buf, i, x_dt, g * sa);
                    }
                    if let Some(ref mut buf) = db {
                        store_float_elem(buf, i, b_dt, g * s_b);
                    }
                    if dsx_ptr != 0 {
                        if let Some(ref xb) = x {
                            acc_sx +=
                                g * load_float_elem(xb, (xo as usize).saturating_add(i), x_dt);
                        }
                    }
                    if dsb_ptr != 0 {
                        if let Some(ref bb) = branch {
                            acc_sb +=
                                g * load_float_elem(bb, (bo as usize).saturating_add(i), b_dt);
                        }
                    }
                }
                if let Some(buf) = dx {
                    write_vram(dx_ptr, &buf);
                }
                if let Some(buf) = db {
                    write_vram(db_ptr, &buf);
                }
                if dsx_ptr != 0 {
                    write_vram(dsx_ptr, &acc_sx.to_le_bytes());
                }
                if dsb_ptr != 0 {
                    write_vram(dsb_ptr, &acc_sb.to_le_bytes());
                }
            }
            true
        }
        "fire_mlp_residual4" => {
            // SAFETY: Matches `run_mlp_residual4` 9-arg ABI.
            let (
                Some(s_ptr),
                Some(p_ptr),
                Some(out_ptr),
                Some(so),
                Some(po),
                Some(n),
                Some(s_dt),
                Some(p_dt),
                Some(out_dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<i32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let Some(stream) = clone_vram(s_ptr) {
                let proj = if p_ptr != 0 { clone_vram(p_ptr) } else { None };
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(out_dt))];
                for i in 0..n_u {
                    let x = load_float_elem(&stream, (so as usize).saturating_add(i), s_dt);
                    let y = if let Some(ref p) = proj {
                        x + load_float_elem(p, (po as usize).saturating_add(i), p_dt) * 4.0f32
                    } else {
                        x * 4.0f32
                    };
                    store_float_elem(&mut out, i, out_dt, y);
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_scaled_relu2" => {
            // SAFETY: Matches `run_scaled_relu2` 8-arg ABI.
            let (
                Some(x_ptr),
                Some(grad_ptr),
                Some(out_ptr),
                Some(xo),
                Some(go),
                Some(n),
                Some(dt),
                Some(scale),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<f32>(params, 7),
                )
            })
            else {
                return true;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let grad = if grad_ptr != 0 {
                    clone_vram(grad_ptr)
                } else {
                    None
                };
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for i in 0..n_u {
                    let v = load_float_elem(&x, (xo as usize).saturating_add(i), dt);
                    let h = if v <= 0.0f32 { 0.0f32 } else { v * scale };
                    let y = match &grad {
                        Some(g) => {
                            (2.0f32 * scale)
                                * h
                                * load_float_elem(g, (go as usize).saturating_add(i), dt)
                        }
                        None => h * h,
                    };
                    store_float_elem(&mut out, i, dt, y);
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_sigmoid_gated_add_fwd" => {
            // SAFETY: Matches `run_sigmoid_gated_add_fwd` 12-arg ABI.
            let [Some(v_ptr), Some(ve_ptr), Some(g_ptr), Some(out_ptr), Some(vo), Some(veo), Some(go), Some(rows), Some(dim)] =
                [0, 1, 2, 3, 4, 5, 6, 7, 8].map(|i| unsafe { read_arg::<u64>(params, i) })
            else {
                return true;
            };
            let (Some(dt), Some(g_dt), Some(scale)) = (unsafe {
                (
                    read_arg::<i32>(params, 9),
                    read_arg::<i32>(params, 10),
                    read_arg::<f32>(params, 11),
                )
            }) else {
                return true;
            };
            if let (Some(v), Some(ve), Some(gate)) =
                (clone_vram(v_ptr), clone_vram(ve_ptr), clone_vram(g_ptr))
            {
                let (rows_u, dim_u) = (rows as usize, dim as usize);
                let mut out = vec![
                    0u8;
                    rows_u
                        .saturating_mul(dim_u)
                        .saturating_mul(elem_bytes_for_float_code(dt))
                ];
                for r in 0..rows_u {
                    let gl = load_float_elem(&gate, (go as usize).saturating_add(r), g_dt);
                    let g = scale / (1.0f32 + (-gl).exp());
                    let base = r.saturating_mul(dim_u);
                    for d in 0..dim_u {
                        let i = base + d;
                        let val = load_float_elem(&v, (vo as usize).saturating_add(i), dt)
                            + g * load_float_elem(&ve, (veo as usize).saturating_add(i), dt);
                        store_float_elem(&mut out, i, dt, val);
                    }
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_sigmoid_gated_add_bwd" => {
            // SAFETY: Matches `run_sigmoid_gated_add_bwd` 13-arg ABI.
            let [Some(go_ptr), Some(ve_ptr), Some(g_ptr), Some(dve_ptr), Some(dg_ptr), Some(goo), Some(veo), Some(go), Some(rows), Some(dim)] =
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(|i| unsafe { read_arg::<u64>(params, i) })
            else {
                return true;
            };
            let (Some(dt), Some(g_dt), Some(scale)) = (unsafe {
                (
                    read_arg::<i32>(params, 10),
                    read_arg::<i32>(params, 11),
                    read_arg::<f32>(params, 12),
                )
            }) else {
                return true;
            };
            if let (Some(grad), Some(gate)) = (clone_vram(go_ptr), clone_vram(g_ptr)) {
                let ve = (ve_ptr != 0).then(|| clone_vram(ve_ptr)).flatten();
                let (rows_u, dim_u) = (rows as usize, dim as usize);
                let mut dve = (dve_ptr != 0).then(|| {
                    vec![
                        0u8;
                        rows_u
                            .saturating_mul(dim_u)
                            .saturating_mul(elem_bytes_for_float_code(dt))
                    ]
                });
                let mut dg = (dg_ptr != 0)
                    .then(|| vec![0u8; rows_u.saturating_mul(elem_bytes_for_float_code(g_dt))]);
                for r in 0..rows_u {
                    let gl = load_float_elem(&gate, (go as usize).saturating_add(r), g_dt);
                    let sig = 1.0f32 / (1.0f32 + (-gl).exp());
                    let g = scale * sig;
                    let base = r.saturating_mul(dim_u);
                    let mut acc = 0.0f32;
                    for d in 0..dim_u {
                        let i = base + d;
                        let dy = load_float_elem(&grad, (goo as usize).saturating_add(i), dt);
                        if let Some(ref mut buf) = dve {
                            store_float_elem(buf, i, dt, dy * g);
                        }
                        if dg.is_some() {
                            if let Some(ref veb) = ve {
                                acc +=
                                    dy * load_float_elem(veb, (veo as usize).saturating_add(i), dt);
                            }
                        }
                    }
                    if let Some(ref mut buf) = dg {
                        store_float_elem(buf, r, g_dt, acc * g * (1.0f32 - sig));
                    }
                }
                if let Some(buf) = dve {
                    write_vram(dve_ptr, &buf);
                }
                if let Some(buf) = dg {
                    write_vram(dg_ptr, &buf);
                }
            }
            true
        }
        _ => false,
    }
}
