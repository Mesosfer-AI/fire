//! Host-RAM mock CUDA evaluator for strided copy, cast, comparison, logical, predicate,
//! broadcast `where`, `masked_fill`, `arange`, and parallel reduction kernels.

use std::ffi::c_void;
use std::ptr;

use fire_types::DType;

use crate::cuda::kernels_core_ext::CudaReduceOp;
use crate::cuda::kernels_nanochat::{Broadcast2Meta, Broadcast3Meta, Strided1Meta};

/// # Safety
/// `params` must point to an array of at least `index + 1` valid argument pointers matching `T`.
pub(super) unsafe fn read_arg<T: Copy>(params: *mut *mut c_void, index: usize) -> Option<T> {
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
pub(super) fn p2_load_f32(buf: &[u8], idx: usize, dt: i32) -> f32 {
    match dt {
        0 => {
            let s = idx * 4;
            buf.get(s..s + 4)
                .map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        1 => {
            let s = idx * 2;
            buf.get(s..s + 2).map_or(0.0, |b| {
                DType::f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))
            })
        }
        2 => {
            let s = idx * 2;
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
pub(super) fn p2_store_f32(buf: &mut [u8], idx: usize, dt: i32, v: f32) {
    match dt {
        0 => {
            let s = idx * 4;
            if let Some(d) = buf.get_mut(s..s + 4) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
        1 => {
            let s = idx * 2;
            if let Some(d) = buf.get_mut(s..s + 2) {
                d.copy_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
            }
        }
        2 => {
            let s = idx * 2;
            if let Some(d) = buf.get_mut(s..s + 2) {
                d.copy_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        3 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = DType::f32_to_f8e4m3fn_bits(v);
            }
        }
        4 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = DType::f32_to_f8e5m2_bits(v);
            }
        }
        _ => {}
    }
}

#[inline]
fn dt17_elem_bytes(dt: i32) -> usize {
    match dt {
        0 | 3 | 15 => 4,
        1 | 2 | 13 | 14 => 2,
        4 | 5 | 6 | 9 | 10 => 1,
        7 | 8 | 11 | 16 => 8,
        12 => 16,
        _ => 4,
    }
}

#[inline]
fn dt17_is_float(dt: i32) -> bool {
    matches!(dt, 0 | 1 | 2 | 8 | 9 | 10)
}

#[inline]
fn dt17_is_complex(dt: i32) -> bool {
    matches!(dt, 11 | 12)
}

#[inline]
fn dt17_is_unsigned(dt: i32) -> bool {
    matches!(dt, 5 | 14 | 15 | 16)
}

fn dt17_load_real_f64(buf: &[u8], idx: usize, dt: i32) -> f64 {
    match dt {
        0 => f64::from(p2_load_f32(buf, idx, 0)),
        1 => f64::from(p2_load_f32(buf, idx, 1)),
        2 => f64::from(p2_load_f32(buf, idx, 2)),
        3 => buf.get(idx * 4..idx * 4 + 4).map_or(0.0, |b| {
            f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        4 => buf.get(idx).map_or(0.0, |&b| f64::from(b as i8)),
        5 => buf.get(idx).map_or(0.0, |&b| f64::from(b)),
        6 => {
            if buf.get(idx).copied().unwrap_or(0) != 0 {
                1.0
            } else {
                0.0
            }
        }
        7 => buf.get(idx * 8..idx * 8 + 8).map_or(0.0, |b| {
            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64
        }),
        8 => buf.get(idx * 8..idx * 8 + 8).map_or(0.0, |b| {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }),
        9 => buf
            .get(idx)
            .map_or(0.0, |&b| f64::from(DType::f8e4m3fn_bits_to_f32(b))),
        10 => buf
            .get(idx)
            .map_or(0.0, |&b| f64::from(DType::f8e5m2_bits_to_f32(b))),
        11 => f64::from(p2_load_f32(buf, idx * 2, 0)),
        12 => buf.get(idx * 16..idx * 16 + 8).map_or(0.0, |b| {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }),
        13 => buf
            .get(idx * 2..idx * 2 + 2)
            .map_or(0.0, |b| f64::from(i16::from_le_bytes([b[0], b[1]]))),
        14 => buf
            .get(idx * 2..idx * 2 + 2)
            .map_or(0.0, |b| f64::from(u16::from_le_bytes([b[0], b[1]]))),
        15 => buf.get(idx * 4..idx * 4 + 4).map_or(0.0, |b| {
            f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        16 => buf.get(idx * 8..idx * 8 + 8).map_or(0.0, |b| {
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64
        }),
        _ => 0.0,
    }
}

fn dt17_load_imag_f64(buf: &[u8], idx: usize, dt: i32) -> f64 {
    match dt {
        11 => f64::from(p2_load_f32(buf, idx * 2 + 1, 0)),
        12 => buf.get(idx * 16 + 8..idx * 16 + 16).map_or(0.0, |b| {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }),
        _ => 0.0,
    }
}

fn dt17_load_i64(buf: &[u8], idx: usize, dt: i32) -> i64 {
    match dt {
        3 => buf.get(idx * 4..idx * 4 + 4).map_or(0, |b| {
            i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        4 => buf.get(idx).map_or(0, |&b| i64::from(b as i8)),
        5 => buf.get(idx).map_or(0, |&b| i64::from(b)),
        6 => i64::from(buf.get(idx).copied().unwrap_or(0) != 0),
        7 => buf.get(idx * 8..idx * 8 + 8).map_or(0, |b| {
            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }),
        13 => buf
            .get(idx * 2..idx * 2 + 2)
            .map_or(0, |b| i64::from(i16::from_le_bytes([b[0], b[1]]))),
        14 => buf
            .get(idx * 2..idx * 2 + 2)
            .map_or(0, |b| i64::from(u16::from_le_bytes([b[0], b[1]]))),
        15 => buf.get(idx * 4..idx * 4 + 4).map_or(0, |b| {
            i64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        16 => buf.get(idx * 8..idx * 8 + 8).map_or(0, |b| {
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as i64
        }),
        _ => dt17_load_real_f64(buf, idx, dt) as i64,
    }
}

fn dt17_load_u64(buf: &[u8], idx: usize, dt: i32) -> u64 {
    match dt {
        5 => buf.get(idx).map_or(0, |&b| u64::from(b)),
        6 => u64::from(buf.get(idx).copied().unwrap_or(0) != 0),
        14 => buf
            .get(idx * 2..idx * 2 + 2)
            .map_or(0, |b| u64::from(u16::from_le_bytes([b[0], b[1]]))),
        15 => buf.get(idx * 4..idx * 4 + 4).map_or(0, |b| {
            u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        16 => buf.get(idx * 8..idx * 8 + 8).map_or(0, |b| {
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }),
        _ => dt17_load_i64(buf, idx, dt) as u64,
    }
}

fn dt17_store_f64(buf: &mut [u8], idx: usize, dt: i32, v: f64) {
    match dt {
        0 => p2_store_f32(buf, idx, 0, v as f32),
        1 => p2_store_f32(buf, idx, 1, v as f32),
        2 => p2_store_f32(buf, idx, 2, v as f32),
        3 => {
            if let Some(d) = buf.get_mut(idx * 4..idx * 4 + 4) {
                d.copy_from_slice(&(v as i32).to_le_bytes());
            }
        }
        4 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = (v as i8) as u8;
            }
        }
        5 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = v as u8;
            }
        }
        6 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = u8::from(v != 0.0);
            }
        }
        7 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                let s = if v.is_nan() {
                    0i64
                } else if v <= i64::MIN as f64 {
                    i64::MIN
                } else if v >= 9_223_372_036_854_775_808.0 {
                    i64::MAX
                } else {
                    v as i64
                };
                d.copy_from_slice(&s.to_le_bytes());
            }
        }
        8 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
        9 => p2_store_f32(buf, idx, 3, v as f32),
        10 => p2_store_f32(buf, idx, 4, v as f32),
        11 => {
            p2_store_f32(buf, idx * 2, 0, v as f32);
            p2_store_f32(buf, idx * 2 + 1, 0, 0.0);
        }
        12 => {
            if let Some(d) = buf.get_mut(idx * 16..idx * 16 + 16) {
                d[..8].copy_from_slice(&v.to_le_bytes());
                d[8..].copy_from_slice(&0.0f64.to_le_bytes());
            }
        }
        13 => {
            if let Some(d) = buf.get_mut(idx * 2..idx * 2 + 2) {
                d.copy_from_slice(&(v as i16).to_le_bytes());
            }
        }
        14 => {
            if let Some(d) = buf.get_mut(idx * 2..idx * 2 + 2) {
                d.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            if let Some(d) = buf.get_mut(idx * 4..idx * 4 + 4) {
                d.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                let s = if v.is_nan() || v <= 0.0 {
                    0u64
                } else if v >= 18_446_744_073_709_551_616.0 {
                    u64::MAX
                } else {
                    v as u64
                };
                d.copy_from_slice(&s.to_le_bytes());
            }
        }
        _ => {}
    }
}

fn dt17_store_i64(buf: &mut [u8], idx: usize, dt: i32, v: i64) {
    match dt {
        3 => {
            if let Some(d) = buf.get_mut(idx * 4..idx * 4 + 4) {
                d.copy_from_slice(&(v as i32).to_le_bytes());
            }
        }
        4 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = (v as i8) as u8;
            }
        }
        5 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = v as u8;
            }
        }
        6 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = u8::from(v != 0);
            }
        }
        7 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
        13 => {
            if let Some(d) = buf.get_mut(idx * 2..idx * 2 + 2) {
                d.copy_from_slice(&(v as i16).to_le_bytes());
            }
        }
        14 => {
            if let Some(d) = buf.get_mut(idx * 2..idx * 2 + 2) {
                d.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            if let Some(d) = buf.get_mut(idx * 4..idx * 4 + 4) {
                d.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                d.copy_from_slice(&(v as u64).to_le_bytes());
            }
        }
        _ => dt17_store_f64(buf, idx, dt, v as f64),
    }
}

fn dt17_store_u64(buf: &mut [u8], idx: usize, dt: i32, v: u64) {
    match dt {
        5 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = v as u8;
            }
        }
        6 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = u8::from(v != 0);
            }
        }
        14 => {
            if let Some(d) = buf.get_mut(idx * 2..idx * 2 + 2) {
                d.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            if let Some(d) = buf.get_mut(idx * 4..idx * 4 + 4) {
                d.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
        _ if dt17_is_float(dt) || dt17_is_complex(dt) => dt17_store_f64(buf, idx, dt, v as f64),
        _ => dt17_store_i64(buf, idx, dt, v as i64),
    }
}

#[inline]
fn eval_strided1(meta: &Strided1Meta, base: u64, gid: usize) -> usize {
    let mut acc = base as i64;
    let mut rem = gid as u64;
    for d in (0..meta.rank as usize).rev() {
        let dim_d = meta.dims[d];
        let coord = rem % dim_d;
        rem /= dim_d;
        acc += (coord as i64) * meta.strides[d];
    }
    acc as usize
}

#[inline]
fn eval_broadcast2(meta: &Broadcast2Meta, a_off: u64, b_off: u64, gid: usize) -> (usize, usize) {
    let mut ia = a_off as i64;
    let mut ib = b_off as i64;
    let mut rem = gid as u64;
    for d in (0..meta.rank as usize).rev() {
        let dim_d = meta.dims[d];
        let coord = rem % dim_d;
        rem /= dim_d;
        ia += (coord as i64) * meta.sa[d];
        ib += (coord as i64) * meta.sb[d];
    }
    (ia as usize, ib as usize)
}

#[inline]
fn eval_broadcast3(
    meta: &Broadcast3Meta,
    a_off: u64,
    b_off: u64,
    c_off: u64,
    gid: usize,
) -> (usize, usize, usize) {
    let mut ia = a_off as i64;
    let mut ib = b_off as i64;
    let mut ic = c_off as i64;
    let mut rem = gid as u64;
    for d in (0..meta.rank as usize).rev() {
        let dim_d = meta.dims[d];
        let coord = rem % dim_d;
        rem /= dim_d;
        ia += (coord as i64) * meta.sa[d];
        ib += (coord as i64) * meta.sb[d];
        ic += (coord as i64) * meta.sc[d];
    }
    (ia as usize, ib as usize, ic as usize)
}

#[inline]
fn dt17_is_truthy(buf: &[u8], idx: usize, dt: i32) -> bool {
    if dt == 6 {
        buf.get(idx).copied().unwrap_or(0) != 0
    } else if dt17_is_complex(dt) {
        let re = dt17_load_real_f64(buf, idx, dt);
        let im = dt17_load_imag_f64(buf, idx, dt);
        re.is_nan() || im.is_nan() || re != 0.0 || im != 0.0
    } else if dt17_is_float(dt) {
        let v = dt17_load_real_f64(buf, idx, dt);
        v.is_nan() || v != 0.0
    } else if dt17_is_unsigned(dt) {
        dt17_load_u64(buf, idx, dt) != 0
    } else {
        dt17_load_i64(buf, idx, dt) != 0
    }
}

#[inline]
fn eval_cmp_f64(av: f64, bv: f64, cmp: u32) -> bool {
    if av.is_nan() || bv.is_nan() {
        return cmp == 1;
    }
    match cmp {
        0 => av == bv,
        1 => av != bv,
        2 => av < bv,
        3 => av <= bv,
        4 => av > bv,
        _ => av >= bv,
    }
}

#[inline]
fn eval_cmp_ord(ord: std::cmp::Ordering, cmp: u32) -> bool {
    use std::cmp::Ordering;
    match cmp {
        0 => ord == Ordering::Equal,
        1 => ord != Ordering::Equal,
        2 => ord == Ordering::Less,
        3 => ord != Ordering::Greater,
        4 => ord == Ordering::Greater,
        _ => ord != Ordering::Less,
    }
}

#[inline]
fn red_combine(a: f32, b: f32, op_code: u32) -> f32 {
    match op_code {
        3 => {
            if a.is_nan() {
                a
            } else if b.is_nan() || b > a {
                b
            } else {
                a
            }
        }
        4 => {
            if a.is_nan() {
                a
            } else if b.is_nan() || b < a {
                b
            } else {
                a
            }
        }
        _ => a + b,
    }
}

/// # Safety
/// `params` must match the parameter layout launched for `kernel_name`.
pub(super) unsafe fn try_eval_mock_strided_compare_kernel(
    kernel_name: &str,
    params: *mut *mut c_void,
    clone_vram: fn(u64) -> Option<Vec<u8>>,
    write_vram: fn(u64, &[u8]),
) -> bool {
    match kernel_name {
        "fire_cuda_strided_to_dense_p2" | "fire_cuda_pack_head128" => {
            // SAFETY: Matches `fire_cuda_strided_to_dense_p2` 6-arg ABI.
            let (Some(sp), Some(dp), Some(soff), Some(n), Some(meta), Some(eb)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<Strided1Meta>(params, 4),
                    read_arg::<u32>(params, 5),
                )
            }) else {
                return true;
            };
            if let Some(src) = clone_vram(sp) {
                let eb_u = eb as usize;
                let mut dst = vec![0u8; (n as usize) * eb_u];
                for gid in 0..n as usize {
                    let si = eval_strided1(&meta, soff, gid);
                    let sb = si * eb_u;
                    let db = gid * eb_u;
                    if sb + eb_u <= src.len() && db + eb_u <= dst.len() {
                        dst[db..db + eb_u].copy_from_slice(&src[sb..sb + eb_u]);
                    }
                }
                write_vram(dp, &dst);
            }
            true
        }
        "fire_cuda_cast_strided_p2" => {
            // SAFETY: Matches `fire_cuda_cast_strided_p2` 8-arg ABI.
            let (
                Some(sp),
                Some(dp),
                Some(soff),
                Some(n),
                Some(meta),
                Some(contig),
                Some(sdt),
                Some(ddt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<Strided1Meta>(params, 4),
                    read_arg::<i32>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return true;
            };
            if let Some(src) = clone_vram(sp) {
                let mut dst = vec![0u8; (n as usize) * dt17_elem_bytes(ddt)];
                for gid in 0..n as usize {
                    let si = if contig != 0 || meta.rank == 0 {
                        soff as usize + gid
                    } else {
                        eval_strided1(&meta, soff, gid)
                    };
                    if dt17_is_complex(ddt) {
                        let re = dt17_load_real_f64(&src, si, sdt);
                        let im = if dt17_is_complex(sdt) {
                            dt17_load_imag_f64(&src, si, sdt)
                        } else {
                            0.0
                        };
                        if ddt == 11 {
                            p2_store_f32(&mut dst, gid * 2, 0, re as f32);
                            p2_store_f32(&mut dst, gid * 2 + 1, 0, im as f32);
                        } else if let Some(sl) = dst.get_mut(gid * 16..gid * 16 + 16) {
                            sl[..8].copy_from_slice(&re.to_le_bytes());
                            sl[8..].copy_from_slice(&im.to_le_bytes());
                        }
                    } else if dt17_is_complex(sdt) && ddt == 6 {
                        let re = dt17_load_real_f64(&src, si, sdt);
                        let im = dt17_load_imag_f64(&src, si, sdt);
                        let truthy =
                            u64::from(re.is_nan() || im.is_nan() || re != 0.0 || im != 0.0);
                        dt17_store_u64(&mut dst, gid, ddt, truthy);
                    } else if dt17_is_complex(sdt) || dt17_is_float(sdt) {
                        dt17_store_f64(&mut dst, gid, ddt, dt17_load_real_f64(&src, si, sdt));
                    } else if dt17_is_unsigned(sdt) {
                        dt17_store_u64(&mut dst, gid, ddt, dt17_load_u64(&src, si, sdt));
                    } else {
                        dt17_store_i64(&mut dst, gid, ddt, dt17_load_i64(&src, si, sdt));
                    }
                }
                write_vram(dp, &dst);
            }
            true
        }
        "fire_cuda_compare_broadcast_p2" => {
            // SAFETY: Matches `fire_cuda_compare_broadcast_p2` 9-arg ABI.
            let (
                Some(ap),
                Some(bp),
                Some(op),
                Some(aoff),
                Some(boff),
                Some(n),
                Some(meta),
                Some(cmp),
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
                    read_arg::<u32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let (Some(ab), Some(bb)) = (clone_vram(ap), clone_vram(bp)) {
                let mut out = vec![0u8; n as usize];
                for (gid, slot) in out.iter_mut().enumerate() {
                    let (ia, ib) = eval_broadcast2(&meta, aoff, boff, gid);
                    let r = if dt17_is_float(dt) {
                        eval_cmp_f64(
                            dt17_load_real_f64(&ab, ia, dt),
                            dt17_load_real_f64(&bb, ib, dt),
                            cmp,
                        )
                    } else if dt17_is_unsigned(dt) || dt == 6 {
                        eval_cmp_ord(
                            dt17_load_u64(&ab, ia, dt).cmp(&dt17_load_u64(&bb, ib, dt)),
                            cmp,
                        )
                    } else {
                        eval_cmp_ord(
                            dt17_load_i64(&ab, ia, dt).cmp(&dt17_load_i64(&bb, ib, dt)),
                            cmp,
                        )
                    };
                    *slot = u8::from(r);
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_compare_scalar_p2" => {
            // SAFETY: Matches `fire_cuda_compare_scalar_p2` 11-arg ABI.
            let (
                Some(ap),
                Some(op),
                Some(aoff),
                Some(n),
                Some(meta),
                Some(cmp),
                Some(mode),
                Some(rf),
                Some(ri),
                Some(ru),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<Strided1Meta>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<f64>(params, 7),
                    read_arg::<i64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return true;
            };
            if let Some(ab) = clone_vram(ap) {
                let mut out = vec![0u8; n as usize];
                for (gid, slot) in out.iter_mut().enumerate() {
                    let r = match mode {
                        3 => false,
                        4 => true,
                        0 => {
                            let ia = eval_strided1(&meta, aoff, gid);
                            eval_cmp_f64(dt17_load_real_f64(&ab, ia, dt), rf, cmp)
                        }
                        1 => {
                            let ia = eval_strided1(&meta, aoff, gid);
                            eval_cmp_ord(dt17_load_i64(&ab, ia, dt).cmp(&ri), cmp)
                        }
                        2 => {
                            let ia = eval_strided1(&meta, aoff, gid);
                            eval_cmp_ord(dt17_load_u64(&ab, ia, dt).cmp(&ru), cmp)
                        }
                        _ => {
                            let ia = eval_strided1(&meta, aoff, gid);
                            let av = dt17_load_real_f64(&ab, ia, dt);
                            if av.is_nan() {
                                cmp == 1
                            } else {
                                use std::cmp::Ordering;
                                let ord = if av < -9_223_372_036_854_775_808.0 {
                                    Ordering::Less
                                } else if av >= 9_223_372_036_854_775_808.0 {
                                    Ordering::Greater
                                } else {
                                    let fl = av.floor();
                                    let fi = fl as i64;
                                    match fi.cmp(&ri) {
                                        Ordering::Equal if av > fl => Ordering::Greater,
                                        o => o,
                                    }
                                };
                                eval_cmp_ord(ord, cmp)
                            }
                        }
                    };
                    *slot = u8::from(r);
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_logical_unary_p2" => {
            // SAFETY: Matches `fire_cuda_logical_unary_p2` 6-arg ABI.
            let (Some(xp), Some(op), Some(xoff), Some(n), Some(meta), Some(dt)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<Strided1Meta>(params, 4),
                    read_arg::<i32>(params, 5),
                )
            }) else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let mut out = vec![0u8; n as usize];
                for (gid, slot) in out.iter_mut().enumerate() {
                    let ix = eval_strided1(&meta, xoff, gid);
                    *slot = u8::from(!dt17_is_truthy(&xb, ix, dt));
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_logical_binary_p2" => {
            // SAFETY: Matches `fire_cuda_logical_binary_p2` 10-arg ABI.
            let (
                Some(ap),
                Some(bp),
                Some(op),
                Some(aoff),
                Some(boff),
                Some(n),
                Some(meta),
                Some(opc),
                Some(adt),
                Some(bdt),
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
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return true;
            };
            if let (Some(ab), Some(bb)) = (clone_vram(ap), clone_vram(bp)) {
                let mut out = vec![0u8; n as usize];
                for (gid, slot) in out.iter_mut().enumerate() {
                    let (ia, ib) = eval_broadcast2(&meta, aoff, boff, gid);
                    let ta = dt17_is_truthy(&ab, ia, adt);
                    let tb = dt17_is_truthy(&bb, ib, bdt);
                    let r = match opc {
                        0 => ta && tb,
                        1 => ta || tb,
                        _ => ta ^ tb,
                    };
                    *slot = u8::from(r);
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_float_pred_p2" => {
            // SAFETY: Matches `fire_cuda_float_pred_p2` 7-arg ABI.
            let (Some(xp), Some(op), Some(xoff), Some(n), Some(meta), Some(pred), Some(dt)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<Strided1Meta>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<i32>(params, 6),
                )
            }) else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let mut out = vec![0u8; n as usize];
                for (gid, slot) in out.iter_mut().enumerate() {
                    if !dt17_is_float(dt) && !dt17_is_complex(dt) {
                        *slot = 0;
                        continue;
                    }
                    let ix = eval_strided1(&meta, xoff, gid);
                    let r = if dt17_is_complex(dt) {
                        let re = dt17_load_real_f64(&xb, ix, dt);
                        let im = dt17_load_imag_f64(&xb, ix, dt);
                        if pred == 0 {
                            re.is_nan() || im.is_nan()
                        } else {
                            re.is_infinite() || im.is_infinite()
                        }
                    } else {
                        let v = dt17_load_real_f64(&xb, ix, dt);
                        if pred == 0 {
                            v.is_nan()
                        } else {
                            v.is_infinite()
                        }
                    };
                    *slot = u8::from(r);
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_where_broadcast_p2" => {
            // SAFETY: Matches `fire_cuda_where_broadcast_p2` 10-arg ABI.
            let (
                Some(cp),
                Some(xp),
                Some(yp),
                Some(op),
                Some(coff),
                Some(xoff),
                Some(yoff),
                Some(n),
                Some(meta),
                Some(eb),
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
                    read_arg::<u32>(params, 9),
                )
            })
            else {
                return true;
            };
            if let (Some(cb), Some(xb), Some(yb)) = (clone_vram(cp), clone_vram(xp), clone_vram(yp))
            {
                let eb_u = eb as usize;
                let mut out = vec![0u8; (n as usize) * eb_u];
                for gid in 0..n as usize {
                    let (ic, ix, iy) = eval_broadcast3(&meta, coff, xoff, yoff, gid);
                    let take_x = cb.get(ic).copied().unwrap_or(0) != 0;
                    let (src, si) = if take_x { (&xb, ix) } else { (&yb, iy) };
                    let sb = si * eb_u;
                    let db = gid * eb_u;
                    if sb + eb_u <= src.len() && db + eb_u <= out.len() {
                        out[db..db + eb_u].copy_from_slice(&src[sb..sb + eb_u]);
                    }
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_masked_fill_strided_p2" => {
            // SAFETY: Matches `fire_cuda_masked_fill_strided_p2` 9-arg ABI.
            let (
                Some(dp),
                Some(mp),
                Some(doff),
                Some(moff),
                Some(n),
                Some(meta),
                Some(eb),
                Some(pat_lo),
                Some(pat_hi),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<Broadcast2Meta>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                )
            })
            else {
                return true;
            };
            if let (Some(mut dst), Some(mb)) = (clone_vram(dp), clone_vram(mp)) {
                let mut pat = [0u8; 16];
                pat[..8].copy_from_slice(&pat_lo.to_le_bytes());
                pat[8..].copy_from_slice(&pat_hi.to_le_bytes());
                let eb_u = eb as usize;
                for gid in 0..n as usize {
                    let (id, im) = eval_broadcast2(&meta, doff, moff, gid);
                    if mb.get(im).copied().unwrap_or(0) != 0 {
                        let db = id * eb_u;
                        if db + eb_u <= dst.len() {
                            dst[db..db + eb_u].copy_from_slice(&pat[..eb_u]);
                        }
                    }
                }
                write_vram(dp, &dst);
            }
            true
        }
        "fire_cuda_arange_p2" => {
            // SAFETY: Matches `fire_cuda_arange_p2` 8-arg ABI.
            let (Some(op), Some(n), Some(sf), Some(stf), Some(si), Some(sti), Some(im), Some(dt)) =
                (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<f64>(params, 2),
                        read_arg::<f64>(params, 3),
                        read_arg::<i64>(params, 4),
                        read_arg::<i64>(params, 5),
                        read_arg::<i32>(params, 6),
                        read_arg::<i32>(params, 7),
                    )
                })
            else {
                return true;
            };
            let mut out = vec![0u8; (n as usize) * dt17_elem_bytes(dt)];
            for gid in 0..n as usize {
                if im != 0 {
                    let v = (si as u64).wrapping_add((gid as u64).wrapping_mul(sti as u64)) as i64;
                    if dt17_is_unsigned(dt) {
                        dt17_store_u64(&mut out, gid, dt, v as u64);
                    } else {
                        dt17_store_i64(&mut out, gid, dt, v);
                    }
                } else {
                    dt17_store_f64(&mut out, gid, dt, sf + (gid as f64) * stf);
                }
            }
            write_vram(op, &out);
            true
        }
        "fire_cuda_reduce_axis_block_p2" => {
            // SAFETY: Matches `fire_cuda_reduce_axis_block_p2` 10-arg ABI.
            let (
                Some(xp),
                Some(op),
                Some(xoff),
                Some(outer),
                Some(axis),
                Some(inner),
                Some(div_cnt),
                Some(opc),
                Some(in_dt),
                Some(out_dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<i32>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let total_slices = (outer * inner) as usize;
                let out_eb = match out_dt {
                    0 => 4,
                    1 | 2 => 2,
                    _ => 1,
                };
                let mut out = vec![0u8; total_slices * out_eb];
                for slice in 0..total_slices {
                    let o = slice / (inner as usize);
                    let i = slice % (inner as usize);
                    let base = (xoff as usize) + o * (axis as usize) * (inner as usize) + i;
                    let mut acc = 0.0f32;
                    for a in 0..axis as usize {
                        let v = p2_load_f32(&xb, base + a * (inner as usize), in_dt);
                        let v = if opc == CudaReduceOp::SumSquares.code() {
                            v * v
                        } else {
                            v
                        };
                        acc = if a == 0 { v } else { red_combine(acc, v, opc) };
                    }
                    let res = if opc == 1 && div_cnt > 0 {
                        acc / (div_cnt as f32)
                    } else {
                        acc
                    };
                    p2_store_f32(&mut out, slice, out_dt, res);
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_reduce_sum_squares_strided_p2" => {
            // SAFETY: Matches `fire_cuda_reduce_sum_squares_strided_p2` 7-arg ABI.
            let (Some(xp), Some(op), Some(xoff), Some(axis), Some(inner), Some(tiles), Some(total)) =
                (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                    )
                })
            else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let mut out = vec![0u8; (total / tiles * inner * 4) as usize];
                for tile in 0..total {
                    let outer_idx = tile / tiles;
                    let start = tile % tiles * 8;
                    for col in start..(start + 8).min(inner) {
                        let base = xoff + outer_idx * axis * inner + col;
                        // The mock uses a serial sum, like the block-per-slice mock.
                        let val = (0..axis)
                            .map(|a| {
                                let v = p2_load_f32(&xb, (base + a * inner) as usize, 0);
                                v * v
                            })
                            .sum();
                        p2_store_f32(&mut out, (outer_idx * inner + col) as usize, 0, val);
                    }
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_reduce_stage1_p2" => {
            // SAFETY: Matches `fire_cuda_reduce_stage1_p2` 8-arg ABI.
            let (
                Some(xp),
                Some(pp),
                Some(xoff),
                Some(slices),
                Some(axis),
                Some(chunks),
                Some(opc),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let ch = chunks as usize;
                let mut partials = vec![0u8; (slices as usize) * ch * 4];
                let stride = ch * 256;
                for slice in 0..slices as usize {
                    let base = (xoff as usize) + slice * (axis as usize);
                    for chunk in 0..ch {
                        let mut acc = 0.0f32;
                        let mut has = false;
                        for tid in 0..256usize {
                            let mut a = chunk * 256 + tid;
                            while a < axis as usize {
                                let v = p2_load_f32(&xb, base + a, dt);
                                let v = if opc == CudaReduceOp::SumSquares.code() {
                                    v * v
                                } else {
                                    v
                                };
                                acc = if !has {
                                    has = true;
                                    v
                                } else {
                                    red_combine(acc, v, opc)
                                };
                                a += stride;
                            }
                        }
                        p2_store_f32(&mut partials, slice * ch + chunk, 0, acc);
                    }
                }
                write_vram(pp, &partials);
            }
            true
        }
        _ => false,
    }
}
