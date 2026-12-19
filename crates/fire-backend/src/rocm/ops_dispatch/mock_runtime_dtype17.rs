//! Host-RAM mock ROCm kernel simulation for 17-dtype cast, contiguous copy, integer,
//! bitwise, compare, reduce, where, and gather HIP kernels.

use std::ffi::c_void;

use fire_types::DType;

use super::mock_runtime::{clone_vram, read_arg, write_vram};
use crate::rocm::driver::HipDevicePtr;

/// Simulates 17-dtype HIP kernels in host-RAM mock VRAM.
///
/// # Safety
/// `params` must follow the exact HIP kernel parameter layout for `kernel_name`.
pub(super) unsafe fn simulate_dtype17_kernel(kernel_name: &str, params: *mut *mut c_void) {
    match kernel_name {
        "fire_hip_cast_dtype17_kernel" => {
            // SAFETY: `fire_hip_cast_dtype17_kernel` passes 9 typed args.
            let (
                Some(src_ptr),
                Some(dst_ptr),
                Some(meta_ptr),
                Some(src_off),
                Some(n),
                Some(rank),
                Some(is_contig),
                Some(src_dt_i32),
                Some(dst_dt_i32),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<i32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return;
            };
            let (Some(src_dt), Some(dst_dt)) = (
                u8::try_from(src_dt_i32).ok().and_then(DType::from_u8),
                u8::try_from(dst_dt_i32).ok().and_then(DType::from_u8),
            ) else {
                return;
            };
            if let Some(src) = clone_vram(src_ptr) {
                let meta = clone_vram(meta_ptr).unwrap_or_default();
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(dst_dt.byte_size())];
                for i in 0..n_u {
                    let pos = if is_contig != 0 {
                        (src_off as usize).saturating_add(i)
                    } else {
                        dt17_strided_offset(i, src_off as usize, &meta, rank as usize)
                    };
                    if src_dt.is_complex() {
                        let re = dt17_read_real_f64(&src, pos, src_dt);
                        let im = dt17_read_imag_f64(&src, pos, src_dt);
                        dt17_write_from_f64(&mut out, i, dst_dt, re, im);
                    } else if src_dt.is_floating_point() {
                        let v = dt17_read_real_f64(&src, pos, src_dt);
                        dt17_write_from_f64(&mut out, i, dst_dt, v, 0.0);
                    } else if matches!(src_dt, DType::U8 | DType::U16 | DType::U32 | DType::U64) {
                        let u = dt17_read_u64(&src, pos, src_dt);
                        dt17_write_from_u64(&mut out, i, dst_dt, u);
                    } else {
                        let s = dt17_read_i64(&src, pos, src_dt);
                        dt17_write_from_i64(&mut out, i, dst_dt, s);
                    }
                }
                write_vram(dst_ptr, &out);
            }
        }
        "fire_hip_contiguous_copy17_kernel" => {
            // SAFETY: `fire_hip_contiguous_copy17_kernel` passes 7 typed args.
            let (
                Some(src_ptr),
                Some(dst_ptr),
                Some(meta_ptr),
                Some(src_off),
                Some(n),
                Some(rank),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                )
            })
            else {
                return;
            };
            if let Some(src) = clone_vram(src_ptr) {
                let meta = clone_vram(meta_ptr).unwrap_or_default();
                let n_u = n as usize;
                let eb = elem_bytes as usize;
                let mut out = vec![0u8; n_u.saturating_mul(eb)];
                for i in 0..n_u {
                    let pos = dt17_strided_offset(i, src_off as usize, &meta, rank as usize);
                    let sb = pos.saturating_mul(eb);
                    let db = i.saturating_mul(eb);
                    if let (Some(ss), Some(ds)) = (src.get(sb..sb + eb), out.get_mut(db..db + eb)) {
                        ds.copy_from_slice(ss);
                    }
                }
                write_vram(dst_ptr, &out);
            }
        }
        "fire_hip_int_unary17_kernel" => {
            // SAFETY: `fire_hip_int_unary17_kernel` passes 6 typed args.
            let (Some(x_ptr), Some(out_ptr), Some(x_off), Some(n), Some(op), Some(dt_i32)) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u32>(params, 4),
                    read_arg::<i32>(params, 5),
                )
            }) else {
                return;
            };
            let Some(dt) = u8::try_from(dt_i32).ok().and_then(DType::from_u8) else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(dt.byte_size())];
                let is_u = matches!(dt, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                for i in 0..n_u {
                    let pos = (x_off as usize).saturating_add(i);
                    if is_u {
                        let u = dt17_read_u64(&x, pos, dt);
                        let r = match op {
                            0 => 0u64.wrapping_sub(u),
                            1 => u,
                            13 => u.wrapping_mul(u),
                            28 => u64::from(u > 0),
                            _ => u,
                        };
                        dt17_write_from_u64(&mut out, i, dt, r);
                    } else {
                        let s = dt17_read_i64(&x, pos, dt);
                        let r = match op {
                            0 => s.wrapping_neg(),
                            1 => s.wrapping_abs(),
                            8 => s.max(0),
                            13 => s.wrapping_mul(s),
                            28 => s.signum(),
                            _ => s,
                        };
                        dt17_write_from_i64(&mut out, i, dt, r);
                    }
                }
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_int_binary17_kernel" => {
            // SAFETY: `fire_hip_int_binary17_kernel` passes 8 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(op),
                Some(dt_i32),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            let Some(dt) = u8::try_from(dt_i32).ok().and_then(DType::from_u8) else {
                return;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(dt.byte_size())];
                let is_u = matches!(dt, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                for i in 0..n_u {
                    let pa = (a_off as usize).saturating_add(i);
                    let pb = (b_off as usize).saturating_add(i);
                    if is_u {
                        let av = dt17_read_u64(&a, pa, dt);
                        let bv = dt17_read_u64(&b, pb, dt);
                        let r = match op {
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
                            5 => av.min(bv),
                            _ => av,
                        };
                        dt17_write_from_u64(&mut out, i, dt, r);
                    } else {
                        let av = dt17_read_i64(&a, pa, dt);
                        let bv = dt17_read_i64(&b, pb, dt);
                        let r = match op {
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
                            5 => av.min(bv),
                            _ => av,
                        };
                        dt17_write_from_i64(&mut out, i, dt, r);
                    }
                }
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_int_bitwise17_kernel" => {
            // SAFETY: `fire_hip_int_bitwise17_kernel` passes 8 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(op),
                Some(dt_i32),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            let Some(dt) = u8::try_from(dt_i32).ok().and_then(DType::from_u8) else {
                return;
            };
            if let Some(a) = clone_vram(a_ptr) {
                let b = clone_vram(b_ptr);
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(dt.byte_size())];
                let bits = (dt.byte_size() * 8) as u64;
                let is_u = matches!(dt, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                for i in 0..n_u {
                    let pa = (a_off as usize).saturating_add(i);
                    let pb = (b_off as usize).saturating_add(i);
                    if dt == DType::Bool {
                        let av = a.get(pa).copied().unwrap_or(0) != 0;
                        let bv = b.as_ref().and_then(|bb| bb.get(pb).copied()).unwrap_or(0) != 0;
                        let r = match op {
                            0 => av & bv,
                            1 => av | bv,
                            2 => av ^ bv,
                            3 => !av,
                            _ => false,
                        };
                        if let Some(slot) = out.get_mut(i) {
                            *slot = u8::from(r);
                        }
                    } else if is_u {
                        let av = dt17_read_u64(&a, pa, dt);
                        let bv = b.as_ref().map_or(0, |bb| dt17_read_u64(bb, pb, dt));
                        let r = match op {
                            0 => av & bv,
                            1 => av | bv,
                            2 => av ^ bv,
                            3 => !av,
                            4 => {
                                if bv < bits {
                                    av.wrapping_shl(bv as u32)
                                } else {
                                    0
                                }
                            }
                            5 | 6 if bv < bits => av.wrapping_shr(bv as u32),
                            _ => 0,
                        };
                        dt17_write_from_u64(&mut out, i, dt, r);
                    } else {
                        let av = dt17_read_i64(&a, pa, dt);
                        let bv = b.as_ref().map_or(0, |bb| dt17_read_i64(bb, pb, dt));
                        let r = match op {
                            0 => av & bv,
                            1 => av | bv,
                            2 => av ^ bv,
                            3 => !av,
                            4 => {
                                if bv >= 0 && (bv as u64) < bits {
                                    (av as u64).wrapping_shl(bv as u32) as i64
                                } else {
                                    0
                                }
                            }
                            5 => {
                                if bv >= 0 && (bv as u64) < bits {
                                    av.wrapping_shr(bv as u32)
                                } else if av < 0 {
                                    -1
                                } else {
                                    0
                                }
                            }
                            6 if bv >= 0 && (bv as u64) < bits => {
                                let mask = if bits == 64 {
                                    u64::MAX
                                } else {
                                    (1u64 << bits) - 1
                                };
                                (((av as u64) & mask).wrapping_shr(bv as u32)) as i64
                            }
                            _ => 0,
                        };
                        dt17_write_from_i64(&mut out, i, dt, r);
                    }
                }
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_int_compare17_kernel" => {
            // SAFETY: `fire_hip_int_compare17_kernel` passes 8 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(cmp),
                Some(dt_i32),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            let Some(dt) = u8::try_from(dt_i32).ok().and_then(DType::from_u8) else {
                return;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u];
                let is_u = matches!(dt, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                for (i, slot) in out.iter_mut().enumerate() {
                    let pa = (a_off as usize).saturating_add(i);
                    let pb = (b_off as usize).saturating_add(i);
                    let res = if dt.is_floating_point() {
                        let av = dt17_read_real_f64(&a, pa, dt);
                        let bv = dt17_read_real_f64(&b, pb, dt);
                        match cmp {
                            0 => av == bv,
                            1 => av != bv,
                            2 => av < bv,
                            3 => av <= bv,
                            4 => av > bv,
                            _ => av >= bv,
                        }
                    } else if is_u {
                        let av = dt17_read_u64(&a, pa, dt);
                        let bv = dt17_read_u64(&b, pb, dt);
                        match cmp {
                            0 => av == bv,
                            1 => av != bv,
                            2 => av < bv,
                            3 => av <= bv,
                            4 => av > bv,
                            _ => av >= bv,
                        }
                    } else {
                        let av = dt17_read_i64(&a, pa, dt);
                        let bv = dt17_read_i64(&b, pb, dt);
                        match cmp {
                            0 => av == bv,
                            1 => av != bv,
                            2 => av < bv,
                            3 => av <= bv,
                            4 => av > bv,
                            _ => av >= bv,
                        }
                    };
                    *slot = u8::from(res);
                }
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_int_reduce17_kernel" => {
            // SAFETY: `fire_hip_int_reduce17_kernel` passes 9 typed args.
            let (
                Some(x_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(outer),
                Some(axis),
                Some(inner),
                Some(op),
                Some(in_dt_i32),
                Some(out_dt_i32),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return;
            };
            let (Some(in_dt), Some(out_dt)) = (
                u8::try_from(in_dt_i32).ok().and_then(DType::from_u8),
                u8::try_from(out_dt_i32).ok().and_then(DType::from_u8),
            ) else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let outer_u = outer as usize;
                let axis_u = axis as usize;
                let inner_u = inner as usize;
                let slices = outer_u.saturating_mul(inner_u);
                let mut out = vec![0u8; slices.saturating_mul(out_dt.byte_size())];
                let is_u = matches!(in_dt, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                for s in 0..slices {
                    let o = s / inner_u;
                    let inn = s % inner_u;
                    let base = (x_off as usize)
                        .saturating_add(o.saturating_mul(axis_u).saturating_mul(inner_u))
                        .saturating_add(inn);
                    if is_u {
                        let mut acc = if op == 1 { 1u64 } else { 0u64 };
                        for a in 0..axis_u {
                            let v = dt17_read_u64(&x, base + a * inner_u, in_dt);
                            match op {
                                0 => acc = acc.wrapping_add(v),
                                1 => acc = acc.wrapping_mul(v),
                                2 => {
                                    if a == 0 || v > acc {
                                        acc = v;
                                    }
                                }
                                _ => {
                                    if a == 0 || v < acc {
                                        acc = v;
                                    }
                                }
                            }
                        }
                        dt17_write_from_u64(&mut out, s, out_dt, acc);
                    } else {
                        let mut acc = if op == 1 { 1i64 } else { 0i64 };
                        for a in 0..axis_u {
                            let v = dt17_read_i64(&x, base + a * inner_u, in_dt);
                            match op {
                                0 => acc = acc.wrapping_add(v),
                                1 => acc = acc.wrapping_mul(v),
                                2 => {
                                    if a == 0 || v > acc {
                                        acc = v;
                                    }
                                }
                                _ => {
                                    if a == 0 || v < acc {
                                        acc = v;
                                    }
                                }
                            }
                        }
                        dt17_write_from_i64(&mut out, s, out_dt, acc);
                    }
                }
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_where17_kernel" => {
            // SAFETY: `fire_hip_where17_kernel` passes 9 typed args.
            let (
                Some(c_ptr),
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(c_off),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<HipDevicePtr>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u32>(params, 8),
                )
            })
            else {
                return;
            };
            if let (Some(c), Some(a), Some(b)) =
                (clone_vram(c_ptr), clone_vram(a_ptr), clone_vram(b_ptr))
            {
                let n_u = n as usize;
                let eb = elem_bytes as usize;
                let mut out = vec![0u8; n_u.saturating_mul(eb)];
                for i in 0..n_u {
                    let take_a = c
                        .get((c_off as usize).saturating_add(i))
                        .copied()
                        .unwrap_or(0)
                        != 0;
                    let (src, soff) = if take_a {
                        (&a, (a_off as usize).saturating_add(i))
                    } else {
                        (&b, (b_off as usize).saturating_add(i))
                    };
                    let sb = soff.saturating_mul(eb);
                    let db = i.saturating_mul(eb);
                    if let (Some(ss), Some(ds)) = (src.get(sb..sb + eb), out.get_mut(db..db + eb)) {
                        ds.copy_from_slice(ss);
                    }
                }
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_gather17_kernel" => {
            // SAFETY: `fire_hip_gather17_kernel` passes 12 typed args.
            let (
                Some(x_ptr),
                Some(i_ptr),
                Some(out_ptr),
                Some(err_ptr),
                Some(x_off),
                Some(i_off),
                Some(outer),
                Some(src_dim),
                Some(idx_dim),
                Some(inner),
                Some(idx_is_i64),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<HipDevicePtr>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<i32>(params, 10),
                    read_arg::<u32>(params, 11),
                )
            })
            else {
                return;
            };
            if let (Some(x), Some(idxs)) = (clone_vram(x_ptr), clone_vram(i_ptr)) {
                let outer_u = outer as usize;
                let src_d = src_dim as usize;
                let idx_d = idx_dim as usize;
                let inner_u = inner as usize;
                let eb = elem_bytes as usize;
                let total = outer_u.saturating_mul(idx_d).saturating_mul(inner_u);
                let mut out = vec![0u8; total.saturating_mul(eb)];
                let mut oob = 0u32;
                let idx_dt = if idx_is_i64 != 0 {
                    DType::I64
                } else {
                    DType::I32
                };
                for gid in 0..total {
                    let inn = gid % inner_u;
                    let o = (gid / inner_u) / idx_d;
                    let raw_idx =
                        dt17_read_i64(&idxs, (i_off as usize).saturating_add(gid), idx_dt);
                    if raw_idx < 0 || (raw_idx as usize) >= src_d {
                        oob = 1;
                        continue;
                    }
                    let src_elem = (x_off as usize)
                        .saturating_add((o * src_d + raw_idx as usize) * inner_u + inn);
                    let sb = src_elem.saturating_mul(eb);
                    let db = gid.saturating_mul(eb);
                    if let (Some(ss), Some(ds)) = (x.get(sb..sb + eb), out.get_mut(db..db + eb)) {
                        ds.copy_from_slice(ss);
                    }
                }
                write_vram(out_ptr, &out);
                write_vram(err_ptr, &oob.to_le_bytes());
            }
        }
        _ => {}
    }
}

fn dt17_strided_offset(flat: usize, base_offset: usize, meta: &[u8], rank: usize) -> usize {
    let mut pos = base_offset;
    let mut rem = flat;
    for d in (0..rank).rev() {
        let dim_b = d.saturating_mul(8);
        let str_b = (rank.saturating_add(d)).saturating_mul(8);
        let dim = meta.get(dim_b..dim_b + 8).map_or(1usize, |s| {
            u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as usize
        });
        let stride = meta.get(str_b..str_b + 8).map_or(0usize, |s| {
            u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as usize
        });
        if dim > 0 {
            let coord = rem % dim;
            rem /= dim;
            pos = pos.saturating_add(coord.saturating_mul(stride));
        }
    }
    pos
}

fn dt17_read_real_f64(bytes: &[u8], idx: usize, dt: DType) -> f64 {
    let es = dt.byte_size();
    let s = idx.saturating_mul(es);
    let Some(sl) = bytes.get(s..s + es) else {
        return 0.0;
    };
    match dt {
        DType::F32 => f64::from(f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
        DType::F16 => f64::from(DType::f16_bits_to_f32(u16::from_le_bytes([sl[0], sl[1]]))),
        DType::BF16 => f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes([sl[0], sl[1]]))),
        DType::I32 => f64::from(i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
        DType::I8 => f64::from(sl[0] as i8),
        DType::U8 => f64::from(sl[0]),
        DType::Bool => {
            if sl[0] != 0 {
                1.0
            } else {
                0.0
            }
        }
        DType::I64 => {
            i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]) as f64
        }
        DType::F64 => f64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]),
        DType::F8E4M3Fn => f64::from(DType::f8e4m3fn_bits_to_f32(sl[0])),
        DType::F8E5M2 => f64::from(DType::f8e5m2_bits_to_f32(sl[0])),
        DType::Complex64 => f64::from(f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
        DType::Complex128 => {
            f64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
        }
        DType::I16 => f64::from(i16::from_le_bytes([sl[0], sl[1]])),
        DType::U16 => f64::from(u16::from_le_bytes([sl[0], sl[1]])),
        DType::U32 => f64::from(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
        DType::U64 => {
            u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]) as f64
        }
    }
}

fn dt17_read_imag_f64(bytes: &[u8], idx: usize, dt: DType) -> f64 {
    let es = dt.byte_size();
    let s = idx.saturating_mul(es);
    let Some(sl) = bytes.get(s..s + es) else {
        return 0.0;
    };
    match dt {
        DType::Complex64 => f64::from(f32::from_le_bytes([sl[4], sl[5], sl[6], sl[7]])),
        DType::Complex128 => {
            f64::from_le_bytes([sl[8], sl[9], sl[10], sl[11], sl[12], sl[13], sl[14], sl[15]])
        }
        _ => 0.0,
    }
}

fn dt17_read_i64(bytes: &[u8], idx: usize, dt: DType) -> i64 {
    let es = dt.byte_size();
    let s = idx.saturating_mul(es);
    let Some(sl) = bytes.get(s..s + es) else {
        return 0;
    };
    match dt {
        DType::I32 => i64::from(i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
        DType::I8 => i64::from(sl[0] as i8),
        DType::U8 => i64::from(sl[0]),
        DType::Bool => i64::from(sl[0] != 0),
        DType::I64 => i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]),
        DType::I16 => i64::from(i16::from_le_bytes([sl[0], sl[1]])),
        DType::U16 => i64::from(u16::from_le_bytes([sl[0], sl[1]])),
        DType::U32 => i64::from(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
        DType::U64 => {
            u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]) as i64
        }
        _ => dt17_read_real_f64(bytes, idx, dt) as i64,
    }
}

fn dt17_read_u64(bytes: &[u8], idx: usize, dt: DType) -> u64 {
    let es = dt.byte_size();
    let s = idx.saturating_mul(es);
    let Some(sl) = bytes.get(s..s + es) else {
        return 0;
    };
    match dt {
        DType::U8 => u64::from(sl[0]),
        DType::Bool => u64::from(sl[0] != 0),
        DType::U16 => u64::from(u16::from_le_bytes([sl[0], sl[1]])),
        DType::U32 => u64::from(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
        DType::U64 => u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]),
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => dt17_read_i64(bytes, idx, dt) as u64,
        _ => dt17_read_real_f64(bytes, idx, dt) as u64,
    }
}

fn dt17_write_from_f64(bytes: &mut [u8], idx: usize, dt: DType, re: f64, im: f64) {
    let es = dt.byte_size();
    let s = idx.saturating_mul(es);
    let Some(sl) = bytes.get_mut(s..s + es) else {
        return;
    };
    match dt {
        DType::F32 => sl.copy_from_slice(&(re as f32).to_le_bytes()),
        DType::F16 => sl.copy_from_slice(&DType::f32_to_f16_bits(re as f32).to_le_bytes()),
        DType::BF16 => sl.copy_from_slice(&DType::f32_to_bf16_bits(re as f32).to_le_bytes()),
        DType::I32 => sl.copy_from_slice(&(re as i32).to_le_bytes()),
        DType::I8 => sl[0] = (re as i8) as u8,
        DType::U8 => sl[0] = re as u8,
        DType::Bool => sl[0] = u8::from(re != 0.0 || im != 0.0),
        DType::I64 => sl.copy_from_slice(&(re as i64).to_le_bytes()),
        DType::F64 => sl.copy_from_slice(&re.to_le_bytes()),
        DType::F8E4M3Fn => sl[0] = DType::f32_to_f8e4m3fn_bits(re as f32),
        DType::F8E5M2 => sl[0] = DType::f32_to_f8e5m2_bits(re as f32),
        DType::Complex64 => {
            sl[0..4].copy_from_slice(&(re as f32).to_le_bytes());
            sl[4..8].copy_from_slice(&(im as f32).to_le_bytes());
        }
        DType::Complex128 => {
            sl[0..8].copy_from_slice(&re.to_le_bytes());
            sl[8..16].copy_from_slice(&im.to_le_bytes());
        }
        DType::I16 => sl.copy_from_slice(&(re as i16).to_le_bytes()),
        DType::U16 => sl.copy_from_slice(&(re as u16).to_le_bytes()),
        DType::U32 => sl.copy_from_slice(&(re as u32).to_le_bytes()),
        DType::U64 => sl.copy_from_slice(&(re as u64).to_le_bytes()),
    }
}

fn dt17_write_from_i64(bytes: &mut [u8], idx: usize, dt: DType, v: i64) {
    let es = dt.byte_size();
    let s = idx.saturating_mul(es);
    let Some(sl) = bytes.get_mut(s..s + es) else {
        return;
    };
    match dt {
        DType::F32 => sl.copy_from_slice(&(v as f32).to_le_bytes()),
        DType::F16 => sl.copy_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes()),
        DType::BF16 => sl.copy_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes()),
        DType::I32 => sl.copy_from_slice(&(v as i32).to_le_bytes()),
        DType::I8 => sl[0] = (v as i8) as u8,
        DType::U8 => sl[0] = v as u8,
        DType::Bool => sl[0] = u8::from(v != 0),
        DType::I64 => sl.copy_from_slice(&v.to_le_bytes()),
        DType::F64 => sl.copy_from_slice(&(v as f64).to_le_bytes()),
        DType::F8E4M3Fn => sl[0] = DType::f32_to_f8e4m3fn_bits(v as f32),
        DType::F8E5M2 => sl[0] = DType::f32_to_f8e5m2_bits(v as f32),
        DType::Complex64 => {
            sl[0..4].copy_from_slice(&(v as f32).to_le_bytes());
            sl[4..8].copy_from_slice(&0.0f32.to_le_bytes());
        }
        DType::Complex128 => {
            sl[0..8].copy_from_slice(&(v as f64).to_le_bytes());
            sl[8..16].copy_from_slice(&0.0f64.to_le_bytes());
        }
        DType::I16 => sl.copy_from_slice(&(v as i16).to_le_bytes()),
        DType::U16 => sl.copy_from_slice(&(v as u16).to_le_bytes()),
        DType::U32 => sl.copy_from_slice(&(v as u32).to_le_bytes()),
        DType::U64 => sl.copy_from_slice(&(v as u64).to_le_bytes()),
    }
}

fn dt17_write_from_u64(bytes: &mut [u8], idx: usize, dt: DType, v: u64) {
    let es = dt.byte_size();
    let s = idx.saturating_mul(es);
    let Some(sl) = bytes.get_mut(s..s + es) else {
        return;
    };
    match dt {
        DType::F32 => sl.copy_from_slice(&(v as f32).to_le_bytes()),
        DType::F16 => sl.copy_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes()),
        DType::BF16 => sl.copy_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes()),
        DType::I32 => sl.copy_from_slice(&(v as i32).to_le_bytes()),
        DType::I8 => sl[0] = (v as i8) as u8,
        DType::U8 => sl[0] = v as u8,
        DType::Bool => sl[0] = u8::from(v != 0),
        DType::I64 => sl.copy_from_slice(&(v as i64).to_le_bytes()),
        DType::F64 => sl.copy_from_slice(&(v as f64).to_le_bytes()),
        DType::F8E4M3Fn => sl[0] = DType::f32_to_f8e4m3fn_bits(v as f32),
        DType::F8E5M2 => sl[0] = DType::f32_to_f8e5m2_bits(v as f32),
        DType::Complex64 => {
            sl[0..4].copy_from_slice(&(v as f32).to_le_bytes());
            sl[4..8].copy_from_slice(&0.0f32.to_le_bytes());
        }
        DType::Complex128 => {
            sl[0..8].copy_from_slice(&(v as f64).to_le_bytes());
            sl[8..16].copy_from_slice(&0.0f64.to_le_bytes());
        }
        DType::I16 => sl.copy_from_slice(&(v as i16).to_le_bytes()),
        DType::U16 => sl.copy_from_slice(&(v as u16).to_le_bytes()),
        DType::U32 => sl.copy_from_slice(&(v as u32).to_le_bytes()),
        DType::U64 => sl.copy_from_slice(&v.to_le_bytes()),
    }
}
