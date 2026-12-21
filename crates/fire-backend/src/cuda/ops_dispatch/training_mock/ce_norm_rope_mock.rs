//! Host-RAM mock CUDA evaluators for broadcast, lerp, clamp, cross-entropy, RMSNorm,
//! unary backward, embedding, and RoPE kernels.

use std::ffi::c_void;

use super::super::mock_math::{
    binary_from_code, elem_bytes_for_float_code, load_float_elem, read_f32_le, store_float_elem,
    unary_from_code, write_f32_le,
};
use super::super::training_norm_embed::EMBED_DET_MAX_INDICES;
use super::{
    eval_broadcast2_coords, eval_broadcast3_coords, eval_unary_bwd_f32, lerp_f32_mock,
    nc_dt17_elem_bytes, nc_is_unsigned_int, nc_load_i64, nc_load_u64, nc_read_index,
    nc_read_u32_le, nc_read_u64_le, nc_store_i64, nc_store_u64, nc_write_u32_le, nc_write_u64_le,
    read_arg,
};
use crate::cpu::elementwise::apply_binary_f32;
use crate::cuda::kernels_nanochat::{Broadcast2Meta, Broadcast3Meta};
use crate::BinaryOp;

/// # Safety
/// `params` must be non-null and match `name`'s CUDA `kernelParams` ABI.
pub(super) unsafe fn try_eval_ce_norm_rope_kernel(
    name: &str,
    params: *mut *mut c_void,
    clone_vram: fn(u64) -> Option<Vec<u8>>,
    write_vram: fn(u64, &[u8]),
) -> bool {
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
        _ => false,
    }
}
