//! Host-RAM mock CUDA evaluators for strided fill/copy/axpy, AdamW, GradScaler unscale,
//! fused residual-RMSNorm, MLP residual, scaled ReLU2, and sigmoid-gated add kernels.

use std::ffi::c_void;

use super::super::grad_scaler::{FireUnscaleBatch, UNSCALE_MULTI_MAX_BATCH};
use super::super::mock_math::{
    elem_bytes_for_float_code, load_float_elem, read_f32_le, store_float_elem, write_f32_le,
};
use super::{eval_broadcast2_coords, eval_strided1_coord, read_arg};
use crate::cuda::kernels_nanochat::{
    Broadcast2Meta, FireAdamwBatch, Strided1Meta, ADAMW_MULTI_MAX_BATCH,
};

/// # Safety
/// `params` must be non-null and match `name`'s CUDA `kernelParams` ABI.
pub(super) unsafe fn try_eval_attn_optim_fp8_kernel(
    name: &str,
    params: *mut *mut c_void,
    clone_vram: fn(u64) -> Option<Vec<u8>>,
    write_vram: fn(u64, &[u8]),
) -> bool {
    match name {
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
