//! Host-RAM mock CUDA kernel evaluators for fused softcap15 cross-entropy, fast Muon
//! optimizer kernels, and tiled FP8 `fire_cuda_scaled_mm` fallback.

use std::ffi::c_void;

use fire_types::DType;

use super::mock_math::{
    elem_bytes_for_float_code, load_float_elem, read_f32_le, store_float_elem, write_f32_le,
};
use super::mock_runtime::{
    clone_vram, read_arg, read_vram_at, read_vram_slice, write_vram, write_vram_at,
};

#[inline]
fn read_target_i64(buf: &[u8], idx: usize, is_i64: bool) -> i64 {
    if is_i64 {
        let s = idx.saturating_mul(8);
        buf.get(s..s + 8).map_or(-1, |b| {
            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        })
    } else {
        let s = idx.saturating_mul(4);
        buf.get(s..s + 4).map_or(-1, |b| {
            i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        })
    }
}

#[inline]
fn read_u64_le(buf: &[u8], idx: usize) -> u64 {
    let s = idx.saturating_mul(8);
    buf.get(s..s + 8).map_or(0, |b| {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    })
}

#[inline]
fn write_u32_le(buf: &mut [u8], idx: usize, val: u32) {
    let s = idx.saturating_mul(4);
    if let Some(dst) = buf.get_mut(s..s + 4) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[inline]
fn write_u16_le(buf: &mut [u8], idx: usize, val: u16) {
    let s = idx.saturating_mul(2);
    if let Some(dst) = buf.get_mut(s..s + 2) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[inline]
fn pack_f32_to_16(val: f32, is_bf16: bool) -> u16 {
    if is_bf16 {
        DType::f32_to_bf16_bits(val)
    } else {
        DType::f32_to_f16_bits(val)
    }
}

/// Evaluates performance-v5 CUDA kernels (`softcap15`, `muon_fast`, `scaled_mm`) inside mock VRAM.
///
/// # Safety
/// `params` must match the parameter ABI launched for `kernel_name`.
pub(super) unsafe fn try_eval_mock_perf_kernel(
    kernel_name: &str,
    grid: [u32; 3],
    params: *mut *mut c_void,
) -> bool {
    match kernel_name {
        "fire_softcap15" => {
            // SAFETY: Matches `CudaContext::run_softcap15` 7-arg ABI.
            let (Some(xp), Some(gp), Some(yp), Some(xo), Some(go), Some(n), Some(dt)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<i32>(params, 6),
                )
            }) else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let n_u = n as usize;
                let xo_u = xo as usize;
                if gp != 0 {
                    if let Some(gb) = clone_vram(gp) {
                        let go_u = go as usize;
                        let mut out = vec![0u8; n_u.saturating_mul(2)];
                        for i in 0..n_u {
                            let y = (load_float_elem(&xb, xo_u + i, dt) / 15.0f32).tanh();
                            let dy = 1.0f32 - y * y;
                            let g = ((read_f32_le(&gb, go_u + i) * 15.0f32) * dy) / 15.0f32;
                            store_float_elem(&mut out, i, dt, g);
                        }
                        write_vram(yp, &out);
                    }
                } else {
                    let mut out = vec![0u8; n_u.saturating_mul(4)];
                    for i in 0..n_u {
                        let y = (load_float_elem(&xb, xo_u + i, dt) / 15.0f32).tanh();
                        write_f32_le(&mut out, i, y * 15.0f32);
                    }
                    write_vram(yp, &out);
                }
            }
            true
        }
        "fire_cuda_softcap15_ce_fwd" => {
            // SAFETY: Matches `CudaContext::run_softcap15_ce_forward` 14-arg ABI.
            let (
                Some(l_ptr),
                Some(t_ptr),
                Some(rl_ptr),
                Some(rv_ptr),
                Some(lse_ptr),
                Some(vc_ptr),
                Some(l_off),
                Some(t_off),
                Some(rows),
                Some(vocab),
                Some(ign),
                Some(smooth),
                Some(is_i64),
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
                    read_arg::<i64>(params, 10),
                    read_arg::<f32>(params, 11),
                    read_arg::<i32>(params, 12),
                    read_arg::<i32>(params, 13),
                )
            })
            else {
                return true;
            };
            if let (Some(lb), Some(tb)) = (clone_vram(l_ptr), clone_vram(t_ptr)) {
                let rows_u = rows as usize;
                let vocab_u = vocab as usize;
                let l_off_u = l_off as usize;
                let t_off_u = t_off as usize;
                let qnan = f32::from_bits(0x7FC0_0000);
                let mut rl = vec![0u8; rows_u * 4];
                let mut rv = vec![0u8; rows_u * 4];
                let mut lse_out = vec![0u8; rows_u * 4];
                let mut valid_total = 0u64;

                for r in 0..rows_u {
                    let target = read_target_i64(&tb, t_off_u + r, is_i64 != 0);
                    if target == ign {
                        write_f32_le(&mut rl, r, 0.0);
                        write_u32_le(&mut rv, r, 0);
                        write_f32_le(&mut lse_out, r, 0.0);
                        continue;
                    }
                    if target < 0 || (target as u64) >= vocab {
                        write_f32_le(&mut rl, r, qnan);
                        write_u32_le(&mut rv, r, 1);
                        write_f32_le(&mut lse_out, r, qnan);
                        continue;
                    }

                    let row_base = l_off_u + r * vocab_u;
                    let mut m = f32::NEG_INFINITY;
                    let mut d = 0.0f32;
                    let mut sum_z = 0.0f32;
                    for c in 0..vocab_u {
                        let z = (load_float_elem(&lb, row_base + c, dt) / 15.0f32).tanh() * 15.0f32;
                        sum_z += z;
                        if m.is_nan() {
                            continue;
                        }
                        if z.is_nan() {
                            m = qnan;
                            d = qnan;
                        } else if z > m {
                            d = if d == 0.0 {
                                1.0
                            } else {
                                d * (m - z).exp() + 1.0
                            };
                            m = z;
                        } else {
                            d += (z - m).exp();
                        }
                    }
                    let lse = if m.is_nan() || d.is_nan() {
                        qnan
                    } else {
                        m + d.ln()
                    };
                    write_f32_le(&mut lse_out, r, lse);
                    let tz = (load_float_elem(&lb, row_base + (target as usize), dt) / 15.0f32)
                        .tanh()
                        * 15.0f32;
                    let nll = if smooth < 1.0 {
                        (1.0 - smooth) * (lse - tz)
                    } else {
                        0.0
                    };
                    let sm_part = if smooth > 0.0 {
                        smooth * (lse - sum_z / (vocab_u as f32))
                    } else {
                        0.0
                    };
                    write_f32_le(&mut rl, r, nll + sm_part);
                    write_u32_le(&mut rv, r, 1);
                    valid_total += 1;
                }

                write_vram(rl_ptr, &rl);
                write_vram(rv_ptr, &rv);
                write_vram(lse_ptr, &lse_out);
                if vc_ptr != 0 {
                    let prev = clone_vram(vc_ptr).map_or(0u64, |b| read_u64_le(&b, 0));
                    write_vram(vc_ptr, &prev.wrapping_add(valid_total).to_le_bytes());
                }
            }
            true
        }
        "fire_cuda_softcap15_ce_bwd_lse" => {
            // SAFETY: Matches `CudaContext::run_softcap15_ce_backward_lse` 19-arg ABI.
            let (
                Some(go_ptr),
                Some(l_ptr),
                Some(t_ptr),
                Some(lse_ptr),
                Some(vc_ptr),
                Some(gl_ptr),
                Some(go_off),
                Some(l_off),
                Some(t_off),
                Some(lse_off),
                Some(vc_off),
                Some(rows),
                Some(vocab),
                Some(ign),
                Some(smooth),
                Some(ext_scale),
                Some(rmode),
                Some(is_i64),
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
                    read_arg::<u64>(params, 11),
                    read_arg::<u64>(params, 12),
                    read_arg::<i64>(params, 13),
                    read_arg::<f32>(params, 14),
                    read_arg::<f32>(params, 15),
                    read_arg::<u32>(params, 16),
                    read_arg::<i32>(params, 17),
                    read_arg::<i32>(params, 18),
                )
            })
            else {
                return true;
            };
            if let (Some(gob), Some(lb), Some(tb), Some(lseb)) = (
                clone_vram(go_ptr),
                clone_vram(l_ptr),
                clone_vram(t_ptr),
                clone_vram(lse_ptr),
            ) {
                let vc = if rmode == 1 && vc_ptr != 0 {
                    clone_vram(vc_ptr).map_or(0u64, |b| read_u64_le(&b, vc_off as usize))
                } else {
                    1u64
                };
                let rows_u = rows as usize;
                let vocab_u = vocab as usize;
                let go_off_u = go_off as usize;
                let l_off_u = l_off as usize;
                let t_off_u = t_off as usize;
                let lse_off_u = lse_off as usize;
                let smooth_term = smooth / (vocab_u as f32);
                let target_w = 1.0f32 - smooth;
                let mut out = vec![0u8; rows_u * vocab_u * 2];

                for r in 0..rows_u {
                    let target = read_target_i64(&tb, t_off_u + r, is_i64 != 0);
                    if target == ign
                        || target < 0
                        || (target as u64) >= vocab
                        || (rmode == 1 && vc == 0)
                    {
                        continue;
                    }
                    let row_lse = read_f32_le(&lseb, lse_off_u + r);
                    let go = if rmode == 0 {
                        read_f32_le(&gob, go_off_u + r)
                    } else {
                        read_f32_le(&gob, go_off_u)
                    };
                    let row_scale = if rmode == 1 {
                        (go / (vc as f32)) * ext_scale
                    } else {
                        go * ext_scale
                    };
                    let target_u = target as usize;
                    let in_base = l_off_u + r * vocab_u;
                    let out_base = r * vocab_u;
                    for c in 0..vocab_u {
                        let x = load_float_elem(&lb, in_base + c, dt);
                        let y = (x / 15.0f32).tanh();
                        let z = y * 15.0f32;
                        let p = (z - row_lse).exp();
                        let q = if c == target_u { target_w } else { 0.0 } + smooth_term;
                        let g_ce = row_scale * (p - q);
                        let dy = 1.0f32 - y * y;
                        let g = ((g_ce * 15.0f32) * dy) / 15.0f32;
                        store_float_elem(&mut out, out_base + c, dt, g);
                    }
                }
                write_vram(gl_ptr, &out);
            }
            true
        }
        "fire_cuda_softcap15_ce_ext_bwd" => {
            // SAFETY: Matches `CudaContext::run_softcap15_ce_ext_backward_scaled` 16-arg ABI.
            let (
                Some(go_ptr),
                Some(l_ptr),
                Some(t_ptr),
                Some(vc_ptr),
                Some(gl_ptr),
                Some(go_off),
                Some(l_off),
                Some(t_off),
                Some(rows),
                Some(vocab),
                Some(ign),
                Some(smooth),
                Some(ext_scale),
                Some(rmode),
                Some(is_i64),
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
                    read_arg::<i64>(params, 10),
                    read_arg::<f32>(params, 11),
                    read_arg::<f32>(params, 12),
                    read_arg::<u32>(params, 13),
                    read_arg::<i32>(params, 14),
                    read_arg::<i32>(params, 15),
                )
            })
            else {
                return true;
            };
            if let (Some(gob), Some(lb), Some(tb)) =
                (clone_vram(go_ptr), clone_vram(l_ptr), clone_vram(t_ptr))
            {
                let vc = if rmode == 1 && vc_ptr != 0 {
                    clone_vram(vc_ptr).map_or(0u64, |b| read_u64_le(&b, 0))
                } else {
                    1u64
                };
                let rows_u = rows as usize;
                let vocab_u = vocab as usize;
                let smooth_w = smooth / (vocab_u as f32);
                let target_w = 1.0f32 - smooth;
                let mut out = vec![0u8; rows_u * vocab_u * 2];
                for r in 0..rows_u {
                    let target = read_target_i64(&tb, (t_off as usize) + r, is_i64 != 0);
                    if target == ign
                        || target < 0
                        || (target as u64) >= vocab
                        || (rmode == 1 && vc == 0)
                    {
                        continue;
                    }
                    let in_base = (l_off as usize) + r * vocab_u;
                    let mut row_max = f32::NEG_INFINITY;
                    for c in 0..vocab_u {
                        let z = (load_float_elem(&lb, in_base + c, dt) / 15.0f32).tanh() * 15.0f32;
                        if z.is_nan() || row_max.is_nan() {
                            row_max = f32::NAN;
                        } else if z > row_max {
                            row_max = z;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for c in 0..vocab_u {
                        let z = (load_float_elem(&lb, in_base + c, dt) / 15.0f32).tanh() * 15.0f32;
                        sum_exp += (z - row_max).exp();
                    }
                    let go = if rmode == 0 {
                        read_f32_le(&gob, (go_off as usize) + r)
                    } else {
                        read_f32_le(&gob, go_off as usize)
                    };
                    let row_scale = if rmode == 1 {
                        (go / (vc as f32)) * ext_scale
                    } else {
                        go * ext_scale
                    };
                    let inv_sum = 1.0f32 / sum_exp;
                    let target_u = target as usize;
                    for c in 0..vocab_u {
                        let y = (load_float_elem(&lb, in_base + c, dt) / 15.0f32).tanh();
                        let z = y * 15.0f32;
                        let p = (z - row_max).exp() * inv_sum;
                        let q = if c == target_u {
                            smooth_w + target_w
                        } else {
                            smooth_w
                        };
                        let g_ce = row_scale * (p - q);
                        let dy = 1.0f32 - y * y;
                        let g = ((g_ce * 15.0f32) * dy) / 15.0f32;
                        store_float_elem(&mut out, r * vocab_u + c, dt, g);
                    }
                }
                write_vram(gl_ptr, &out);
            }
            true
        }
        "fire_cuda_scaled_mm" => {
            // SAFETY: Matches `CudaContext::launch_fire_cuda_scaled_mm` 21-arg ABI.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(bias_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(a_s0),
                Some(a_s1),
                Some(b_off),
                Some(b_s0),
                Some(b_s1),
                Some(bias_off),
                Some(m),
                Some(k),
                Some(n),
                Some(scale_a),
                Some(scale_b),
                Some(a_dt),
                Some(b_dt),
                Some(bias_dt),
                Some(out_dt),
                Some(has_bias),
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
                    read_arg::<u32>(params, 11),
                    read_arg::<u32>(params, 12),
                    read_arg::<u32>(params, 13),
                    read_arg::<f32>(params, 14),
                    read_arg::<f32>(params, 15),
                    read_arg::<i32>(params, 16),
                    read_arg::<i32>(params, 17),
                    read_arg::<i32>(params, 18),
                    read_arg::<i32>(params, 19),
                    read_arg::<i32>(params, 20),
                )
            })
            else {
                return true;
            };
            let (m_u, k_u, n_u) = (m as usize, k as usize, n as usize);
            let ab = if k_u > 0 {
                read_vram_at(a_ptr)
            } else {
                Some(Vec::new())
            };
            let bb = if k_u > 0 {
                read_vram_at(b_ptr)
            } else {
                Some(Vec::new())
            };
            let bias_b = if has_bias != 0 {
                read_vram_at(bias_ptr)
            } else {
                None
            };
            if let (Some(a_bytes), Some(b_bytes)) = (ab, bb) {
                let eb = elem_bytes_for_float_code(out_dt);
                let mut out = vec![0u8; m_u.saturating_mul(n_u).saturating_mul(eb)];
                let scale = scale_a * scale_b;
                for r in 0..m_u {
                    for c in 0..n_u {
                        let mut acc = 0.0f32;
                        for p in 0..k_u {
                            let ai = (a_off as usize) + r * (a_s0 as usize) + p * (a_s1 as usize);
                            let bi = (b_off as usize) + p * (b_s0 as usize) + c * (b_s1 as usize);
                            acc += load_float_elem(&a_bytes, ai, a_dt)
                                * load_float_elem(&b_bytes, bi, b_dt);
                        }
                        let mut val = acc * scale;
                        if let Some(ref bbuf) = bias_b {
                            val += load_float_elem(bbuf, (bias_off as usize) + c, bias_dt);
                        }
                        store_float_elem(&mut out, r * n_u + c, out_dt, val);
                    }
                }
                write_vram_at(out_ptr, &out);
            }
            true
        }
        "fire_cuda_muon_nesterov" => {
            // SAFETY: Matches `fire_cuda_muon_nesterov` 8-arg ABI with by-value `[u64; 64]`.
            let (
                Some(grads),
                Some(mom_ptr),
                Some(x_ptr),
                Some(sums_ptr),
                Some(rows),
                Some(cols),
                Some(mu),
                Some(grad_scale),
            ) = (unsafe {
                (
                    read_arg::<[u64; 64]>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<i32>(params, 4),
                    read_arg::<i32>(params, 5),
                    read_arg::<f32>(params, 6),
                    read_arg::<f32>(params, 7),
                )
            })
            else {
                return true;
            };
            let (rows_u, cols_u) = (rows as usize, cols as usize);
            let total_rows = grid[0] as usize;
            if rows_u == 0 || cols_u == 0 || !total_rows.is_multiple_of(rows_u) {
                return true;
            }
            let batch = total_rows / rows_u;
            let total_elems = total_rows * cols_u;
            let mat_bytes = rows_u * cols_u * 4;
            let Some(mut mom) = read_vram_slice(mom_ptr, total_elems * 4) else {
                return true;
            };
            let mut x_out = vec![0u8; total_elems * 4];
            let mut sums_out = vec![0u8; total_rows * 4];
            for (b, &g_ptr) in grads.iter().take(batch).enumerate() {
                let Some(gb) = read_vram_slice(g_ptr, mat_bytes) else {
                    return true;
                };
                for r in 0..rows_u {
                    let row = b * rows_u + r;
                    let mut s = 0.0f32;
                    for j in 0..cols_u {
                        let raw = read_f32_le(&gb, r * cols_u + j);
                        let g = if grad_scale == 1.0 {
                            raw
                        } else {
                            raw * grad_scale
                        };
                        let idx = row * cols_u + j;
                        let m_prev = read_f32_le(&mom, idx);
                        let m = m_prev + (1.0 - mu) * (g - m_prev);
                        write_f32_le(&mut mom, idx, m);
                        let xi = m - (1.0 - mu) * (m - g);
                        write_f32_le(&mut x_out, idx, xi);
                        s += xi * xi;
                    }
                    write_f32_le(&mut sums_out, row, s);
                }
            }
            write_vram_at(mom_ptr, &mom);
            write_vram_at(x_ptr, &x_out);
            write_vram_at(sums_ptr, &sums_out);
            true
        }
        "fire_cuda_muon_prep_scales" => {
            // SAFETY: Matches `fire_cuda_muon_prep_scales` 3-arg ABI.
            let (Some(sums_ptr), Some(norms_ptr), Some(rows)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<i32>(params, 2),
                )
            }) else {
                return true;
            };
            let batch = grid[0] as usize;
            let rows_u = rows as usize;
            let sums_bytes = batch * rows_u * 4;
            let Some(mut sums) = read_vram_slice(sums_ptr, sums_bytes) else {
                return true;
            };
            let mut norms = vec![0u8; batch * 4];
            for b in 0..batch {
                let base = b * rows_u;
                let tot: f32 = (0..rows_u).map(|r| read_f32_le(&sums, base + r)).sum();
                let target = tot.sqrt() / (rows_u as f32).sqrt();
                let mut eq_tot = 0.0f32;
                for r in 0..rows_u {
                    let sr = read_f32_le(&sums, base + r);
                    let rms_r = sr.sqrt();
                    let eq = target / rms_r.max(1e-6_f32);
                    write_f32_le(&mut sums, base + r, eq);
                    let eq_rms = eq * rms_r;
                    eq_tot += eq_rms * eq_rms;
                }
                write_f32_le(&mut norms, b, eq_tot.sqrt() * 1.01 + 1e-6);
            }
            write_vram_at(sums_ptr, &sums);
            write_vram_at(norms_ptr, &norms);
            true
        }
        "fire_cuda_muon_eq_norm_pack" => {
            // SAFETY: Matches `fire_cuda_muon_eq_norm_pack` 7-arg ABI.
            let (
                Some(x_ptr),
                Some(sums_ptr),
                Some(norms_ptr),
                Some(sx_ptr),
                Some(rows),
                Some(cols),
                Some(is_bf16),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<i32>(params, 4),
                    read_arg::<i32>(params, 5),
                    read_arg::<i32>(params, 6),
                )
            })
            else {
                return true;
            };
            let (rows_u, cols_u) = (rows as usize, cols as usize);
            let cols4 = cols_u >> 2;
            let n4 = (grid[0] as usize) * 256;
            let n = n4 * 4;
            if rows_u == 0 || cols4 == 0 {
                return true;
            }
            let total_rows = n4 / cols4;
            let batch = total_rows / rows_u;
            let (Some(mut x), Some(sums), Some(norms)) = (
                read_vram_slice(x_ptr, n * 4),
                read_vram_slice(sums_ptr, total_rows * 4),
                read_vram_slice(norms_ptr, batch * 4),
            ) else {
                return true;
            };
            let mut sx = (sx_ptr != 0).then(|| vec![0u8; n * 2]);
            let bf16 = is_bf16 != 0;
            for i4 in 0..n4 {
                let row = i4 / cols4;
                let b = row / rows_u;
                let eq = read_f32_le(&sums, row);
                let denom = read_f32_le(&norms, b);
                for k in 0..4 {
                    let idx = i4 * 4 + k;
                    let v = (read_f32_le(&x, idx) * eq) / denom;
                    write_f32_le(&mut x, idx, v);
                    if let Some(ref mut sxb) = sx {
                        write_u16_le(sxb, idx, pack_f32_to_16(v, bf16));
                    }
                }
            }
            write_vram_at(x_ptr, &x);
            if let Some(sxb) = sx {
                write_vram_at(sx_ptr, &sxb);
            }
            true
        }
        "fire_cuda_muon_pack_16" => {
            // SAFETY: Matches `fire_cuda_muon_pack_16` 4-arg ABI.
            let (Some(src_ptr), Some(dst_ptr), Some(n4), Some(is_bf16)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<i32>(params, 2),
                    read_arg::<i32>(params, 3),
                )
            }) else {
                return true;
            };
            let n = (n4.max(0) as usize) * 4;
            if let Some(src) = read_vram_slice(src_ptr, n * 4) {
                let mut dst = vec![0u8; n * 2];
                let bf16 = is_bf16 != 0;
                for i in 0..n {
                    write_u16_le(&mut dst, i, pack_f32_to_16(read_f32_le(&src, i), bf16));
                }
                write_vram_at(dst_ptr, &dst);
            }
            true
        }
        "fire_cuda_muon_poly_16" => {
            // SAFETY: Matches `fire_cuda_muon_poly_16` 10-arg ABI.
            let (
                Some(m_ptr),
                Some(g_ptr),
                Some(d),
                Some(a),
                Some(b),
                Some(c),
                Some(acc_ptr),
                Some(sm_ptr),
                Some(write_m),
                Some(is_bf16),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<i32>(params, 2),
                    read_arg::<f32>(params, 3),
                    read_arg::<f32>(params, 4),
                    read_arg::<f32>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<i32>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return true;
            };
            let n = (grid[0] as usize) * 256;
            let d_u = d as usize;
            if d_u == 0 {
                return true;
            }
            if let (Some(mb), Some(gb)) =
                (read_vram_slice(m_ptr, n * 4), read_vram_slice(g_ptr, n * 4))
            {
                let mut m_out = (write_m != 0).then(|| vec![0u8; n * 4]);
                let mut acc_out = (acc_ptr != 0).then(|| vec![0u8; n * 4]);
                let mut sm_out = (sm_ptr != 0).then(|| vec![0u8; n * 2]);
                let bf16 = is_bf16 != 0;
                for i in 0..n {
                    let diag = if (i % d_u) == ((i / d_u) % d_u) {
                        a
                    } else {
                        0.0
                    };
                    let val = (c * read_f32_le(&mb, i) + b * read_f32_le(&gb, i)) + diag;
                    if let Some(ref mut mo) = m_out {
                        write_f32_le(mo, i, val);
                    }
                    if let Some(ref mut ao) = acc_out {
                        write_f32_le(ao, i, val);
                    }
                    if let Some(ref mut sm) = sm_out {
                        write_u16_le(sm, i, pack_f32_to_16(val, bf16));
                    }
                }
                if let Some(mo) = m_out {
                    write_vram_at(m_ptr, &mo);
                }
                if let Some(ao) = acc_out {
                    write_vram_at(acc_ptr, &ao);
                }
                if let Some(sm) = sm_out {
                    write_vram_at(sm_ptr, &sm);
                }
            }
            true
        }
        "fire_cuda_muon_residual_16" => {
            // SAFETY: Matches `fire_cuda_muon_residual_16` 5-arg ABI.
            let (Some(y_ptr), Some(x_ptr), Some(a), Some(sx_ptr), Some(is_bf16)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<f32>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<i32>(params, 4),
                )
            }) else {
                return true;
            };
            let n = (grid[0] as usize) * 1024;
            if let (Some(mut yb), Some(xb)) =
                (read_vram_slice(y_ptr, n * 4), read_vram_slice(x_ptr, n * 4))
            {
                let mut sx = (sx_ptr != 0).then(|| vec![0u8; n * 2]);
                let bf16 = is_bf16 != 0;
                for i in 0..n {
                    let val = read_f32_le(&yb, i) + a * read_f32_le(&xb, i);
                    write_f32_le(&mut yb, i, val);
                    if let Some(ref mut sxb) = sx {
                        write_u16_le(sxb, i, pack_f32_to_16(val, bf16));
                    }
                }
                write_vram_at(y_ptr, &yb);
                if let Some(sxb) = sx {
                    write_vram_at(sx_ptr, &sxb);
                }
            }
            true
        }
        "fire_cuda_muon_axis_sq" => {
            // SAFETY: Matches `fire_cuda_muon_axis_sq` 5-arg ABI.
            let (Some(x_ptr), Some(sums_ptr), Some(rows), Some(cols), Some(wide)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<i32>(params, 2),
                    read_arg::<i32>(params, 3),
                    read_arg::<i32>(params, 4),
                )
            }) else {
                return true;
            };
            let (rows_u, cols_u) = (rows as usize, cols as usize);
            if rows_u == 0 || cols_u == 0 {
                return true;
            }
            if wide != 0 {
                let batch = grid[1] as usize;
                let Some(xb) = read_vram_slice(x_ptr, batch * rows_u * cols_u * 4) else {
                    return true;
                };
                let mut sums = vec![0u8; batch * cols_u * 4];
                for b in 0..batch {
                    for c in 0..cols_u {
                        let mut s = 0.0f32;
                        for r in 0..rows_u {
                            let v = read_f32_le(&xb, (b * rows_u + r) * cols_u + c);
                            s += v * v;
                        }
                        write_f32_le(&mut sums, b * cols_u + c, s);
                    }
                }
                write_vram_at(sums_ptr, &sums);
            } else {
                let total_rows = grid[0] as usize;
                let Some(xb) = read_vram_slice(x_ptr, total_rows * cols_u * 4) else {
                    return true;
                };
                let mut sums = vec![0u8; total_rows * 4];
                for row in 0..total_rows {
                    let mut s = 0.0f32;
                    for c in 0..cols_u {
                        let v = read_f32_le(&xb, row * cols_u + c);
                        s += v * v;
                    }
                    write_f32_le(&mut sums, row, s);
                }
                write_vram_at(sums_ptr, &sums);
            }
            true
        }
        "fire_cuda_muon_norm_var" => {
            // SAFETY: Matches `fire_cuda_muon_norm_var` 5-arg ABI.
            let (Some(sums_ptr), Some(var_ptr), Some(d), Some(l), Some(beta2)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<i32>(params, 2),
                    read_arg::<i32>(params, 3),
                    read_arg::<f32>(params, 4),
                )
            }) else {
                return true;
            };
            let batch = grid[0] as usize;
            let (d_f, l_u) = (d as f32, l as usize);
            let bytes = batch * l_u * 4;
            let (Some(mut sums), Some(mut var)) = (
                read_vram_slice(sums_ptr, bytes),
                read_vram_slice(var_ptr, bytes),
            ) else {
                return true;
            };
            for b in 0..batch {
                let base = b * l_u;
                let raw_tot: f32 = (0..l_u).map(|i| read_f32_le(&sums, base + i)).sum();
                let norm_b = d_f.sqrt() / raw_tot.sqrt().max(1e-6);
                let scale_mean = (norm_b * norm_b) / d_f;
                let mut before = 0.0f32;
                let mut after = 0.0f32;
                for i in 0..l_u {
                    let j = base + i;
                    let mean = read_f32_le(&sums, j) * scale_mean;
                    let mut vj = read_f32_le(&var, j);
                    vj += (1.0 - beta2) * (mean - vj);
                    write_f32_le(&mut var, j, vj);
                    let step = vj.max(1e-10).sqrt().recip();
                    let mean_d = mean * d_f;
                    before += mean_d;
                    after += mean_d * step * step;
                    write_f32_le(&mut sums, j, step);
                }
                let ratio = before.sqrt() / after.sqrt().max(1e-10);
                let scale = ratio * norm_b;
                for i in 0..l_u {
                    let j = base + i;
                    let v = read_f32_le(&sums, j) * scale;
                    write_f32_le(&mut sums, j, v);
                }
            }
            write_vram_at(sums_ptr, &sums);
            write_vram_at(var_ptr, &var);
            true
        }
        "fire_cuda_muon_update_vec4" => {
            // SAFETY: Matches `fire_cuda_muon_update_vec4` 8-arg ABI.
            let (
                Some(p_ptr),
                Some(x_ptr),
                Some(scales_ptr),
                Some(rows),
                Some(cols),
                Some(wide),
                Some(lr),
                Some(wd),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<i32>(params, 3),
                    read_arg::<i32>(params, 4),
                    read_arg::<i32>(params, 5),
                    read_arg::<f32>(params, 6),
                    read_arg::<f32>(params, 7),
                )
            })
            else {
                return true;
            };
            let (rows_u, cols_u) = (rows as usize, cols as usize);
            let cols4 = cols_u >> 2;
            let n4 = (grid[0] as usize) * 256;
            let n = n4 * 4;
            if rows_u == 0 || cols4 == 0 {
                return true;
            }
            let total_rows = n4 / cols4;
            let batch = total_rows / rows_u;
            let scales_len = if wide != 0 {
                batch * cols_u
            } else {
                total_rows
            };
            let (Some(mut p), Some(x), Some(scales)) = (
                read_vram_slice(p_ptr, n * 4),
                read_vram_slice(x_ptr, n * 4),
                read_vram_slice(scales_ptr, scales_len * 4),
            ) else {
                return true;
            };
            let lr_wd = lr * wd;
            for i4 in 0..n4 {
                let row = i4 / cols4;
                let col4 = i4 - row * cols4;
                let b = row / rows_u;
                for k in 0..4 {
                    let idx = i4 * 4 + k;
                    let sv = if wide != 0 {
                        read_f32_le(&scales, b * cols_u + col4 * 4 + k)
                    } else {
                        read_f32_le(&scales, row)
                    };
                    let pv = read_f32_le(&p, idx);
                    let xv = read_f32_le(&x, idx);
                    let g = xv * sv;
                    let decay = if g * pv >= 0.0 { lr_wd * pv } else { 0.0 };
                    write_f32_le(&mut p, idx, pv - (lr * g + decay));
                }
            }
            write_vram_at(p_ptr, &p);
            true
        }
        _ => false,
    }
}
