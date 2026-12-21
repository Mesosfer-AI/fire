//! Host-RAM mock CUDA simulator for FlashAttention-2, attention softmax, and CE backward.

use std::ffi::c_void;

use super::super::strided_compare_mock::{
    p2_load_f32, p2_store_f32, read_arg, try_eval_mock_strided_compare_kernel,
};

#[inline]
pub(super) fn flash_unmasked(q_idx: usize, kv_idx: usize, sm: u32, win: usize) -> bool {
    match sm {
        1 => kv_idx <= q_idx,
        2 => kv_idx <= q_idx && (win == 0 || (q_idx - kv_idx) < win),
        _ => true,
    }
}

/// Evaluates all Wave 2 (`P2`) CUDA kernels inside `mock_cuda_runtime`.
///
/// # Safety
/// `params` must match the parameter layout launched for `kernel_name`.
pub(crate) unsafe fn try_eval_mock_p2_kernel(
    kernel_name: &str,
    params: *mut *mut c_void,
    clone_vram: fn(u64) -> Option<Vec<u8>>,
    write_vram: fn(u64, &[u8]),
) -> bool {
    // SAFETY: Caller upholds the parameter layout contract for `kernel_name`.
    if unsafe { try_eval_mock_strided_compare_kernel(kernel_name, params, clone_vram, write_vram) }
    {
        return true;
    }
    match kernel_name {
        "fire_cuda_flash_attn_fwd_p2" => {
            // SAFETY: Matches `fire_cuda_flash_attn_fwd_p2` 26-arg ABI.
            let (
                Some(qp),
                Some(kp),
                Some(vp),
                Some(bp),
                Some(op),
                Some(lp),
                Some(qoff),
                Some(koff),
                Some(voff),
                Some(boff),
                Some(batch),
                Some(nh),
                Some(nkv),
                Some(sq),
                Some(sk),
                Some(hd),
                Some(scale),
                Some(sm),
                Some(win),
                Some(has_bias),
                Some(dt),
                Some(bdt),
                Some(bb_st),
                Some(bh_st),
                Some(bq_st),
                Some(bk_st),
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
                    read_arg::<u32>(params, 10),
                    read_arg::<u32>(params, 11),
                    read_arg::<u32>(params, 12),
                    read_arg::<u32>(params, 13),
                    read_arg::<u32>(params, 14),
                    read_arg::<u32>(params, 15),
                    read_arg::<f32>(params, 16),
                    read_arg::<u32>(params, 17),
                    read_arg::<u32>(params, 18),
                    read_arg::<i32>(params, 19),
                    read_arg::<i32>(params, 20),
                    read_arg::<i32>(params, 21),
                    read_arg::<u64>(params, 22),
                    read_arg::<u64>(params, 23),
                    read_arg::<u64>(params, 24),
                    read_arg::<u64>(params, 25),
                )
            })
            else {
                return true;
            };
            if let (Some(qb), Some(kb), Some(vb)) = (clone_vram(qp), clone_vram(kp), clone_vram(vp))
            {
                let bias_buf = if has_bias != 0 { clone_vram(bp) } else { None };
                let (b_u, nh_u, nkv_u, sq_u, sk_u, hd_u) = (
                    batch as usize,
                    nh as usize,
                    nkv as usize,
                    sq as usize,
                    sk as usize,
                    hd as usize,
                );
                let gqa = nh_u / nkv_u;
                let eb = if dt == 0 { 4 } else { 2 };
                let mut out = vec![0u8; b_u * nh_u * sq_u * hd_u * eb];
                let mut lse = vec![0u8; b_u * nh_u * sq_u * 4];
                for b in 0..b_u {
                    for h in 0..nh_u {
                        let h_kv = h / gqa;
                        for qi in 0..sq_u {
                            let q_base = (qoff as usize) + (((b * nh_u + h) * sq_u) + qi) * hd_u;
                            let mut scores = Vec::with_capacity(sk_u);
                            let mut m = f32::NEG_INFINITY;
                            for ki in 0..sk_u {
                                if !flash_unmasked(qi, ki, sm, win as usize) {
                                    scores.push(f32::NEG_INFINITY);
                                    continue;
                                }
                                let k_base =
                                    (koff as usize) + (((b * nkv_u + h_kv) * sk_u) + ki) * hd_u;
                                let mut dot = 0.0f32;
                                for d in 0..hd_u {
                                    dot += p2_load_f32(&qb, q_base + d, dt)
                                        * p2_load_f32(&kb, k_base + d, dt);
                                }
                                let mut s = dot * scale;
                                if let Some(ref bb) = bias_buf {
                                    let bi = (boff as usize)
                                        + b * (bb_st as usize)
                                        + h * (bh_st as usize)
                                        + qi * (bq_st as usize)
                                        + ki * (bk_st as usize);
                                    s += p2_load_f32(bb, bi, bdt);
                                }
                                if s.is_infinite() && s.is_sign_negative() {
                                    scores.push(f32::NEG_INFINITY);
                                } else {
                                    if s.is_nan() || m.is_nan() {
                                        m = f32::NAN;
                                    } else if s > m || (m.is_infinite() && m.is_sign_negative()) {
                                        m = s;
                                    }
                                    scores.push(s);
                                }
                            }
                            let o_base = (((b * nh_u + h) * sq_u) + qi) * hd_u;
                            let lse_idx = (b * nh_u + h) * sq_u + qi;
                            if m.is_infinite() && m.is_sign_negative() {
                                for d in 0..hd_u {
                                    p2_store_f32(&mut out, o_base + d, dt, 0.0);
                                }
                                p2_store_f32(&mut lse, lse_idx, 0, f32::NEG_INFINITY);
                            } else {
                                let mut sum_e = 0.0f32;
                                let mut acc = vec![0.0f32; hd_u];
                                for (ki, &s) in scores.iter().enumerate() {
                                    if s.is_infinite() && s.is_sign_negative() {
                                        continue;
                                    }
                                    let p = (s - m).exp();
                                    sum_e += p;
                                    let v_base =
                                        (voff as usize) + (((b * nkv_u + h_kv) * sk_u) + ki) * hd_u;
                                    for (d, slot) in acc.iter_mut().enumerate() {
                                        *slot += p * p2_load_f32(&vb, v_base + d, dt);
                                    }
                                }
                                let valid_out = sum_e > 0.0 || sum_e.is_nan() || m.is_nan();
                                let inv = if valid_out { 1.0 / sum_e } else { 0.0 };
                                for (d, &val) in acc.iter().enumerate() {
                                    let ov = if valid_out { val * inv } else { 0.0 };
                                    p2_store_f32(&mut out, o_base + d, dt, ov);
                                }
                                let lse_v = if valid_out {
                                    m + sum_e.ln()
                                } else {
                                    f32::NEG_INFINITY
                                };
                                p2_store_f32(&mut lse, lse_idx, 0, lse_v);
                            }
                        }
                    }
                }
                write_vram(op, &out);
                write_vram(lp, &lse);
            }
            true
        }
        "fire_cuda_flash_attn_bwd_prep_p2" => {
            // SAFETY: Matches `fire_cuda_flash_attn_bwd_prep_p2` 10-arg ABI.
            let (
                Some(gop),
                Some(op),
                Some(dp),
                Some(go_off),
                Some(o_off),
                Some(batch),
                Some(nh),
                Some(sq),
                Some(hd),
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
                    read_arg::<u32>(params, 7),
                    read_arg::<u32>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return true;
            };
            if let (Some(gob), Some(ob)) = (clone_vram(gop), clone_vram(op)) {
                let rows = (batch as usize) * (nh as usize) * (sq as usize);
                let hd_u = hd as usize;
                let mut delta = vec![0u8; rows * 4];
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for d in 0..hd_u {
                        acc += p2_load_f32(&gob, (go_off as usize) + r * hd_u + d, dt)
                            * p2_load_f32(&ob, (o_off as usize) + r * hd_u + d, dt);
                    }
                    p2_store_f32(&mut delta, r, 0, acc);
                }
                write_vram(dp, &delta);
            }
            true
        }
        "fire_cuda_flash_attn_bwd_dkv_p2" => {
            // SAFETY: Matches `fire_cuda_flash_attn_bwd_dkv_p2` 31-arg ABI.
            let (
                Some(gop),
                Some(qp),
                Some(kp),
                Some(vp),
                Some(lp),
                Some(deltap),
                Some(bp),
                Some(dkp),
                Some(dvp),
                Some(go_off),
                Some(qoff),
                Some(koff),
                Some(voff),
                Some(loff),
                Some(boff),
                Some(batch),
                Some(nh),
                Some(nkv),
                Some(sq),
                Some(sk),
                Some(hd),
                Some(scale),
                Some(sm),
                Some(win),
                Some(has_bias),
                Some(dt),
                Some(bdt),
                Some(bb_st),
                Some(bh_st),
                Some(bq_st),
                Some(bk_st),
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
                    read_arg::<u64>(params, 13),
                    read_arg::<u64>(params, 14),
                    read_arg::<u32>(params, 15),
                    read_arg::<u32>(params, 16),
                    read_arg::<u32>(params, 17),
                    read_arg::<u32>(params, 18),
                    read_arg::<u32>(params, 19),
                    read_arg::<u32>(params, 20),
                    read_arg::<f32>(params, 21),
                    read_arg::<u32>(params, 22),
                    read_arg::<u32>(params, 23),
                    read_arg::<i32>(params, 24),
                    read_arg::<i32>(params, 25),
                    read_arg::<i32>(params, 26),
                    read_arg::<u64>(params, 27),
                    read_arg::<u64>(params, 28),
                    read_arg::<u64>(params, 29),
                    read_arg::<u64>(params, 30),
                )
            })
            else {
                return true;
            };
            if let (Some(gob), Some(qb), Some(kb), Some(vb), Some(lb), Some(db)) = (
                clone_vram(gop),
                clone_vram(qp),
                clone_vram(kp),
                clone_vram(vp),
                clone_vram(lp),
                clone_vram(deltap),
            ) {
                let bias_buf = if has_bias != 0 { clone_vram(bp) } else { None };
                let (b_u, nh_u, nkv_u, sq_u, sk_u, hd_u) = (
                    batch as usize,
                    nh as usize,
                    nkv as usize,
                    sq as usize,
                    sk as usize,
                    hd as usize,
                );
                let gqa = nh_u / nkv_u;
                let eb = if dt == 0 { 4 } else { 2 };
                let mut dk = vec![0u8; b_u * nkv_u * sk_u * hd_u * eb];
                let mut dv = vec![0u8; b_u * nkv_u * sk_u * hd_u * eb];
                for b in 0..b_u {
                    for h_kv in 0..nkv_u {
                        for ki in 0..sk_u {
                            let kv_rel = (((b * nkv_u + h_kv) * sk_u) + ki) * hd_u;
                            let mut dk_acc = vec![0.0f32; hd_u];
                            let mut dv_acc = vec![0.0f32; hd_u];
                            for g in 0..gqa {
                                let h = h_kv * gqa + g;
                                for qi in 0..sq_u {
                                    if !flash_unmasked(qi, ki, sm, win as usize) {
                                        continue;
                                    }
                                    let bh_q = (b * nh_u + h) * sq_u + qi;
                                    let lse_q = p2_load_f32(&lb, (loff as usize) + bh_q, 0);
                                    if lse_q.is_infinite() && lse_q.is_sign_negative() {
                                        continue;
                                    }
                                    let delta_q = p2_load_f32(&db, bh_q, 0);
                                    let q_rel = bh_q * hd_u;
                                    let mut dot_qk = 0.0f32;
                                    let mut dot_dov = 0.0f32;
                                    for d in 0..hd_u {
                                        dot_qk += p2_load_f32(&qb, (qoff as usize) + q_rel + d, dt)
                                            * p2_load_f32(&kb, (koff as usize) + kv_rel + d, dt);
                                        dot_dov +=
                                            p2_load_f32(&gob, (go_off as usize) + q_rel + d, dt)
                                                * p2_load_f32(
                                                    &vb,
                                                    (voff as usize) + kv_rel + d,
                                                    dt,
                                                );
                                    }
                                    let mut score = dot_qk * scale;
                                    if let Some(ref bb) = bias_buf {
                                        let bi = (boff as usize)
                                            + b * (bb_st as usize)
                                            + h * (bh_st as usize)
                                            + qi * (bq_st as usize)
                                            + ki * (bk_st as usize);
                                        score += p2_load_f32(bb, bi, bdt);
                                    }
                                    if score.is_infinite() && score.is_sign_negative() {
                                        continue;
                                    }
                                    let p = (score - lse_q).exp();
                                    let ds = p * (dot_dov - delta_q) * scale;
                                    for d in 0..hd_u {
                                        dv_acc[d] += p * p2_load_f32(
                                            &gob,
                                            (go_off as usize) + q_rel + d,
                                            dt,
                                        );
                                        dk_acc[d] +=
                                            ds * p2_load_f32(&qb, (qoff as usize) + q_rel + d, dt);
                                    }
                                }
                            }
                            for d in 0..hd_u {
                                p2_store_f32(&mut dk, kv_rel + d, dt, dk_acc[d]);
                                p2_store_f32(&mut dv, kv_rel + d, dt, dv_acc[d]);
                            }
                        }
                    }
                }
                write_vram(dkp, &dk);
                write_vram(dvp, &dv);
            }
            true
        }
        "fire_cuda_flash_attn_bwd_dq_p2" => {
            // SAFETY: Matches `fire_cuda_flash_attn_bwd_dq_p2` 30-arg ABI.
            let (
                Some(gop),
                Some(qp),
                Some(kp),
                Some(vp),
                Some(lp),
                Some(deltap),
                Some(bp),
                Some(dqp),
                Some(go_off),
                Some(qoff),
                Some(koff),
                Some(voff),
                Some(loff),
                Some(boff),
                Some(batch),
                Some(nh),
                Some(nkv),
                Some(sq),
                Some(sk),
                Some(hd),
                Some(scale),
                Some(sm),
                Some(win),
                Some(has_bias),
                Some(dt),
                Some(bdt),
                Some(bb_st),
                Some(bh_st),
                Some(bq_st),
                Some(bk_st),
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
                    read_arg::<u64>(params, 13),
                    read_arg::<u32>(params, 14),
                    read_arg::<u32>(params, 15),
                    read_arg::<u32>(params, 16),
                    read_arg::<u32>(params, 17),
                    read_arg::<u32>(params, 18),
                    read_arg::<u32>(params, 19),
                    read_arg::<f32>(params, 20),
                    read_arg::<u32>(params, 21),
                    read_arg::<u32>(params, 22),
                    read_arg::<i32>(params, 23),
                    read_arg::<i32>(params, 24),
                    read_arg::<i32>(params, 25),
                    read_arg::<u64>(params, 26),
                    read_arg::<u64>(params, 27),
                    read_arg::<u64>(params, 28),
                    read_arg::<u64>(params, 29),
                )
            })
            else {
                return true;
            };
            if let (Some(gob), Some(qb), Some(kb), Some(vb), Some(lb), Some(db)) = (
                clone_vram(gop),
                clone_vram(qp),
                clone_vram(kp),
                clone_vram(vp),
                clone_vram(lp),
                clone_vram(deltap),
            ) {
                let bias_buf = if has_bias != 0 { clone_vram(bp) } else { None };
                let (b_u, nh_u, nkv_u, sq_u, sk_u, hd_u) = (
                    batch as usize,
                    nh as usize,
                    nkv as usize,
                    sq as usize,
                    sk as usize,
                    hd as usize,
                );
                let gqa = nh_u / nkv_u;
                let eb = if dt == 0 { 4 } else { 2 };
                let mut dq = vec![0u8; b_u * nh_u * sq_u * hd_u * eb];
                for b in 0..b_u {
                    for h in 0..nh_u {
                        let h_kv = h / gqa;
                        for qi in 0..sq_u {
                            let bh_q = (b * nh_u + h) * sq_u + qi;
                            let q_rel = bh_q * hd_u;
                            let lse_q = p2_load_f32(&lb, (loff as usize) + bh_q, 0);
                            if lse_q.is_infinite() && lse_q.is_sign_negative() {
                                continue;
                            }
                            let delta_q = p2_load_f32(&db, bh_q, 0);
                            let mut dq_acc = vec![0.0f32; hd_u];
                            for ki in 0..sk_u {
                                if !flash_unmasked(qi, ki, sm, win as usize) {
                                    continue;
                                }
                                let kv_rel = (((b * nkv_u + h_kv) * sk_u) + ki) * hd_u;
                                let mut dot_qk = 0.0f32;
                                let mut dot_dov = 0.0f32;
                                for d in 0..hd_u {
                                    dot_qk += p2_load_f32(&qb, (qoff as usize) + q_rel + d, dt)
                                        * p2_load_f32(&kb, (koff as usize) + kv_rel + d, dt);
                                    dot_dov += p2_load_f32(&gob, (go_off as usize) + q_rel + d, dt)
                                        * p2_load_f32(&vb, (voff as usize) + kv_rel + d, dt);
                                }
                                let mut score = dot_qk * scale;
                                if let Some(ref bb) = bias_buf {
                                    let bi = (boff as usize)
                                        + b * (bb_st as usize)
                                        + h * (bh_st as usize)
                                        + qi * (bq_st as usize)
                                        + ki * (bk_st as usize);
                                    score += p2_load_f32(bb, bi, bdt);
                                }
                                if score.is_infinite() && score.is_sign_negative() {
                                    continue;
                                }
                                let p = (score - lse_q).exp();
                                let ds = p * (dot_dov - delta_q) * scale;
                                for (d, acc) in dq_acc.iter_mut().enumerate().take(hd_u) {
                                    *acc += ds * p2_load_f32(&kb, (koff as usize) + kv_rel + d, dt);
                                }
                            }
                            for (d, &acc) in dq_acc.iter().enumerate().take(hd_u) {
                                p2_store_f32(&mut dq, q_rel + d, dt, acc);
                            }
                        }
                    }
                }
                write_vram(dqp, &dq);
            }
            true
        }
        "fire_cuda_attn_softmax_fwd_p3" | "fire_cuda_attn_softmax512" => {
            // SAFETY: Matches `fire_cuda_attn_softmax_fwd_p3` / `fire_cuda_attn_softmax512` 22-arg ABI.
            let Some((
                sp,
                pp,
                bp,
                lp,
                boff,
                batch,
                nh,
                sq,
                sk,
                sm,
                win,
                has_bias,
                sdt,
                pdt,
                bdt,
                bb_st,
                bh_st,
                bq_st,
                bk_st,
                start,
                full_sq,
                lse_off,
            )) = (|| unsafe {
                Some((
                    read_arg::<u64>(params, 0)?,
                    read_arg::<u64>(params, 1)?,
                    read_arg::<u64>(params, 2)?,
                    read_arg::<u64>(params, 3)?,
                    read_arg::<u64>(params, 4)?,
                    read_arg::<u32>(params, 5)?,
                    read_arg::<u32>(params, 6)?,
                    read_arg::<u32>(params, 7)?,
                    read_arg::<u32>(params, 8)?,
                    read_arg::<u32>(params, 9)?,
                    read_arg::<u32>(params, 10)?,
                    read_arg::<i32>(params, 11)?,
                    read_arg::<i32>(params, 12)?,
                    read_arg::<i32>(params, 13)?,
                    read_arg::<i32>(params, 14)?,
                    read_arg::<u64>(params, 15)?,
                    read_arg::<u64>(params, 16)?,
                    read_arg::<u64>(params, 17)?,
                    read_arg::<u64>(params, 18)?,
                    read_arg::<u32>(params, 19)?,
                    read_arg::<u32>(params, 20)?,
                    read_arg::<u64>(params, 21)?,
                ))
            })()
            else {
                return true;
            };
            debug_assert!(
                kernel_name != "fire_cuda_attn_softmax512" || matches!(pdt, 1 | 2),
                "fire_cuda_attn_softmax512 expects F16 (1) or BF16 (2) probs_dtype_code, got {pdt}"
            );
            if let (Some(sbuf), Some(mut pbuf)) = (clone_vram(sp), clone_vram(pp)) {
                let bias_buf = if has_bias != 0 { clone_vram(bp) } else { None };
                let (b_u, nh_u, sq_u, sk_u) =
                    (batch as usize, nh as usize, sq as usize, sk as usize);
                let lse_off_u = lse_off as usize;
                let Some(mut lse) = clone_vram(lp) else {
                    return true;
                };
                for b in 0..b_u {
                    for h in 0..nh_u {
                        for qi in 0..sq_u {
                            let tile_row = (b * nh_u + h) * sq_u + qi;
                            let qi = qi + start as usize;
                            let row = (b * nh_u + h) * full_sq as usize + qi;
                            let lse_idx = lse_off_u + row;
                            let row_base = tile_row * sk_u;
                            let mut scores = Vec::with_capacity(sk_u);
                            let mut ok_flags = Vec::with_capacity(sk_u);
                            let mut row_max = f32::NEG_INFINITY;
                            let mut any_valid = false;
                            for ki in 0..sk_u {
                                let mut ok = flash_unmasked(qi, ki, sm, win as usize);
                                let mut sc = f32::NEG_INFINITY;
                                if ok {
                                    if let Some(ref bb) = bias_buf {
                                        let bi = (boff as usize)
                                            + b * (bb_st as usize)
                                            + h * (bh_st as usize)
                                            + qi * (bq_st as usize)
                                            + ki * (bk_st as usize);
                                        let bv = p2_load_f32(bb, bi, bdt);
                                        if bv.is_infinite() && bv.is_sign_negative() {
                                            ok = false;
                                        } else {
                                            sc = p2_load_f32(&sbuf, row_base + ki, sdt) + bv;
                                            if sc.is_infinite() && sc.is_sign_negative() {
                                                ok = false;
                                            }
                                        }
                                    } else {
                                        sc = p2_load_f32(&sbuf, row_base + ki, sdt);
                                        if sc.is_infinite() && sc.is_sign_negative() {
                                            ok = false;
                                        }
                                    }
                                }
                                if ok {
                                    if !any_valid {
                                        row_max = sc;
                                        any_valid = true;
                                    } else if sc.is_nan() || row_max.is_nan() {
                                        row_max = f32::NAN;
                                    } else if sc > row_max {
                                        row_max = sc;
                                    }
                                }
                                scores.push(sc);
                                ok_flags.push(ok);
                            }
                            if !any_valid {
                                for ki in 0..sk_u {
                                    p2_store_f32(&mut pbuf, row_base + ki, pdt, 0.0);
                                }
                                p2_store_f32(&mut lse, lse_idx, 0, f32::NEG_INFINITY);
                            } else {
                                let mut sum_e = 0.0f32;
                                let mut exps = Vec::with_capacity(sk_u);
                                for ki in 0..sk_u {
                                    let w = if ok_flags[ki] {
                                        (scores[ki] - row_max).exp()
                                    } else {
                                        0.0
                                    };
                                    sum_e += w;
                                    exps.push(w);
                                }
                                let valid_out = sum_e > 0.0 || sum_e.is_nan() || row_max.is_nan();
                                let inv = if valid_out { 1.0 / sum_e } else { 0.0 };
                                for (ki, &w) in exps.iter().enumerate() {
                                    let pv = if ok_flags[ki] && valid_out {
                                        w * inv
                                    } else {
                                        0.0
                                    };
                                    p2_store_f32(&mut pbuf, row_base + ki, pdt, pv);
                                }
                                let lse_v = if valid_out {
                                    row_max + sum_e.ln()
                                } else {
                                    f32::NEG_INFINITY
                                };
                                p2_store_f32(&mut lse, lse_idx, 0, lse_v);
                            }
                        }
                    }
                }
                write_vram(pp, &pbuf);
                write_vram(lp, &lse);
            }
            true
        }
        "fire_cuda_attn_softmax_bwd_p3" => {
            // SAFETY: Matches `fire_cuda_attn_softmax_bwd_p3` 34-arg ABI.
            let Some((
                gop,
                op,
                lp,
                bp,
                sp,
                dpp,
                pp,
                go_off,
                o_off,
                l_off,
                b_off,
                batch,
                nh,
                sq,
                sk,
                hd,
                sm,
                win,
                has_bias,
                qdt,
                sdt,
                bdt,
                bb_st,
                bh_st,
                bq_st,
                bk_st,
                start,
                full_sq,
                q_src,
                k_src,
                q_dst,
                k_dst,
                q_src_off,
                k_src_off,
            )) = (|| unsafe {
                Some((
                    read_arg::<u64>(params, 0)?,
                    read_arg::<u64>(params, 1)?,
                    read_arg::<u64>(params, 2)?,
                    read_arg::<u64>(params, 3)?,
                    read_arg::<u64>(params, 4)?,
                    read_arg::<u64>(params, 5)?,
                    read_arg::<u64>(params, 6)?,
                    read_arg::<u64>(params, 7)?,
                    read_arg::<u64>(params, 8)?,
                    read_arg::<u64>(params, 9)?,
                    read_arg::<u64>(params, 10)?,
                    read_arg::<u32>(params, 11)?,
                    read_arg::<u32>(params, 12)?,
                    read_arg::<u32>(params, 13)?,
                    read_arg::<u32>(params, 14)?,
                    read_arg::<u32>(params, 15)?,
                    read_arg::<u32>(params, 16)?,
                    read_arg::<u32>(params, 17)?,
                    read_arg::<i32>(params, 18)?,
                    read_arg::<i32>(params, 19)?,
                    read_arg::<i32>(params, 20)?,
                    read_arg::<i32>(params, 21)?,
                    read_arg::<u64>(params, 22)?,
                    read_arg::<u64>(params, 23)?,
                    read_arg::<u64>(params, 24)?,
                    read_arg::<u64>(params, 25)?,
                    read_arg::<u32>(params, 26)?,
                    read_arg::<u32>(params, 27)?,
                    read_arg::<u64>(params, 28)?,
                    read_arg::<u64>(params, 29)?,
                    read_arg::<u64>(params, 30)?,
                    read_arg::<u64>(params, 31)?,
                    read_arg::<u64>(params, 32)?,
                    read_arg::<u64>(params, 33)?,
                ))
            })()
            else {
                return true;
            };
            if let (Some(gob), Some(ob), Some(lb), Some(mut sbuf), Some(dpbuf), Some(mut pbuf)) = (
                clone_vram(gop),
                clone_vram(op),
                clone_vram(lp),
                clone_vram(sp),
                clone_vram(dpp),
                clone_vram(pp),
            ) {
                let bias_buf = if has_bias != 0 { clone_vram(bp) } else { None };
                let (b_u, nh_u, sq_u, sk_u, hd_u) = (
                    batch as usize,
                    nh as usize,
                    sq as usize,
                    sk as usize,
                    hd as usize,
                );
                if q_dst != 0 {
                    for (src, dst, off) in [(q_src, q_dst, q_src_off), (k_src, k_dst, k_src_off)] {
                        let input = clone_vram(src).expect("fused input");
                        let mut output = clone_vram(dst).expect("fused output");
                        for i in 0..b_u * nh_u * sq_u * hd_u {
                            p2_store_f32(
                                &mut output,
                                i,
                                0,
                                p2_load_f32(&input, off as usize + i, qdt),
                            );
                        }
                        write_vram(dst, &output);
                    }
                }
                for b in 0..b_u {
                    for h in 0..nh_u {
                        for qi in 0..sq_u {
                            let tile_row = (b * nh_u + h) * sq_u + qi;
                            let qi = qi + start as usize;
                            let row = (b * nh_u + h) * full_sq as usize + qi;
                            let o_base = row * hd_u;
                            let mut delta = 0.0f32;
                            for d in 0..hd_u {
                                delta += p2_load_f32(&gob, (go_off as usize) + o_base + d, qdt)
                                    * p2_load_f32(&ob, (o_off as usize) + o_base + d, qdt);
                            }
                            let lse_q = p2_load_f32(&lb, (l_off as usize) + row, 0);
                            let row_base = tile_row * sk_u;
                            let p_base = if qdt != sdt { 2 * row_base } else { row_base };
                            if lse_q.is_infinite() && lse_q.is_sign_negative() {
                                for ki in 0..sk_u {
                                    p2_store_f32(&mut pbuf, p_base + ki, qdt, 0.0);
                                    p2_store_f32(&mut sbuf, row_base + ki, sdt, 0.0);
                                }
                                continue;
                            }
                            for ki in 0..sk_u {
                                let mut p = 0.0f32;
                                let mut ds = 0.0f32;
                                if flash_unmasked(qi, ki, sm, win as usize) {
                                    let mut ok = true;
                                    let mut bv = 0.0f32;
                                    if let Some(ref bb) = bias_buf {
                                        let bi = (b_off as usize)
                                            + b * (bb_st as usize)
                                            + h * (bh_st as usize)
                                            + qi * (bq_st as usize)
                                            + ki * (bk_st as usize);
                                        bv = p2_load_f32(bb, bi, bdt);
                                        if bv.is_infinite() && bv.is_sign_negative() {
                                            ok = false;
                                        }
                                    }
                                    if ok {
                                        let sc = p2_load_f32(&sbuf, row_base + ki, sdt) + bv;
                                        if !(sc.is_infinite() && sc.is_sign_negative()) {
                                            let dp = p2_load_f32(&dpbuf, row_base + ki, sdt);
                                            p = (sc - lse_q).exp();
                                            ds = p * (dp - delta);
                                        }
                                    }
                                }
                                p2_store_f32(&mut pbuf, p_base + ki, qdt, p);
                                p2_store_f32(&mut sbuf, row_base + ki, sdt, ds);
                            }
                        }
                    }
                }
                write_vram(pp, &pbuf);
                write_vram(sp, &sbuf);
            }
            true
        }
        "fire_cuda_ce_ext_bwd_p3" => {
            // SAFETY: Matches `fire_cuda_ce_ext_bwd_p3` 16-arg ABI.
            let Some((
                gop,
                lp,
                tp,
                vcp,
                glp,
                go_off,
                l_off,
                t_off,
                rows,
                vocab,
                ign,
                smooth,
                ext_scale,
                rmode,
                is_i64,
                dt,
            )) = (|| unsafe {
                Some((
                    read_arg::<u64>(params, 0)?,
                    read_arg::<u64>(params, 1)?,
                    read_arg::<u64>(params, 2)?,
                    read_arg::<u64>(params, 3)?,
                    read_arg::<u64>(params, 4)?,
                    read_arg::<u64>(params, 5)?,
                    read_arg::<u64>(params, 6)?,
                    read_arg::<u64>(params, 7)?,
                    read_arg::<u64>(params, 8)?,
                    read_arg::<u64>(params, 9)?,
                    read_arg::<i64>(params, 10)?,
                    read_arg::<f32>(params, 11)?,
                    read_arg::<f32>(params, 12)?,
                    read_arg::<u32>(params, 13)?,
                    read_arg::<i32>(params, 14)?,
                    read_arg::<i32>(params, 15)?,
                ))
            })()
            else {
                return true;
            };
            if let (Some(gob), Some(lb), Some(tb)) =
                (clone_vram(gop), clone_vram(lp), clone_vram(tp))
            {
                let valid_count = if rmode == 1 && vcp != 0 {
                    clone_vram(vcp)
                        .and_then(|vb| {
                            vb.get(0..8).map(|s| {
                                u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
                            })
                        })
                        .unwrap_or(0)
                } else {
                    1
                };
                let (r_u, v_u) = (rows as usize, vocab as usize);
                let eb = if dt == 0 { 4 } else { 2 };
                let mut gl = vec![0u8; r_u * v_u * eb];
                for r in 0..r_u {
                    let t_pos = (t_off as usize) + r;
                    let target = if is_i64 != 0 {
                        tb.get(t_pos * 8..t_pos * 8 + 8).map_or(ign, |s| {
                            i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
                        })
                    } else {
                        tb.get(t_pos * 4..t_pos * 4 + 4).map_or(ign, |s| {
                            i64::from(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                        })
                    };
                    if target == ign
                        || target < 0
                        || (target as usize) >= v_u
                        || (rmode == 1 && valid_count == 0)
                    {
                        continue;
                    }
                    let in_base = (l_off as usize) + r * v_u;
                    let mut row_max = f32::NEG_INFINITY;
                    for c in 0..v_u {
                        let v = p2_load_f32(&lb, in_base + c, dt);
                        if v.is_nan() || row_max.is_nan() {
                            row_max = f32::NAN;
                        } else if v > row_max {
                            row_max = v;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for c in 0..v_u {
                        sum_exp += (p2_load_f32(&lb, in_base + c, dt) - row_max).exp();
                    }
                    let row_scale = match rmode {
                        0 => p2_load_f32(&gob, (go_off as usize) + r, dt) * ext_scale,
                        1 => {
                            (p2_load_f32(&gob, go_off as usize, dt) / (valid_count as f32))
                                * ext_scale
                        }
                        _ => p2_load_f32(&gob, go_off as usize, dt) * ext_scale,
                    };
                    let inv_sum = 1.0 / sum_exp;
                    let smooth_w = smooth / (v_u as f32);
                    let target_w = 1.0 - smooth;
                    let target_u = target as usize;
                    for c in 0..v_u {
                        let z = p2_load_f32(&lb, in_base + c, dt);
                        let p = (z - row_max).exp() * inv_sum;
                        let q = if c == target_u {
                            smooth_w + target_w
                        } else {
                            smooth_w
                        };
                        p2_store_f32(&mut gl, r * v_u + c, dt, row_scale * (p - q));
                    }
                }
                write_vram(glp, &gl);
            }
            true
        }
        _ => false,
    }
}
