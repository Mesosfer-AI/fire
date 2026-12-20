//! Host-RAM mock CUDA evaluator for FlashAttention-2, fused attention softmax, and extended
//! cross-entropy backward kernels, delegating strided/compare/reduce kernels to
//! [`super::strided_compare_mock`].

use std::ffi::c_void;

use super::strided_compare_mock::{
    p2_load_f32, p2_store_f32, read_arg, try_eval_mock_strided_compare_kernel,
};

#[inline]
fn flash_unmasked(q_idx: usize, kv_idx: usize, sm: u32, win: usize) -> bool {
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
pub(super) unsafe fn try_eval_mock_p2_kernel(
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

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use fire_types::{DType, Shape, Strides};

    use super::flash_unmasked;
    use crate::cuda::kernels_flash_attn::{
        CUDA_P3_ATTN_SOFTMAX_BWD_SRC, CUDA_P3_ATTN_SOFTMAX_FWD_SRC, CUDA_SM75_ATTN_BWD_SRC,
    };
    use crate::cuda::ops_dispatch::flash_attention::{
        build_tc_attn_bwd_options, build_tc_attn_fwd_options, resolve_p3_fwd_chunk_batch,
        resolve_tc_attn_bwd_dtype_ok, resolve_tc_attn_bwd_max_tile_bytes,
        resolve_tc_attn_fwd_enabled,
    };
    use crate::cuda::ops_dispatch::{new_mock_cuda_context, MAX_GRID_X};
    use crate::cuda::pool::CudaBuffer;
    use crate::dispatch_gpu_flex_sparse::is_p3_cublas_attn_eligible;
    use crate::{StorageBuffer, TensorView};

    fn encode_dtype_vals(vals: &[f32], dtype: DType) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * dtype.byte_size());
        for &v in vals {
            match dtype {
                DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
                DType::F16 => out.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes()),
                DType::BF16 => out.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes()),
                other => panic!("unsupported test dtype {other}"),
            }
        }
        out
    }

    fn decode_dtype_vals(buf: &CudaBuffer, dtype: DType) -> Vec<f32> {
        let bytes = buf.copy_to_host_bytes().expect("read device buffer");
        let eb = dtype.byte_size();
        assert_eq!(bytes.len() % eb, 0);
        let mut out = Vec::with_capacity(bytes.len() / eb);
        for chunk in bytes.chunks_exact(eb) {
            let v = match dtype {
                DType::F32 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                DType::F16 => DType::f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
                DType::BF16 => DType::bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
                other => panic!("unsupported test dtype {other}"),
            };
            out.push(v);
        }
        out
    }

    fn roundtrip_dtype(vals: &[f32], dtype: DType) -> Vec<f32> {
        vals.iter()
            .map(|&v| match dtype {
                DType::F32 => v,
                DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(v)),
                DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v)),
                other => panic!("unsupported test dtype {other}"),
            })
            .collect()
    }

    fn det_values(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn make_view<'a>(
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf,
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    struct AttnRefOut {
        out: Vec<f32>,
        lse: Vec<f32>,
        dq: Vec<f32>,
        dk: Vec<f32>,
        dv: Vec<f32>,
    }

    struct BiasCase<'a> {
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        vals: &'a [f32],
        ref_strides: [usize; 4],
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_attn_fwd_bwd_ref(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        go: &[f32],
        bias: Option<(&[f32], [usize; 4])>,
        batch: usize,
        nh: usize,
        nkv: usize,
        sq: usize,
        sk: usize,
        hd: usize,
        scale: f32,
        sm: u32,
        win: usize,
    ) -> AttnRefOut {
        let gqa = nh / nkv;
        let mut out = vec![0.0f32; batch * nh * sq * hd];
        let mut lse = vec![f32::NEG_INFINITY; batch * nh * sq];
        let mut dq = vec![0.0f32; batch * nh * sq * hd];
        let mut dk = vec![0.0f32; batch * nkv * sk * hd];
        let mut dv = vec![0.0f32; batch * nkv * sk * hd];

        for b in 0..batch {
            for h in 0..nh {
                let h_kv = h / gqa;
                for qi in 0..sq {
                    let row = (b * nh + h) * sq + qi;
                    let q_base = row * hd;
                    let mut scores = vec![f32::NEG_INFINITY; sk];
                    let mut row_max = f32::NEG_INFINITY;
                    let mut any_valid = false;
                    for (ki, slot) in scores.iter_mut().enumerate() {
                        if !flash_unmasked(qi, ki, sm, win) {
                            continue;
                        }
                        let k_base = ((b * nkv + h_kv) * sk + ki) * hd;
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q[q_base + d] * k[k_base + d];
                        }
                        let mut s = dot * scale;
                        if let Some((bb, st)) = bias {
                            s += bb[b * st[0] + h * st[1] + qi * st[2] + ki * st[3]];
                        }
                        if !(s.is_infinite() && s.is_sign_negative()) {
                            if !any_valid || s > row_max {
                                row_max = s;
                                any_valid = true;
                            }
                            *slot = s;
                        }
                    }
                    if !any_valid {
                        continue;
                    }
                    let mut probs = vec![0.0f32; sk];
                    let mut sum_e = 0.0f32;
                    for ki in 0..sk {
                        if !(scores[ki].is_infinite() && scores[ki].is_sign_negative()) {
                            let w = (scores[ki] - row_max).exp();
                            probs[ki] = w;
                            sum_e += w;
                        }
                    }
                    let inv = 1.0 / sum_e;
                    lse[row] = row_max + sum_e.ln();
                    for (ki, p) in probs.iter_mut().enumerate() {
                        *p *= inv;
                        let v_base = ((b * nkv + h_kv) * sk + ki) * hd;
                        for d in 0..hd {
                            out[q_base + d] += *p * v[v_base + d];
                        }
                    }
                    let mut delta = 0.0f32;
                    for d in 0..hd {
                        delta += go[q_base + d] * out[q_base + d];
                    }
                    for (ki, &p) in probs.iter().enumerate() {
                        if p == 0.0 {
                            continue;
                        }
                        let kv_base = ((b * nkv + h_kv) * sk + ki) * hd;
                        let mut dp = 0.0f32;
                        for d in 0..hd {
                            dp += go[q_base + d] * v[kv_base + d];
                            dv[kv_base + d] += p * go[q_base + d];
                        }
                        let ds = p * (dp - delta) * scale;
                        for d in 0..hd {
                            dq[q_base + d] += ds * k[kv_base + d];
                            dk[kv_base + d] += ds * q[q_base + d];
                        }
                    }
                }
            }
        }
        AttnRefOut {
            out,
            lse,
            dq,
            dk,
            dv,
        }
    }

    fn assert_close(label: &str, actual: &[f32], expected: &[f32], atol: f32) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let mut max_diff = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = if a.is_infinite() && e.is_infinite() && a.signum() == e.signum() {
                0.0
            } else {
                (a - e).abs()
            };
            if diff > max_diff || diff.is_nan() {
                max_diff = diff;
                worst_idx = i;
            }
        }
        assert!(
            max_diff <= atol,
            "{label}: max abs diff {max_diff} > {atol} at idx {worst_idx} (actual={}, expected={})",
            actual[worst_idx],
            expected[worst_idx]
        );
    }

    #[test]
    fn flash_p3_eligibility_allows_b16_h6_t512_and_guards_single_batch() {
        let ctx = new_mock_cuda_context(700).expect("mock cuda ctx");
        let dummy = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("dummy"));
        let mk = |dims: &[usize], dtype: DType| {
            let shape = Shape::new(dims);
            let strides = Strides::contiguous(&shape);
            (shape, strides, dtype)
        };

        // B=16, H=6, T=512, D=128 -> total 25.17M > 16.78M, single item 1.57M <= 16.78M.
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let (qs, qst, dt) = mk(&[16, 6, 512, 128], dtype);
            let (ks, kst, _) = mk(&[16, 2, 512, 128], dtype);
            let (bs, bst, _) = mk(&[16, 6, 512, 512], dtype);
            let q = make_view(&dummy, &qs, &qst, dt);
            let k = make_view(&dummy, &ks, &kst, dt);
            let b = make_view(&dummy, &bs, &bst, dt);
            for sm in [0u8, 1, 2, 7] {
                assert!(
                    is_p3_cublas_attn_eligible(&q, &k, &k, Some(&b), None, None, sm),
                    "expected eligible for dtype={dtype}, sm={sm}"
                );
            }
            assert!(!is_p3_cublas_attn_eligible(
                &q,
                &k,
                &k,
                None,
                Some(&b),
                None,
                1
            ));
            assert!(!is_p3_cublas_attn_eligible(
                &q,
                &k,
                &k,
                None,
                None,
                Some(&b),
                1
            ));
            assert!(!is_p3_cublas_attn_eligible(&q, &k, &k, None, None, None, 4));
        }

        // Single batch item > 16_777_216 (65 * 512 * 512 = 17_039_360) must be rejected.
        let (qs, qst, dt) = mk(&[1, 65, 512, 128], DType::BF16);
        let q = make_view(&dummy, &qs, &qst, dt);
        assert!(!is_p3_cublas_attn_eligible(&q, &q, &q, None, None, None, 1));

        // batch == 0 and batch > 65_535 must be rejected.
        let (qs0, qst0, _) = mk(&[0, 6, 512, 128], DType::F16);
        let q0 = make_view(&dummy, &qs0, &qst0, DType::F16);
        assert!(!is_p3_cublas_attn_eligible(
            &q0, &q0, &q0, None, None, None, 1
        ));

        let (qs_big, qst_big, _) = mk(&[65_536, 1, 16, 16], DType::F16);
        let q_big = make_view(&dummy, &qs_big, &qst_big, DType::F16);
        assert!(!is_p3_cublas_attn_eligible(
            &q_big, &q_big, &q_big, None, None, None, 1
        ));
    }

    #[test]
    fn flash_p3_chunk_sizing_tc_bwd_policy_and_kernel_sources() {
        // B=16, H=6, T=512, D=128 -> per_b_scores = 1_572_864, max_b = 10 -> chunks [10, 6].
        let (max_b, per_b) =
            resolve_p3_fwd_chunk_batch(16, 6, 6, 512, 512, 128, 512, true, 16_777_216, "test")
                .expect("chunk sizing");
        assert_eq!(per_b, 6 * 512 * 512);
        assert_eq!(max_b, 10);
        assert!(max_b * 6 * 512 <= MAX_GRID_X);

        // Large head count still clamps max_b so cur_bc * m_grp <= MAX_GRID_X for fast512.
        let (max_b_h32, _) =
            resolve_p3_fwd_chunk_batch(16, 32, 32, 512, 512, 128, 512, true, 16_777_216, "test")
                .expect("chunk sizing h32");
        assert_eq!(max_b_h32, 2);
        assert!(max_b_h32 * 32 * 512 <= MAX_GRID_X);

        // Tensor-Core backward dtype/CC policy: F16 on sm_75+, BF16 on sm_80+.
        assert!(resolve_tc_attn_bwd_dtype_ok(DType::F16, (7, 5), "Tesla T4"));
        assert!(resolve_tc_attn_bwd_dtype_ok(DType::F16, (8, 0), "A100"));
        assert!(resolve_tc_attn_bwd_dtype_ok(DType::F16, (0, 0), "Tesla T4"));
        assert!(!resolve_tc_attn_bwd_dtype_ok(DType::F16, (7, 0), "V100"));
        assert!(!resolve_tc_attn_bwd_dtype_ok(
            DType::BF16,
            (7, 5),
            "Tesla T4"
        ));
        assert!(!resolve_tc_attn_bwd_dtype_ok(
            DType::BF16,
            (0, 0),
            "Tesla T4"
        ));
        assert!(resolve_tc_attn_bwd_dtype_ok(DType::BF16, (8, 0), "A100"));
        assert!(resolve_tc_attn_bwd_dtype_ok(DType::BF16, (8, 9), "L40S"));
        assert!(!resolve_tc_attn_bwd_dtype_ok(DType::F32, (9, 0), "H100"));

        // Tile workspace cap: 128 MiB on >= 12 GiB VRAM, 32 MiB below.
        assert_eq!(
            resolve_tc_attn_bwd_max_tile_bytes(8 * 1024 * 1024 * 1024),
            32 * 1024 * 1024
        );
        assert_eq!(
            resolve_tc_attn_bwd_max_tile_bytes(12 * 1024 * 1024 * 1024),
            128 * 1024 * 1024
        );
        assert_eq!(
            resolve_tc_attn_bwd_max_tile_bytes(24 * 1024 * 1024 * 1024),
            128 * 1024 * 1024
        );
        // B=16, H=6, T=512 tile workspace is 96 MiB, which fits under the 128 MiB cap.
        assert!(
            16 * 6 * 512 * 512 * 4 <= resolve_tc_attn_bwd_max_tile_bytes(12 * 1024 * 1024 * 1024)
        );

        assert_eq!(
            build_tc_attn_bwd_options("--gpu-architecture=compute_80", true, true, true),
            vec![
                "--gpu-architecture=compute_80",
                "-DFIRE_BF16=1",
                "-DFIRE_DQ_TILES=1",
                "-DFIRE_ATTN_REUSE=1",
            ]
        );
        assert_eq!(
            build_tc_attn_bwd_options("--gpu-architecture=compute_75", false, false, false),
            vec!["--gpu-architecture=compute_75"]
        );

        // Source-level invariants for BF16 MMA and softmax512 BF16/lse_off support.
        assert!(
            CUDA_SM75_ATTN_BWD_SRC.contains("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32")
        );
        assert!(CUDA_SM75_ATTN_BWD_SRC.contains("#define FIRE_DS_LO_SCALE 1.f"));
        assert!(CUDA_SM75_ATTN_BWD_SRC.contains("#define FIRE_DS_INV_LO_SCALE 1.f"));
        assert!(CUDA_P3_ATTN_SOFTMAX_FWD_SRC
            .contains("(probs_dtype_code == 2) ? fire_f32_to_bf16(p0) : fire_f32_to_f16(p0)"));
        assert!(CUDA_P3_ATTN_SOFTMAX_FWD_SRC.contains("lse[lse_off + row]"));
        assert!(CUDA_P3_ATTN_SOFTMAX_BWD_SRC.contains("fire_bf16_to_f32(q_half[q_off+i])"));
    }

    #[test]
    fn flash_p3_chunked_fwd_bwd_f16_bf16_parity_and_per_batch_bias() {
        let ctx = new_mock_cuda_context(701).expect("mock cuda ctx");
        let (batch, nh, nkv, sq, sk, hd) = (5usize, 4usize, 2usize, 8usize, 8usize, 16usize);
        let scale = (hd as f32).recip().sqrt();
        // Force max_b = 2 so B=5 executes 3 uneven chunks: [2, 2, 1].
        let small_chunk_cap = 2 * nh * sq * sk;

        let q_sh = Shape::new(&[batch, nh, sq, hd]);
        let kv_sh = Shape::new(&[batch, nkv, sk, hd]);
        let lse_sh = Shape::new(&[batch, nh, sq]);
        let q_st = Strides::contiguous(&q_sh);
        let kv_st = Strides::contiguous(&kv_sh);
        let lse_st = Strides::contiguous(&lse_sh);

        let q_raw = det_values(batch * nh * sq * hd, 11, 0.5);
        let k_raw = det_values(batch * nkv * sk * hd, 22, 0.5);
        let v_raw = det_values(batch * nkv * sk * hd, 33, 0.5);
        let go_raw = det_values(batch * nh * sq * hd, 44, 0.5);

        // Per-batch bias [B, H, Tq, Tk] with distinct per-batch offsets so any batch-stride bug shows up.
        let mut bias_per_batch = det_values(batch * nh * sq * sk, 55, 0.25);
        for b in 0..batch {
            let shift = (b as f32 - 2.0) * 0.6;
            let base = b * nh * sq * sk;
            for v in &mut bias_per_batch[base..base + nh * sq * sk] {
                *v += shift;
            }
        }
        let bias_bcast = det_values(nh * sq * sk, 66, 0.3);

        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let atol_fwd = match dtype {
                DType::F32 => 1e-5,
                DType::F16 => 5e-3,
                DType::BF16 => 3e-2,
                _ => unreachable!(),
            };
            let atol_bwd = match dtype {
                DType::F32 => 1e-4,
                DType::F16 => 1e-2,
                DType::BF16 => 5e-2,
                _ => unreachable!(),
            };

            let q_vals = roundtrip_dtype(&q_raw, dtype);
            let k_vals = roundtrip_dtype(&k_raw, dtype);
            let v_vals = roundtrip_dtype(&v_raw, dtype);
            let go_vals = roundtrip_dtype(&go_raw, dtype);

            let qb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&q_vals, dtype))
                    .expect("q"),
            );
            let kb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&k_vals, dtype))
                    .expect("k"),
            );
            let vb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&v_vals, dtype))
                    .expect("v"),
            );
            let gob = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&go_vals, dtype))
                    .expect("go"),
            );

            let b_pb_sh = Shape::new(&[batch, nh, sq, sk]);
            let b_pb_st = Strides::contiguous(&b_pb_sh);
            let b_pb_vals = roundtrip_dtype(&bias_per_batch, dtype);
            let b_pb_buf = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&b_pb_vals, dtype))
                    .expect("per-batch bias"),
            );

            let b_bc_sh = Shape::new(&[1, nh, sq, sk]);
            let b_bc_st = Strides::contiguous(&b_bc_sh);
            let b_bc_vals = roundtrip_dtype(&bias_bcast, dtype);
            let b_bc_buf = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&b_bc_vals, dtype))
                    .expect("broadcast bias"),
            );

            let cases = [
                ("causal_no_bias", 1u32, 0usize, None),
                (
                    "per_batch_bias",
                    7,
                    0,
                    Some(BiasCase {
                        buf: &b_pb_buf,
                        shape: &b_pb_sh,
                        strides: &b_pb_st,
                        vals: &b_pb_vals,
                        ref_strides: [nh * sq * sk, sq * sk, sk, 1],
                    }),
                ),
                (
                    "window_bcast_bias",
                    2,
                    4,
                    Some(BiasCase {
                        buf: &b_bc_buf,
                        shape: &b_bc_sh,
                        strides: &b_bc_st,
                        vals: &b_bc_vals,
                        ref_strides: [0, sq * sk, sk, 1],
                    }),
                ),
            ];

            for (case_name, sm, win, bias_cfg) in cases {
                let qv = make_view(&qb, &q_sh, &q_st, dtype);
                let kv = make_view(&kb, &kv_sh, &kv_st, dtype);
                let vv = make_view(&vb, &kv_sh, &kv_st, dtype);
                let gov = make_view(&gob, &q_sh, &q_st, dtype);
                let bv = bias_cfg
                    .as_ref()
                    .map(|c| make_view(c.buf, c.shape, c.strides, dtype));

                let (out_ch, lse_ch) = ctx
                    .run_cublas_flash_attn_fwd_p3_chunked(
                        qv,
                        kv,
                        vv,
                        bv,
                        sm,
                        scale,
                        win,
                        small_chunk_cap,
                    )
                    .expect("chunked fwd");
                let (out_un, lse_un) = ctx
                    .run_cublas_flash_attn_fwd_p3_chunked(
                        qv,
                        kv,
                        vv,
                        bv,
                        sm,
                        scale,
                        win,
                        usize::MAX,
                    )
                    .expect("unchunked fwd");

                // Chunked vs unchunked must be bit-identical.
                assert_eq!(
                    out_ch.copy_to_host_bytes().expect("out_ch"),
                    out_un.copy_to_host_bytes().expect("out_un"),
                    "fwd out mismatch chunked vs unchunked ({dtype}, {case_name})"
                );
                assert_eq!(
                    lse_ch.copy_to_host_bytes().expect("lse_ch"),
                    lse_un.copy_to_host_bytes().expect("lse_un"),
                    "fwd lse mismatch chunked vs unchunked ({dtype}, {case_name})"
                );

                let out_sb = StorageBuffer::Cuda(out_ch);
                let lse_sb = StorageBuffer::Cuda(lse_ch);
                let ov = make_view(&out_sb, &q_sh, &q_st, dtype);
                let lsev = make_view(&lse_sb, &lse_sh, &lse_st, DType::F32);

                let (dq_ch, dk_ch, dv_ch) = ctx
                    .run_cublas_flash_attn_bwd_p3_chunked(
                        gov,
                        qv,
                        kv,
                        vv,
                        ov,
                        lsev,
                        bv,
                        sm,
                        scale,
                        win,
                        small_chunk_cap,
                    )
                    .expect("chunked bwd");
                let (dq_un, dk_un, dv_un) = ctx
                    .run_cublas_flash_attn_bwd_p3_chunked(
                        gov,
                        qv,
                        kv,
                        vv,
                        ov,
                        lsev,
                        bv,
                        sm,
                        scale,
                        win,
                        usize::MAX,
                    )
                    .expect("unchunked bwd");

                assert_eq!(
                    dq_ch.copy_to_host_bytes().expect("dq_ch"),
                    dq_un.copy_to_host_bytes().expect("dq_un"),
                    "bwd dq mismatch chunked vs unchunked ({dtype}, {case_name})"
                );
                assert_eq!(
                    dk_ch.copy_to_host_bytes().expect("dk_ch"),
                    dk_un.copy_to_host_bytes().expect("dk_un"),
                    "bwd dk mismatch chunked vs unchunked ({dtype}, {case_name})"
                );
                assert_eq!(
                    dv_ch.copy_to_host_bytes().expect("dv_ch"),
                    dv_un.copy_to_host_bytes().expect("dv_un"),
                    "bwd dv mismatch chunked vs unchunked ({dtype}, {case_name})"
                );

                let ref_bias = bias_cfg.as_ref().map(|c| (c.vals, c.ref_strides));
                let ref_res = cpu_attn_fwd_bwd_ref(
                    &q_vals, &k_vals, &v_vals, &go_vals, ref_bias, batch, nh, nkv, sq, sk, hd,
                    scale, sm, win,
                );
                let StorageBuffer::Cuda(out_buf) = out_sb else {
                    unreachable!()
                };
                let StorageBuffer::Cuda(lse_buf) = lse_sb else {
                    unreachable!()
                };
                assert_close(
                    &format!("fwd out ({dtype}, {case_name})"),
                    &decode_dtype_vals(&out_buf, dtype),
                    &ref_res.out,
                    atol_fwd,
                );
                assert_close(
                    &format!("fwd lse ({dtype}, {case_name})"),
                    &decode_dtype_vals(&lse_buf, DType::F32),
                    &ref_res.lse,
                    atol_fwd,
                );
                assert_close(
                    &format!("bwd dq ({dtype}, {case_name})"),
                    &decode_dtype_vals(&dq_ch, dtype),
                    &ref_res.dq,
                    atol_bwd,
                );
                assert_close(
                    &format!("bwd dk ({dtype}, {case_name})"),
                    &decode_dtype_vals(&dk_ch, dtype),
                    &ref_res.dk,
                    atol_bwd,
                );
                assert_close(
                    &format!("bwd dv ({dtype}, {case_name})"),
                    &decode_dtype_vals(&dv_ch, dtype),
                    &ref_res.dv,
                    atol_bwd,
                );
            }
        }
    }

    #[test]
    fn flash_p3_chunked_fast512_fwd_f16_and_bf16_per_batch_bias() {
        let ctx = new_mock_cuda_context(702).expect("mock cuda ctx");
        // Exact fast512 kernel path (T=512, D=128, GQA=1) chunked across 2 batches (max_b=1).
        let (batch, nh, seq, hd) = (2usize, 1usize, 512usize, 128usize);
        let scale = (hd as f32).recip().sqrt();
        let chunk_cap = seq * seq;

        let q_sh = Shape::new(&[batch, nh, seq, hd]);
        let q_st = Strides::contiguous(&q_sh);
        // Per-batch bias [2, 1, 1, 512] exercises batch_stride != 0 in softmax512.
        let b_sh = Shape::new(&[batch, nh, 1, seq]);
        let b_st = Strides::contiguous(&b_sh);

        let q_raw = det_values(batch * nh * seq * hd, 101, 0.25);
        let k_raw = det_values(batch * nh * seq * hd, 102, 0.25);
        let v_raw = det_values(batch * nh * seq * hd, 103, 0.25);
        let mut b_raw = det_values(batch * nh * seq, 104, 0.2);
        for v in &mut b_raw[seq..] {
            *v += 0.75;
        }

        for dtype in [DType::F16, DType::BF16] {
            let qb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&q_raw, dtype))
                    .expect("q"),
            );
            let kb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&k_raw, dtype))
                    .expect("k"),
            );
            let vb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&v_raw, dtype))
                    .expect("v"),
            );
            let bb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&b_raw, dtype))
                    .expect("bias"),
            );
            let qv = make_view(&qb, &q_sh, &q_st, dtype);
            let kv = make_view(&kb, &q_sh, &q_st, dtype);
            let vv = make_view(&vb, &q_sh, &q_st, dtype);
            let bv = make_view(&bb, &b_sh, &b_st, dtype);

            let (out_ch, lse_ch) = ctx
                .run_cublas_flash_attn_fwd_p3_chunked(qv, kv, vv, Some(bv), 1, scale, 0, chunk_cap)
                .expect("fast512 chunked fwd");
            let (out_un, lse_un) = ctx
                .run_cublas_flash_attn_fwd_p3_chunked(qv, kv, vv, Some(bv), 1, scale, 0, usize::MAX)
                .expect("fast512 unchunked fwd");

            assert_eq!(
                out_ch.copy_to_host_bytes().expect("out_ch"),
                out_un.copy_to_host_bytes().expect("out_un"),
                "fast512 chunked vs unchunked out mismatch ({dtype})"
            );
            assert_eq!(
                lse_ch.copy_to_host_bytes().expect("lse_ch"),
                lse_un.copy_to_host_bytes().expect("lse_un"),
                "fast512 chunked vs unchunked lse mismatch ({dtype})"
            );
            // Sanity check batch 0 and batch 1 produced distinct LSE rows (per-batch bias applied).
            let lse_vals = decode_dtype_vals(&lse_ch, DType::F32);
            assert!((lse_vals[0] - lse_vals[seq]).abs() > 0.1);
        }
    }

    #[test]
    fn flash_p3_public_api_chunks_above_16m_scores_in_f16_and_bf16() {
        let ctx = new_mock_cuda_context(703).expect("mock cuda ctx");
        // 65 * 1 * 512 * 512 = 17_039_360 > 16_777_216 -> public API chunks into [64, 1].
        let (batch, nh, seq, hd) = (65usize, 1usize, 512usize, 1usize);
        let scale = 1.0f32;
        let q_sh = Shape::new(&[batch, nh, seq, hd]);
        let q_st = Strides::contiguous(&q_sh);
        let lse_sh = Shape::new(&[batch, nh, seq]);
        let lse_st = Strides::contiguous(&lse_sh);
        let b_sh = Shape::new(&[batch, nh, 1, seq]);
        let b_st = Strides::contiguous(&b_sh);

        let q_raw = det_values(batch * nh * seq * hd, 201, 0.5);
        let k_raw = det_values(batch * nh * seq * hd, 202, 0.5);
        let v_raw = det_values(batch * nh * seq * hd, 203, 0.5);
        let go_raw = det_values(batch * nh * seq * hd, 204, 0.5);
        let mut b_raw = det_values(batch * seq, 205, 0.2);
        // Distinct shift on the overflow chunk (batch index 64) to verify chunk 1 offset.
        for v in &mut b_raw[64 * seq..] {
            *v += 1.25;
        }

        for dtype in [DType::F16, DType::BF16] {
            let qb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&q_raw, dtype))
                    .expect("q"),
            );
            let kb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&k_raw, dtype))
                    .expect("k"),
            );
            let vb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&v_raw, dtype))
                    .expect("v"),
            );
            let gob = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&go_raw, dtype))
                    .expect("go"),
            );
            let bb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_dtype_vals(&b_raw, dtype))
                    .expect("bias"),
            );
            let qv = make_view(&qb, &q_sh, &q_st, dtype);
            let kv = make_view(&kb, &q_sh, &q_st, dtype);
            let vv = make_view(&vb, &q_sh, &q_st, dtype);
            let gov = make_view(&gob, &q_sh, &q_st, dtype);
            let bv = make_view(&bb, &b_sh, &b_st, dtype);

            let (out_buf, lse_buf) = ctx
                .run_cublas_flash_attn_fwd_p3(qv, kv, vv, Some(bv), 1, scale, 0)
                .expect("public >16M fwd");
            let out_sb = StorageBuffer::Cuda(out_buf);
            let lse_sb = StorageBuffer::Cuda(lse_buf);
            let ov = make_view(&out_sb, &q_sh, &q_st, dtype);
            let lsev = make_view(&lse_sb, &lse_sh, &lse_st, DType::F32);
            let (dq_buf, dk_buf, dv_buf) = ctx
                .run_cublas_flash_attn_bwd_p3(gov, qv, kv, vv, ov, lsev, Some(bv), 1, scale, 0)
                .expect("public >16M bwd");

            // Verify the overflow batch item (b=64) matches exact single-batch CPU reference.
            let b64 = 64 * seq;
            let q64 = roundtrip_dtype(&q_raw[b64..b64 + seq], dtype);
            let k64 = roundtrip_dtype(&k_raw[b64..b64 + seq], dtype);
            let v64 = roundtrip_dtype(&v_raw[b64..b64 + seq], dtype);
            let go64 = roundtrip_dtype(&go_raw[b64..b64 + seq], dtype);
            let bias64 = roundtrip_dtype(&b_raw[b64..b64 + seq], dtype);
            let ref_res = cpu_attn_fwd_bwd_ref(
                &q64,
                &k64,
                &v64,
                &go64,
                Some((&bias64, [0, 0, 0, 1])),
                1,
                1,
                1,
                seq,
                seq,
                1,
                scale,
                1,
                0,
            );

            let StorageBuffer::Cuda(out_b) = out_sb else {
                unreachable!()
            };
            let StorageBuffer::Cuda(lse_b) = lse_sb else {
                unreachable!()
            };
            let atol = if dtype == DType::F16 { 5e-3 } else { 3e-2 };
            assert_close(
                &format!(">16M b=64 fwd out ({dtype})"),
                &decode_dtype_vals(&out_b, dtype)[b64..b64 + seq],
                &ref_res.out,
                atol,
            );
            assert_close(
                &format!(">16M b=64 fwd lse ({dtype})"),
                &decode_dtype_vals(&lse_b, DType::F32)[b64..b64 + seq],
                &ref_res.lse,
                atol,
            );
            assert_close(
                &format!(">16M b=64 bwd dq ({dtype})"),
                &decode_dtype_vals(&dq_buf, dtype)[b64..b64 + seq],
                &ref_res.dq,
                atol * 2.0,
            );
            assert_close(
                &format!(">16M b=64 bwd dk ({dtype})"),
                &decode_dtype_vals(&dk_buf, dtype)[b64..b64 + seq],
                &ref_res.dk,
                atol * 2.0,
            );
            assert_close(
                &format!(">16M b=64 bwd dv ({dtype})"),
                &decode_dtype_vals(&dv_buf, dtype)[b64..b64 + seq],
                &ref_res.dv,
                atol * 2.0,
            );
        }
    }

    #[test]
    fn tc_attn_fwd_options_toggle_and_sm75_kernel_contract() {
        assert!(resolve_tc_attn_fwd_enabled(None));
        assert!(resolve_tc_attn_fwd_enabled(Some(OsStr::new("1"))));
        assert!(!resolve_tc_attn_fwd_enabled(Some(OsStr::new("0"))));

        let f16_sm75 = build_tc_attn_fwd_options("--gpu-architecture=compute_75", false);
        assert_eq!(f16_sm75, vec!["--gpu-architecture=compute_75"]);
        let bf16_sm80 = build_tc_attn_fwd_options("--gpu-architecture=compute_80", true);
        assert_eq!(
            bf16_sm80,
            vec!["--gpu-architecture=compute_80", "-DFIRE_BF16=1"]
        );
        let f16_l4 = build_tc_attn_fwd_options("--gpu-architecture=compute_89", false);
        let bf16_l4 = build_tc_attn_fwd_options("--gpu-architecture=compute_89", true);
        assert_ne!(f16_l4, bf16_l4);

        assert!(!CUDA_SM75_ATTN_BWD_SRC.contains("#include"));
        assert!(CUDA_SM75_ATTN_BWD_SRC.contains("float max_nan(float a, float b)"));
        assert!(CUDA_SM75_ATTN_BWD_SRC.contains("void stage128("));
        assert!(CUDA_SM75_ATTN_BWD_SRC.contains("head_setup("));

        let count_kernel_params = |sig: &str| -> Vec<String> {
            let sig_pos = CUDA_SM75_ATTN_BWD_SRC
                .find(sig)
                .unwrap_or_else(|| panic!("missing signature: {sig}"));
            let after_sig = &CUDA_SM75_ATTN_BWD_SRC[sig_pos + sig.len()..];
            let close_paren = after_sig
                .find(')')
                .unwrap_or_else(|| panic!("missing closing paren for {sig}"));
            let mut active = String::new();
            let mut skipping_else = false;
            for line in after_sig[..close_paren].lines() {
                let t = line.trim();
                if t.starts_with("#ifdef") {
                    continue;
                } else if t.starts_with("#else") {
                    skipping_else = true;
                    continue;
                } else if t.starts_with("#endif") {
                    skipping_else = false;
                    continue;
                }
                if !skipping_else {
                    active.push_str(t);
                    active.push(' ');
                }
            }
            active
                .split(',')
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect()
        };

        for (sig, expected) in [
            (
                r#"extern "C" __global__ __launch_bounds__(128, 2) void fire_attention_sm75_fwd("#,
                18usize,
            ),
            (
                r#"extern "C" __global__ void fire_attention_sm75_delta("#,
                6usize,
            ),
            (
                r#"extern "C" __global__ __launch_bounds__(256,2) void fire_attention_sm75_bwd("#,
                21usize,
            ),
            (
                r#"extern "C" __global__ void fire_attention_sm75_dq("#,
                9usize,
            ),
        ] {
            let params = count_kernel_params(sig);
            assert_eq!(
                params.len(),
                expected,
                "{sig} must accept exactly {expected} parameters, got {params:?}"
            );
            assert!(
                params.last().is_some_and(|p| p.contains("bthd_mask")),
                "{sig} must end with bthd_mask, got {params:?}"
            );
        }

        let fwd_sig =
            r#"extern "C" __global__ __launch_bounds__(128, 2) void fire_attention_sm75_fwd("#;
        let fwd_pos = CUDA_SM75_ATTN_BWD_SRC.find(fwd_sig).unwrap();
        let after_sig = &CUDA_SM75_ATTN_BWD_SRC[fwd_pos + fwd_sig.len()..];
        let close_paren = after_sig.find(')').unwrap();
        let body = &after_sig[close_paren..];
        for needle in [
            "__shared__ __align__(16) HalfBits skv[32 * 128];",
            "stage128(",
            "mma8(",
            "logf(",
            "bthd_mask",
        ] {
            assert!(body.contains(needle), "missing {needle}");
        }
        let (mut stack, mut in_str, mut esc) = (Vec::new(), false, false);
        let mut chars = CUDA_SM75_ATTN_BWD_SRC.chars().peekable();
        while let Some(ch) = chars.next() {
            if in_str {
                if esc {
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    in_str = false;
                }
            } else if ch == '"' {
                in_str = true;
            } else if ch == '/' && chars.peek() == Some(&'/') {
                let _ = chars.by_ref().find(|&c| c == '\n');
            } else if matches!(ch, '{' | '(' | '[') {
                stack.push(ch);
            } else if let Some(exp) = match ch {
                '}' => Some('{'),
                ')' => Some('('),
                ']' => Some('['),
                _ => None,
            } {
                assert_eq!(stack.pop(), Some(exp));
            }
        }
        assert!(!in_str && stack.is_empty());
    }

    #[test]
    fn tc_attn_fwd_stage128_swizzle_and_mma_layout_invariants() {
        let swiz = |r: usize, c: usize| r * 128 + (c ^ ((r & 7) * 8));
        let stage128 = |src: &[u16]| -> [u16; 32 * 128] {
            let mut dst = [0u16; 32 * 128];
            let mut seen = [false; 32 * 128];
            for tid in 0..128usize {
                let col = (tid % 16) * 8;
                for row in (tid / 16..32).step_by(8) {
                    let s = swiz(row, col);
                    for i in 0..8 {
                        assert!(!seen[s + i], "duplicate stage128 write at {s}+{i}");
                        seen[s + i] = true;
                        dst[s + i] = src[row * 128 + col + i];
                    }
                }
            }
            assert!(seen.iter().all(|&v| v));
            dst
        };

        let q_raw = det_values(32 * 128, 301, 0.4);
        let k_raw = det_values(32 * 128, 302, 0.4);
        let v_raw = det_values(32 * 128, 303, 0.4);
        for dt in [DType::F16, DType::BF16] {
            let to_b = |x: f32| {
                if dt == DType::F16 {
                    DType::f32_to_f16_bits(x)
                } else {
                    DType::f32_to_bf16_bits(x)
                }
            };
            let to_f = |b: u16| {
                if dt == DType::F16 {
                    DType::f16_bits_to_f32(b)
                } else {
                    DType::bf16_bits_to_f32(b)
                }
            };
            let q_b: Vec<u16> = q_raw.iter().map(|&x| to_b(x)).collect();
            let k_b: Vec<u16> = k_raw.iter().map(|&x| to_b(x)).collect();
            let v_b: Vec<u16> = v_raw.iter().map(|&x| to_b(x)).collect();
            let (sq, sk, sv) = (stage128(&q_b), stage128(&k_b), stage128(&v_b));

            // Verify warp-1 Q[16..32] @ K[8..16]^T via swizzled matrix2<false> + matrix1<false>.
            let mut score = [[0.0f32; 8]; 16];
            for j in 0..16 {
                let pq: [usize; 16] = std::array::from_fn(|l| swiz(16 + l, j * 8));
                let pk: [usize; 8] = std::array::from_fn(|l| swiz(8 + l, j * 8));
                for r in 0..16 {
                    for n in 0..8 {
                        for k in 0..8 {
                            score[r][n] += to_f(sq[pq[r] + k]) * to_f(sk[pk[n] + k]);
                        }
                    }
                }
            }
            // Verify P[16x8] @ V[8..16, 24..32] via matrix1<true> transpose load layout.
            let pv_bits: [[u16; 8]; 16] =
                std::array::from_fn(|r| std::array::from_fn(|n| to_b(score[r][n] * 0.1)));
            let p_v: [usize; 8] = std::array::from_fn(|l| swiz(8 + l, 24));
            for r in 0..16 {
                for n in 0..8 {
                    let expected_qk: f32 = (0..128)
                        .map(|d| to_f(q_b[(16 + r) * 128 + d]) * to_f(k_b[(8 + n) * 128 + d]))
                        .sum();
                    assert!((score[r][n] - expected_qk).abs() < 1e-4);
                    let got_pv: f32 = (0..8)
                        .map(|k| to_f(pv_bits[r][k]) * to_f(sv[p_v[k] + n]))
                        .sum();
                    let exp_pv: f32 = (0..8)
                        .map(|k| to_f(pv_bits[r][k]) * to_f(v_b[(8 + k) * 128 + 24 + n]))
                        .sum();
                    assert!((got_pv - exp_pv).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn tc_attn_sm75_bthd_layout_and_bf16_tile_bytes_halving() {
        use crate::cuda::ops_dispatch::flash_attention::{
            is_sm75_bthd_layout, resolve_tc_attn_bwd_tile_bytes,
        };
        let vram_24g = 24usize * 1024 * 1024 * 1024;
        // B=32, H=6, T=512: BF16 tile workspace is 96 MiB (fits <= 128 MiB), F16 is 192 MiB (too big).
        assert_eq!(
            resolve_tc_attn_bwd_tile_bytes(32 * 6 * 512, 512, 512, true, vram_24g),
            Some(96 * 1024 * 1024)
        );
        assert_eq!(
            resolve_tc_attn_bwd_tile_bytes(32 * 6 * 512, 512, 512, false, vram_24g),
            None
        );
        assert!(is_sm75_bthd_layout(
            &[32, 6, 512, 128],
            &[6 * 512 * 128, 128, 6 * 128, 1]
        ));
        assert!(!is_sm75_bthd_layout(
            &[32, 6, 512, 128],
            &[6 * 512 * 128, 512 * 128, 128, 1]
        ));
    }
}
