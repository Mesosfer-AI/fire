//! Unit tests for fused softcap15 CE, typed embedding cast/backward, dual QK RoPE+RMSNorm,
//! and single-launch QKV split/pack.

use fire_types::{DType, FireResult, Shape};

use super::super::{mock_cuda_launch_count, new_mock_cuda_context};
use super::{assert_close, decode_floats, det_vals, encode_floats, TestTensor};
use crate::{CrossEntropyOpts, ReductionMode};

#[test]
fn softcap15_ce_forward_and_backward_lse_parity_and_edge_cases() -> FireResult<()> {
    let ctx = new_mock_cuda_context(861)?;
    let (rows, vocab) = (4usize, 19usize);
    let raw_f32 = det_vals(rows * vocab, 3, 1.15);
    let tgts_i64: [i64; 4] = [3, -100, 18, 0];
    let tgts_i32: [i32; 4] = [3, -100, 18, 0];

    for (dt, tol) in [(DType::F16, 2e-2f32), (DType::BF16, 6e-2f32)] {
        let logits = TestTensor::floats(&ctx, &[rows, vocab], &raw_f32, dt)?;
        let xq: Vec<f32> = raw_f32
            .iter()
            .map(|&v| match dt {
                DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(v)),
                DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v)),
                _ => unreachable!(),
            })
            .collect();

        let tgt_cases = [
            (
                DType::I64,
                tgts_i64
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            (
                DType::I32,
                tgts_i32
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        ];
        for (t_dt, t_bytes) in tgt_cases {
            let tgts = TestTensor::from_bytes(&ctx, &[rows], &t_bytes, t_dt)?;
            for &smooth in &[0.0f32, 0.1f32] {
                for &red in &[ReductionMode::Mean, ReductionMode::Sum, ReductionMode::None] {
                    let opts = CrossEntropyOpts {
                        ignore_index: -100,
                        label_smoothing: smooth,
                        reduction: red,
                    };
                    let (loss_sh, loss_b, lse_b, vc_b) =
                        ctx.run_softcap15_ce_forward(logits.view(), tgts.view(), opts)?;
                    let vc =
                        u64::from_le_bytes(vc_b.read_to_host_bytes()?[..8].try_into().unwrap());
                    assert_eq!(vc, 3);

                    let mut ref_loss = vec![0.0f32; rows];
                    let mut ref_lse = vec![0.0f32; rows];
                    let mut ref_grad = vec![0.0f32; rows * vocab];
                    let go_vals: Vec<f32> = match red {
                        ReductionMode::None => vec![0.5, 1.25, -0.75, 2.0],
                        _ => vec![1.5],
                    };
                    let ext_scale = 2.0f32;
                    for r in 0..rows {
                        let tgt = tgts_i64[r];
                        if tgt == -100 {
                            continue;
                        }
                        let row = &xq[r * vocab..(r + 1) * vocab];
                        let z: Vec<f32> = row.iter().map(|&x| (x / 15.0).tanh() * 15.0).collect();
                        let max_z = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let lse = max_z + z.iter().map(|&v| (v - max_z).exp()).sum::<f32>().ln();
                        ref_lse[r] = lse;
                        let mean_z = z.iter().sum::<f32>() / (vocab as f32);
                        ref_loss[r] =
                            (1.0 - smooth) * (lse - z[tgt as usize]) + smooth * (lse - mean_z);
                        let row_scale = match red {
                            ReductionMode::None => go_vals[r] * ext_scale,
                            ReductionMode::Mean => (go_vals[0] / 3.0) * ext_scale,
                            ReductionMode::Sum => go_vals[0] * ext_scale,
                        };
                        for c in 0..vocab {
                            let y = (row[c] / 15.0).tanh();
                            let p = (z[c] - lse).exp();
                            let q = if c == tgt as usize { 1.0 - smooth } else { 0.0 }
                                + smooth / (vocab as f32);
                            ref_grad[r * vocab + c] = row_scale * (p - q) * (1.0 - y * y);
                        }
                    }

                    let got_loss = decode_floats(&loss_b, DType::F32);
                    match red {
                        ReductionMode::None => {
                            assert_eq!(loss_sh, Shape::new(&[rows]));
                            assert_close("sc15 none", &got_loss, &ref_loss, 1e-4);
                        }
                        ReductionMode::Sum => {
                            assert_eq!(loss_sh, Shape::scalar());
                            assert_close("sc15 sum", &got_loss, &[ref_loss.iter().sum()], 1e-3);
                        }
                        ReductionMode::Mean => {
                            assert_eq!(loss_sh, Shape::scalar());
                            let exp_m = ref_loss.iter().sum::<f32>() / 3.0;
                            assert_close("sc15 mean", &got_loss, &[exp_m], 1e-3);
                        }
                    }
                    assert_close(
                        "sc15 lse",
                        &decode_floats(&lse_b, DType::F32),
                        &ref_lse,
                        1e-4,
                    );

                    let go_dims: &[usize] = if red == ReductionMode::None {
                        &[rows]
                    } else {
                        &[]
                    };
                    let go = TestTensor::floats(&ctx, go_dims, &go_vals, DType::F32)?;
                    let lse_t = TestTensor::from_buf(lse_b, &[rows], DType::F32);
                    let vc_t = TestTensor::from_buf(vc_b, &[1], DType::U64);
                    let grad_b = ctx.run_softcap15_ce_backward_lse(
                        go.view(),
                        logits.view(),
                        tgts.view(),
                        lse_t.view(),
                        vc_t.view(),
                        opts,
                        rows,
                        vocab,
                        ext_scale,
                    )?;
                    let got_grad = decode_floats(&grad_b, dt);
                    assert_close(
                        &format!("sc15 bwd {dt} {t_dt} s={smooth} {red:?}"),
                        &got_grad,
                        &ref_grad,
                        tol,
                    );
                    assert!(got_grad[vocab..2 * vocab].iter().all(|&v| v == 0.0));
                }
            }
        }
    }

    // OOB targets propagate canonical qNaN in forward and zero-fill in backward.
    let oob_l = TestTensor::floats(&ctx, &[2, 8], &det_vals(16, 9, 0.5), DType::F16)?;
    let oob_tb: Vec<u8> = [-1i64, 8i64].iter().flat_map(|v| v.to_le_bytes()).collect();
    let oob_t = TestTensor::from_bytes(&ctx, &[2], &oob_tb, DType::I64)?;
    let oob_opts = CrossEntropyOpts {
        ignore_index: -100,
        label_smoothing: 0.0,
        reduction: ReductionMode::None,
    };
    let (_, oob_loss, oob_lse, oob_vc) =
        ctx.run_softcap15_ce_forward(oob_l.view(), oob_t.view(), oob_opts)?;
    for v in decode_floats(&oob_loss, DType::F32)
        .into_iter()
        .chain(decode_floats(&oob_lse, DType::F32))
    {
        assert!(v.is_nan() && v.to_bits() == 0x7FC0_0000);
    }
    let go2 = TestTensor::floats(&ctx, &[2], &[1.0, 1.0], DType::F32)?;
    let lse_t = TestTensor::from_buf(oob_lse, &[2], DType::F32);
    let vc_t = TestTensor::from_buf(oob_vc, &[1], DType::U64);
    let oob_g = ctx.run_softcap15_ce_backward_lse(
        go2.view(),
        oob_l.view(),
        oob_t.view(),
        lse_t.view(),
        vc_t.view(),
        oob_opts,
        2,
        8,
        1.0,
    )?;
    assert!(decode_floats(&oob_g, DType::F16).iter().all(|&v| v == 0.0));

    // rows == 0 edge case across all 3 reduction modes.
    let z_l = TestTensor::zeros(&ctx, &[0, 8], DType::BF16)?;
    let z_t = TestTensor::zeros(&ctx, &[0], DType::I64)?;
    for red in [ReductionMode::None, ReductionMode::Sum, ReductionMode::Mean] {
        let opts = CrossEntropyOpts {
            ignore_index: -100,
            label_smoothing: 0.0,
            reduction: red,
        };
        let (sh, lb, lseb, vcb) = ctx.run_softcap15_ce_forward(z_l.view(), z_t.view(), opts)?;
        assert_eq!(lseb.len(), 0);
        assert_eq!(
            u64::from_le_bytes(vcb.read_to_host_bytes()?[..8].try_into().unwrap()),
            0
        );
        match red {
            ReductionMode::None => {
                assert_eq!(sh, Shape::new(&[0]));
                assert_eq!(lb.len(), 0);
            }
            ReductionMode::Sum => assert_eq!(decode_floats(&lb, DType::F32), vec![0.0]),
            ReductionMode::Mean => assert!(decode_floats(&lb, DType::F32)[0].is_nan()),
        }
        let go = if red == ReductionMode::None {
            TestTensor::zeros(&ctx, &[0], DType::F32)?
        } else {
            TestTensor::floats(&ctx, &[], &[1.0], DType::F32)?
        };
        let lse0 = TestTensor::from_buf(lseb, &[0], DType::F32);
        let vc0 = TestTensor::from_buf(vcb, &[1], DType::U64);
        let gb0 = ctx.run_softcap15_ce_backward_lse(
            go.view(),
            z_l.view(),
            z_t.view(),
            lse0.view(),
            vc0.view(),
            opts,
            0,
            8,
            1.0,
        )?;
        assert_eq!(gb0.len(), 0);
    }
    Ok(())
}

#[test]
fn embedding_cast_and_backward_typed_parity_and_oob_zeroing() -> FireResult<()> {
    let ctx = new_mock_cuda_context(862)?;
    let vocab = 6usize;
    let idx_vals: [i64; 6] = [2, -1, 0, 2, 6, 5];
    let idx_bytes: Vec<u8> = idx_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let idx = TestTensor::from_bytes(&ctx, &[2, 3], &idx_bytes, DType::I64)?;

    for dim in [16usize, 13usize] {
        let w_vals = det_vals(vocab * dim, 11, 0.25);
        let mut exp_fwd = vec![0.0f32; idx_vals.len() * dim];
        for (r, &tok) in idx_vals.iter().enumerate() {
            if tok >= 0 && (tok as usize) < vocab {
                exp_fwd[r * dim..(r + 1) * dim]
                    .copy_from_slice(&w_vals[(tok as usize) * dim..(tok as usize + 1) * dim]);
            }
        }
        for (w_dt, out_dt, tol) in [
            (DType::F32, DType::F16, 2e-3f32),
            (DType::F32, DType::BF16, 2e-2f32),
            (DType::F16, DType::F32, 2e-3f32),
            (DType::BF16, DType::F32, 2e-2f32),
            (DType::F16, DType::BF16, 2e-2f32),
        ] {
            let w = TestTensor::floats(&ctx, &[vocab, dim], &w_vals, w_dt)?;
            let out = ctx.run_embedding_cast(w.view(), idx.view(), out_dt)?;
            assert_close(
                &format!("embed_cast d={dim} {w_dt}->{out_dt}"),
                &decode_floats(&out, out_dt),
                &exp_fwd,
                tol,
            );
        }

        let go_vals = det_vals(idx_vals.len() * dim, 29, 0.3);
        let mut exp_gw = vec![0.0f32; vocab * dim];
        for (r, &tok) in idx_vals.iter().enumerate() {
            if tok >= 0 && (tok as usize) < vocab {
                for c in 0..dim {
                    exp_gw[(tok as usize) * dim + c] += go_vals[r * dim + c];
                }
            }
        }
        for (go_dt, tol) in [(DType::F16, 4e-3f32), (DType::BF16, 3e-2f32)] {
            let go = TestTensor::floats(&ctx, &[2, 3, dim], &go_vals, go_dt)?;
            let b0 = mock_cuda_launch_count();
            let gw_f32 =
                ctx.run_embedding_backward_typed(go.view(), idx.view(), vocab, dim, DType::F32)?;
            assert!(mock_cuda_launch_count() > b0);
            assert_close(
                "embed_bwd_f32",
                &decode_floats(&gw_f32, DType::F32),
                &exp_gw,
                tol,
            );

            let b1 = mock_cuda_launch_count();
            let gw_16 =
                ctx.run_embedding_backward_typed(go.view(), idx.view(), vocab, dim, go_dt)?;
            assert!(mock_cuda_launch_count() > b1);
            assert_close(
                "embed_bwd_16",
                &decode_floats(&gw_16, go_dt),
                &exp_gw,
                tol * 2.0,
            );
        }
    }
    Ok(())
}

#[test]
fn qk_rope_rms_norm_forward_and_backward_mha_gqa_and_conj_parity() -> FireResult<()> {
    let ctx = new_mock_cuda_context(863)?;
    for &(b, t, hq, hk, d) in &[
        (2usize, 3usize, 4usize, 4usize, 128usize),
        (2, 3, 6, 2, 128),
        (2, 3, 4, 2, 64),
    ] {
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let q =
                TestTensor::floats(&ctx, &[b, t, hq, d], &det_vals(b * t * hq * d, 5, 0.2), dt)?;
            let k =
                TestTensor::floats(&ctx, &[b, t, hk, d], &det_vals(b * t * hk * d, 13, 0.2), dt)?;
            let cos =
                TestTensor::floats(&ctx, &[1, t, 1, d / 2], &det_vals(t * (d / 2), 21, 0.1), dt)?;
            let sin =
                TestTensor::floats(&ctx, &[1, t, 1, d / 2], &det_vals(t * (d / 2), 37, 0.1), dt)?;
            let gq = TestTensor::floats(
                &ctx,
                &[b, t, hq, d],
                &det_vals(b * t * hq * d, 41, 0.15),
                dt,
            )?;
            let gk = TestTensor::floats(
                &ctx,
                &[b, t, hk, d],
                &det_vals(b * t * hk * d, 53, 0.15),
                dt,
            )?;

            for conj in [false, true] {
                let c0 = mock_cuda_launch_count();
                let (yq, yk, rq, rk) = ctx.run_qk_rope_rms_norm(
                    q.view(),
                    k.view(),
                    cos.view(),
                    sin.view(),
                    1e-6,
                    1.25,
                    0.85,
                    conj,
                )?;
                assert!(mock_cuda_launch_count() > c0);

                let (yq_ref, rq_ref) =
                    ctx.run_rope_rms_norm(q.view(), cos.view(), sin.view(), 1e-6, 1.25, conj)?;
                let (yk_ref, rk_ref) =
                    ctx.run_rope_rms_norm(k.view(), cos.view(), sin.view(), 1e-6, 0.85, conj)?;
                assert_eq!(yq.read_to_host_bytes()?, yq_ref.read_to_host_bytes()?);
                assert_eq!(yk.read_to_host_bytes()?, yk_ref.read_to_host_bytes()?);
                assert_eq!(rq.read_to_host_bytes()?, rq_ref.read_to_host_bytes()?);
                assert_eq!(rk.read_to_host_bytes()?, rk_ref.read_to_host_bytes()?);

                let yq_t = TestTensor::from_buf(yq, &[b, t, hq, d], dt);
                let yk_t = TestTensor::from_buf(yk, &[b, t, hk, d], dt);
                let rq_t = TestTensor::from_buf(rq, &[b, t, hq], DType::F32);
                let rk_t = TestTensor::from_buf(rk, &[b, t, hk], DType::F32);
                let c1 = mock_cuda_launch_count();
                let (dq, dk) = ctx.run_qk_rope_rms_norm_backward(
                    gq.view(),
                    gk.view(),
                    yq_t.view(),
                    yk_t.view(),
                    rq_t.view(),
                    rk_t.view(),
                    cos.view(),
                    sin.view(),
                    1.25,
                    0.85,
                    conj,
                )?;
                assert!(mock_cuda_launch_count() > c1);

                let dq_ref = ctx.run_rope_rms_norm_backward(
                    gq.view(),
                    yq_t.view(),
                    rq_t.view(),
                    cos.view(),
                    sin.view(),
                    1.25,
                    conj,
                )?;
                let dk_ref = ctx.run_rope_rms_norm_backward(
                    gk.view(),
                    yk_t.view(),
                    rk_t.view(),
                    cos.view(),
                    sin.view(),
                    0.85,
                    conj,
                )?;
                assert_eq!(dq.read_to_host_bytes()?, dq_ref.read_to_host_bytes()?);
                assert_eq!(dk.read_to_host_bytes()?, dk_ref.read_to_host_bytes()?);
            }
        }
    }
    Ok(())
}

#[test]
fn qkv_split_and_pack_last_dim_aligned_unaligned_and_null_zero_fill() -> FireResult<()> {
    let ctx = new_mock_cuda_context(864)?;
    for &(rows, dq, dk, dv) in &[(4usize, 16usize, 8usize, 8usize), (3, 5, 3, 7)] {
        let d_tot = dq + dk + dv;
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let eb = dt.byte_size();
            let raw = encode_floats(&det_vals(rows * d_tot, 19, 0.5), dt);
            let qkv = TestTensor::from_bytes(&ctx, &[rows, d_tot], &raw, dt)?;

            let (q_b, k_b, v_b) = ctx.run_qkv_split_last_dim(qkv.view(), dq, dk, dv)?;
            let q = TestTensor::from_buf(q_b, &[rows, dq], dt);
            let k = TestTensor::from_buf(k_b, &[rows, dk], dt);
            let v = TestTensor::from_buf(v_b, &[rows, dv], dt);

            let full = ctx.run_qkv_pack_last_dim(
                Some(q.view()),
                Some(k.view()),
                Some(v.view()),
                rows,
                dq,
                dk,
                dv,
                dt,
            )?;
            assert_eq!(full.read_to_host_bytes()?, raw);

            let only_k =
                ctx.run_qkv_pack_last_dim(None, Some(k.view()), None, rows, dq, dk, dv, dt)?;
            let got = only_k.read_to_host_bytes()?;
            for r in 0..rows {
                let rb = r * d_tot * eb;
                assert!(got[rb..rb + dq * eb].iter().all(|&b| b == 0));
                assert_eq!(
                    &got[rb + dq * eb..rb + (dq + dk) * eb],
                    &raw[rb + dq * eb..rb + (dq + dk) * eb]
                );
                assert!(got[rb + (dq + dk) * eb..rb + d_tot * eb]
                    .iter()
                    .all(|&b| b == 0));
            }

            let all_none = ctx.run_qkv_pack_last_dim(None, None, None, rows, dq, dk, dv, dt)?;
            assert!(all_none.read_to_host_bytes()?.iter().all(|&b| b == 0));
        }
    }
    Ok(())
}
