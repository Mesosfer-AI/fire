use crate::igpu::pool::IgpuBuffer;
use crate::igpu::IgpuContext;
use crate::TensorView;
use crate::{require_igpu, StorageBuffer};
use fire_types::Strides;
use fire_types::{DType, Shape};

fn igpu_f32(ctx: &IgpuContext, vals: &[f32]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc f32"))
}

fn igpu_f64(ctx: &IgpuContext, vals: &[f64]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc f64"))
}

fn igpu_bf16(ctx: &IgpuContext, vals: &[f32]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = (v.to_bits() >> 16) as u16;
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc bf16"))
}

fn igpu_i32(ctx: &IgpuContext, vals: &[i32]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc i32"))
}

fn igpu_i64(ctx: &IgpuContext, vals: &[i64]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc i64"))
}

fn igpu_bool(ctx: &IgpuContext, vals: &[bool]) -> StorageBuffer {
    let bytes: Vec<u8> = vals.iter().map(|&b| u8::from(b)).collect();
    StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc bool"))
}

fn read_f32(buf: &IgpuBuffer) -> Vec<f32> {
    let bytes = buf.read_to_host_bytes().expect("read f32");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_f64(buf: &IgpuBuffer) -> Vec<f64> {
    let bytes = buf.read_to_host_bytes().expect("read f64");
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

fn read_bf16(buf: &IgpuBuffer) -> Vec<f32> {
    let bytes = buf.read_to_host_bytes().expect("read bf16");
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
        .collect()
}

fn read_i64(buf: &IgpuBuffer) -> Vec<i64> {
    let bytes = buf.read_to_host_bytes().expect("read i64");
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

fn tv<'a>(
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

fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if x.is_nan() && y.is_nan() {
            continue;
        }
        if x.is_infinite() && y.is_infinite() && x.is_sign_positive() == y.is_sign_positive() {
            continue;
        }
        let diff = (x - y).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got {x}, expected {y} (diff {diff} > tol {tol})"
        );
    }
}

#[test]
fn wave14_igpu_flex_attention_all_modes_and_gradcheck() {
    if !crate::igpu_is_available() {
        if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
            return;
        }
        panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
    }
    let ctx = require_igpu().expect("OpenCL iGPU context");
    let (b, hq, hkv, tq, tk, d, dv) = (1usize, 4, 2, 4, 4, 4, 3);
    let sq = Shape::new(&[b, hq, tq, d]);
    let sk = Shape::new(&[b, hkv, tk, d]);
    let sv = Shape::new(&[b, hkv, tk, dv]);
    let so = Shape::new(&[b, hq, tq, dv]);
    let slse = Shape::new(&[b, hq, tq]);
    let stq = Strides::contiguous(&sq);
    let stk = Strides::contiguous(&sk);
    let stv = Strides::contiguous(&sv);
    let sto = Strides::contiguous(&so);
    let stlse = Strides::contiguous(&slse);

    let q_vals: Vec<f32> = (0..sq.numel())
        .map(|i| ((i as f32) * 0.37).sin() * 0.7)
        .collect();
    let k_vals: Vec<f32> = (0..sk.numel())
        .map(|i| ((i as f32) * 0.53).cos() * 0.6)
        .collect();
    let v_vals: Vec<f32> = (0..sv.numel())
        .map(|i| ((i as f32) * 0.29).sin() * 0.8)
        .collect();
    let go_vals: Vec<f32> = (0..so.numel())
        .map(|i| ((i as f32) * 0.41).cos() * 0.5)
        .collect();

    let q_buf = igpu_f32(ctx, &q_vals);
    let k_buf = igpu_f32(ctx, &k_vals);
    let v_buf = igpu_f32(ctx, &v_vals);
    let go_buf = igpu_f32(ctx, &go_vals);

    let sbias = Shape::new(&[1, hq, 1, tk]);
    let stbias = Strides::contiguous(&sbias);
    let bias_vals: Vec<f32> = (0..sbias.numel())
        .map(|i| ((i as f32) * 0.21).sin() * 0.3)
        .collect();
    let bias_buf = igpu_f32(ctx, &bias_vals);

    let sdoc = Shape::new(&[b, tq]);
    let stdoc = Strides::contiguous(&sdoc);
    let doc_buf = igpu_i32(ctx, &[0, 0, 1, 1]);

    let sslope = Shape::new(&[hq]);
    let stslope = Strides::contiguous(&sslope);
    let slope_buf = igpu_f32(ctx, &[0.5, 0.25, 0.125, 0.0625]);

    let sbm = Shape::new(&[1, 1, tq, tk]);
    let stbm = Strides::contiguous(&sbm);
    // Row 0 completely masked to verify zero-NaN all-masked handling!
    let bm_vals = vec![
        false, false, false, false, // row 0 all-masked
        true, true, false, false, // row 1
        true, true, true, false, // row 2
        false, true, true, true, // row 3
    ];
    let bm_buf = igpu_bool(ctx, &bm_vals);

    let scale = 0.5f32;
    let softcap = 2.5f32;
    let window = 2i32;

    // Test all 8 score_mod codes + block_mask + analytical finite-difference gradcheck.
    for code in 0u8..=7u8 {
        let opt_bias = (code == 7).then(|| tv(&bias_buf, &sbias, &stbias, DType::F32));
        let opt_doc = (code == 6).then(|| tv(&doc_buf, &sdoc, &stdoc, DType::I32));
        let opt_slopes = (code == 3).then(|| tv(&slope_buf, &sslope, &stslope, DType::F32));
        let opt_bm = (code == 0).then(|| tv(&bm_buf, &sbm, &stbm, DType::Bool));

        let (out_buf, lse_buf, _, _) = ctx
            .run_flex_attention_fwd(
                tv(&q_buf, &sq, &stq, DType::F32),
                tv(&k_buf, &sk, &stk, DType::F32),
                tv(&v_buf, &sv, &stv, DType::F32),
                opt_bias,
                opt_bm,
                opt_doc,
                opt_slopes,
                code,
                scale,
                softcap,
                window,
            )
            .expect("flex fwd");
        let out_host = read_f32(&out_buf);
        let lse_host = read_f32(&lse_buf);
        assert!(
            out_host.iter().all(|x| !x.is_nan()),
            "code={code}: out has NaN"
        );
        if code == 0 {
            // Row 0 of every head is all-masked -> out == 0.0, lse == -inf
            for h in 0..hq {
                assert_eq!(lse_host[h * tq], f32::NEG_INFINITY);
                for j in 0..dv {
                    assert_eq!(out_host[(h * tq) * dv + j], 0.0);
                }
            }
        }

        let out_s = StorageBuffer::Igpu(out_buf);
        let lse_s = StorageBuffer::Igpu(lse_buf);
        let (dq_b, dk_b, dv_b, db_opt, _, _) = ctx
            .run_flex_attention_bwd(
                tv(&go_buf, &so, &sto, DType::F32),
                tv(&q_buf, &sq, &stq, DType::F32),
                tv(&k_buf, &sk, &stk, DType::F32),
                tv(&v_buf, &sv, &stv, DType::F32),
                tv(&out_s, &so, &sto, DType::F32),
                tv(&lse_s, &slse, &stlse, DType::F32),
                opt_bias,
                opt_bm,
                opt_doc,
                opt_slopes,
                code,
                scale,
                softcap,
                window,
            )
            .expect("flex bwd");

        let dq = read_f32(&dq_b);
        let dk = read_f32(&dk_b);
        let dv_g = read_f32(&dv_b);
        assert!(dq.iter().all(|x| !x.is_nan()), "code={code}: dq has NaN");
        assert!(dk.iter().all(|x| !x.is_nan()), "code={code}: dk has NaN");
        assert!(dv_g.iter().all(|x| !x.is_nan()), "code={code}: dv has NaN");

        // Finite-difference spot-check on SoftcapCausal (5) and BiasTensor (7)
        if code == 5 || code == 7 {
            let eps = 1e-3f32;
            let loss_of = |qv: &[f32], kv: &[f32], vv: &[f32], bv: &[f32]| -> f32 {
                let qb = igpu_f32(ctx, qv);
                let kb = igpu_f32(ctx, kv);
                let vb = igpu_f32(ctx, vv);
                let bb = igpu_f32(ctx, bv);
                let ob = (code == 7).then(|| tv(&bb, &sbias, &stbias, DType::F32));
                let (o, _, _, _) = ctx
                    .run_flex_attention_fwd(
                        tv(&qb, &sq, &stq, DType::F32),
                        tv(&kb, &sk, &stk, DType::F32),
                        tv(&vb, &sv, &stv, DType::F32),
                        ob,
                        None,
                        None,
                        None,
                        code,
                        scale,
                        softcap,
                        window,
                    )
                    .expect("fd fwd");
                read_f32(&o)
                    .iter()
                    .zip(&go_vals)
                    .map(|(&a, &g)| a * g)
                    .sum()
            };
            for idx in [0, 7, 19, sq.numel() - 1] {
                let mut qp = q_vals.clone();
                let mut qm = q_vals.clone();
                qp[idx] += eps;
                qm[idx] -= eps;
                let fd = (loss_of(&qp, &k_vals, &v_vals, &bias_vals)
                    - loss_of(&qm, &k_vals, &v_vals, &bias_vals))
                    / (2.0 * eps);
                assert!(
                    (dq[idx] - fd).abs() < 2e-3,
                    "code={code} dQ[{idx}]: analytical={} vs fd={fd}",
                    dq[idx]
                );
            }
            for idx in [0, 5, sk.numel() - 1] {
                let mut kp = k_vals.clone();
                let mut km = k_vals.clone();
                kp[idx] += eps;
                km[idx] -= eps;
                let fd = (loss_of(&q_vals, &kp, &v_vals, &bias_vals)
                    - loss_of(&q_vals, &km, &v_vals, &bias_vals))
                    / (2.0 * eps);
                assert!(
                    (dk[idx] - fd).abs() < 2e-3,
                    "code={code} dK[{idx}]: analytical={} vs fd={fd}",
                    dk[idx]
                );
            }
            for idx in [0, 4, sv.numel() - 1] {
                let mut vp = v_vals.clone();
                let mut vm = v_vals.clone();
                vp[idx] += eps;
                vm[idx] -= eps;
                let fd = (loss_of(&q_vals, &k_vals, &vp, &bias_vals)
                    - loss_of(&q_vals, &k_vals, &vm, &bias_vals))
                    / (2.0 * eps);
                assert!(
                    (dv_g[idx] - fd).abs() < 2e-3,
                    "code={code} dV[{idx}]: analytical={} vs fd={fd}",
                    dv_g[idx]
                );
            }
            if code == 7 {
                let db = read_f32(db_opt.as_ref().expect("dbias"));
                assert_eq!(db.len(), sbias.numel());
                for idx in 0..sbias.numel() {
                    let mut bp = bias_vals.clone();
                    let mut bm = bias_vals.clone();
                    bp[idx] += eps;
                    bm[idx] -= eps;
                    let fd = (loss_of(&q_vals, &k_vals, &v_vals, &bp)
                        - loss_of(&q_vals, &k_vals, &v_vals, &bm))
                        / (2.0 * eps);
                    assert!(
                        (db[idx] - fd).abs() < 2e-3,
                        "code=7 dBias[{idx}]: analytical={} vs fd={fd}",
                        db[idx]
                    );
                }
            }
        }
    }

    // Verify BF16 and F64 paths compile & run natively with zero errors.
    let q_bf = igpu_bf16(ctx, &q_vals);
    let k_bf = igpu_bf16(ctx, &k_vals);
    let v_bf = igpu_bf16(ctx, &v_vals);
    let (out_bf, lse_bf, _, _) = ctx
        .run_flex_attention_fwd(
            tv(&q_bf, &sq, &stq, DType::BF16),
            tv(&k_bf, &sk, &stk, DType::BF16),
            tv(&v_bf, &sv, &stv, DType::BF16),
            None,
            None,
            None,
            None,
            1,
            scale,
            softcap,
            window,
        )
        .expect("flex bf16 fwd");
    assert_eq!(read_bf16(&out_bf).len(), so.numel());
    assert_eq!(read_f32(&lse_bf).len(), slse.numel());

    let q64: Vec<f64> = q_vals.iter().map(|&x| f64::from(x)).collect();
    let k64: Vec<f64> = k_vals.iter().map(|&x| f64::from(x)).collect();
    let v64: Vec<f64> = v_vals.iter().map(|&x| f64::from(x)).collect();
    let qb64 = igpu_f64(ctx, &q64);
    let kb64 = igpu_f64(ctx, &k64);
    let vb64 = igpu_f64(ctx, &v64);
    let (out_64, lse_64, _, _) = ctx
        .run_flex_attention_fwd(
            tv(&qb64, &sq, &stq, DType::F64),
            tv(&kb64, &sk, &stk, DType::F64),
            tv(&vb64, &sv, &stv, DType::F64),
            None,
            None,
            None,
            None,
            5,
            scale,
            softcap,
            window,
        )
        .expect("flex f64 fwd");
    assert_eq!(read_f64(&out_64).len(), so.numel());
    assert_eq!(read_f64(&lse_64).len(), slse.numel());

    // Verify coarse block_mask [1, 1, 2, 2] on Tq=4, Tk=4 + default Alibi (slopes=None)
    let scoarse = Shape::new(&[1, 1, 2, 2]);
    let stcoarse = Strides::contiguous(&scoarse);
    let coarse_bm = igpu_bool(ctx, &[false, false, true, true]);
    let (o_c, lse_c, _, _) = ctx
        .run_flex_attention_fwd(
            tv(&q_buf, &sq, &stq, DType::F32),
            tv(&k_buf, &sk, &stk, DType::F32),
            tv(&v_buf, &sv, &stv, DType::F32),
            None,
            Some(tv(&coarse_bm, &scoarse, &stcoarse, DType::Bool)),
            None,
            None,
            3, // Alibi with default slopes (None)
            scale,
            softcap,
            window,
        )
        .expect("flex coarse block_mask + default alibi");
    let lse_cv = read_f32(&lse_c);
    let o_cv = read_f32(&o_c);
    // First block rows (qi=0,1) are completely masked -> out=0.0, lse=-inf
    for h in 0..hq {
        assert_eq!(lse_cv[h * tq], f32::NEG_INFINITY);
        assert_eq!(lse_cv[h * tq + 1], f32::NEG_INFINITY);
        assert!(lse_cv[h * tq + 2].is_finite());
        assert!(lse_cv[h * tq + 3].is_finite());
    }
    assert!(o_cv.iter().all(|v| v.is_finite()));
}

#[test]
fn wave14_igpu_channels_last_and_as_strided_scatter() {
    if !crate::igpu_is_available() {
        if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
            return;
        }
        panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
    }
    let ctx = require_igpu().expect("OpenCL iGPU context");
    // channels_last_permute: [N=2, C=3, H=2, W=2] -> NHWC physical strides [12, 1, 6, 3]
    let sh = Shape::new(&[2, 3, 2, 2]);
    let st = Strides::contiguous(&sh);
    let vals: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let x_buf = igpu_f32(ctx, &vals);
    let dst_strides = [12usize, 1, 6, 3];
    let (out_buf, _, _) = ctx
        .run_channels_last_permute(tv(&x_buf, &sh, &st, DType::F32), &dst_strides, 24)
        .expect("channels_last_permute");
    let got = read_f32(&out_buf);
    for n in 0..2 {
        for c in 0..3 {
            for h in 0..2 {
                for w in 0..2 {
                    let src_i = ((n * 3 + c) * 2 + h) * 2 + w;
                    let dst_i = n * 12 + c + h * 6 + w * 3;
                    assert_eq!(got[dst_i], vals[src_i]);
                }
            }
        }
    }

    // as_strided_scatter: scatter 2x2 into 4x4 diagonal/strided slice with offset 1
    let s_base = Shape::new(&[4, 4]);
    let st_base = Strides::contiguous(&s_base);
    let base_vals = vec![1.0f32; 16];
    let base_buf = igpu_f32(ctx, &base_vals);

    let s_src = Shape::new(&[2, 2]);
    let st_src = Strides::contiguous(&s_src);
    let src_buf = igpu_f32(ctx, &[10.0, 20.0, 30.0, 40.0]);

    let (scat_buf, _, _) = ctx
        .run_as_strided_scatter(
            tv(&base_buf, &s_base, &st_base, DType::F32),
            tv(&src_buf, &s_src, &st_src, DType::F32),
            &[2, 2],
            &[5, 2],
            1,
        )
        .expect("as_strided_scatter");
    let scat = read_f32(&scat_buf);
    let mut expected = vec![1.0f32; 16];
    expected[1] = 10.0;
    expected[3] = 20.0;
    expected[6] = 30.0;
    expected[8] = 40.0;
    assert_eq!(scat, expected);
}

#[test]
fn wave14_igpu_conv_tbc_fwd_and_bwd() {
    if !crate::igpu_is_available() {
        if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
            return;
        }
        panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
    }
    let ctx = require_igpu().expect("OpenCL iGPU context");
    let (t, b, cin, kw, cout, pad) = (4usize, 2, 3, 3, 5, 1);
    let si = Shape::new(&[t, b, cin]);
    let sw = Shape::new(&[kw, cin, cout]);
    let sb = Shape::new(&[cout]);
    let so = Shape::new(&[t + 2 * pad - kw + 1, b, cout]);
    let (sti, stw, stb, sto) = (
        Strides::contiguous(&si),
        Strides::contiguous(&sw),
        Strides::contiguous(&sb),
        Strides::contiguous(&so),
    );
    let iv: Vec<f32> = (0..si.numel()).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let wv: Vec<f32> = (0..sw.numel()).map(|i| ((i as f32) * 0.3).sin()).collect();
    let bv: Vec<f32> = (0..sb.numel()).map(|i| (i as f32) * 0.25).collect();
    let gov: Vec<f32> = (0..so.numel()).map(|i| ((i as f32) * 0.7).cos()).collect();

    let ib = igpu_f32(ctx, &iv);
    let wb = igpu_f32(ctx, &wv);
    let bb = igpu_f32(ctx, &bv);
    let gob = igpu_f32(ctx, &gov);

    let (out_buf, _, _) = ctx
        .run_conv_tbc_fwd(
            tv(&ib, &si, &sti, DType::F32),
            tv(&wb, &sw, &stw, DType::F32),
            tv(&bb, &sb, &stb, DType::F32),
            pad,
        )
        .expect("conv_tbc_fwd");
    let out_got = read_f32(&out_buf);

    // Reference CPU calculation
    let tout = t + 2 * pad - kw + 1;
    let mut out_ref = vec![0.0f32; so.numel()];
    for to in 0..tout {
        for bi in 0..b {
            for co in 0..cout {
                let mut acc = bv[co];
                for k in 0..kw {
                    let ti = (to + k) as isize - pad as isize;
                    if ti >= 0 && (ti as usize) < t {
                        for ci in 0..cin {
                            acc += iv[((ti as usize) * b + bi) * cin + ci]
                                * wv[(k * cin + ci) * cout + co];
                        }
                    }
                }
                out_ref[(to * b + bi) * cout + co] = acc;
            }
        }
    }
    assert_close(&out_got, &out_ref, 1e-4, "conv_tbc_fwd");

    let (dx_b, dw_b, db_b, _, _) = ctx
        .run_conv_tbc_bwd(
            tv(&gob, &so, &sto, DType::F32),
            tv(&ib, &si, &sti, DType::F32),
            tv(&wb, &sw, &stw, DType::F32),
            pad,
        )
        .expect("conv_tbc_bwd");
    let dx = read_f32(&dx_b);
    let dw = read_f32(&dw_b);
    let db = read_f32(&db_b);

    // Exact reference gradients
    let mut dx_ref = vec![0.0f32; si.numel()];
    let mut dw_ref = vec![0.0f32; sw.numel()];
    let mut db_ref = vec![0.0f32; sb.numel()];
    for to in 0..tout {
        for bi in 0..b {
            for co in 0..cout {
                let g = gov[(to * b + bi) * cout + co];
                db_ref[co] += g;
                for k in 0..kw {
                    let ti = (to + k) as isize - pad as isize;
                    if ti >= 0 && (ti as usize) < t {
                        for ci in 0..cin {
                            dx_ref[((ti as usize) * b + bi) * cin + ci] +=
                                g * wv[(k * cin + ci) * cout + co];
                            dw_ref[(k * cin + ci) * cout + co] +=
                                g * iv[((ti as usize) * b + bi) * cin + ci];
                        }
                    }
                }
            }
        }
    }
    assert_close(&dx, &dx_ref, 1e-4, "conv_tbc_bwd dx");
    assert_close(&dw, &dw_ref, 1e-4, "conv_tbc_bwd dw");
    assert_close(&db, &db_ref, 1e-4, "conv_tbc_bwd db");
}

#[test]
fn wave14_igpu_fractional_max_pool_2d_and_3d() {
    if !crate::igpu_is_available() {
        if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
            return;
        }
        panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
    }
    let ctx = require_igpu().expect("OpenCL iGPU context");
    // 2D parity against verified PyTorch 2.14.1 output:
    // x2 = arange(1..=49).reshape(1, 1, 7, 7), s = [[[0.9, 0.1]]], k=(2,2), out=(4,4)
    let s2 = Shape::new(&[1, 1, 7, 7]);
    let st2 = Strides::contiguous(&s2);
    let x2: Vec<f32> = (1..=49).map(|i| i as f32).collect();
    let x2_buf = igpu_f32(ctx, &x2);
    let srs2 = Shape::new(&[1, 1, 2]);
    let strs2 = Strides::contiguous(&srs2);
    let rs2_buf = igpu_f32(ctx, &[0.9, 0.1]);

    let (o2_buf, idx2_buf, _, _) = ctx
        .run_fractional_max_pool2d_fwd(
            tv(&x2_buf, &s2, &st2, DType::F32),
            [2, 2],
            [4, 4],
            tv(&rs2_buf, &srs2, &strs2, DType::F32),
        )
        .expect("frac_pool2d_fwd");
    let idx2 = read_i64(&idx2_buf);
    // Expected starts: H=[0, 1, 3, 5] (+1 -> [1, 2, 4, 6]), W=[0, 2, 3, 5] (+1 -> [1, 3, 4, 6])
    let exp_rows = [1i64, 2, 4, 6];
    let exp_cols = [1i64, 3, 4, 6];
    for (oh, &r) in exp_rows.iter().enumerate() {
        for (ow, &c) in exp_cols.iter().enumerate() {
            assert_eq!(idx2[oh * 4 + ow], r * 7 + c);
        }
    }
    let o2 = read_f32(&o2_buf);
    for (k, &idx) in idx2.iter().enumerate() {
        assert_eq!(o2[k], x2[idx as usize]);
    }

    // 2D backward scatter-add
    let s_go2 = Shape::new(&[1, 1, 4, 4]);
    let st_go2 = Strides::contiguous(&s_go2);
    let go2_buf = igpu_f32(ctx, &[1.0f32; 16]);
    let idx2_s = StorageBuffer::Igpu(idx2_buf);
    let (gi2_buf, _, _) = ctx
        .run_fractional_max_pool2d_bwd(
            tv(&go2_buf, &s_go2, &st_go2, DType::F32),
            tv(&idx2_s, &s_go2, &st_go2, DType::I64),
            [1, 1, 7, 7],
        )
        .expect("frac_pool2d_bwd");
    let gi2 = read_f32(&gi2_buf);
    assert_eq!(gi2.iter().sum::<f32>(), 16.0);
    for &idx in &idx2 {
        assert_eq!(gi2[idx as usize], 1.0);
    }

    // 3D parity against verified PyTorch 2.14.1 output:
    // x3 = arange(1..=343).reshape(1, 1, 7, 7, 7), s=[[[0.9, 0.5, 0.1]]], k=(2,2,2), out=(4,4,4)
    let s3 = Shape::new(&[1, 1, 7, 7, 7]);
    let st3 = Strides::contiguous(&s3);
    let x3: Vec<f32> = (1..=343).map(|i| i as f32).collect();
    let x3_buf = igpu_f32(ctx, &x3);
    let srs3 = Shape::new(&[1, 1, 3]);
    let strs3 = Strides::contiguous(&srs3);
    let rs3_buf = igpu_f32(ctx, &[0.9, 0.5, 0.1]);

    let (_o3_buf, idx3_buf, _, _) = ctx
        .run_fractional_max_pool3d_fwd(
            tv(&x3_buf, &s3, &st3, DType::F32),
            [2, 2, 2],
            [4, 4, 4],
            tv(&rs3_buf, &srs3, &strs3, DType::F32),
        )
        .expect("frac_pool3d_fwd");
    let idx3 = read_i64(&idx3_buf);
    // Expected starts+1: D=[1, 3, 4, 6], H=[1, 3, 5, 6], W=[1, 2, 4, 6]
    assert_eq!(idx3[0], 49 + 7 + 1);
    assert_eq!(idx3[1], 49 + 7 + 2);
    assert_eq!(idx3[4], 49 + 3 * 7 + 1);
    assert_eq!(idx3[16], 3 * 49 + 7 + 1);

    let s_go3 = Shape::new(&[1, 1, 4, 4, 4]);
    let st_go3 = Strides::contiguous(&s_go3);
    let go3_buf = igpu_f32(ctx, &[2.0f32; 64]);
    let idx3_s = StorageBuffer::Igpu(idx3_buf);
    let (gi3_buf, _, _) = ctx
        .run_fractional_max_pool3d_bwd(
            tv(&go3_buf, &s_go3, &st_go3, DType::F32),
            tv(&idx3_s, &s_go3, &st_go3, DType::I64),
            [1, 1, 7, 7, 7],
        )
        .expect("frac_pool3d_bwd");
    let gi3 = read_f32(&gi3_buf);
    assert_eq!(gi3.iter().sum::<f32>(), 128.0);
}

#[test]
fn wave14_igpu_threshold_rrelu_bsr_and_sampled_addmm() {
    if !crate::igpu_is_available() {
        if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
            return;
        }
        panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
    }
    let ctx = require_igpu().expect("OpenCL iGPU context");

    // 1. threshold F32 & F64 (with NaN propagation & exact f64 threshold precision)
    let s5 = Shape::new(&[5]);
    let st5 = Strides::contiguous(&s5);
    let x_f32 = igpu_f32(ctx, &[-1.0, 0.0, 0.5, 1.0, f32::NAN]);
    let g_f32 = igpu_f32(ctx, &[1.0, 2.0, 3.0, 4.0, 5.0]);
    let (tf_buf, _, _) = ctx
        .run_threshold_fwd(tv(&x_f32, &s5, &st5, DType::F32), 0.5, -99.0)
        .expect("threshold_fwd f32");
    assert_close(
        &read_f32(&tf_buf),
        &[-99.0, -99.0, -99.0, 1.0, f32::NAN],
        0.0,
        "threshold_fwd",
    );
    let (tb_buf, _, _) = ctx
        .run_threshold_bwd(
            tv(&g_f32, &s5, &st5, DType::F32),
            tv(&x_f32, &s5, &st5, DType::F32),
            0.5,
        )
        .expect("threshold_bwd f32");
    assert_close(
        &read_f32(&tb_buf),
        &[0.0, 0.0, 0.0, 4.0, 5.0],
        0.0,
        "threshold_bwd",
    );

    let x_f64 = igpu_f64(ctx, &[-1.0, -0.0, 0.5, 1.0, f64::NAN]);
    let g_f64 = igpu_f64(ctx, &[1.0, 2.0, 3.0, 4.0, 5.0]);
    let (tf64_buf, _, _) = ctx
        .run_threshold_fwd(tv(&x_f64, &s5, &st5, DType::F64), 0.5, -99.0)
        .expect("threshold_fwd f64");
    let tf64 = read_f64(&tf64_buf);
    assert_eq!(tf64[0], -99.0);
    assert_eq!(tf64[1], -99.0);
    assert_eq!(tf64[2], -99.0);
    assert_eq!(tf64[3], 1.0);
    assert!(tf64[4].is_nan());

    let (tb64_buf, _, _) = ctx
        .run_threshold_bwd(
            tv(&g_f64, &s5, &st5, DType::F64),
            tv(&x_f64, &s5, &st5, DType::F64),
            0.5,
        )
        .expect("threshold_bwd f64");
    assert_eq!(read_f64(&tb64_buf), vec![0.0, 0.0, 0.0, 4.0, 5.0]);

    // Exact F64 threshold precision beyond f32 ULP (1.0 + 1e-12 vs 1.0 + 2e-12)
    let s3 = Shape::new(&[3]);
    let st3 = Strides::contiguous(&s3);
    let t_exact = 1.0f64 + 1e-12;
    let v_exact = -7.0f64 - 1e-12;
    let x_hi = igpu_f64(ctx, &[1.0, t_exact, 1.0 + 2e-12]);
    let (tf_hi, _, _) = ctx
        .run_threshold_fwd(tv(&x_hi, &s3, &st3, DType::F64), t_exact, v_exact)
        .expect("threshold_fwd f64 exact");
    assert_eq!(read_f64(&tf_hi), vec![v_exact, v_exact, 1.0 + 2e-12]);

    // 2. rrelu fwd & bwd
    let noise_f32 = igpu_f32(ctx, &[0.2, 0.3, 0.4, 0.5, 0.6]);
    let x_rr = igpu_f32(ctx, &[-2.0, 0.0, 3.0, -4.0, 5.0]);
    let (rf_buf, _, _) = ctx
        .run_rrelu_fwd(
            tv(&x_rr, &s5, &st5, DType::F32),
            tv(&noise_f32, &s5, &st5, DType::F32),
        )
        .expect("rrelu_fwd");
    assert_close(
        &read_f32(&rf_buf),
        &[-0.4, 0.0, 3.0, -2.0, 5.0],
        1e-6,
        "rrelu_fwd",
    );
    let (rb_buf, _, _) = ctx
        .run_rrelu_bwd(
            tv(&g_f32, &s5, &st5, DType::F32),
            tv(&x_rr, &s5, &st5, DType::F32),
            tv(&noise_f32, &s5, &st5, DType::F32),
        )
        .expect("rrelu_bwd");
    assert_close(
        &read_f32(&rb_buf),
        &[0.2, 0.6, 3.0, 2.0, 5.0],
        1e-6,
        "rrelu_bwd",
    );

    // 3. bsr_spmm: 2x2 blocks of size 2x2 (4x4 logical A) @ dense[4, 2]
    // Block (0, 0) = [[1, 2], [3, 4]], Block (1, 1) = [[5, 6], [7, 8]]
    let scrow = Shape::new(&[3]);
    let scol = Shape::new(&[2]);
    let svals = Shape::new(&[2, 2, 2]);
    let sdense = Shape::new(&[4, 2]);
    let (stcrow, stcol, stvals, stdense) = (
        Strides::contiguous(&scrow),
        Strides::contiguous(&scol),
        Strides::contiguous(&svals),
        Strides::contiguous(&sdense),
    );
    let crow_b = igpu_i64(ctx, &[0, 1, 2]);
    let col_b = igpu_i64(ctx, &[0, 1]);
    let vals_b = igpu_f32(ctx, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let dense_b = igpu_f32(ctx, &[1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 2.0]);
    let (bsr_out, _, _) = ctx
        .run_bsr_spmm(
            tv(&crow_b, &scrow, &stcrow, DType::I64),
            tv(&col_b, &scol, &stcol, DType::I64),
            tv(&vals_b, &svals, &stvals, DType::F32),
            tv(&dense_b, &sdense, &stdense, DType::F32),
            2,
            2,
            2,
            2,
        )
        .expect("bsr_spmm");
    // Row 0: [1, 2]@[1,0;0,1] = [1, 2]; Row 1: [3, 4]
    // Row 2: [5, 6]@[2,1;1,2] = [16, 17]; Row 3: [7, 8]@[2,1;1,2] = [22, 23]
    assert_close(
        &read_f32(&bsr_out),
        &[1.0, 2.0, 3.0, 4.0, 16.0, 17.0, 22.0, 23.0],
        1e-5,
        "bsr_spmm",
    );

    // 4. sampled_addmm_csr: M=4 (with empty rows 0 and 2!), K=2, N=3, nnz=3
    let scrow_s = Shape::new(&[5]);
    let scol_s = Shape::new(&[3]);
    let sm1 = Shape::new(&[4, 2]);
    let sm2 = Shape::new(&[2, 3]);
    let (stcrow_s, stcol_s, stm1, stm2) = (
        Strides::contiguous(&scrow_s),
        Strides::contiguous(&scol_s),
        Strides::contiguous(&sm1),
        Strides::contiguous(&sm2),
    );
    // Empty row 0, row 1 has cols (0, 2), empty row 2, row 3 has col (1)
    let crow_s = igpu_i32(ctx, &[0, 0, 2, 2, 3]);
    let col_s = igpu_i32(ctx, &[0, 2, 1]);
    let vals_s = igpu_f32(ctx, &[10.0, 20.0, 30.0]);
    let m1_s = igpu_f32(ctx, &[0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 4.0]);
    let m2_s = igpu_f32(ctx, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    // (1,0): 1*1 + 2*4 = 9 -> 0.5*10 + 2*9 = 23
    // (1,2): 1*3 + 2*6 = 15 -> 0.5*20 + 2*15 = 40
    // (3,1): 3*2 + 4*5 = 26 -> 0.5*30 + 2*26 = 67
    let (sam_out, _, _) = ctx
        .run_sampled_addmm_csr(
            tv(&crow_s, &scrow_s, &stcrow_s, DType::I32),
            tv(&col_s, &scol_s, &stcol_s, DType::I32),
            tv(&vals_s, &scol_s, &stcol_s, DType::F32),
            tv(&m1_s, &sm1, &stm1, DType::F32),
            tv(&m2_s, &sm2, &stm2, DType::F32),
            4,
            2,
            3,
            0.5,
            2.0,
        )
        .expect("sampled_addmm_csr");
    assert_close(
        &read_f32(&sam_out),
        &[23.0, 40.0, 67.0],
        1e-5,
        "sampled_addmm_csr",
    );
}

#[test]
fn wave14_igpu_f16_bf16_f64_multi_dtype_smoke() {
    if !crate::igpu_is_available() {
        if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
            return;
        }
        panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
    }
    let ctx = require_igpu().expect("OpenCL iGPU context");
    let fb_before = crate::execution_stats().cpu_fallback_ops;

    // Helper: upload f32 slice as target float dtype (F16/BF16/F64) via native iGPU cast
    let cast_to = |vals: &[f32], shape: &Shape, dt: DType| -> StorageBuffer {
        let src = igpu_f32(ctx, vals);
        if dt == DType::F32 {
            return src;
        }
        let st = Strides::contiguous(shape);
        let (buf, _, _) = ctx
            .run_cast(tv(&src, shape, &st, DType::F32), dt)
            .expect("igpu cast");
        StorageBuffer::Igpu(buf)
    };

    for dt in [DType::F16, DType::BF16, DType::F64] {
        // 1. conv_tbc fwd + bwd
        let si = Shape::new(&[3, 1, 2]);
        let sw = Shape::new(&[2, 2, 2]);
        let sb = Shape::new(&[2]);
        let so = Shape::new(&[2, 1, 2]);
        let (sti, stw, stb, sto) = (
            Strides::contiguous(&si),
            Strides::contiguous(&sw),
            Strides::contiguous(&sb),
            Strides::contiguous(&so),
        );
        let ib = cast_to(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &si, dt);
        let wb = cast_to(&[1.0, 0.0, 0.0, 1.0, 0.5, -0.5, 0.25, 0.75], &sw, dt);
        let bb = cast_to(&[0.5, -0.5], &sb, dt);
        let (out_c, _, _) = ctx
            .run_conv_tbc_fwd(
                tv(&ib, &si, &sti, dt),
                tv(&wb, &sw, &stw, dt),
                tv(&bb, &sb, &stb, dt),
                0,
            )
            .expect("conv_tbc fwd multi-dtype");
        let out_cs = StorageBuffer::Igpu(out_c);
        let (dx, dw, db, _, _) = ctx
            .run_conv_tbc_bwd(
                tv(&out_cs, &so, &sto, dt),
                tv(&ib, &si, &sti, dt),
                tv(&wb, &sw, &stw, dt),
                0,
            )
            .expect("conv_tbc bwd multi-dtype");
        assert_eq!(dx.len(), si.numel() * dt.byte_size());
        assert_eq!(dw.len(), sw.numel() * dt.byte_size());
        assert_eq!(db.len(), sb.numel() * dt.byte_size());

        // 2. fractional_max_pool2d fwd + bwd
        let sp = Shape::new(&[1, 1, 4, 4]);
        let stp = Strides::contiguous(&sp);
        let x_p: Vec<f32> = (1..=16).map(|i| i as f32).collect();
        let pb = cast_to(&x_p, &sp, dt);
        let srs = Shape::new(&[1, 1, 2]);
        let strs = Strides::contiguous(&srs);
        let rsb = cast_to(&[0.25, 0.5], &srs, dt);
        let (po, pi, _, _) = ctx
            .run_fractional_max_pool2d_fwd(
                tv(&pb, &sp, &stp, dt),
                [2, 2],
                [2, 2],
                tv(&rsb, &srs, &strs, dt),
            )
            .expect("fmp2d fwd multi-dtype");
        let spo = Shape::new(&[1, 1, 2, 2]);
        let stpo = Strides::contiguous(&spo);
        let po_s = StorageBuffer::Igpu(po);
        let pi_s = StorageBuffer::Igpu(pi);
        let (pgi, _, _) = ctx
            .run_fractional_max_pool2d_bwd(
                tv(&po_s, &spo, &stpo, dt),
                tv(&pi_s, &spo, &stpo, DType::I64),
                [1, 1, 4, 4],
            )
            .expect("fmp2d bwd multi-dtype");
        assert_eq!(pgi.len(), sp.numel() * dt.byte_size());

        // 3. threshold + rrelu fwd & bwd
        let s4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&s4);
        let xb = cast_to(&[-2.0, 0.0, 0.5, 2.0], &s4, dt);
        let nb = cast_to(&[0.25, 0.25, 0.25, 0.25], &s4, dt);
        let (tf, _, _) = ctx
            .run_threshold_fwd(tv(&xb, &s4, &st4, dt), 0.5, -1.0)
            .expect("threshold fwd multi-dtype");
        let tfs = StorageBuffer::Igpu(tf);
        let (tb, _, _) = ctx
            .run_threshold_bwd(tv(&tfs, &s4, &st4, dt), tv(&xb, &s4, &st4, dt), 0.5)
            .expect("threshold bwd multi-dtype");
        assert_eq!(tb.len(), s4.numel() * dt.byte_size());

        let (rf, _, _) = ctx
            .run_rrelu_fwd(tv(&xb, &s4, &st4, dt), tv(&nb, &s4, &st4, dt))
            .expect("rrelu fwd multi-dtype");
        let rfs = StorageBuffer::Igpu(rf);
        let (rb, _, _) = ctx
            .run_rrelu_bwd(
                tv(&rfs, &s4, &st4, dt),
                tv(&xb, &s4, &st4, dt),
                tv(&nb, &s4, &st4, dt),
            )
            .expect("rrelu bwd multi-dtype");
        assert_eq!(rb.len(), s4.numel() * dt.byte_size());

        // 4. bsr_spmm + sampled_addmm_csr
        let scrow = Shape::new(&[2]);
        let scol = Shape::new(&[1]);
        let svals = Shape::new(&[1, 2, 2]);
        let sdense = Shape::new(&[2, 2]);
        let (stcrow, stcol, stvals, stdense) = (
            Strides::contiguous(&scrow),
            Strides::contiguous(&scol),
            Strides::contiguous(&svals),
            Strides::contiguous(&sdense),
        );
        let crow_b = igpu_i32(ctx, &[0, 1]);
        let col_b = igpu_i32(ctx, &[0]);
        let vals_b = cast_to(&[1.0, 2.0, 3.0, 4.0], &svals, dt);
        let dense_b = cast_to(&[1.0, 0.0, 0.0, 1.0], &sdense, dt);
        let (bsr_o, _, _) = ctx
            .run_bsr_spmm(
                tv(&crow_b, &scrow, &stcrow, DType::I32),
                tv(&col_b, &scol, &stcol, DType::I32),
                tv(&vals_b, &svals, &stvals, dt),
                tv(&dense_b, &sdense, &stdense, dt),
                1,
                2,
                2,
                2,
            )
            .expect("bsr_spmm multi-dtype");
        assert_eq!(bsr_o.len(), 4 * dt.byte_size());

        let scrow2 = Shape::new(&[3]);
        let stcrow2 = Strides::contiguous(&scrow2);
        let crow2_b = igpu_i32(ctx, &[0, 1, 1]);
        let v1 = cast_to(&[5.0], &scol, dt);
        let (sam_o, _, _) = ctx
            .run_sampled_addmm_csr(
                tv(&crow2_b, &scrow2, &stcrow2, DType::I32),
                tv(&col_b, &scol, &stcol, DType::I32),
                tv(&v1, &scol, &stcol, dt),
                tv(&dense_b, &sdense, &stdense, dt),
                tv(&dense_b, &sdense, &stdense, dt),
                2,
                2,
                2,
                1.0,
                1.0,
            )
            .expect("sampled_addmm_csr multi-dtype");
        assert_eq!(sam_o.len(), dt.byte_size());
    }

    assert_eq!(
        crate::execution_stats().cpu_fallback_ops - fb_before,
        0,
        "Wave 14 multi-dtype OpenCL iGPU tests must incur zero CPU fallbacks"
    );
}

#[test]
fn wave14_igpu_semi_structured_2_4_mm_and_edge_validations() {
    if !crate::igpu_is_available() {
        if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
            return;
        }
        panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
    }
    let ctx = require_igpu().expect("OpenCL iGPU context");
    let fb_before = crate::execution_stats().cpu_fallback_ops;

    // 1. semi_structured_2_4_mm: M=2, K=8, N=3
    // Row 0: group 0 picks (0, 2) with values (2.0, -3.0); group 1 picks (1, 3) with values (4.0, 5.0)
    // Row 1: group 0 picks (1, 2) with values (-1.0, 0.5); group 1 picks (0, 3) with values (3.0, -2.0)
    let meta_vals: [u8; 4] = [2 << 2, 1 | (3 << 2), 1 | (2 << 2), 3 << 2];
    let comp_vals: [f32; 8] = [2.0, -3.0, 4.0, 5.0, -1.0, 0.5, 3.0, -2.0];
    let rhs_vals: Vec<f32> = (1..=24).map(|x| x as f32 * 0.25).collect();

    let s_comp = Shape::new(&[2, 4]);
    let s_meta = Shape::new(&[2, 2]);
    let s_rhs = Shape::new(&[8, 3]);
    let (st_comp, st_meta, st_rhs) = (
        Strides::contiguous(&s_comp),
        Strides::contiguous(&s_meta),
        Strides::contiguous(&s_rhs),
    );
    let comp_b = igpu_f32(ctx, &comp_vals);
    let meta_b = StorageBuffer::Igpu(ctx.alloc_from_bytes(&meta_vals).expect("meta"));
    let rhs_b = igpu_f32(ctx, &rhs_vals);

    let (out_f32, _, _) = ctx
        .run_semi_structured_2_4_mm(
            tv(&comp_b, &s_comp, &st_comp, DType::F32),
            tv(&meta_b, &s_meta, &st_meta, DType::U8),
            tv(&rhs_b, &s_rhs, &st_rhs, DType::F32),
            2,
            8,
            3,
        )
        .expect("semi_structured_2_4_mm f32");

    // Reference dense product
    let mut expected = [0.0f32; 6];
    for i in 0..2 {
        for g in 0..2 {
            let b = meta_vals[i * 2 + g];
            let i0 = (b & 3) as usize;
            let i1 = ((b >> 2) & 3) as usize;
            let v0 = comp_vals[i * 4 + 2 * g];
            let v1 = comp_vals[i * 4 + 2 * g + 1];
            for j in 0..3 {
                expected[i * 3 + j] +=
                    v0 * rhs_vals[(4 * g + i0) * 3 + j] + v1 * rhs_vals[(4 * g + i1) * 3 + j];
            }
        }
    }
    assert_close(
        &read_f32(&out_f32),
        &expected,
        1e-5,
        "semi_structured_2_4_mm f32",
    );

    // F64 parity
    let comp64 = igpu_f64(
        ctx,
        &comp_vals.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
    );
    let rhs64 = igpu_f64(
        ctx,
        &rhs_vals.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
    );
    let (out_f64, _, _) = ctx
        .run_semi_structured_2_4_mm(
            tv(&comp64, &s_comp, &st_comp, DType::F64),
            tv(&meta_b, &s_meta, &st_meta, DType::U8),
            tv(&rhs64, &s_rhs, &st_rhs, DType::F64),
            2,
            8,
            3,
        )
        .expect("semi_structured_2_4_mm f64");
    let got64 = read_f64(&out_f64);
    for (k, &e) in expected.iter().enumerate() {
        assert!((got64[k] - f64::from(e)).abs() < 1e-10);
    }

    // Invalid metadata (i0 >= i1 or upper bits non-zero) must fail even when n == 0
    let bad_meta = StorageBuffer::Igpu(
        ctx.alloc_from_bytes(&[0x12u8, 0x05u8, 0x05u8, 0x05u8])
            .expect("bad"),
    );
    let err_bad = ctx.run_semi_structured_2_4_mm(
        tv(&comp_b, &s_comp, &st_comp, DType::F32),
        tv(&bad_meta, &s_meta, &st_meta, DType::U8),
        tv(&rhs_b, &s_rhs, &st_rhs, DType::F32),
        2,
        8,
        3,
    );
    assert!(err_bad.is_err(), "invalid upper metadata bits must error");

    let s_rhs0 = Shape::new(&[8, 0]);
    let st_rhs0 = Strides::contiguous(&s_rhs0);
    let rhs0 = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).expect("empty rhs"));
    let err_bad_n0 = ctx.run_semi_structured_2_4_mm(
        tv(&comp_b, &s_comp, &st_comp, DType::F32),
        tv(&bad_meta, &s_meta, &st_meta, DType::U8),
        tv(&rhs0, &s_rhs0, &st_rhs0, DType::F32),
        2,
        8,
        0,
    );
    assert!(
        err_bad_n0.is_err(),
        "invalid metadata must error even when n == 0"
    );

    // 2. conv_tbc t_out == 0 boundary (t_in=2, pad=0, kw=3 => padded_plus_one=3 == kw => t_out=0)
    let si0 = Shape::new(&[2, 1, 2]);
    let sw0 = Shape::new(&[3, 2, 2]);
    let sb0 = Shape::new(&[2]);
    let ib0 = igpu_f32(ctx, &[1.0; 4]);
    let wb0 = igpu_f32(ctx, &[1.0; 12]);
    let bb0 = igpu_f32(ctx, &[0.0; 2]);
    let (c0_out, _, _) = ctx
        .run_conv_tbc_fwd(
            tv(&ib0, &si0, &Strides::contiguous(&si0), DType::F32),
            tv(&wb0, &sw0, &Strides::contiguous(&sw0), DType::F32),
            tv(&bb0, &sb0, &Strides::contiguous(&sb0), DType::F32),
            0,
        )
        .expect("conv_tbc t_out == 0");
    assert_eq!(c0_out.len(), 0);

    // 3. bsr_spmm validates crow[0] when m_blocks == 0 and active col bounds when n_cols == 0
    let sc1 = Shape::new(&[1]);
    let sc0 = Shape::new(&[0]);
    let sv0 = Shape::new(&[0, 2, 2]);
    let sd2 = Shape::new(&[2, 2]);
    let bad_crow0 = igpu_i32(ctx, &[-1]);
    let empty_i32 = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).expect("empty"));
    let empty_f32 = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).expect("empty"));
    let dense2 = igpu_f32(ctx, &[1.0; 4]);
    assert!(
        ctx.run_bsr_spmm(
            tv(&bad_crow0, &sc1, &Strides::contiguous(&sc1), DType::I32),
            tv(&empty_i32, &sc0, &Strides::contiguous(&sc0), DType::I32),
            tv(&empty_f32, &sv0, &Strides::contiguous(&sv0), DType::F32),
            tv(&dense2, &sd2, &Strides::contiguous(&sd2), DType::F32),
            0,
            2,
            2,
            2,
        )
        .is_err(),
        "bsr_spmm m_blocks == 0 with negative crow[0] must error"
    );

    let sc2 = Shape::new(&[2]);
    let scol1 = Shape::new(&[1]);
    let sv1 = Shape::new(&[1, 2, 2]);
    let sd0 = Shape::new(&[2, 0]);
    let crow_ok = igpu_i32(ctx, &[0, 1]);
    let col_oob = igpu_i32(ctx, &[5]);
    let vals1 = igpu_f32(ctx, &[1.0; 4]);
    let dense0 = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).expect("empty dense"));
    assert!(
        ctx.run_bsr_spmm(
            tv(&crow_ok, &sc2, &Strides::contiguous(&sc2), DType::I32),
            tv(&col_oob, &scol1, &Strides::contiguous(&scol1), DType::I32),
            tv(&vals1, &sv1, &Strides::contiguous(&sv1), DType::F32),
            tv(&dense0, &sd0, &Strides::contiguous(&sd0), DType::F32),
            1,
            2,
            2,
            0,
        )
        .is_err(),
        "bsr_spmm n_cols == 0 with out-of-bounds active col must error"
    );

    assert_eq!(
        crate::execution_stats().cpu_fallback_ops - fb_before,
        0,
        "semi_structured_2_4_mm and edge validations must incur zero CPU fallbacks"
    );
}
