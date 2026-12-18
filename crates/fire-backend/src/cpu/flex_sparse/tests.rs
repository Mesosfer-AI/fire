use super::flex_attention::BlockMaskLayout;
use super::*;
use crate::{cpu_pool, StorageBuffer};
use fire_types::{Shape, Strides};

fn make_f64_buf(vals: &[f64]) -> StorageBuffer {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes).expect("alloc"))
}

fn make_f32_buf(vals: &[f32]) -> StorageBuffer {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes).expect("alloc"))
}

fn make_i64_buf(vals: &[i64]) -> StorageBuffer {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes).expect("alloc"))
}

fn make_bool_buf(vals: &[bool]) -> StorageBuffer {
    let bytes: Vec<u8> = vals.iter().map(|&b| u8::from(b)).collect();
    StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes).expect("alloc"))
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

fn read_f64s(buf: &PooledCpuBuffer) -> Vec<f64> {
    crate::cpu::bytes_to_f64_vec(buf.as_slice()).expect("f64")
}

fn read_f32s(buf: &PooledCpuBuffer) -> Vec<f32> {
    crate::cpu::bytes_to_f32_vec(buf.as_slice()).expect("f32")
}

fn read_i64s(buf: &PooledCpuBuffer) -> Vec<i64> {
    crate::cpu::bytes_to_i64_vec(buf.as_slice()).expect("i64")
}

#[test]
fn flex_attention_softcap_and_bias_finite_diff_gradcheck_f64() {
    let (b, hq, hkv, tq, tk, d, dv) = (1, 2, 1, 3, 4, 3, 2);
    let q_shape = Shape::new(&[b, hq, tq, d]);
    let k_shape = Shape::new(&[b, hkv, tk, d]);
    let v_shape = Shape::new(&[b, hkv, tk, dv]);
    let o_shape = Shape::new(&[b, hq, tq, dv]);
    let lse_shape = Shape::new(&[b, hq, tq]);
    let bias_shape = Shape::new(&[1, hq, 1, tk]);

    let q_st = Strides::contiguous(&q_shape);
    let k_st = Strides::contiguous(&k_shape);
    let v_st = Strides::contiguous(&v_shape);
    let o_st = Strides::contiguous(&o_shape);
    let lse_st = Strides::contiguous(&lse_shape);
    let bias_st = Strides::contiguous(&bias_shape);

    let q_vals: Vec<f64> = (0..q_shape.numel())
        .map(|i| ((i as f64) * 0.37).sin() * 0.7)
        .collect();
    let k_vals: Vec<f64> = (0..k_shape.numel())
        .map(|i| ((i as f64) * 0.53).cos() * 0.6)
        .collect();
    let v_vals: Vec<f64> = (0..v_shape.numel())
        .map(|i| ((i as f64) * 0.29 + 0.5).sin() * 0.8)
        .collect();
    let bias_vals: Vec<f64> = (0..bias_shape.numel())
        .map(|i| ((i as f64) * 0.41).cos() * 0.25)
        .collect();
    let go_vals: Vec<f64> = (0..o_shape.numel())
        .map(|i| ((i as f64) * 0.67 + 0.2).sin())
        .collect();

    let scale = 1.0f32 / (d as f32).sqrt();
    let eps = 1e-6f64;

    // Check SoftcapCausal (code 5) and BiasTensor (code 7)
    for &(code, softcap, use_bias) in &[
        (SCORE_MOD_SOFTCAP_CAUSAL, 1.5f32, false),
        (SCORE_MOD_BIAS_TENSOR, 0.0f32, true),
    ] {
        let qb = make_f64_buf(&q_vals);
        let kb = make_f64_buf(&k_vals);
        let vb = make_f64_buf(&v_vals);
        let bb = make_f64_buf(&bias_vals);
        let gob = make_f64_buf(&go_vals);

        let bias_v = use_bias.then(|| tv(&bb, &bias_shape, &bias_st, DType::F64));
        let (out_cpu, lse_cpu) = run_flex_attention_fwd(
            cpu_pool(),
            tv(&qb, &q_shape, &q_st, DType::F64),
            tv(&kb, &k_shape, &k_st, DType::F64),
            tv(&vb, &v_shape, &v_st, DType::F64),
            bias_v,
            None,
            None,
            None,
            code,
            scale,
            softcap,
            0,
        )
        .expect("fwd");

        let out_sb = StorageBuffer::Cpu(out_cpu);
        let lse_sb = StorageBuffer::Cpu(lse_cpu);
        let (dq, dk, dv_g, db) = run_flex_attention_bwd(
            cpu_pool(),
            tv(&gob, &o_shape, &o_st, DType::F64),
            tv(&qb, &q_shape, &q_st, DType::F64),
            tv(&kb, &k_shape, &k_st, DType::F64),
            tv(&vb, &v_shape, &v_st, DType::F64),
            tv(&out_sb, &o_shape, &o_st, DType::F64),
            tv(&lse_sb, &lse_shape, &lse_st, DType::F64),
            bias_v,
            None,
            None,
            None,
            code,
            scale,
            softcap,
            0,
        )
        .expect("bwd");

        let eval_loss = |qv: &[f64], kv: &[f64], vv: &[f64], bv: &[f64]| -> f64 {
            let q_b = make_f64_buf(qv);
            let k_b = make_f64_buf(kv);
            let v_b = make_f64_buf(vv);
            let b_b = make_f64_buf(bv);
            let b_v = use_bias.then(|| tv(&b_b, &bias_shape, &bias_st, DType::F64));
            let (o, _) = run_flex_attention_fwd(
                cpu_pool(),
                tv(&q_b, &q_shape, &q_st, DType::F64),
                tv(&k_b, &k_shape, &k_st, DType::F64),
                tv(&v_b, &v_shape, &v_st, DType::F64),
                b_v,
                None,
                None,
                None,
                code,
                scale,
                softcap,
                0,
            )
            .expect("eval");
            read_f64s(&o).iter().zip(&go_vals).map(|(x, g)| x * g).sum()
        };

        let dq_v = read_f64s(&dq);
        for i in 0..q_vals.len() {
            let mut qp = q_vals.clone();
            let mut qm = q_vals.clone();
            qp[i] += eps;
            qm[i] -= eps;
            let num = (eval_loss(&qp, &k_vals, &v_vals, &bias_vals)
                - eval_loss(&qm, &k_vals, &v_vals, &bias_vals))
                / (2.0 * eps);
            assert!(
                (dq_v[i] - num).abs() < 1e-7,
                "code={code} dq[{i}]: analytical={} numeric={num}",
                dq_v[i]
            );
        }

        let dk_v = read_f64s(&dk);
        for i in 0..k_vals.len() {
            let mut kp = k_vals.clone();
            let mut km = k_vals.clone();
            kp[i] += eps;
            km[i] -= eps;
            let num = (eval_loss(&q_vals, &kp, &v_vals, &bias_vals)
                - eval_loss(&q_vals, &km, &v_vals, &bias_vals))
                / (2.0 * eps);
            assert!(
                (dk_v[i] - num).abs() < 1e-7,
                "code={code} dk[{i}]: analytical={} numeric={num}",
                dk_v[i]
            );
        }

        let dv_v = read_f64s(&dv_g);
        for i in 0..v_vals.len() {
            let mut vp = v_vals.clone();
            let mut vm = v_vals.clone();
            vp[i] += eps;
            vm[i] -= eps;
            let num = (eval_loss(&q_vals, &k_vals, &vp, &bias_vals)
                - eval_loss(&q_vals, &k_vals, &vm, &bias_vals))
                / (2.0 * eps);
            assert!(
                (dv_v[i] - num).abs() < 1e-7,
                "code={code} dv[{i}]: analytical={} numeric={num}",
                dv_v[i]
            );
        }

        if use_bias {
            let db_v = read_f64s(db.as_ref().expect("dbias"));
            for i in 0..bias_vals.len() {
                let mut bp = bias_vals.clone();
                let mut bm = bias_vals.clone();
                bp[i] += eps;
                bm[i] -= eps;
                let num = (eval_loss(&q_vals, &k_vals, &v_vals, &bp)
                    - eval_loss(&q_vals, &k_vals, &v_vals, &bm))
                    / (2.0 * eps);
                assert!(
                    (db_v[i] - num).abs() < 1e-7,
                    "dbias[{i}]: analytical={} numeric={num}",
                    db_v[i]
                );
            }
        }
    }
}

#[test]
fn flex_attention_all_masked_row_is_nan_free() {
    let s = Shape::new(&[1, 1, 2, 2]);
    let st = Strides::contiguous(&s);
    let q = make_f32_buf(&[1.0, 2.0, 3.0, 4.0]);
    let k = make_f32_buf(&[1.0, -1.0, 0.5, 0.5]);
    let v = make_f32_buf(&[2.0, 3.0, 4.0, 5.0]);
    let mask_s = Shape::new(&[1, 1, 2, 2]);
    let mask_st = Strides::contiguous(&mask_s);
    // Row 0 is completely masked out; row 1 attends to both keys.
    let mask = make_bool_buf(&[false, false, true, true]);
    let (o, lse) = run_flex_attention_fwd(
        cpu_pool(),
        tv(&q, &s, &st, DType::F32),
        tv(&k, &s, &st, DType::F32),
        tv(&v, &s, &st, DType::F32),
        None,
        Some(tv(&mask, &mask_s, &mask_st, DType::Bool)),
        None,
        None,
        SCORE_MOD_NOOP,
        0.5,
        0.0,
        0,
    )
    .expect("fwd");
    let o_v = read_f32s(&o);
    let lse_v = read_f32s(&lse);
    assert_eq!(o_v[0], 0.0);
    assert_eq!(o_v[1], 0.0);
    assert!(lse_v[0] == f32::NEG_INFINITY);
    assert!(lse_v[1].is_finite());

    let go = make_f32_buf(&[1.0, 1.0, 1.0, 1.0]);
    let o_sb = StorageBuffer::Cpu(o);
    let lse_sb = StorageBuffer::Cpu(lse);
    let lse_s = Shape::new(&[1, 1, 2]);
    let lse_st = Strides::contiguous(&lse_s);
    let (dq, dk, dv, _) = run_flex_attention_bwd(
        cpu_pool(),
        tv(&go, &s, &st, DType::F32),
        tv(&q, &s, &st, DType::F32),
        tv(&k, &s, &st, DType::F32),
        tv(&v, &s, &st, DType::F32),
        tv(&o_sb, &s, &st, DType::F32),
        tv(&lse_sb, &lse_s, &lse_st, DType::F32),
        None,
        Some(tv(&mask, &mask_s, &mask_st, DType::Bool)),
        None,
        None,
        SCORE_MOD_NOOP,
        0.5,
        0.0,
        0,
    )
    .expect("bwd");
    assert!(read_f32s(&dq).iter().all(|v| v.is_finite()));
    assert!(read_f32s(&dk).iter().all(|v| v.is_finite()));
    assert!(read_f32s(&dv).iter().all(|v| v.is_finite()));
    assert_eq!(read_f32s(&dq)[0], 0.0);
    assert_eq!(read_f32s(&dq)[1], 0.0);
}

#[test]
fn conv_tbc_and_fractional_max_pool_and_sparse_cpu_parity() {
    // 1. conv_tbc fwd + bwd
    let in_s = Shape::new(&[4, 2, 3]);
    let w_s = Shape::new(&[3, 3, 2]);
    let b_s = Shape::new(&[2]);
    let in_st = Strides::contiguous(&in_s);
    let w_st = Strides::contiguous(&w_s);
    let b_st = Strides::contiguous(&b_s);
    let inp: Vec<f64> = (0..24).map(|i| (i as f64) * 0.1 - 1.0).collect();
    let wt: Vec<f64> = (0..18).map(|i| ((i as f64) * 0.3).sin()).collect();
    let bs = vec![0.25, -0.5];
    let ib = make_f64_buf(&inp);
    let wb = make_f64_buf(&wt);
    let bb = make_f64_buf(&bs);
    let out = run_conv_tbc_fwd(
        cpu_pool(),
        tv(&ib, &in_s, &in_st, DType::F64),
        tv(&wb, &w_s, &w_st, DType::F64),
        tv(&bb, &b_s, &b_st, DType::F64),
        1,
    )
    .expect("conv_tbc");
    let out_v = read_f64s(&out);
    assert_eq!(out_v.len(), 4 * 2 * 2);

    let go_s = Shape::new(&[4, 2, 2]);
    let go_st = Strides::contiguous(&go_s);
    let go_vals: Vec<f64> = (0..16).map(|i| ((i as f64) * 0.5).cos()).collect();
    let gob = make_f64_buf(&go_vals);
    let (di, dw, db) = run_conv_tbc_bwd(
        cpu_pool(),
        tv(&gob, &go_s, &go_st, DType::F64),
        tv(&ib, &in_s, &in_st, DType::F64),
        tv(&wb, &w_s, &w_st, DType::F64),
        1,
    )
    .expect("conv_tbc_bwd");
    let db_v = read_f64s(&db);
    let exp_db0: f64 = go_vals.iter().step_by(2).sum();
    let exp_db1: f64 = go_vals.iter().skip(1).step_by(2).sum();
    assert!((db_v[0] - exp_db0).abs() < 1e-12);
    assert!((db_v[1] - exp_db1).abs() < 1e-12);
    assert_eq!(read_f64s(&di).len(), 24);
    assert_eq!(read_f64s(&dw).len(), 18);

    // 2. fractional_max_pool2d fwd + bwd (sample order [W, H])
    let p_in_s = Shape::new(&[1, 1, 5, 5]);
    let p_in_st = Strides::contiguous(&p_in_s);
    let p_vals: Vec<f32> = (0..25).map(|i| i as f32).collect();
    let p_buf = make_f32_buf(&p_vals);
    let rs_s = Shape::new(&[1, 1, 2]);
    let rs_st = Strides::contiguous(&rs_s);
    let rs_buf = make_f32_buf(&[0.25, 0.75]);
    let (p_out, p_idx) = run_fractional_max_pool2d_fwd(
        cpu_pool(),
        tv(&p_buf, &p_in_s, &p_in_st, DType::F32),
        [2, 2],
        [3, 3],
        tv(&rs_buf, &rs_s, &rs_st, DType::F32),
    )
    .expect("fmp2d");
    let p_out_v = read_f32s(&p_out);
    let p_idx_v = read_i64s(&p_idx);
    assert_eq!(p_out_v.len(), 9);
    for (&v, &idx) in p_out_v.iter().zip(&p_idx_v) {
        assert_eq!(v, p_vals[idx as usize]);
    }

    let p_go_s = Shape::new(&[1, 1, 3, 3]);
    let p_go_st = Strides::contiguous(&p_go_s);
    let p_go_buf = make_f32_buf(&[1.0; 9]);
    let p_idx_sb = StorageBuffer::Cpu(p_idx);
    let p_gi = run_fractional_max_pool2d_bwd(
        cpu_pool(),
        tv(&p_go_buf, &p_go_s, &p_go_st, DType::F32),
        tv(&p_idx_sb, &p_go_s, &p_go_st, DType::I64),
        [1, 1, 5, 5],
    )
    .expect("fmp2d_bwd");
    let sum_gi: f32 = read_f32s(&p_gi).iter().sum();
    assert!((sum_gi - 9.0).abs() < 1e-6);

    // 3. BSR SpMM & sampled_addmm_csr
    let crow = make_i64_buf(&[0, 1, 2]);
    let col = make_i64_buf(&[0, 1]);
    let vals = make_f32_buf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let dense = make_f32_buf(&[1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 2.0]);
    let crow_s = Shape::new(&[3]);
    let col_s = Shape::new(&[2]);
    let vals_s = Shape::new(&[2, 2, 2]);
    let dense_s = Shape::new(&[4, 2]);
    let bsr_out = run_bsr_spmm(
        cpu_pool(),
        tv(&crow, &crow_s, &Strides::contiguous(&crow_s), DType::I64),
        tv(&col, &col_s, &Strides::contiguous(&col_s), DType::I64),
        tv(&vals, &vals_s, &Strides::contiguous(&vals_s), DType::F32),
        tv(&dense, &dense_s, &Strides::contiguous(&dense_s), DType::F32),
        2,
        2,
        2,
        2,
    )
    .expect("bsr_spmm");
    // Block 0: [[1,2],[3,4]] @ [[1,0],[0,1]] = [[1,2],[3,4]]
    // Block 1: [[5,6],[7,8]] @ [[2,1],[1,2]] = [[16,17],[22,23]]
    assert_eq!(
        read_f32s(&bsr_out),
        vec![1.0, 2.0, 3.0, 4.0, 16.0, 17.0, 22.0, 23.0]
    );

    let s_crow = make_i64_buf(&[0, 1, 2]);
    let s_col = make_i64_buf(&[1, 0]);
    let s_vals = make_f32_buf(&[10.0, 20.0]);
    let m1 = make_f32_buf(&[1.0, 2.0, 3.0, 4.0]);
    let m2 = make_f32_buf(&[5.0, 6.0, 7.0, 8.0]);
    let s_vals_s = Shape::new(&[2]);
    let m_s = Shape::new(&[2, 2]);
    let s_out = run_sampled_addmm_csr(
        cpu_pool(),
        tv(&s_crow, &crow_s, &Strides::contiguous(&crow_s), DType::I64),
        tv(&s_col, &col_s, &Strides::contiguous(&col_s), DType::I64),
        tv(
            &s_vals,
            &s_vals_s,
            &Strides::contiguous(&s_vals_s),
            DType::F32,
        ),
        tv(&m1, &m_s, &Strides::contiguous(&m_s), DType::F32),
        tv(&m2, &m_s, &Strides::contiguous(&m_s), DType::F32),
        2,
        2,
        2,
        0.5,
        2.0,
    )
    .expect("sampled_addmm_csr");
    // (0,1): 0.5*10 + 2*(1*6 + 2*8) = 5 + 44 = 49
    // (1,0): 0.5*20 + 2*(3*5 + 4*7) = 10 + 86 = 96
    assert_eq!(read_f32s(&s_out), vec![49.0, 96.0]);
}

#[test]
fn wave14_cpu_all_remaining_ops_and_pytorch_oracle_parity() {
    // 1. PyTorch 2.14.1 exact oracle checks: fractional_max_pool2d & 3d
    let p2_s = Shape::new(&[1, 1, 5, 5]);
    let p2_buf = make_f32_buf(&(0..25).map(|i| i as f32).collect::<Vec<_>>());
    let rs2_s = Shape::new(&[1, 1, 2]);
    let rs2_buf = make_f32_buf(&[0.25, 0.75]);
    let (o2, i2) = run_fractional_max_pool2d_fwd(
        cpu_pool(),
        tv(&p2_buf, &p2_s, &Strides::contiguous(&p2_s), DType::F32),
        [2, 2],
        [3, 3],
        tv(&rs2_buf, &rs2_s, &Strides::contiguous(&rs2_s), DType::F32),
    )
    .expect("fmp2d");
    assert_eq!(
        read_f32s(&o2),
        vec![6.0, 7.0, 9.0, 11.0, 12.0, 14.0, 21.0, 22.0, 24.0]
    );
    assert_eq!(read_i64s(&i2), vec![6, 7, 9, 11, 12, 14, 21, 22, 24]);

    let p3_s = Shape::new(&[1, 1, 4, 4, 4]);
    let p3_buf = make_f32_buf(&(0..64).map(|i| i as f32).collect::<Vec<_>>());
    let rs3_s = Shape::new(&[1, 1, 3]);
    let rs3_buf = make_f32_buf(&[0.2, 0.5, 0.8]);
    let (o3, i3) = run_fractional_max_pool3d_fwd(
        cpu_pool(),
        tv(&p3_buf, &p3_s, &Strides::contiguous(&p3_s), DType::F32),
        [2, 2, 2],
        [2, 2, 2],
        tv(&rs3_buf, &rs3_s, &Strides::contiguous(&rs3_s), DType::F32),
    )
    .expect("fmp3d");
    assert_eq!(
        read_f32s(&o3),
        vec![21.0, 23.0, 29.0, 31.0, 53.0, 55.0, 61.0, 63.0]
    );
    assert_eq!(read_i64s(&i3), vec![21, 23, 29, 31, 53, 55, 61, 63]);

    let go3_s = Shape::new(&[1, 1, 2, 2, 2]);
    let go3_buf = make_f32_buf(&[1.0; 8]);
    let i3_sb = StorageBuffer::Cpu(i3);
    let gi3 = run_fractional_max_pool3d_bwd(
        cpu_pool(),
        tv(&go3_buf, &go3_s, &Strides::contiguous(&go3_s), DType::F32),
        tv(&i3_sb, &go3_s, &Strides::contiguous(&go3_s), DType::I64),
        [1, 1, 4, 4, 4],
    )
    .expect("fmp3d_bwd");
    assert_eq!(read_f32s(&gi3).iter().sum::<f32>(), 8.0);

    // 2. channels_last_permute (NCHW [1, 2, 2, 2] -> NHWC strides [8, 1, 4, 2])
    let nchw_s = Shape::new(&[1, 2, 2, 2]);
    let nchw = make_f32_buf(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let nhwc = run_channels_last_permute(
        cpu_pool(),
        tv(&nchw, &nchw_s, &Strides::contiguous(&nchw_s), DType::F32),
        &[8, 1, 4, 2],
        8,
    )
    .expect("cl_permute");
    assert_eq!(
        read_f32s(&nhwc),
        vec![0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0]
    );

    // 3. as_strided_scatter
    let base_s = Shape::new(&[6]);
    let base = make_f32_buf(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let src_s = Shape::new(&[2]);
    let src = make_f32_buf(&[99.0, 88.0]);
    let scat = run_as_strided_scatter(
        cpu_pool(),
        tv(&base, &base_s, &Strides::contiguous(&base_s), DType::F32),
        tv(&src, &src_s, &Strides::contiguous(&src_s), DType::F32),
        &[2],
        &[2],
        1,
    )
    .expect("as_strided_scatter");
    assert_eq!(read_f32s(&scat), vec![0.0, 99.0, 2.0, 88.0, 4.0, 5.0]);

    // 4. threshold fwd + bwd & rrelu fwd + bwd
    let x_s = Shape::new(&[4]);
    let x = make_f32_buf(&[-2.0, 0.0, 0.5, 3.0]);
    let go = make_f32_buf(&[1.0, 2.0, 3.0, 4.0]);
    let th_o = run_threshold_fwd(
        cpu_pool(),
        tv(&x, &x_s, &Strides::contiguous(&x_s), DType::F32),
        0.25,
        -9.0,
    )
    .expect("th_fwd");
    assert_eq!(read_f32s(&th_o), vec![-9.0, -9.0, 0.5, 3.0]);
    let th_g = run_threshold_bwd(
        cpu_pool(),
        tv(&go, &x_s, &Strides::contiguous(&x_s), DType::F32),
        tv(&x, &x_s, &Strides::contiguous(&x_s), DType::F32),
        0.25,
    )
    .expect("th_bwd");
    assert_eq!(read_f32s(&th_g), vec![0.0, 0.0, 3.0, 4.0]);

    let noise = make_f32_buf(&[0.2, 0.3, 0.4, 0.5]);
    let rr_o = run_rrelu_fwd(
        cpu_pool(),
        tv(&x, &x_s, &Strides::contiguous(&x_s), DType::F32),
        tv(&noise, &x_s, &Strides::contiguous(&x_s), DType::F32),
    )
    .expect("rr_fwd");
    assert_eq!(read_f32s(&rr_o), vec![-0.4, 0.0, 0.5, 3.0]);
    let rr_g = run_rrelu_bwd(
        cpu_pool(),
        tv(&go, &x_s, &Strides::contiguous(&x_s), DType::F32),
        tv(&x, &x_s, &Strides::contiguous(&x_s), DType::F32),
        tv(&noise, &x_s, &Strides::contiguous(&x_s), DType::F32),
    )
    .expect("rr_bwd");
    assert_eq!(read_f32s(&rr_g), vec![0.2, 0.6, 3.0, 4.0]);

    // 5. FlexAttention SlidingWindow, Alibi, DocumentMask
    let s = Shape::new(&[1, 2, 4, 2]);
    let st = Strides::contiguous(&s);
    let q = make_f32_buf(&(0..16).map(|i| (i as f32) * 0.1).collect::<Vec<_>>());
    let k = make_f32_buf(
        &(0..16)
            .map(|i| ((i as f32) * 0.2).cos())
            .collect::<Vec<_>>(),
    );
    let v = make_f32_buf(&(0..16).map(|i| (i as f32) * 0.05 + 1.0).collect::<Vec<_>>());
    let doc_s = Shape::new(&[1, 4]);
    let doc_st = Strides::contiguous(&doc_s);
    let doc = make_i64_buf(&[0, 0, 1, 1]);
    let sl_s = Shape::new(&[2]);
    let sl_st = Strides::contiguous(&sl_s);
    let slopes = make_f32_buf(&[0.5, 0.25]);

    for &(code, use_doc, use_slopes, win) in &[
        (SCORE_MOD_SLIDING_WINDOW, false, false, 2i32),
        (SCORE_MOD_ALIBI, false, true, 0i32),
        (SCORE_MOD_DOCUMENT_MASK, true, false, 0i32),
    ] {
        let doc_v = use_doc.then(|| tv(&doc, &doc_s, &doc_st, DType::I64));
        let sl_v = use_slopes.then(|| tv(&slopes, &sl_s, &sl_st, DType::F32));
        let (o, lse) = run_flex_attention_fwd(
            cpu_pool(),
            tv(&q, &s, &st, DType::F32),
            tv(&k, &s, &st, DType::F32),
            tv(&v, &s, &st, DType::F32),
            None,
            None,
            doc_v,
            sl_v,
            code,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            win,
        )
        .expect("flex mode");
        assert!(read_f32s(&o).iter().all(|x| x.is_finite()));
        assert!(read_f32s(&lse).iter().all(|x| x.is_finite()));
    }
}

#[test]
fn wave14_cpu_remediation_semi_structured_threshold_and_block_mask() {
    // 1. BlockMaskLayout rejects non-realizable qm (tq=5, qm=4 => bq=2, 5.div_ceil(2)=3 != 4)
    //    and validates tq > 0 independently when tk == 0
    let bm_bad = make_bool_buf(&[true; 4]);
    let bm_s = Shape::new(&[1, 1, 4, 1]);
    assert!(
        BlockMaskLayout::from_view(
            &tv(&bm_bad, &bm_s, &Strides::contiguous(&bm_s), DType::Bool),
            1,
            1,
            5,
            1,
        )
        .is_err(),
        "non-realizable block count qm=4 for tq=5 must error"
    );
    let bm_empty = make_bool_buf(&[]);
    let bm_empty_s = Shape::new(&[1, 1, 0, 0]);
    assert!(
        BlockMaskLayout::from_view(
            &tv(
                &bm_empty,
                &bm_empty_s,
                &Strides::contiguous(&bm_empty_s),
                DType::Bool
            ),
            1,
            1,
            4,
            0,
        )
        .is_err(),
        "qm=0 with tq=4 must error even when tk=0"
    );

    // 2. threshold exact f64 + NaN propagation and rrelu_bwd NaN behavior
    let s4 = Shape::new(&[4]);
    let st4 = Strides::contiguous(&s4);
    let t_hi = 1.0f64 + 1e-12;
    let v_hi = -5.0f64 - 1e-12;
    let x64 = make_f64_buf(&[1.0, t_hi, 1.0 + 2e-12, f64::NAN]);
    let go64 = make_f64_buf(&[1.0, 2.0, 3.0, 4.0]);
    let tf64 = run_threshold_fwd(cpu_pool(), tv(&x64, &s4, &st4, DType::F64), t_hi, v_hi)
        .expect("th_fwd f64");
    let tfv = read_f64s(&tf64);
    assert_eq!(tfv[0], v_hi);
    assert_eq!(tfv[1], v_hi);
    assert_eq!(tfv[2], 1.0 + 2e-12);
    assert!(tfv[3].is_nan());
    let tb64 = run_threshold_bwd(
        cpu_pool(),
        tv(&go64, &s4, &st4, DType::F64),
        tv(&x64, &s4, &st4, DType::F64),
        t_hi,
    )
    .expect("th_bwd f64");
    assert_eq!(read_f64s(&tb64), vec![0.0, 0.0, 3.0, 4.0]);

    let rx = make_f64_buf(&[-1.0, 0.0, 2.0, f64::NAN]);
    let rn = make_f64_buf(&[0.5, 0.5, 0.5, 0.5]);
    let rg = run_rrelu_bwd(
        cpu_pool(),
        tv(&go64, &s4, &st4, DType::F64),
        tv(&rx, &s4, &st4, DType::F64),
        tv(&rn, &s4, &st4, DType::F64),
    )
    .expect("rrelu_bwd nan");
    assert_eq!(read_f64s(&rg), vec![0.5, 1.0, 3.0, 2.0]);

    // 3. semi_structured_2_4_mm via crate-root re-export (`fire_backend::run_semi_structured_2_4_mm`)
    let meta_bytes: [u8; 4] = [2 << 2, 1 | (3 << 2), 1 | (2 << 2), 3 << 2];
    let comp_vals: [f32; 8] = [2.0, -3.0, 4.0, 5.0, -1.0, 0.5, 3.0, -2.0];
    let rhs_vals: Vec<f32> = (1..=24).map(|x| x as f32 * 0.25).collect();
    let comp_b = make_f32_buf(&comp_vals);
    let meta_b = StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&meta_bytes).expect("meta"));
    let rhs_b = make_f32_buf(&rhs_vals);
    let sc = Shape::new(&[2, 4]);
    let sm = Shape::new(&[2, 2]);
    let sr = Shape::new(&[8, 3]);
    let out_sb = crate::run_semi_structured_2_4_mm(
        tv(&comp_b, &sc, &Strides::contiguous(&sc), DType::F32),
        tv(&meta_b, &sm, &Strides::contiguous(&sm), DType::U8),
        tv(&rhs_b, &sr, &Strides::contiguous(&sr), DType::F32),
        2,
        8,
        3,
    )
    .expect("root run_semi_structured_2_4_mm");
    let got = out_sb.copy_to_host_f32().expect("host f32");
    let mut expected = [0.0f32; 6];
    for i in 0..2 {
        for g in 0..2 {
            let b = meta_bytes[i * 2 + g];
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
    assert_eq!(got, expected);

    // Reject invalid metadata (i0 >= i1)
    let bad_meta = StorageBuffer::Cpu(
        cpu_pool()
            .alloc_from_bytes(&[2u8 | (1u8 << 2), 0x05, 0x05, 0x05])
            .expect("bad meta"),
    );
    assert!(crate::run_semi_structured_2_4_mm(
        tv(&comp_b, &sc, &Strides::contiguous(&sc), DType::F32),
        tv(&bad_meta, &sm, &Strides::contiguous(&sm), DType::U8),
        tv(&rhs_b, &sr, &Strides::contiguous(&sr), DType::F32),
        2,
        8,
        3,
    )
    .is_err());
}
