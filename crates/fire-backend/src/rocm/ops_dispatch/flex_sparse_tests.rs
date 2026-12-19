use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, Shape, Strides};

use super::flex_attention::{
    f32_to_le_bytes, is_rocm_capturing, read_f32_slice, read_i64_slice, FlexAttentionRocmParams,
};
use crate::rocm::async_rt::{current_rocm_stream, set_current_rocm_stream, HipGraph, RocmStream};
use crate::rocm::driver::{HipError, HipFunction, HipStream, LoadedHipDriver, HIP_SUCCESS};
use crate::rocm::hiprtc::{
    HiprtcCompiler, HiprtcProgram, HiprtcResult, HiprtcSymbols, HIPRTC_SUCCESS,
};
use crate::rocm::kernels_flex_sparse::RocmFlexScoreMod;
use crate::rocm::ops_dispatch::{mock_rocm_launch_count, new_mock_rocm_context};
use crate::rocm::pool::mock_vram::{mock_async_symbols, mock_runtime_symbols};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{StorageBuffer, TensorView};
use std::ffi::{c_char, c_int, c_uint};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    f32_to_le_bytes(vals)
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_f32s(buf: &RocmBuffer) -> Vec<f32> {
    read_f32_slice(buf, 0, buf.len() / 4).expect("read_f32s")
}

fn read_i64s(buf: &RocmBuffer) -> Vec<i64> {
    read_i64_slice(buf, 0, buf.len() / 8).expect("read_i64s")
}

fn view_of<'a>(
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

#[test]
fn wave14_rocm_flex_attention_all_8_modes_gqa_all_masked_and_softcap_gradcheck() {
    let ctx = new_mock_rocm_context(0).expect("mock rocm ctx");
    let launches_before = mock_rocm_launch_count();

    // GQA: B=1, Hq=2, Hkv=1, Tq=3, Tk=3, D=2
    let q_sh = Shape::new(&[1, 2, 3, 2]);
    let kv_sh = Shape::new(&[1, 1, 3, 2]);
    let lse_sh = Shape::new(&[1, 2, 3]);
    let b_sh = Shape::new(&[1, 1, 3, 3]);
    let bm_sh = Shape::new(&[1, 1, 3, 3]);
    let doc_sh = Shape::new(&[1, 3]);
    let sl_sh = Shape::new(&[2]);

    let q_st = Strides::contiguous(&q_sh);
    let kv_st = Strides::contiguous(&kv_sh);
    let lse_st = Strides::contiguous(&lse_sh);
    let b_st = Strides::contiguous(&b_sh);
    let bm_st = Strides::contiguous(&bm_sh);
    let doc_st = Strides::contiguous(&doc_sh);
    let sl_st = Strides::contiguous(&sl_sh);

    let q_vals = vec![
        0.3f32, -0.4, 0.5, 0.2, -0.1, 0.7, 0.2, 0.6, -0.3, 0.4, 0.8, -0.2,
    ];
    let k_vals = vec![0.4f32, 0.1, -0.2, 0.5, 0.6, -0.3];
    let v_vals = vec![1.0f32, 0.5, -0.5, 0.8, 0.2, -0.4];
    let bias_vals = vec![0.1f32, -0.2, 0.05, 0.0, 0.15, -0.1, 0.2, 0.0, -0.05];
    let slopes_vals = vec![0.25f32, 0.5];
    let doc_vals = vec![0i32, 0, 1];
    // Block mask with block_size = 1 where row 0 is completely masked out -> out=0, lse=-inf!
    let bm_vals = vec![0u8, 0, 0, 1, 1, 0, 1, 1, 1];

    let qb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&q_vals)).expect("q"));
    let kb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&k_vals)).expect("k"));
    let vb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&v_vals)).expect("v"));
    let bb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&bias_vals)).expect("b"));
    let bmb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&bm_vals).expect("bm"));
    let docb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&doc_vals)).expect("doc"));
    let slb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&slopes_vals)).expect("sl"));

    for mode in [
        RocmFlexScoreMod::Identity,
        RocmFlexScoreMod::Causal,
        RocmFlexScoreMod::SlidingWindow,
        RocmFlexScoreMod::Alibi,
        RocmFlexScoreMod::Softcap,
        RocmFlexScoreMod::CausalSoftcap,
        RocmFlexScoreMod::DocumentMask,
        RocmFlexScoreMod::PrefixLm,
    ] {
        let params = FlexAttentionRocmParams {
            score_mod: mode,
            scale: Some(std::f32::consts::FRAC_1_SQRT_2),
            window_size: 2,
            softcap: 2.0,
            prefix_len: 2,
            block_size_q: 1,
            block_size_k: 1,
        };
        let (out, lse) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &kv_sh, &kv_st, DType::F32),
                view_of(&vb, &kv_sh, &kv_st, DType::F32),
                Some(view_of(&bb, &b_sh, &b_st, DType::F32)),
                None,
                if mode == RocmFlexScoreMod::DocumentMask {
                    Some(view_of(&docb, &doc_sh, &doc_st, DType::I32))
                } else {
                    None
                },
                if mode == RocmFlexScoreMod::Alibi {
                    Some(view_of(&slb, &sl_sh, &sl_st, DType::F32))
                } else {
                    None
                },
                params,
            )
            .expect("flex fwd");
        assert_eq!(read_f32s(&out).len(), 12);
        assert!(read_f32s(&lse).iter().all(|v| v.is_finite()));
    }

    // All-masked row produces exact 0.0 output and -INFINITY LSE.
    let bm_params = FlexAttentionRocmParams {
        score_mod: RocmFlexScoreMod::Identity,
        block_size_q: 1,
        block_size_k: 1,
        ..Default::default()
    };
    let (out_m, lse_m) = ctx
        .run_flex_attention_fwd_rocm(
            view_of(&qb, &q_sh, &q_st, DType::F32),
            view_of(&kb, &kv_sh, &kv_st, DType::F32),
            view_of(&vb, &kv_sh, &kv_st, DType::F32),
            None,
            Some(view_of(&bmb, &bm_sh, &bm_st, DType::Bool)),
            None,
            None,
            bm_params,
        )
        .expect("all-masked fwd");
    let om_v = read_f32s(&out_m);
    let lm_v = read_f32s(&lse_m);
    assert_eq!(om_v[0], 0.0);
    assert_eq!(om_v[1], 0.0);
    assert_eq!(lm_v[0], f32::NEG_INFINITY);
    assert_eq!(lm_v[3], f32::NEG_INFINITY);

    // Numerical finite-difference gradcheck for CausalSoftcap + dbias (`sech^2`).
    let sc_params = FlexAttentionRocmParams {
        score_mod: RocmFlexScoreMod::CausalSoftcap,
        scale: Some(0.7),
        softcap: 1.5,
        ..Default::default()
    };
    let (out_sc, lse_sc) = ctx
        .run_flex_attention_fwd_rocm(
            view_of(&qb, &q_sh, &q_st, DType::F32),
            view_of(&kb, &kv_sh, &kv_st, DType::F32),
            view_of(&vb, &kv_sh, &kv_st, DType::F32),
            Some(view_of(&bb, &b_sh, &b_st, DType::F32)),
            None,
            None,
            None,
            sc_params,
        )
        .expect("softcap fwd");
    let go_vals = vec![
        0.2f32, -0.3, 0.4, 0.1, -0.5, 0.6, 0.3, -0.1, 0.2, 0.5, -0.4, 0.7,
    ];
    let gob = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&go_vals)).expect("go"));
    let out_sb = StorageBuffer::Rocm(out_sc);
    let lse_sb = StorageBuffer::Rocm(lse_sc);
    let (dq, dk, dv, dbias) = ctx
        .run_flex_attention_bwd_rocm(
            view_of(&gob, &q_sh, &q_st, DType::F32),
            view_of(&qb, &q_sh, &q_st, DType::F32),
            view_of(&kb, &kv_sh, &kv_st, DType::F32),
            view_of(&vb, &kv_sh, &kv_st, DType::F32),
            view_of(&out_sb, &q_sh, &q_st, DType::F32),
            view_of(&lse_sb, &lse_sh, &lse_st, DType::F32),
            Some(view_of(&bb, &b_sh, &b_st, DType::F32)),
            None,
            None,
            None,
            true,
            sc_params,
        )
        .expect("softcap bwd");

    let dq_v = read_f32s(&dq);
    let dk_v = read_f32s(&dk);
    let dv_v = read_f32s(&dv);
    let db_v = read_f32s(&dbias.expect("dbias"));

    let eps = 1e-3f32;
    let eval_loss = |qv: &[f32], kv: &[f32], vv: &[f32], bv: &[f32]| -> f32 {
        let tq = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(qv)).expect("tq"));
        let tk = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(kv)).expect("tk"));
        let tv = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(vv)).expect("tv"));
        let tb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(bv)).expect("tb"));
        let (o, _) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&tq, &q_sh, &q_st, DType::F32),
                view_of(&tk, &kv_sh, &kv_st, DType::F32),
                view_of(&tv, &kv_sh, &kv_st, DType::F32),
                Some(view_of(&tb, &b_sh, &b_st, DType::F32)),
                None,
                None,
                None,
                sc_params,
            )
            .expect("eval_loss");
        read_f32s(&o)
            .iter()
            .zip(go_vals.iter())
            .map(|(a, b)| a * b)
            .sum()
    };

    for i in 0..q_vals.len() {
        let (mut p, mut m) = (q_vals.clone(), q_vals.clone());
        p[i] += eps;
        m[i] -= eps;
        let num = (eval_loss(&p, &k_vals, &v_vals, &bias_vals)
            - eval_loss(&m, &k_vals, &v_vals, &bias_vals))
            / (2.0 * eps);
        assert!(
            (dq_v[i] - num).abs() < 2e-3,
            "dq[{i}] mismatch: analytical={} numeric={num}",
            dq_v[i]
        );
    }
    for i in 0..k_vals.len() {
        let (mut p, mut m) = (k_vals.clone(), k_vals.clone());
        p[i] += eps;
        m[i] -= eps;
        let num = (eval_loss(&q_vals, &p, &v_vals, &bias_vals)
            - eval_loss(&q_vals, &m, &v_vals, &bias_vals))
            / (2.0 * eps);
        assert!(
            (dk_v[i] - num).abs() < 2e-3,
            "dk[{i}] mismatch: analytical={} numeric={num}",
            dk_v[i]
        );
    }
    for i in 0..v_vals.len() {
        let (mut p, mut m) = (v_vals.clone(), v_vals.clone());
        p[i] += eps;
        m[i] -= eps;
        let num = (eval_loss(&q_vals, &k_vals, &p, &bias_vals)
            - eval_loss(&q_vals, &k_vals, &m, &bias_vals))
            / (2.0 * eps);
        assert!(
            (dv_v[i] - num).abs() < 2e-3,
            "dv[{i}] mismatch: analytical={} numeric={num}",
            dv_v[i]
        );
    }
    for i in 0..bias_vals.len() {
        let (mut p, mut m) = (bias_vals.clone(), bias_vals.clone());
        p[i] += eps;
        m[i] -= eps;
        let num = (eval_loss(&q_vals, &k_vals, &v_vals, &p)
            - eval_loss(&q_vals, &k_vals, &v_vals, &m))
            / (2.0 * eps);
        assert!(
            (db_v[i] - num).abs() < 2e-3,
            "dbias[{i}] mismatch: analytical={} numeric={num}",
            db_v[i]
        );
    }
    assert!(mock_rocm_launch_count() > launches_before);
}

#[test]
fn wave14_rocm_remaining_14_launchers_execute_with_exact_numerics() {
    let ctx = new_mock_rocm_context(0).expect("mock rocm ctx");
    let launches_before = mock_rocm_launch_count();

    // 1. Channels-last 2D & 3D roundtrip.
    let sh4 = Shape::new(&[1, 2, 2, 3]);
    let st4 = Strides::contiguous(&sh4);
    let vals4: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let b4 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&vals4)).expect("b4"));
    let (nhwc_sh, nhwc_buf) = ctx
        .run_channels_last_permute_rocm(view_of(&b4, &sh4, &st4, DType::F32), true)
        .expect("2d to cl");
    assert_eq!(nhwc_sh.dims(), &[1, 2, 3, 2]);
    let nhwc_st = Strides::contiguous(&nhwc_sh);
    let nhwc_sb = StorageBuffer::Rocm(nhwc_buf);
    let (rt4_sh, rt4_buf) = ctx
        .run_channels_last_permute_rocm(view_of(&nhwc_sb, &nhwc_sh, &nhwc_st, DType::F32), false)
        .expect("2d from cl");
    assert_eq!(rt4_sh.dims(), &[1, 2, 2, 3]);
    assert_eq!(read_f32s(&rt4_buf), vals4);

    let sh5 = Shape::new(&[1, 2, 2, 2, 2]);
    let st5 = Strides::contiguous(&sh5);
    let vals5: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let b5 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&vals5)).expect("b5"));
    let (ndhwc_sh, ndhwc_buf) = ctx
        .run_channels_last_permute_rocm(view_of(&b5, &sh5, &st5, DType::F32), true)
        .expect("3d to cl");
    assert_eq!(ndhwc_sh.dims(), &[1, 2, 2, 2, 2]);
    let ndhwc_st = Strides::contiguous(&ndhwc_sh);
    let ndhwc_sb = StorageBuffer::Rocm(ndhwc_buf);
    let (_, rt5_buf) = ctx
        .run_channels_last_permute_rocm(view_of(&ndhwc_sb, &ndhwc_sh, &ndhwc_st, DType::F32), false)
        .expect("3d from cl");
    assert_eq!(read_f32s(&rt5_buf), vals5);

    // 2. as_strided_scatter
    let base_sh = Shape::new(&[6]);
    let base_st = Strides::contiguous(&base_sh);
    let src_sh = Shape::new(&[2]);
    let src_st = Strides::contiguous(&src_sh);
    let base_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[0.0; 6])).expect("base"));
    let src_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[7.0, 9.0])).expect("src"));
    let scattered = ctx
        .run_as_strided_scatter_rocm(
            view_of(&base_b, &base_sh, &base_st, DType::F32),
            view_of(&src_b, &src_sh, &src_st, DType::F32),
            &[2],
            &[2],
            1,
        )
        .expect("as_strided_scatter");
    assert_eq!(read_f32s(&scattered), vec![0.0, 7.0, 0.0, 9.0, 0.0, 0.0]);

    // 3. conv_tbc fwd & bwd
    let tbc_in_sh = Shape::new(&[3, 1, 2]);
    let tbc_w_sh = Shape::new(&[2, 2, 1]);
    let tbc_b_sh = Shape::new(&[1]);
    let tbc_in_st = Strides::contiguous(&tbc_in_sh);
    let tbc_w_st = Strides::contiguous(&tbc_w_sh);
    let tbc_b_st = Strides::contiguous(&tbc_b_sh);
    let tbc_in = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("tbc_in"),
    );
    let tbc_w = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
            .expect("w"),
    );
    let tbc_bias = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[0.5])).expect("bias"));
    let (tbc_out_sh, tbc_out) = ctx
        .run_conv_tbc_fwd_rocm(
            view_of(&tbc_in, &tbc_in_sh, &tbc_in_st, DType::F32),
            view_of(&tbc_w, &tbc_w_sh, &tbc_w_st, DType::F32),
            Some(view_of(&tbc_bias, &tbc_b_sh, &tbc_b_st, DType::F32)),
            0,
        )
        .expect("conv_tbc_fwd");
    assert_eq!(tbc_out_sh.dims(), &[2, 1, 1]);
    assert_eq!(read_f32s(&tbc_out), vec![10.5, 18.5]);

    let tbc_go_st = Strides::contiguous(&tbc_out_sh);
    let tbc_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0])).expect("go"));
    let (gx, gw, gb) = ctx
        .run_conv_tbc_bwd_rocm(
            view_of(&tbc_go, &tbc_out_sh, &tbc_go_st, DType::F32),
            view_of(&tbc_in, &tbc_in_sh, &tbc_in_st, DType::F32),
            view_of(&tbc_w, &tbc_w_sh, &tbc_w_st, DType::F32),
            true,
            0,
        )
        .expect("conv_tbc_bwd");
    assert_eq!(read_f32s(&gx), vec![1.0, 1.0, 3.0, 3.0, 2.0, 2.0]);
    assert_eq!(read_f32s(&gw), vec![7.0, 10.0, 13.0, 16.0]);
    assert_eq!(read_f32s(&gb.expect("gb")), vec![3.0]);

    // 4. fractional_max_pool2d & 3d fwd/bwd
    let f2_sh = Shape::new(&[1, 1, 4, 4]);
    let f2_st = Strides::contiguous(&f2_sh);
    let rs2_sh = Shape::new(&[1, 1, 2]);
    let rs2_st = Strides::contiguous(&rs2_sh);
    let f2_vals: Vec<f32> = (1..=16).map(|i| i as f32).collect();
    let f2_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&f2_vals)).expect("f2"));
    let rs2_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[0.5, 0.5])).expect("rs2"));
    let (f2_out_sh, f2_out, f2_idx) = ctx
        .run_fractional_max_pool2d_fwd_rocm(
            view_of(&f2_b, &f2_sh, &f2_st, DType::F32),
            [2, 2],
            [2, 2],
            view_of(&rs2_b, &rs2_sh, &rs2_st, DType::F32),
        )
        .expect("fmp2d fwd");
    assert_eq!(f2_out_sh.dims(), &[1, 1, 2, 2]);
    assert_eq!(read_f32s(&f2_out), vec![6.0, 8.0, 14.0, 16.0]);
    assert_eq!(read_i64s(&f2_idx), vec![5, 7, 13, 15]);
    let f2_go_st = Strides::contiguous(&f2_out_sh);
    let f2_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("f2go"));
    let f2_idx_sb = StorageBuffer::Rocm(f2_idx);
    let f2_gi = ctx
        .run_fractional_max_pool2d_bwd_rocm(
            view_of(&f2_go, &f2_out_sh, &f2_go_st, DType::F32),
            view_of(&f2_idx_sb, &f2_out_sh, &f2_go_st, DType::I64),
            &f2_sh,
        )
        .expect("fmp2d bwd");
    let f2_gi_v = read_f32s(&f2_gi);
    assert_eq!(f2_gi_v[5], 1.0);
    assert_eq!(f2_gi_v[15], 1.0);
    assert_eq!(f2_gi_v.iter().sum::<f32>(), 4.0);

    let f3_sh = Shape::new(&[1, 1, 3, 3, 3]);
    let f3_st = Strides::contiguous(&f3_sh);
    let rs3_sh = Shape::new(&[1, 1, 3]);
    let rs3_st = Strides::contiguous(&rs3_sh);
    let f3_vals: Vec<f32> = (1..=27).map(|i| i as f32).collect();
    let f3_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&f3_vals)).expect("f3"));
    let rs3_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[0.5, 0.5, 0.5]))
            .expect("rs3"),
    );
    let (f3_out_sh, f3_out, f3_idx) = ctx
        .run_fractional_max_pool3d_fwd_rocm(
            view_of(&f3_b, &f3_sh, &f3_st, DType::F32),
            [2, 2, 2],
            [2, 2, 2],
            view_of(&rs3_b, &rs3_sh, &rs3_st, DType::F32),
        )
        .expect("fmp3d fwd");
    assert_eq!(f3_out_sh.dims(), &[1, 1, 2, 2, 2]);
    assert_eq!(*read_f32s(&f3_out).last().unwrap(), 27.0);
    let f3_go_st = Strides::contiguous(&f3_out_sh);
    let f3_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 8])).expect("f3go"));
    let f3_idx_sb = StorageBuffer::Rocm(f3_idx);
    let f3_gi = ctx
        .run_fractional_max_pool3d_bwd_rocm(
            view_of(&f3_go, &f3_out_sh, &f3_go_st, DType::F32),
            view_of(&f3_idx_sb, &f3_out_sh, &f3_go_st, DType::I64),
            &f3_sh,
        )
        .expect("fmp3d bwd");
    assert_eq!(read_f32s(&f3_gi).iter().sum::<f32>(), 8.0);

    // 5. bsr_spmm: 4x4 matrix with 2x2 blocks
    let crow_sh = Shape::new(&[3]);
    let crow_st = Strides::contiguous(&crow_sh);
    let col_sh = Shape::new(&[2]);
    let col_st = Strides::contiguous(&col_sh);
    let val_sh = Shape::new(&[2, 2, 2]);
    let val_st = Strides::contiguous(&val_sh);
    let db_sh = Shape::new(&[4, 2]);
    let db_st = Strides::contiguous(&db_sh);
    let crow_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 2])).expect("cr"));
    let col_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("cl"));
    let val_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]))
            .expect("val"),
    );
    let db_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
            .expect("db"),
    );
    let (bsr_sh, bsr_out) = ctx
        .run_bsr_spmm_rocm(
            view_of(&crow_b, &crow_sh, &crow_st, DType::I32),
            view_of(&col_b, &col_sh, &col_st, DType::I32),
            view_of(&val_b, &val_sh, &val_st, DType::F32),
            view_of(&db_b, &db_sh, &db_st, DType::F32),
            4,
            4,
        )
        .expect("bsr_spmm");
    assert_eq!(bsr_sh.dims(), &[4, 2]);
    assert_eq!(
        read_f32s(&bsr_out),
        vec![1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 14.0, 16.0]
    );

    // 6. sampled_addmm_csr (with an empty middle row to stress binary search)
    let s_crow_sh = Shape::new(&[4]);
    let s_crow_st = Strides::contiguous(&s_crow_sh);
    let s_nnz_sh = Shape::new(&[2]);
    let s_nnz_st = Strides::contiguous(&s_nnz_sh);
    let m1_sh = Shape::new(&[3, 2]);
    let m1_st = Strides::contiguous(&m1_sh);
    let m2_sh = Shape::new(&[2, 2]);
    let m2_st = Strides::contiguous(&m2_sh);
    let s_crow_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 1, 2]))
            .expect("scrow"),
    );
    let s_col_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("scol"));
    let s_val_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[10.0, 20.0]))
            .expect("sval"),
    );
    let m1_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 0.0, 0.0, 3.0, 4.0]))
            .expect("m1"),
    );
    let m2_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[2.0, 1.0, 3.0, 5.0]))
            .expect("m2"),
    );
    let sddmm_out = ctx
        .run_sampled_addmm_csr_rocm(
            view_of(&s_crow_b, &s_crow_sh, &s_crow_st, DType::I32),
            view_of(&s_col_b, &s_nnz_sh, &s_nnz_st, DType::I32),
            view_of(&s_val_b, &s_nnz_sh, &s_nnz_st, DType::F32),
            view_of(&m1_b, &m1_sh, &m1_st, DType::F32),
            view_of(&m2_b, &m2_sh, &m2_st, DType::F32),
            2.0,
            0.5,
        )
        .expect("sampled_addmm_csr");
    assert_eq!(read_f32s(&sddmm_out), vec![21.0, 56.0]);

    // 7. threshold & rrelu fwd/bwd
    let act_sh = Shape::new(&[4]);
    let act_st = Strides::contiguous(&act_sh);
    let act_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[-2.0, 0.0, 1.0, 3.0]))
            .expect("act"),
    );
    let act_go = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("go"),
    );
    let th_out = ctx
        .run_threshold_fwd_rocm(view_of(&act_b, &act_sh, &act_st, DType::F32), 0.5, -1.0)
        .expect("threshold fwd");
    assert_eq!(read_f32s(&th_out), vec![-1.0, -1.0, 1.0, 3.0]);
    let th_gi = ctx
        .run_threshold_bwd_rocm(
            view_of(&act_go, &act_sh, &act_st, DType::F32),
            view_of(&act_b, &act_sh, &act_st, DType::F32),
            0.5,
        )
        .expect("threshold bwd");
    assert_eq!(read_f32s(&th_gi), vec![0.0, 0.0, 3.0, 4.0]);

    let (rr_eval, _) = ctx
        .run_rrelu_fwd_rocm(
            view_of(&act_b, &act_sh, &act_st, DType::F32),
            0.1,
            0.3,
            false,
            42,
            None,
        )
        .expect("rrelu eval");
    assert_eq!(read_f32s(&rr_eval), vec![-0.4, 0.0, 1.0, 3.0]);

    let (rr_tr, rr_noise) = ctx
        .run_rrelu_fwd_rocm(
            view_of(&act_b, &act_sh, &act_st, DType::F32),
            0.1,
            0.3,
            true,
            42,
            None,
        )
        .expect("rrelu train");
    let n_vals = read_f32s(&rr_noise);
    assert!(n_vals[0] >= 0.1 && n_vals[0] < 0.3);
    assert!((read_f32s(&rr_tr)[0] - (-2.0 * n_vals[0])).abs() < 1e-6);

    let noise_sb = StorageBuffer::Rocm(rr_noise);
    let rr_gi = ctx
        .run_rrelu_bwd_rocm(
            view_of(&act_go, &act_sh, &act_st, DType::F32),
            view_of(&act_b, &act_sh, &act_st, DType::F32),
            Some(view_of(&noise_sb, &act_sh, &act_st, DType::F32)),
            0.1,
            0.3,
        )
        .expect("rrelu bwd");
    let rr_gi_v = read_f32s(&rr_gi);
    assert!((rr_gi_v[0] - n_vals[0]).abs() < 1e-6);
    assert_eq!(rr_gi_v[2], 3.0);
    assert_eq!(rr_gi_v[3], 4.0);

    assert!(mock_rocm_launch_count() > launches_before);
}

#[test]
fn wave14_rocm_launchers_honor_tls_stream_and_skip_sync_during_hip_graph_capture() {
    static W14_ROCM_LAST_STREAM: AtomicUsize = AtomicUsize::new(0);
    static W14_ROCM_STREAM_SYNCS: AtomicUsize = AtomicUsize::new(0);
    const MOCK_HSACO: &[u8] = b"\x7fELF\x02\x01\x01\x00MOCK_W14";

    unsafe extern "C" fn record_launch(
        f: HipFunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        sm: c_uint,
        st: HipStream,
        p: *mut *mut c_void,
        e: *mut *mut c_void,
    ) -> HipError {
        W14_ROCM_LAST_STREAM.store(st as usize, Ordering::Relaxed);
        // SAFETY: Forwarding to baseline mock symbol.
        unsafe {
            (mock_runtime_symbols().hip_module_launch_kernel)(
                f, gx, gy, gz, bx, by, bz, sm, st, p, e,
            )
        }
    }
    unsafe extern "C" fn record_sync(st: HipStream) -> HipError {
        W14_ROCM_STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding to baseline mock symbol.
        unsafe { (mock_runtime_symbols().hip_stream_synchronize)(st) }
    }
    unsafe extern "C" fn mock_hiprtc_create(
        p: *mut HiprtcProgram,
        _: *const c_char,
        _: *const c_char,
        _: c_int,
        _: *const *const c_char,
        _: *const *const c_char,
    ) -> HiprtcResult {
        // SAFETY: Test caller passes valid non-null output pointer.
        unsafe { *p = 0x55usize as HiprtcProgram };
        HIPRTC_SUCCESS
    }
    unsafe extern "C" fn mock_hiprtc_ok(
        _: HiprtcProgram,
        _: c_int,
        _: *const *const c_char,
    ) -> HiprtcResult {
        HIPRTC_SUCCESS
    }
    unsafe extern "C" fn mock_hiprtc_code_sz(_: HiprtcProgram, sz: *mut usize) -> HiprtcResult {
        // SAFETY: Valid non-null pointer.
        unsafe { *sz = MOCK_HSACO.len() };
        HIPRTC_SUCCESS
    }
    unsafe extern "C" fn mock_hiprtc_code(_: HiprtcProgram, buf: *mut c_char) -> HiprtcResult {
        // SAFETY: Caller allocated `MOCK_HSACO.len()` bytes.
        unsafe {
            ptr::copy_nonoverlapping(MOCK_HSACO.as_ptr(), buf.cast::<u8>(), MOCK_HSACO.len())
        };
        HIPRTC_SUCCESS
    }
    unsafe extern "C" fn mock_hiprtc_log_sz(_: HiprtcProgram, sz: *mut usize) -> HiprtcResult {
        // SAFETY: Valid non-null pointer.
        unsafe { *sz = 0 };
        HIPRTC_SUCCESS
    }
    unsafe extern "C" fn mock_hiprtc_log(_: HiprtcProgram, _: *mut c_char) -> HiprtcResult {
        HIPRTC_SUCCESS
    }
    unsafe extern "C" fn mock_hiprtc_destroy(p: *mut HiprtcProgram) -> HiprtcResult {
        // SAFETY: Valid non-null pointer.
        unsafe { *p = ptr::null_mut() };
        HIPRTC_SUCCESS
    }

    let mut syms = mock_runtime_symbols();
    syms.hip_module_launch_kernel = record_launch;
    syms.hip_stream_synchronize = record_sync;
    let drv = Arc::new(LoadedHipDriver::from_symbols_with_async(
        syms,
        mock_async_symbols(),
    ));
    let hiprtc = HiprtcCompiler::from_symbols(HiprtcSymbols {
        hiprtc_create_program: mock_hiprtc_create,
        hiprtc_compile_program: mock_hiprtc_ok,
        hiprtc_get_code_size: mock_hiprtc_code_sz,
        hiprtc_get_code: mock_hiprtc_code,
        hiprtc_get_program_log_size: mock_hiprtc_log_sz,
        hiprtc_get_program_log: mock_hiprtc_log,
        hiprtc_destroy_program: mock_hiprtc_destroy,
    });
    let cache_dir =
        std::env::temp_dir().join(format!("fire_rocm_w14_graph_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let ctx = RocmContext::from_parts(
        0,
        Arc::clone(&drv),
        Some(hiprtc),
        None,
        Some(cache_dir.clone()),
    )
    .expect("ctx");

    let sh = Shape::new(&[4]);
    let st = Strides::contiguous(&sh);
    let xb = StorageBuffer::Rocm(ctx.alloc_zeroed(16).expect("x"));
    let gob = StorageBuffer::Rocm(ctx.alloc_zeroed(16).expect("go"));
    let idxb = StorageBuffer::Rocm(ctx.alloc_zeroed(32).expect("idx"));
    let psh = Shape::new(&[1, 1, 2, 2]);
    let pst = Strides::contiguous(&psh);

    let prev = set_current_rocm_stream(RocmStream::default_for(0));
    let graph = HipGraph::new_with_driver(0, Arc::clone(&drv));
    graph.capture_begin(None).expect("capture_begin");
    let cap_stream = current_rocm_stream(0);
    let cap_raw = cap_stream.raw_handle() as usize;
    assert!(is_rocm_capturing(0));
    assert_ne!(cap_raw, 0);

    let syncs_before = W14_ROCM_STREAM_SYNCS.load(Ordering::Relaxed);
    let _ = ctx
        .run_threshold_fwd_rocm(view_of(&xb, &sh, &st, DType::F32), 0.0, 0.0)
        .expect("threshold during capture");
    // Backward op requiring zero-init must ALSO skip host sync during HIP graph capture!
    let _ = ctx
        .run_fractional_max_pool2d_bwd_rocm(
            view_of(&gob, &psh, &pst, DType::F32),
            view_of(&idxb, &psh, &pst, DType::I64),
            &psh,
        )
        .expect("fmp2d bwd during capture");
    // RReLU forward with provided_noise must ALSO skip host sync during HIP graph capture!
    let _ = ctx
        .run_rrelu_fwd_rocm(
            view_of(&xb, &sh, &st, DType::F32),
            0.1,
            0.3,
            true,
            7,
            Some(view_of(&gob, &sh, &st, DType::F32)),
        )
        .expect("rrelu provided_noise during capture");
    assert_eq!(W14_ROCM_LAST_STREAM.load(Ordering::Relaxed), cap_raw);
    assert_eq!(
        W14_ROCM_STREAM_SYNCS.load(Ordering::Relaxed),
        syncs_before,
        "Wave 14 ROCm launchers must NOT synchronize host stream during HipGraph capture"
    );

    graph.capture_end().expect("capture_end");
    let _ = set_current_rocm_stream(prev);
    let _ = std::fs::remove_dir_all(&cache_dir);
    let _ = HIP_SUCCESS;
}

#[test]
fn r14_04_remediation_regression_all_edge_cases() {
    let ctx = new_mock_rocm_context(0).expect("mock rocm ctx");

    // 1. [#3] Asymmetric head_dim_v (D=2, Dv=3) fwd+bwd gradcheck & Dv=0 lse=-inf guard.
    let q_sh = Shape::new(&[1, 2, 2, 2]);
    let k_sh = Shape::new(&[1, 1, 3, 2]);
    let v_sh = Shape::new(&[1, 1, 3, 3]);
    let o_sh = Shape::new(&[1, 2, 2, 3]);
    let lse_sh = Shape::new(&[1, 2, 2]);
    let q_st = Strides::contiguous(&q_sh);
    let k_st = Strides::contiguous(&k_sh);
    let v_st = Strides::contiguous(&v_sh);
    let o_st = Strides::contiguous(&o_sh);
    let lse_st = Strides::contiguous(&lse_sh);

    let q_vals = vec![0.3f32, -0.4, 0.5, 0.2, -0.1, 0.7, 0.2, 0.6];
    let k_vals = vec![0.4f32, 0.1, -0.2, 0.5, 0.6, -0.3];
    let v_vals = vec![1.0f32, 0.5, -0.25, -0.5, 0.8, 0.3, 0.2, -0.4, 0.9];
    let go_vals = vec![
        0.2f32, -0.3, 0.4, 0.1, -0.5, 0.6, 0.3, -0.1, 0.2, 0.5, -0.4, 0.7,
    ];
    let qb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&q_vals)).expect("q"));
    let kb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&k_vals)).expect("k"));
    let vb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&v_vals)).expect("v"));
    let gob = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&go_vals)).expect("go"));

    let asym_params = FlexAttentionRocmParams {
        score_mod: RocmFlexScoreMod::Identity,
        scale: Some(std::f32::consts::FRAC_1_SQRT_2),
        ..Default::default()
    };
    let (out_a, lse_a) = ctx
        .run_flex_attention_fwd_rocm(
            view_of(&qb, &q_sh, &q_st, DType::F32),
            view_of(&kb, &k_sh, &k_st, DType::F32),
            view_of(&vb, &v_sh, &v_st, DType::F32),
            None,
            None,
            None,
            None,
            asym_params,
        )
        .expect("asym fwd");
    assert_eq!(read_f32s(&out_a).len(), 12);
    let out_a_sb = StorageBuffer::Rocm(out_a);
    let lse_a_sb = StorageBuffer::Rocm(lse_a);
    let (dq_a, dk_a, dv_a, _) = ctx
        .run_flex_attention_bwd_rocm(
            view_of(&gob, &o_sh, &o_st, DType::F32),
            view_of(&qb, &q_sh, &q_st, DType::F32),
            view_of(&kb, &k_sh, &k_st, DType::F32),
            view_of(&vb, &v_sh, &v_st, DType::F32),
            view_of(&out_a_sb, &o_sh, &o_st, DType::F32),
            view_of(&lse_a_sb, &lse_sh, &lse_st, DType::F32),
            None,
            None,
            None,
            None,
            false,
            asym_params,
        )
        .expect("asym bwd");
    assert_eq!(read_f32s(&dq_a).len(), q_vals.len());
    assert_eq!(read_f32s(&dk_a).len(), k_vals.len());
    let dv_v = read_f32s(&dv_a);
    assert_eq!(dv_v.len(), v_vals.len());
    let eps = 1e-3f32;
    for i in 0..v_vals.len() {
        let (mut vp, mut vm) = (v_vals.clone(), v_vals.clone());
        vp[i] += eps;
        vm[i] -= eps;
        let vpb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&vp)).expect("vp"));
        let vmb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&vm)).expect("vm"));
        let (op, _) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &k_sh, &k_st, DType::F32),
                view_of(&vpb, &v_sh, &v_st, DType::F32),
                None,
                None,
                None,
                None,
                asym_params,
            )
            .expect("op");
        let (om, _) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &k_sh, &k_st, DType::F32),
                view_of(&vmb, &v_sh, &v_st, DType::F32),
                None,
                None,
                None,
                None,
                asym_params,
            )
            .expect("om");
        let lp: f32 = read_f32s(&op)
            .iter()
            .zip(&go_vals)
            .map(|(a, b)| a * b)
            .sum();
        let lm: f32 = read_f32s(&om)
            .iter()
            .zip(&go_vals)
            .map(|(a, b)| a * b)
            .sum();
        let num = (lp - lm) / (2.0 * eps);
        assert!(
            (dv_v[i] - num).abs() < 2e-3,
            "asym dv[{i}] mismatch: analytical={} numeric={num}",
            dv_v[i]
        );
    }

    // Dv=0 with lse_numel > 0 must still fill lse with -inf.
    let v0_sh = Shape::new(&[1, 1, 3, 0]);
    let v0_st = Strides::contiguous(&v0_sh);
    let v0_b = StorageBuffer::Rocm(ctx.alloc_zeroed(0).expect("v0"));
    let (out0, lse0) = ctx
        .run_flex_attention_fwd_rocm(
            view_of(&qb, &q_sh, &q_st, DType::F32),
            view_of(&kb, &k_sh, &k_st, DType::F32),
            view_of(&v0_b, &v0_sh, &v0_st, DType::F32),
            None,
            None,
            None,
            None,
            asym_params,
        )
        .expect("dv=0 fwd");
    assert_eq!(out0.len(), 0);
    assert_eq!(read_f32s(&lse0), vec![f32::NEG_INFINITY; 4]);

    // 2. [#4] 2D [B, Hq] and [B, 1] slopes support.
    let q2_sh = Shape::new(&[2, 2, 2, 2]);
    let kv2_sh = Shape::new(&[2, 2, 2, 2]);
    let q2_st = Strides::contiguous(&q2_sh);
    let q2_vals = vec![0.5f32; 16];
    let k2_vals = vec![0.25f32; 16];
    let v2_vals: Vec<f32> = (1..=16).map(|i| i as f32 * 0.25).collect();
    let q2b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&q2_vals)).expect("q2"));
    let k2b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&k2_vals)).expect("k2"));
    let v2b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&v2_vals)).expect("v2"));
    let sl_bh_sh = Shape::new(&[2, 2]);
    let sl_bh_st = Strides::contiguous(&sl_bh_sh);
    let sl_bh_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[0.1, 0.2, 1.5, 2.5]))
            .expect("sl_bh"),
    );
    let sl_b1_sh = Shape::new(&[2, 1]);
    let sl_b1_st = Strides::contiguous(&sl_b1_sh);
    let sl_b1_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[0.1, 1.5]))
            .expect("sl_b1"),
    );
    let alibi_p = FlexAttentionRocmParams {
        score_mod: RocmFlexScoreMod::Alibi,
        scale: Some(1.0),
        ..Default::default()
    };
    let (o_bh, _) = ctx
        .run_flex_attention_fwd_rocm(
            view_of(&q2b, &q2_sh, &q2_st, DType::F32),
            view_of(&k2b, &kv2_sh, &q2_st, DType::F32),
            view_of(&v2b, &kv2_sh, &q2_st, DType::F32),
            None,
            None,
            None,
            Some(view_of(&sl_bh_b, &sl_bh_sh, &sl_bh_st, DType::F32)),
            alibi_p,
        )
        .expect("2d [B, H] slopes");
    let (o_b1, _) = ctx
        .run_flex_attention_fwd_rocm(
            view_of(&q2b, &q2_sh, &q2_st, DType::F32),
            view_of(&k2b, &kv2_sh, &q2_st, DType::F32),
            view_of(&v2b, &kv2_sh, &q2_st, DType::F32),
            None,
            None,
            None,
            Some(view_of(&sl_b1_b, &sl_b1_sh, &sl_b1_st, DType::F32)),
            alibi_p,
        )
        .expect("2d [B, 1] slopes");
    // Head 0 of both batches uses the exact same slopes (0.1 and 1.5) in [B,H] and [B,1].
    let obh = read_f32s(&o_bh);
    let ob1 = read_f32s(&o_b1);
    assert_eq!(&obh[0..4], &ob1[0..4]);
    assert_eq!(&obh[8..12], &ob1[8..12]);
    // Head 1 differs between [B,H] and [B,1] because slopes differ (0.2 vs 0.1).
    assert_ne!(&obh[4..8], &ob1[4..8]);

    // 3. [#8] Auto-derived block_size when 0 + clamping, [#11] doc_ids gated on DocumentMask,
    // and NaN propagation in FlexAttention fwd.
    let doc_sh = Shape::new(&[1, 3]);
    let doc_st = Strides::contiguous(&doc_sh);
    let doc_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 1])).expect("doc"));
    let (o_id_nodoc, _) = ctx
        .run_flex_attention_fwd_rocm(
            view_of(&qb, &q_sh, &q_st, DType::F32),
            view_of(&kb, &k_sh, &k_st, DType::F32),
            view_of(&vb, &v_sh, &v_st, DType::F32),
            None,
            None,
            None,
            None,
            asym_params,
        )
        .expect("id nodoc");
    let (o_id_withdoc, _) = ctx
        .run_flex_attention_fwd_rocm(
            view_of(&qb, &q_sh, &q_st, DType::F32),
            view_of(&kb, &k_sh, &k_st, DType::F32),
            view_of(&vb, &v_sh, &v_st, DType::F32),
            None,
            None,
            Some(view_of(&doc_b, &doc_sh, &doc_st, DType::I32)),
            None,
            asym_params,
        )
        .expect("id withdoc");
    assert_eq!(
        read_f32s(&o_id_nodoc),
        read_f32s(&o_id_withdoc),
        "doc_ids must be gated on DocumentMask score_mod"
    );
    let bm_small_sh = Shape::new(&[1, 1, 1, 2]);
    let bm_small_st = Strides::contiguous(&bm_small_sh);
    let bm_small_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&[1u8, 1]).expect("bm_small"));
    let (o_auto_bm, _) = ctx
        .run_flex_attention_fwd_rocm(
            view_of(&qb, &q_sh, &q_st, DType::F32),
            view_of(&kb, &k_sh, &k_st, DType::F32),
            view_of(&vb, &v_sh, &v_st, DType::F32),
            None,
            Some(view_of(
                &bm_small_b,
                &bm_small_sh,
                &bm_small_st,
                DType::Bool,
            )),
            None,
            None,
            FlexAttentionRocmParams {
                block_size_q: 0,
                block_size_k: 0,
                ..asym_params
            },
        )
        .expect("auto block_size");
    assert_eq!(read_f32s(&o_auto_bm), read_f32s(&o_id_nodoc));

    // NaN propagation in FlexAttention forward.
    let mut q_nan_vals = q_vals.clone();
    q_nan_vals[0] = f32::NAN;
    let q_nan_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&q_nan_vals))
            .expect("q_nan"),
    );
    let (o_nan, l_nan) = ctx
        .run_flex_attention_fwd_rocm(
            view_of(&q_nan_b, &q_sh, &q_st, DType::F32),
            view_of(&kb, &k_sh, &k_st, DType::F32),
            view_of(&vb, &v_sh, &v_st, DType::F32),
            None,
            None,
            None,
            None,
            asym_params,
        )
        .expect("nan fwd");
    let onv = read_f32s(&o_nan);
    let lnv = read_f32s(&l_nan);
    assert!(onv[0].is_nan() && onv[1].is_nan() && onv[2].is_nan());
    assert!(lnv[0].is_nan());
    assert!(onv[3].is_finite() && lnv[1].is_finite());

    // 4. [#5] Fractional max pool 2D & 3D backward leading dim mismatch validation.
    let f2_in_sh = Shape::new(&[1, 2, 4, 4]);
    let f2_bad_sh = Shape::new(&[1, 3, 2, 2]);
    let f2_bad_st = Strides::contiguous(&f2_bad_sh);
    let f2_go_b = StorageBuffer::Rocm(ctx.alloc_zeroed(12 * 4).expect("f2go"));
    let f2_idx_b = StorageBuffer::Rocm(ctx.alloc_zeroed(12 * 8).expect("f2idx"));
    assert!(matches!(
        ctx.run_fractional_max_pool2d_bwd_rocm(
            view_of(&f2_go_b, &f2_bad_sh, &f2_bad_st, DType::F32),
            view_of(&f2_idx_b, &f2_bad_sh, &f2_bad_st, DType::I64),
            &f2_in_sh,
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    let f3_in_sh = Shape::new(&[2, 4, 4, 4]);
    let f3_bad_sh = Shape::new(&[3, 2, 2, 2]);
    let f3_bad_st = Strides::contiguous(&f3_bad_sh);
    let f3_go_b = StorageBuffer::Rocm(ctx.alloc_zeroed(24 * 4).expect("f3go"));
    let f3_idx_b = StorageBuffer::Rocm(ctx.alloc_zeroed(24 * 8).expect("f3idx"));
    assert!(matches!(
        ctx.run_fractional_max_pool3d_bwd_rocm(
            view_of(&f3_go_b, &f3_bad_sh, &f3_bad_st, DType::F32),
            view_of(&f3_idx_b, &f3_bad_sh, &f3_bad_st, DType::I64),
            &f3_in_sh,
        ),
        Err(FireError::ShapeMismatch(_))
    ));

    // 5. [#6] as_strided_scatter with src_numel == 0 and sliced base (offset 0, len > base_bytes).
    let big_base = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]))
            .expect("big_base"),
    );
    let slice_sh = Shape::new(&[3]);
    let slice_st = Strides::contiguous(&slice_sh);
    let empty_sh = Shape::new(&[0]);
    let empty_st = Strides::contiguous(&empty_sh);
    let empty_src = StorageBuffer::Rocm(ctx.alloc_zeroed(0).expect("empty_src"));
    let sc_empty = ctx
        .run_as_strided_scatter_rocm(
            view_of(&big_base, &slice_sh, &slice_st, DType::F32),
            view_of(&empty_src, &empty_sh, &empty_st, DType::F32),
            &[0],
            &[1],
            0,
        )
        .expect("scatter empty src");
    assert_eq!(read_f32s(&sc_empty), vec![10.0, 20.0, 30.0]);

    // 6. [#7] rrelu_fwd eval/equal-bounds ignores provided_noise & training sliced provided_noise populates noise_buf.
    let r_sh = Shape::new(&[4]);
    let r_st = Strides::contiguous(&r_sh);
    let rx_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[-2.0, 0.0, 1.0, 3.0]))
            .expect("rx"),
    );
    let prov_big = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[0.9, 0.9, 0.15, 0.25, 0.35, 0.45]))
            .expect("prov_big"),
    );
    let prov_sliced = TensorView {
        buf: &prov_big,
        shape: &r_sh,
        strides: &r_st,
        offset: 2,
        dtype: DType::F32,
    };
    let (eval_o, eval_n) = ctx
        .run_rrelu_fwd_rocm(
            view_of(&rx_b, &r_sh, &r_st, DType::F32),
            0.1,
            0.3,
            false,
            0,
            Some(prov_sliced),
        )
        .expect("rrelu eval with prov");
    assert_eq!(read_f32s(&eval_o), vec![-0.4, 0.0, 1.0, 3.0]);
    assert_eq!(read_f32s(&eval_n), vec![0.2, 0.2, 1.0, 1.0]);

    let (tr_o, tr_n) = ctx
        .run_rrelu_fwd_rocm(
            view_of(&rx_b, &r_sh, &r_st, DType::F32),
            0.1,
            0.5,
            true,
            0,
            Some(prov_sliced),
        )
        .expect("rrelu train sliced prov");
    assert_eq!(read_f32s(&tr_o), vec![-0.3, 0.0, 1.0, 3.0]);
    assert_eq!(read_f32s(&tr_n), vec![0.15, 0.25, 0.35, 0.45]);

    // 7. [#9] conv_tbc pad*2 overflow check & t_out == 0 support.
    let t1_sh = Shape::new(&[1, 1, 2]);
    let t1_st = Strides::contiguous(&t1_sh);
    let w2_sh = Shape::new(&[2, 2, 1]);
    let w2_st = Strides::contiguous(&w2_sh);
    let b1_sh = Shape::new(&[1]);
    let b1_st = Strides::contiguous(&b1_sh);
    let t1_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0])).expect("t1"));
    let w2_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
            .expect("w2"),
    );
    let b1_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[0.5])).expect("b1"));
    assert!(matches!(
        ctx.run_conv_tbc_fwd_rocm(
            view_of(&t1_b, &t1_sh, &t1_st, DType::F32),
            view_of(&w2_b, &w2_sh, &w2_st, DType::F32),
            Some(view_of(&b1_b, &b1_sh, &b1_st, DType::F32)),
            usize::MAX,
        ),
        Err(FireError::InvalidArgument(_))
    ));
    let (t0_sh, t0_buf) = ctx
        .run_conv_tbc_fwd_rocm(
            view_of(&t1_b, &t1_sh, &t1_st, DType::F32),
            view_of(&w2_b, &w2_sh, &w2_st, DType::F32),
            Some(view_of(&b1_b, &b1_sh, &b1_st, DType::F32)),
            0,
        )
        .expect("conv_tbc t_out == 0");
    assert_eq!(t0_sh.dims(), &[0, 1, 1]);
    assert_eq!(t0_buf.len(), 0);
    let t0_st = Strides::contiguous(&t0_sh);
    let t0_sb = StorageBuffer::Rocm(t0_buf);
    let (gx0, gw0, gb0) = ctx
        .run_conv_tbc_bwd_rocm(
            view_of(&t0_sb, &t0_sh, &t0_st, DType::F32),
            view_of(&t1_b, &t1_sh, &t1_st, DType::F32),
            view_of(&w2_b, &w2_sh, &w2_st, DType::F32),
            true,
            0,
        )
        .expect("conv_tbc bwd t_out == 0");
    assert_eq!(read_f32s(&gx0), vec![0.0, 0.0]);
    assert_eq!(read_f32s(&gw0), vec![0.0, 0.0, 0.0, 0.0]);
    assert_eq!(read_f32s(&gb0.expect("gb0")), vec![0.0]);

    // 8. [#10] BSR SpMM negative crow values must not wrap to nnzb.
    let ncrow_sh = Shape::new(&[2]);
    let ncrow_st = Strides::contiguous(&ncrow_sh);
    let ncol_sh = Shape::new(&[1]);
    let ncol_st = Strides::contiguous(&ncol_sh);
    let nval_sh = Shape::new(&[1, 2, 2]);
    let nval_st = Strides::contiguous(&nval_sh);
    let ndb_sh = Shape::new(&[2, 2]);
    let ndb_st = Strides::contiguous(&ndb_sh);
    let ncrow_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[-5, -2])).expect("nc"));
    let ncol_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0])).expect("ncl"));
    let nval_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("nv"),
    );
    let ndb_b = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0]))
            .expect("ndb"),
    );
    let (_, nbsr_out) = ctx
        .run_bsr_spmm_rocm(
            view_of(&ncrow_b, &ncrow_sh, &ncrow_st, DType::I32),
            view_of(&ncol_b, &ncol_sh, &ncol_st, DType::I32),
            view_of(&nval_b, &nval_sh, &nval_st, DType::F32),
            view_of(&ndb_b, &ndb_sh, &ndb_st, DType::F32),
            2,
            2,
        )
        .expect("neg crow bsr");
    assert_eq!(read_f32s(&nbsr_out), vec![0.0, 0.0, 0.0, 0.0]);

    // 9. [#11] sampled_addmm_csr rejects nnz > 0 with empty m/n and non-finite alpha/beta.
    let e_crow_sh = Shape::new(&[1]);
    let e_crow_st = Strides::contiguous(&e_crow_sh);
    let e_nnz_sh = Shape::new(&[1]);
    let e_nnz_st = Strides::contiguous(&e_nnz_sh);
    let e_m1_sh = Shape::new(&[0, 2]);
    let e_m1_st = Strides::contiguous(&e_m1_sh);
    let e_m2_sh = Shape::new(&[2, 2]);
    let e_m2_st = Strides::contiguous(&e_m2_sh);
    let e_crow_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0])).expect("ec"));
    let e_col_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0])).expect("ecl"));
    let e_val_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0])).expect("ev"));
    let e_m1_b = StorageBuffer::Rocm(ctx.alloc_zeroed(0).expect("em1"));
    let e_m2_b = StorageBuffer::Rocm(ctx.alloc_zeroed(16).expect("em2"));
    assert!(matches!(
        ctx.run_sampled_addmm_csr_rocm(
            view_of(&e_crow_b, &e_crow_sh, &e_crow_st, DType::I32),
            view_of(&e_col_b, &e_nnz_sh, &e_nnz_st, DType::I32),
            view_of(&e_val_b, &e_nnz_sh, &e_nnz_st, DType::F32),
            view_of(&e_m1_b, &e_m1_sh, &e_m1_st, DType::F32),
            view_of(&e_m2_b, &e_m2_sh, &e_m2_st, DType::F32),
            1.0,
            1.0,
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ctx.run_sampled_addmm_csr_rocm(
            view_of(&e_crow_b, &e_crow_sh, &e_crow_st, DType::I32),
            view_of(&e_col_b, &e_nnz_sh, &e_nnz_st, DType::I32),
            view_of(&e_val_b, &e_nnz_sh, &e_nnz_st, DType::F32),
            view_of(&e_m1_b, &e_m1_sh, &e_m1_st, DType::F32),
            view_of(&e_m2_b, &e_m2_sh, &e_m2_st, DType::F32),
            f32::NAN,
            1.0,
        ),
        Err(FireError::InvalidArgument(_))
    ));
}
