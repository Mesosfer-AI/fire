use super::flex_attention::{f32_to_le_bytes, read_f32_slice, read_i64_slice};
use super::fractional_sparse::frac_pool_start_host;
use super::*;
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::async_rt::{set_current_cuda_stream, CudaGraph, CudaStream};
use crate::cuda::driver::{CuFunction, CuResult, CuStream, LoadedCudaDriver};
use crate::cuda::kernels_flex_sparse::CudaFlexScoreMod;
use crate::cuda::nvrtc::{NvrtcCompiler, NvrtcProgram, NvrtcResult, NvrtcSymbols, NVRTC_SUCCESS};
use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};
use crate::cuda::pool::mock_vram::{
    mock_async_symbols, mock_runtime_symbols, MOCK_ASYNC_TEST_LOCK,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};
use fire_types::{DType, Shape, Strides};
use std::ffi::{c_char, c_int, c_uint};
use std::ptr;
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

fn read_f32s(buf: &CudaBuffer) -> Vec<f32> {
    read_f32_slice(buf, 0, buf.len() / 4).expect("read_f32s")
}

fn read_i64s(buf: &CudaBuffer) -> Vec<i64> {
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
fn wave14_cuda_flex_attention_all_8_modes_gqa_all_masked_and_softcap_gradcheck() {
    let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
    let launches_before = mock_cuda_launch_count();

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

    let qb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&q_vals)).expect("q"));
    let kb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&k_vals)).expect("k"));
    let vb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&v_vals)).expect("v"));
    let bb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&bias_vals)).expect("b"));
    let bmb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&bm_vals).expect("bm"));
    let docb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&doc_vals)).expect("doc"));
    let slb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&slopes_vals)).expect("sl"));

    // Exercise all 8 score_mod_code modes (matching `FlexScoreModKind` 0..=7).
    for mode in [
        CudaFlexScoreMod::Noop,
        CudaFlexScoreMod::Causal,
        CudaFlexScoreMod::SlidingWindow,
        CudaFlexScoreMod::Alibi,
        CudaFlexScoreMod::Softcap,
        CudaFlexScoreMod::SoftcapCausal,
        CudaFlexScoreMod::DocumentMask,
        CudaFlexScoreMod::BiasTensor,
    ] {
        let params = FlexAttentionCudaParams {
            score_mod: mode,
            scale: Some(std::f32::consts::FRAC_1_SQRT_2),
            window_size: 2,
            softcap: 2.0,
            block_size_q: 0,
            block_size_k: 0,
        };
        let (out, lse) = ctx
            .run_flex_attention_fwd_cuda(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &kv_sh, &kv_st, DType::F32),
                view_of(&vb, &kv_sh, &kv_st, DType::F32),
                Some(view_of(&bb, &b_sh, &b_st, DType::F32)),
                None,
                if mode == CudaFlexScoreMod::DocumentMask {
                    Some(view_of(&docb, &doc_sh, &doc_st, DType::I32))
                } else {
                    None
                },
                if mode == CudaFlexScoreMod::Alibi {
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

    // Verify all-masked row produces exact 0.0 output and -INFINITY LSE (and zero NaN in bwd).
    let bm_params = FlexAttentionCudaParams {
        score_mod: CudaFlexScoreMod::Noop,
        block_size_q: 1,
        block_size_k: 1,
        ..Default::default()
    };
    let (out_m, lse_m) = ctx
        .run_flex_attention_fwd_cuda(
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

    // Numerical finite-difference check of analytical SoftcapCausal + dbias backward (`sech^2`).
    let sc_params = FlexAttentionCudaParams {
        score_mod: CudaFlexScoreMod::SoftcapCausal,
        scale: Some(0.7),
        softcap: 1.5,
        ..Default::default()
    };
    let (out_sc, lse_sc) = ctx
        .run_flex_attention_fwd_cuda(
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
    let gob = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&go_vals)).expect("go"));
    let out_sb = StorageBuffer::Cuda(out_sc);
    let lse_sb = StorageBuffer::Cuda(lse_sc);
    let (dq, dk, dv, dbias) = ctx
        .run_flex_attention_bwd_cuda(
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
        let tq = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(qv)).expect("tq"));
        let tk = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(kv)).expect("tk"));
        let tv = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(vv)).expect("tv"));
        let tb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(bv)).expect("tb"));
        let (o, _) = ctx
            .run_flex_attention_fwd_cuda(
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
    assert!(mock_cuda_launch_count() > launches_before);
}

#[test]
fn wave14_cuda_remaining_14_launchers_execute_with_exact_numerics() {
    let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
    let launches_before = mock_cuda_launch_count();

    // 1. Channels-last 2D & 3D roundtrip (generic byte-width).
    let sh4 = Shape::new(&[1, 2, 2, 3]);
    let st4 = Strides::contiguous(&sh4);
    let vals4: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let b4 = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&vals4)).expect("b4"));
    let (nhwc_sh, nhwc_buf) = ctx
        .run_channels_last_permute_cuda(view_of(&b4, &sh4, &st4, DType::F32), true)
        .expect("2d to cl");
    assert_eq!(nhwc_sh.dims(), &[1, 2, 3, 2]);
    let nhwc_st = Strides::contiguous(&nhwc_sh);
    let nhwc_sb = StorageBuffer::Cuda(nhwc_buf);
    let (rt4_sh, rt4_buf) = ctx
        .run_channels_last_permute_cuda(view_of(&nhwc_sb, &nhwc_sh, &nhwc_st, DType::F32), false)
        .expect("2d from cl");
    assert_eq!(rt4_sh.dims(), &[1, 2, 2, 3]);
    assert_eq!(read_f32s(&rt4_buf), vals4);

    let sh5 = Shape::new(&[1, 2, 2, 2, 2]);
    let st5 = Strides::contiguous(&sh5);
    let vals5: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let b5 = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&vals5)).expect("b5"));
    let (ndhwc_sh, ndhwc_buf) = ctx
        .run_channels_last_permute_cuda(view_of(&b5, &sh5, &st5, DType::F32), true)
        .expect("3d to cl");
    assert_eq!(ndhwc_sh.dims(), &[1, 2, 2, 2, 2]);
    let ndhwc_st = Strides::contiguous(&ndhwc_sh);
    let ndhwc_sb = StorageBuffer::Cuda(ndhwc_buf);
    let (_, rt5_buf) = ctx
        .run_channels_last_permute_cuda(view_of(&ndhwc_sb, &ndhwc_sh, &ndhwc_st, DType::F32), false)
        .expect("3d from cl");
    assert_eq!(read_f32s(&rt5_buf), vals5);

    // 2. as_strided_scatter
    let base_sh = Shape::new(&[6]);
    let base_st = Strides::contiguous(&base_sh);
    let src_sh = Shape::new(&[2]);
    let src_st = Strides::contiguous(&src_sh);
    let base_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[0.0; 6])).expect("base"));
    let src_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[7.0, 9.0])).expect("src"));
    let scattered = ctx
        .run_as_strided_scatter_cuda(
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
    let tbc_in = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("tbc_in"),
    );
    let tbc_w = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
            .expect("w"),
    );
    let tbc_bias = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[0.5])).expect("bias"));
    let (tbc_out_sh, tbc_out) = ctx
        .run_conv_tbc_fwd_cuda(
            view_of(&tbc_in, &tbc_in_sh, &tbc_in_st, DType::F32),
            view_of(&tbc_w, &tbc_w_sh, &tbc_w_st, DType::F32),
            Some(view_of(&tbc_bias, &tbc_b_sh, &tbc_b_st, DType::F32)),
            0,
        )
        .expect("conv_tbc_fwd");
    assert_eq!(tbc_out_sh.dims(), &[2, 1, 1]);
    assert_eq!(read_f32s(&tbc_out), vec![10.5, 18.5]);

    let tbc_go_st = Strides::contiguous(&tbc_out_sh);
    let tbc_go = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0])).expect("go"));
    let (gx, gw, gb) = ctx
        .run_conv_tbc_bwd_cuda(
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
    let f2_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&f2_vals)).expect("f2"));
    let rs2_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[0.5, 0.5])).expect("rs2"));
    let (f2_out_sh, f2_out, f2_idx) = ctx
        .run_fractional_max_pool2d_fwd_cuda(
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
    let f2_go = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("f2go"));
    let f2_idx_sb = StorageBuffer::Cuda(f2_idx);
    let f2_gi = ctx
        .run_fractional_max_pool2d_bwd_cuda(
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
    let f3_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&f3_vals)).expect("f3"));
    let rs3_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[0.5, 0.5, 0.5]))
            .expect("rs3"),
    );
    let (f3_out_sh, f3_out, f3_idx) = ctx
        .run_fractional_max_pool3d_fwd_cuda(
            view_of(&f3_b, &f3_sh, &f3_st, DType::F32),
            [2, 2, 2],
            [2, 2, 2],
            view_of(&rs3_b, &rs3_sh, &rs3_st, DType::F32),
        )
        .expect("fmp3d fwd");
    assert_eq!(f3_out_sh.dims(), &[1, 1, 2, 2, 2]);
    assert_eq!(*read_f32s(&f3_out).last().unwrap(), 27.0);
    let f3_go_st = Strides::contiguous(&f3_out_sh);
    let f3_go = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 8])).expect("f3go"));
    let f3_idx_sb = StorageBuffer::Cuda(f3_idx);
    let f3_gi = ctx
        .run_fractional_max_pool3d_bwd_cuda(
            view_of(&f3_go, &f3_out_sh, &f3_go_st, DType::F32),
            view_of(&f3_idx_sb, &f3_out_sh, &f3_go_st, DType::I64),
            &f3_sh,
        )
        .expect("fmp3d bwd");
    assert_eq!(read_f32s(&f3_gi).iter().sum::<f32>(), 8.0);

    // 5. bsr_spmm: 4x4 matrix with 2x2 blocks (block(0,0)=I, block(1,1)=2*I)
    let crow_sh = Shape::new(&[3]);
    let crow_st = Strides::contiguous(&crow_sh);
    let col_sh = Shape::new(&[2]);
    let col_st = Strides::contiguous(&col_sh);
    let val_sh = Shape::new(&[2, 2, 2]);
    let val_st = Strides::contiguous(&val_sh);
    let db_sh = Shape::new(&[4, 2]);
    let db_st = Strides::contiguous(&db_sh);
    let crow_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 2])).expect("cr"));
    let col_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("cl"));
    let val_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]))
            .expect("val"),
    );
    let db_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
            .expect("db"),
    );
    let (bsr_sh, bsr_out) = ctx
        .run_bsr_spmm_cuda(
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
    let s_crow_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 1, 2]))
            .expect("scrow"),
    );
    let s_col_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("scol"));
    let s_val_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[10.0, 20.0]))
            .expect("sval"),
    );
    let m1_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 0.0, 0.0, 3.0, 4.0]))
            .expect("m1"),
    );
    let m2_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[2.0, 1.0, 3.0, 5.0]))
            .expect("m2"),
    );
    let sddmm_out = ctx
        .run_sampled_addmm_csr_cuda(
            view_of(&s_crow_b, &s_crow_sh, &s_crow_st, DType::I32),
            view_of(&s_col_b, &s_nnz_sh, &s_nnz_st, DType::I32),
            view_of(&s_val_b, &s_nnz_sh, &s_nnz_st, DType::F32),
            view_of(&m1_b, &m1_sh, &m1_st, DType::F32),
            view_of(&m2_b, &m2_sh, &m2_st, DType::F32),
            2.0,
            0.5,
        )
        .expect("sampled_addmm_csr");
    // row 0 col 0: dot=1*2+2*3=8 -> 2*8 + 0.5*10 = 21; row 2 col 1: dot=3*1+4*5=23 -> 2*23 + 0.5*20 = 56
    assert_eq!(read_f32s(&sddmm_out), vec![21.0, 56.0]);

    // 7. threshold & rrelu fwd/bwd
    let act_sh = Shape::new(&[4]);
    let act_st = Strides::contiguous(&act_sh);
    let act_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[-2.0, 0.0, 1.0, 3.0]))
            .expect("act"),
    );
    let act_go = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("go"),
    );
    let th_out = ctx
        .run_threshold_fwd_cuda(view_of(&act_b, &act_sh, &act_st, DType::F32), 0.5, -1.0)
        .expect("threshold fwd");
    assert_eq!(read_f32s(&th_out), vec![-1.0, -1.0, 1.0, 3.0]);
    let th_gi = ctx
        .run_threshold_bwd_cuda(
            view_of(&act_go, &act_sh, &act_st, DType::F32),
            view_of(&act_b, &act_sh, &act_st, DType::F32),
            0.5,
        )
        .expect("threshold bwd");
    assert_eq!(read_f32s(&th_gi), vec![0.0, 0.0, 3.0, 4.0]);

    let (rr_eval, _) = ctx
        .run_rrelu_fwd_cuda(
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
        .run_rrelu_fwd_cuda(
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

    let noise_sb = StorageBuffer::Cuda(rr_noise);
    let rr_gi = ctx
        .run_rrelu_bwd_cuda(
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

    assert!(mock_cuda_launch_count() > launches_before);
}

#[test]
fn wave14_launchers_honor_tls_stream_and_skip_sync_during_graph_capture() {
    static W14_LAST_STREAM: AtomicUsize = AtomicUsize::new(0);
    static W14_STREAM_SYNCS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn record_launch(
        f: CuFunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        sm: c_uint,
        st: CuStream,
        p: *mut *mut c_void,
        e: *mut *mut c_void,
    ) -> CuResult {
        W14_LAST_STREAM.store(st as usize, Ordering::Relaxed);
        // SAFETY: Forwarding to baseline mock symbol.
        unsafe {
            (mock_runtime_symbols().cu_launch_kernel)(f, gx, gy, gz, bx, by, bz, sm, st, p, e)
        }
    }
    unsafe extern "system" fn record_sync(st: CuStream) -> CuResult {
        W14_STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding to baseline mock symbol.
        unsafe { (mock_runtime_symbols().cu_stream_synchronize)(st) }
    }
    unsafe extern "C" fn mock_nvrtc_create(
        p: *mut NvrtcProgram,
        _: *const c_char,
        _: *const c_char,
        _: c_int,
        _: *const *const c_char,
        _: *const *const c_char,
    ) -> NvrtcResult {
        // SAFETY: Test caller passes valid non-null output pointer.
        unsafe { *p = 0x55usize as NvrtcProgram };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn mock_nvrtc_ok(
        _: NvrtcProgram,
        _: c_int,
        _: *const *const c_char,
    ) -> NvrtcResult {
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn mock_nvrtc_ptx_sz(_: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Valid non-null pointer.
        unsafe { *sz = 12 };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn mock_nvrtc_ptx(_: NvrtcProgram, buf: *mut c_char) -> NvrtcResult {
        let ptx = b".version 8\n\0";
        // SAFETY: Caller allocated 12 bytes.
        unsafe { ptr::copy_nonoverlapping(ptx.as_ptr(), buf.cast::<u8>(), ptx.len()) };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn mock_nvrtc_log_sz(_: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Valid non-null pointer.
        unsafe { *sz = 0 };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn mock_nvrtc_log(_: NvrtcProgram, _: *mut c_char) -> NvrtcResult {
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn mock_nvrtc_destroy(p: *mut NvrtcProgram) -> NvrtcResult {
        // SAFETY: Valid non-null pointer.
        unsafe { *p = ptr::null_mut() };
        NVRTC_SUCCESS
    }

    let _guard = MOCK_ASYNC_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let mut syms = mock_runtime_symbols();
    syms.cu_launch_kernel = record_launch;
    syms.cu_stream_synchronize = record_sync;
    let drv = Arc::new(LoadedCudaDriver::from_symbols_with_async(
        syms,
        mock_async_symbols(),
    ));
    let nvrtc = NvrtcCompiler::from_symbols(NvrtcSymbols {
        nvrtc_create_program: mock_nvrtc_create,
        nvrtc_compile_program: mock_nvrtc_ok,
        nvrtc_get_ptx_size: mock_nvrtc_ptx_sz,
        nvrtc_get_ptx: mock_nvrtc_ptx,
        nvrtc_get_program_log_size: mock_nvrtc_log_sz,
        nvrtc_get_program_log: mock_nvrtc_log,
        nvrtc_destroy_program: mock_nvrtc_destroy,
    });
    let cache_dir =
        std::env::temp_dir().join(format!("fire_cuda_w14_graph_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let ctx = CudaContext::from_parts(
        0,
        Arc::clone(&drv),
        Some(nvrtc),
        None,
        Some(cache_dir.clone()),
    )
    .expect("ctx");

    let sh = Shape::new(&[4]);
    let st = Strides::contiguous(&sh);
    let xb = StorageBuffer::Cuda(ctx.alloc_zeroed(16).expect("x"));
    let gob = StorageBuffer::Cuda(ctx.alloc_zeroed(16).expect("go"));
    let idxb = StorageBuffer::Cuda(ctx.alloc_zeroed(32).expect("idx"));
    let psh = Shape::new(&[1, 1, 2, 2]);
    let pst = Strides::contiguous(&psh);

    let prev = set_current_cuda_stream(CudaStream::default_for(0));
    let graph = CudaGraph::new_with_driver(0, Arc::clone(&drv));
    graph.capture_begin(None).expect("capture_begin");
    let cap_stream = current_cuda_stream(0);
    let cap_raw = cap_stream.raw_handle() as usize;
    assert!(cap_stream.is_capturing());
    assert_ne!(cap_raw, 0);

    let syncs_before = W14_STREAM_SYNCS.load(Ordering::Relaxed);
    let _ = ctx
        .run_threshold_fwd_cuda(view_of(&xb, &sh, &st, DType::F32), 0.0, 0.0)
        .expect("threshold during capture");
    // Backward op requiring zero-init must ALSO skip host sync during graph capture!
    let _ = ctx
        .run_fractional_max_pool2d_bwd_cuda(
            view_of(&gob, &psh, &pst, DType::F32),
            view_of(&idxb, &psh, &pst, DType::I64),
            &psh,
        )
        .expect("fmp2d_bwd during capture");
    // RReLU forward with provided_noise must populate noise_buf on-stream without host sync!
    let _ = ctx
        .run_rrelu_fwd_cuda(
            view_of(&xb, &sh, &st, DType::F32),
            0.1,
            0.3,
            true,
            7,
            Some(view_of(&gob, &sh, &st, DType::F32)),
        )
        .expect("rrelu_fwd provided_noise during capture");

    assert_eq!(W14_LAST_STREAM.load(Ordering::Relaxed), cap_raw);
    assert_eq!(
        W14_STREAM_SYNCS.load(Ordering::Relaxed),
        syncs_before,
        "Wave 14 CUDA launchers must skip cuStreamSynchronize while capturing a CUDA Graph"
    );

    graph.capture_end().expect("capture_end");
    let _ = set_current_cuda_stream(prev);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn wave14_cuda_audit_a14_04_regressions() {
    let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");

    // [C1] fractional_max_pool2d/3d bwd must reject mismatched leading [C] / [N, C] dims.
    let go2_3d_sh = Shape::new(&[2, 2, 2]);
    let go2_3d_st = Strides::contiguous(&go2_3d_sh);
    let go2_3d_b = StorageBuffer::Cuda(ctx.alloc_zeroed(2 * 2 * 2 * 4).expect("go2_3d"));
    let idx2_3d_b = StorageBuffer::Cuda(ctx.alloc_zeroed(2 * 2 * 2 * 8).expect("idx2_3d"));
    assert!(matches!(
        ctx.run_fractional_max_pool2d_bwd_cuda(
            view_of(&go2_3d_b, &go2_3d_sh, &go2_3d_st, DType::F32),
            view_of(&idx2_3d_b, &go2_3d_sh, &go2_3d_st, DType::I64),
            &Shape::new(&[3, 4, 4]),
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    let go2_4d_sh = Shape::new(&[1, 2, 2, 2]);
    let go2_4d_st = Strides::contiguous(&go2_4d_sh);
    assert!(matches!(
        ctx.run_fractional_max_pool2d_bwd_cuda(
            view_of(&go2_3d_b, &go2_4d_sh, &go2_4d_st, DType::F32),
            view_of(&idx2_3d_b, &go2_4d_sh, &go2_4d_st, DType::I64),
            &Shape::new(&[2, 2, 4, 4]),
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    let go3_4d_sh = Shape::new(&[2, 1, 2, 2]);
    let go3_4d_st = Strides::contiguous(&go3_4d_sh);
    assert!(matches!(
        ctx.run_fractional_max_pool3d_bwd_cuda(
            view_of(&go2_3d_b, &go3_4d_sh, &go3_4d_st, DType::F32),
            view_of(&idx2_3d_b, &go3_4d_sh, &go3_4d_st, DType::I64),
            &Shape::new(&[3, 2, 4, 4]),
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    let go3_5d_sh = Shape::new(&[1, 2, 1, 2, 2]);
    let go3_5d_st = Strides::contiguous(&go3_5d_sh);
    assert!(matches!(
        ctx.run_fractional_max_pool3d_bwd_cuda(
            view_of(&go2_3d_b, &go3_5d_sh, &go3_5d_st, DType::F32),
            view_of(&idx2_3d_b, &go3_5d_sh, &go3_5d_st, DType::I64),
            &Shape::new(&[2, 2, 2, 4, 4]),
        ),
        Err(FireError::ShapeMismatch(_))
    ));

    // [M1] conv_tbc fwd/bwd: t_out == 0 boundary succeeds; padded + 1 < k and pad overflow return Err.
    let tbc_in_sh = Shape::new(&[1, 1, 2]);
    let tbc_w_sh = Shape::new(&[2, 2, 1]);
    let tbc_in_st = Strides::contiguous(&tbc_in_sh);
    let tbc_w_st = Strides::contiguous(&tbc_w_sh);
    let tbc_in_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0])).expect("in"));
    let tbc_w_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("w"));
    let (zero_out_sh, zero_out_buf) = ctx
        .run_conv_tbc_fwd_cuda(
            view_of(&tbc_in_b, &tbc_in_sh, &tbc_in_st, DType::F32),
            view_of(&tbc_w_b, &tbc_w_sh, &tbc_w_st, DType::F32),
            None,
            0,
        )
        .expect("t_out == 0 fwd");
    assert_eq!(zero_out_sh.dims(), &[0, 1, 1]);
    assert_eq!(zero_out_buf.len(), 0);

    let zero_go_st = Strides::contiguous(&zero_out_sh);
    let zero_go_b = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("zero go"));
    let (z_gx, z_gw, z_gb) = ctx
        .run_conv_tbc_bwd_cuda(
            view_of(&zero_go_b, &zero_out_sh, &zero_go_st, DType::F32),
            view_of(&tbc_in_b, &tbc_in_sh, &tbc_in_st, DType::F32),
            view_of(&tbc_w_b, &tbc_w_sh, &tbc_w_st, DType::F32),
            true,
            0,
        )
        .expect("t_out == 0 bwd");
    assert_eq!(read_f32s(&z_gx), vec![0.0, 0.0]);
    assert_eq!(read_f32s(&z_gw), vec![0.0; 4]);
    assert_eq!(read_f32s(&z_gb.expect("gb")), vec![0.0]);

    let tbc_w3_sh = Shape::new(&[3, 2, 1]);
    let tbc_w3_st = Strides::contiguous(&tbc_w3_sh);
    let tbc_w3_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 6])).expect("w3"));
    assert!(matches!(
        ctx.run_conv_tbc_fwd_cuda(
            view_of(&tbc_in_b, &tbc_in_sh, &tbc_in_st, DType::F32),
            view_of(&tbc_w3_b, &tbc_w3_sh, &tbc_w3_st, DType::F32),
            None,
            0,
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ctx.run_conv_tbc_bwd_cuda(
            view_of(&zero_go_b, &zero_out_sh, &zero_go_st, DType::F32),
            view_of(&tbc_in_b, &tbc_in_sh, &tbc_in_st, DType::F32),
            view_of(&tbc_w3_b, &tbc_w3_sh, &tbc_w3_st, DType::F32),
            false,
            0,
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ctx.run_conv_tbc_fwd_cuda(
            view_of(&tbc_in_b, &tbc_in_sh, &tbc_in_st, DType::F32),
            view_of(&tbc_w_b, &tbc_w_sh, &tbc_w_st, DType::F32),
            None,
            usize::MAX,
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.run_conv_tbc_bwd_cuda(
            view_of(&zero_go_b, &zero_out_sh, &zero_go_st, DType::F32),
            view_of(&tbc_in_b, &tbc_in_sh, &tbc_in_st, DType::F32),
            view_of(&tbc_w_b, &tbc_w_sh, &tbc_w_st, DType::F32),
            false,
            usize::MAX,
        ),
        Err(FireError::InvalidArgument(_))
    ));

    // [M2] frac_pool_start_host matches F32 arithmetic (not F64).
    let s32 = 0.2f32;
    let alpha32 = 5.0f32 / 3.0f32;
    let expected_f32 = (((1.0f32 + s32) * alpha32) as isize - (s32 * alpha32) as isize) as usize;
    assert_eq!(frac_pool_start_host(s32, 1, 7, 4, 2), expected_f32);

    // [M3] run_rrelu_fwd_cuda populates noise_buf correctly for eval, lower==upper, and offset provided_noise.
    let r_sh = Shape::new(&[4]);
    let r_st = Strides::contiguous(&r_sh);
    let rx_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[-2.0, -1.0, 1.0, 2.0]))
            .expect("rx"),
    );
    // Oversized buffer with 6 elements; view selects offset=2..6 (`[0.11, 0.22, 0.33, 0.44]`).
    let rp_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[0.99, 0.88, 0.11, 0.22, 0.33, 0.44]))
            .expect("rp"),
    );
    let rp_offset_view = TensorView {
        buf: &rp_b,
        shape: &r_sh,
        strides: &r_st,
        offset: 2,
        dtype: DType::F32,
    };
    // Eval mode ignores provided_noise and writes 1.0 / mid into noise_buf.
    let (re_out, re_noise) = ctx
        .run_rrelu_fwd_cuda(
            view_of(&rx_b, &r_sh, &r_st, DType::F32),
            0.1,
            0.3,
            false,
            0,
            Some(rp_offset_view),
        )
        .expect("rrelu eval with prov");
    assert_eq!(read_f32s(&re_out), vec![-0.4, -0.2, 1.0, 2.0]);
    assert_eq!(read_f32s(&re_noise), vec![0.2, 0.2, 1.0, 1.0]);

    // Training with lower == upper also ignores provided_noise and writes 1.0 / mid.
    let (req_out, req_noise) = ctx
        .run_rrelu_fwd_cuda(
            view_of(&rx_b, &r_sh, &r_st, DType::F32),
            0.25,
            0.25,
            true,
            0,
            Some(rp_offset_view),
        )
        .expect("rrelu lower==upper with prov");
    assert_eq!(read_f32s(&req_out), vec![-0.5, -0.25, 1.0, 2.0]);
    assert_eq!(read_f32s(&req_noise), vec![0.25, 0.25, 1.0, 1.0]);

    // Training with lower < upper and offset provided_noise populates exact offset slice into noise_buf.
    let (rt_out, rt_noise) = ctx
        .run_rrelu_fwd_cuda(
            view_of(&rx_b, &r_sh, &r_st, DType::F32),
            0.1,
            0.5,
            true,
            0,
            Some(rp_offset_view),
        )
        .expect("rrelu train offset prov");
    assert_eq!(read_f32s(&rt_noise), vec![0.11, 0.22, 0.33, 0.44]);
    let rt_ov = read_f32s(&rt_out);
    assert!((rt_ov[0] - (-0.22)).abs() < 1e-6);
    assert!((rt_ov[1] - (-0.22)).abs() < 1e-6);
    assert_eq!(rt_ov[2], 1.0);
    assert_eq!(rt_ov[3], 2.0);

    // [M4] & [m2] FlexAttention: doc_ids gated to DocumentMask, head_dim_v==0 -> lse=-inf, NaN propagates.
    let fq_sh = Shape::new(&[1, 1, 2, 2]);
    let fq_st = Strides::contiguous(&fq_sh);
    let fq_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0]))
            .expect("fq"),
    );
    let fk_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0]))
            .expect("fk"),
    );
    let fv_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 10.0, 20.0]))
            .expect("fv"),
    );
    let fdoc_sh = Shape::new(&[1, 2]);
    let fdoc_st = Strides::contiguous(&fdoc_sh);
    let fdoc_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("fdoc"));
    let (out_noop_doc, _) = ctx
        .run_flex_attention_fwd_cuda(
            view_of(&fq_b, &fq_sh, &fq_st, DType::F32),
            view_of(&fk_b, &fq_sh, &fq_st, DType::F32),
            view_of(&fv_b, &fq_sh, &fq_st, DType::F32),
            None,
            None,
            Some(view_of(&fdoc_b, &fdoc_sh, &fdoc_st, DType::I32)),
            None,
            FlexAttentionCudaParams {
                score_mod: CudaFlexScoreMod::Noop,
                scale: Some(1.0),
                ..Default::default()
            },
        )
        .expect("flex noop with doc_ids");
    let (out_noop_nodoc, _) = ctx
        .run_flex_attention_fwd_cuda(
            view_of(&fq_b, &fq_sh, &fq_st, DType::F32),
            view_of(&fk_b, &fq_sh, &fq_st, DType::F32),
            view_of(&fv_b, &fq_sh, &fq_st, DType::F32),
            None,
            None,
            None,
            None,
            FlexAttentionCudaParams {
                score_mod: CudaFlexScoreMod::Noop,
                scale: Some(1.0),
                ..Default::default()
            },
        )
        .expect("flex noop without doc_ids");
    assert_eq!(read_f32s(&out_noop_doc), read_f32s(&out_noop_nodoc));

    // head_dim_v == 0 must leave lse = -INFINITY matching kernel & CPU.
    let fv0_sh = Shape::new(&[1, 1, 2, 0]);
    let fv0_st = Strides::contiguous(&fv0_sh);
    let fv0_b = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("fv0"));
    let (out_dv0, lse_dv0) = ctx
        .run_flex_attention_fwd_cuda(
            view_of(&fq_b, &fq_sh, &fq_st, DType::F32),
            view_of(&fk_b, &fq_sh, &fq_st, DType::F32),
            view_of(&fv0_b, &fv0_sh, &fv0_st, DType::F32),
            None,
            None,
            None,
            None,
            FlexAttentionCudaParams::default(),
        )
        .expect("flex dv==0");
    assert_eq!(out_dv0.len(), 0);
    assert_eq!(
        read_f32s(&lse_dv0),
        vec![f32::NEG_INFINITY, f32::NEG_INFINITY]
    );

    // NaN in Q must propagate to both out and lse (never swallowed into 0.0 / -inf).
    let fq_nan_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[f32::NAN, 0.0, 0.0, 1.0]))
            .expect("fq_nan"),
    );
    let (out_nan, lse_nan) = ctx
        .run_flex_attention_fwd_cuda(
            view_of(&fq_nan_b, &fq_sh, &fq_st, DType::F32),
            view_of(&fk_b, &fq_sh, &fq_st, DType::F32),
            view_of(&fv_b, &fq_sh, &fq_st, DType::F32),
            None,
            None,
            None,
            None,
            FlexAttentionCudaParams::default(),
        )
        .expect("flex nan");
    let on_v = read_f32s(&out_nan);
    let ln_v = read_f32s(&lse_nan);
    assert!(on_v[0].is_nan() && on_v[1].is_nan());
    assert!(ln_v[0].is_nan());
    assert!(ln_v[1].is_finite());

    // [M5] sampled_addmm_csr rejects nnz > 0 with m == 0 or n == 0, and non-finite alpha/beta.
    let crow1_sh = Shape::new(&[1]);
    let crow1_st = Strides::contiguous(&crow1_sh);
    let nnz1_sh = Shape::new(&[1]);
    let nnz1_st = Strides::contiguous(&nnz1_sh);
    let m0_sh = Shape::new(&[0, 2]);
    let m0_st = Strides::contiguous(&m0_sh);
    let m2_sh = Shape::new(&[2, 2]);
    let m2_st = Strides::contiguous(&m2_sh);
    let crow1_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[0])).expect("c1"));
    let col1_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[0])).expect("col1"));
    let val1_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0])).expect("val1"));
    let m0_b = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("m0"));
    let m2_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("m2"));
    assert!(matches!(
        ctx.run_sampled_addmm_csr_cuda(
            view_of(&crow1_b, &crow1_sh, &crow1_st, DType::I32),
            view_of(&col1_b, &nnz1_sh, &nnz1_st, DType::I32),
            view_of(&val1_b, &nnz1_sh, &nnz1_st, DType::F32),
            view_of(&m0_b, &m0_sh, &m0_st, DType::F32),
            view_of(&m2_b, &m2_sh, &m2_st, DType::F32),
            1.0,
            1.0,
        ),
        Err(FireError::OutOfBounds(_))
    ));
    let crow2_sh = Shape::new(&[3]);
    let crow2_st = Strides::contiguous(&crow2_sh);
    let crow2_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 1])).expect("c2"));
    let n0_sh = Shape::new(&[2, 0]);
    let n0_st = Strides::contiguous(&n0_sh);
    assert!(matches!(
        ctx.run_sampled_addmm_csr_cuda(
            view_of(&crow2_b, &crow2_sh, &crow2_st, DType::I32),
            view_of(&col1_b, &nnz1_sh, &nnz1_st, DType::I32),
            view_of(&val1_b, &nnz1_sh, &nnz1_st, DType::F32),
            view_of(&m2_b, &m2_sh, &m2_st, DType::F32),
            view_of(&m0_b, &n0_sh, &n0_st, DType::F32),
            1.0,
            1.0,
        ),
        Err(FireError::OutOfBounds(_))
    ));
    assert!(matches!(
        ctx.run_sampled_addmm_csr_cuda(
            view_of(&crow2_b, &crow2_sh, &crow2_st, DType::I32),
            view_of(&col1_b, &nnz1_sh, &nnz1_st, DType::I32),
            view_of(&val1_b, &nnz1_sh, &nnz1_st, DType::F32),
            view_of(&m2_b, &m2_sh, &m2_st, DType::F32),
            view_of(&m2_b, &m2_sh, &m2_st, DType::F32),
            f32::NAN,
            1.0,
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.run_sampled_addmm_csr_cuda(
            view_of(&crow2_b, &crow2_sh, &crow2_st, DType::I32),
            view_of(&col1_b, &nnz1_sh, &nnz1_st, DType::I32),
            view_of(&val1_b, &nnz1_sh, &nnz1_st, DType::F32),
            view_of(&m2_b, &m2_sh, &m2_st, DType::F32),
            view_of(&m2_b, &m2_sh, &m2_st, DType::F32),
            1.0,
            f32::INFINITY,
        ),
        Err(FireError::InvalidArgument(_))
    ));

    // [m1] as_strided_scatter with src_numel == 0 on oversized base (offset=0) copies base.
    let big_base_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[3.0, 4.0, 5.0, 6.0, 99.0, 100.0]))
            .expect("big_base"),
    );
    let sub_base_sh = Shape::new(&[4]);
    let sub_base_st = Strides::contiguous(&sub_base_sh);
    let empty_src_sh = Shape::new(&[0]);
    let empty_src_st = Strides::contiguous(&empty_src_sh);
    let empty_src_b = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty_src"));
    let sc_empty = ctx
        .run_as_strided_scatter_cuda(
            view_of(&big_base_b, &sub_base_sh, &sub_base_st, DType::F32),
            view_of(&empty_src_b, &empty_src_sh, &empty_src_st, DType::F32),
            &[0],
            &[1],
            0,
        )
        .expect("scatter empty src on oversized base");
    assert_eq!(read_f32s(&sc_empty), vec![3.0, 4.0, 5.0, 6.0]);

    // [m1] bsr_spmm host mock with negative crow values does not wrap to usize::MAX.
    let neg_crow_sh = Shape::new(&[2]);
    let neg_crow_st = Strides::contiguous(&neg_crow_sh);
    let neg_crow_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&i32_bytes(&[-5, -2]))
            .expect("neg_crow"),
    );
    let bsr_col_sh = Shape::new(&[1]);
    let bsr_col_st = Strides::contiguous(&bsr_col_sh);
    let bsr_val_sh = Shape::new(&[1, 2, 2]);
    let bsr_val_st = Strides::contiguous(&bsr_val_sh);
    let (_, neg_bsr_out) = ctx
        .run_bsr_spmm_cuda(
            view_of(&neg_crow_b, &neg_crow_sh, &neg_crow_st, DType::I32),
            view_of(&col1_b, &bsr_col_sh, &bsr_col_st, DType::I32),
            view_of(&m2_b, &bsr_val_sh, &bsr_val_st, DType::F32),
            view_of(&m2_b, &m2_sh, &m2_st, DType::F32),
            2,
            2,
        )
        .expect("bsr negative crow");
    assert_eq!(read_f32s(&neg_bsr_out), vec![0.0; 4]);
}
