use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::{bf16_bytes, f16_bytes, f32_bytes, read_bf16s, read_f16s, read_f32s};
use crate::cuda::ops_dispatch::grad_scaler::FireUnscaleBatch;
use crate::cuda::ops_dispatch::{
    new_mock_cuda_context, CudaUnscaleBuf, CudaUnscaleItem, MockCudaContextGuard,
};
use crate::{BinaryOp, CrossEntropyOpts, ReductionMode, StorageBuffer, TensorView, UnaryOp};

#[test]
fn nanochat_cuda_kernels_end_to_end_on_mock_context() {
    let ctx = new_mock_cuda_context(0).expect("mock cuda");

    // 1. Broadcast binary: F32 [2, 3] + [1, 3] and I16 [2, 2] * [2, 1]
    let a_f = ctx
        .alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .expect("a_f");
    let b_f = ctx
        .alloc_from_bytes(&f32_bytes(&[10.0, 20.0, 30.0]))
        .expect("b_f");
    let mut out_f = ctx.alloc_zeroed(6 * 4).expect("out_f");
    ctx.launch_binary_broadcast(
        &a_f,
        &b_f,
        &mut out_f,
        0,
        0,
        &[2, 3],
        &[3, 1],
        &[0, 1],
        BinaryOp::Add,
        DType::F32,
    )
    .expect("bcast add f32");
    assert_eq!(read_f32s(&out_f), vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);

    let a_i16 = ctx
        .alloc_from_bytes(
            &[-2i16, 3, 4, -5]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("a_i16");
    let b_i16 = ctx
        .alloc_from_bytes(
            &[10i16, -2]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("b_i16");
    let mut out_i16 = ctx.alloc_zeroed(4 * 2).expect("out_i16");
    ctx.launch_binary_broadcast(
        &a_i16,
        &b_i16,
        &mut out_i16,
        0,
        0,
        &[2, 2],
        &[2, 1],
        &[1, 0],
        BinaryOp::Mul,
        DType::I16,
    )
    .expect("bcast mul i16");
    let got_i16: Vec<i16> = out_i16
        .read_to_host_bytes()
        .expect("d2h")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    assert_eq!(got_i16, vec![-20, 30, -8, 10]);

    // 2. Broadcast lerp_scalar & lerp_tensor
    let sh23 = Shape::new(&[2, 3]);
    let st23 = Strides::contiguous(&sh23);
    let sh13 = Shape::new(&[1, 3]);
    let st13 = Strides::contiguous(&sh13);
    let sa = StorageBuffer::Cuda(a_f);
    let sb = StorageBuffer::Cuda(b_f);
    let va = TensorView {
        buf: &sa,
        shape: &sh23,
        strides: &st23,
        offset: 0,
        dtype: DType::F32,
    };
    let vb = TensorView {
        buf: &sb,
        shape: &sh13,
        strides: &st13,
        offset: 0,
        dtype: DType::F32,
    };
    let lerp_s = ctx.run_lerp_scalar(va, vb, 1.0).expect("lerp scalar");
    assert_eq!(read_f32s(&lerp_s), vec![10.0, 20.0, 30.0, 10.0, 20.0, 30.0]);
    let w_sb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[0.5, 0.0, 1.0]))
            .expect("w"),
    );
    let vw = TensorView {
        buf: &w_sb,
        shape: &sh13,
        strides: &st13,
        offset: 0,
        dtype: DType::F32,
    };
    let lerp_t = ctx.run_lerp_tensor(va, vb, vw).expect("lerp tensor");
    assert_eq!(read_f32s(&lerp_t), vec![5.5, 2.0, 30.0, 7.0, 5.0, 30.0]);

    // 3. Clamp forward & backward (including NaN and min > max)
    let sh4 = Shape::new(&[4]);
    let st4 = Strides::contiguous(&sh4);
    let cx_sb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[-2.0, 0.5, 3.0, f32::NAN]))
            .expect("cx"),
    );
    let cgo_sb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("cgo"),
    );
    let vcx = TensorView {
        buf: &cx_sb,
        shape: &sh4,
        strides: &st4,
        offset: 0,
        dtype: DType::F32,
    };
    let vcgo = TensorView {
        buf: &cgo_sb,
        shape: &sh4,
        strides: &st4,
        offset: 0,
        dtype: DType::F32,
    };
    let cl = read_f32s(&ctx.run_clamp(vcx, Some(0.0), Some(2.0)).expect("clamp"));
    assert_eq!(cl[0], 0.0);
    assert_eq!(cl[1], 0.5);
    assert_eq!(cl[2], 2.0);
    assert!(cl[3].is_nan());
    let cl_inv = read_f32s(
        &ctx.run_clamp(vcx, Some(5.0), Some(1.0))
            .expect("clamp min>max"),
    );
    assert_eq!(&cl_inv[..3], &[1.0, 1.0, 1.0]);
    assert!(cl_inv[3].is_nan());
    let cl_bwd = read_f32s(
        &ctx.run_clamp_backward(vcgo, vcx, Some(0.0), Some(2.0))
            .expect("clamp bwd"),
    );
    assert_eq!(cl_bwd, vec![0.0, 2.0, 0.0, 0.0]);

    // 4. Cross-entropy ext forward, backward, count_valid_targets, & OOB err_flag
    let sh_l = Shape::new(&[2, 3]);
    let st_l = Strides::contiguous(&sh_l);
    let sh_t = Shape::new(&[2]);
    let st_t = Strides::contiguous(&sh_t);
    let logits_sb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]))
            .expect("logits"),
    );
    let targets_sb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(
            &[1i64, -100i64]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("targets"),
    );
    let vl = TensorView {
        buf: &logits_sb,
        shape: &sh_l,
        strides: &st_l,
        offset: 0,
        dtype: DType::F32,
    };
    let vt = TensorView {
        buf: &targets_sb,
        shape: &sh_t,
        strides: &st_t,
        offset: 0,
        dtype: DType::I64,
    };
    assert_eq!(ctx.run_count_valid_targets(vt, -100).expect("valid"), 1);
    let opts = CrossEntropyOpts {
        ignore_index: -100,
        reduction: ReductionMode::Mean,
        label_smoothing: 0.0,
    };
    let (ce_sh, ce_buf) = ctx.run_cross_entropy_ext(vl, vt, opts).expect("ce fwd");
    assert_eq!(ce_sh, Shape::scalar());
    assert!((read_f32s(&ce_buf)[0] - 3.0f32.ln()).abs() < 1e-5);
    let go_sc_sh = Shape::scalar();
    let go_sc_st = Strides::contiguous(&go_sc_sh);
    let go_sc_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0])).expect("go_sc"));
    let vgo_sc = TensorView {
        buf: &go_sc_sb,
        shape: &go_sc_sh,
        strides: &go_sc_st,
        offset: 0,
        dtype: DType::F32,
    };
    let ce_bwd = read_f32s(
        &ctx.run_cross_entropy_ext_backward_scaled(vgo_sc, vl, vt, opts, 1.0)
            .expect("ce bwd"),
    );
    assert!((ce_bwd[0] - 1.0 / 3.0).abs() < 1e-5);
    assert!((ce_bwd[1] + 2.0 / 3.0).abs() < 1e-5);
    assert_eq!(&ce_bwd[3..6], &[0.0, 0.0, 0.0]);

    let oob_sb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(
            &[0i32, 99i32]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("oob"),
    );
    let voob = TensorView {
        buf: &oob_sb,
        shape: &sh_t,
        strides: &st_t,
        offset: 0,
        dtype: DType::I32,
    };
    assert!(matches!(
        ctx.run_cross_entropy_ext(vl, voob, opts),
        Err(FireError::OutOfBounds(_))
    ));

    // 5. RMSNorm backward
    let sh_w = Shape::new(&[3]);
    let st_w = Strides::contiguous(&sh_w);
    let w_rms_sb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0, 1.0]))
            .expect("w_rms"),
    );
    let vw_rms = TensorView {
        buf: &w_rms_sb,
        shape: &sh_w,
        strides: &st_w,
        offset: 0,
        dtype: DType::F32,
    };
    let (gx_rms, gw_rms) = ctx
        .run_rms_norm_backward(va, va, Some(vw_rms), 1e-5)
        .expect("rms bwd");
    assert_eq!(read_f32s(&gx_rms).len(), 6);
    assert_eq!(read_f32s(gw_rms.as_ref().expect("gw")).len(), 3);

    // 6. Unary backward (Relu, Abs, Gelu, Silu)
    let ub_relu = read_f32s(
        &ctx.run_unary_backward(UnaryOp::Relu, vcgo, vcx)
            .expect("relu bwd"),
    );
    assert_eq!(ub_relu, vec![0.0, 2.0, 3.0, 4.0]);

    // 7. Embedding forward & backward
    let emb_idx_sb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(
            &[1i32, 0i32]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("emb_idx"),
    );
    let v_emb_idx = TensorView {
        buf: &emb_idx_sb,
        shape: &sh_t,
        strides: &st_t,
        offset: 0,
        dtype: DType::I32,
    };
    let (emb_sh, emb_out) = ctx.run_embedding(va, v_emb_idx).expect("emb fwd");
    assert_eq!(emb_sh, Shape::new(&[2, 3]));
    assert_eq!(read_f32s(&emb_out), vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
    let emb_gw = ctx
        .run_embedding_backward(va, v_emb_idx, 2, 3)
        .expect("emb bwd");
    assert_eq!(read_f32s(&emb_gw), vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);

    // 8. RoPE forward -> backward must recover input (orthogonal rotation)
    let sh_r = Shape::new(&[1, 2, 3, 4]);
    let st_r = Strides::contiguous(&sh_r);
    let rope_vals: Vec<f32> = (1..=24).map(|i| i as f32 * 0.25).collect();
    let rope_sb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&rope_vals))
            .expect("rope_x"),
    );
    let v_rope = TensorView {
        buf: &rope_sb,
        shape: &sh_r,
        strides: &st_r,
        offset: 0,
        dtype: DType::F32,
    };
    let rope_y = ctx.run_apply_rope(v_rope, 10_000.0, 5).expect("rope fwd");
    let rope_y_sb = StorageBuffer::Cuda(rope_y);
    let v_rope_y = TensorView {
        buf: &rope_y_sb,
        shape: &sh_r,
        strides: &st_r,
        offset: 0,
        dtype: DType::F32,
    };
    let rope_x_rec = read_f32s(
        &ctx.run_apply_rope_backward(v_rope_y, 10_000.0, 5)
            .expect("rope bwd"),
    );
    for (a, b) in rope_vals.iter().zip(rope_x_rec.iter()) {
        assert!((a - b).abs() < 1e-4, "rope inverse mismatch {a} vs {b}");
    }

    // 9. Strided mutators: fill, copy_into, axpy
    let mut dst = ctx.alloc_zeroed(6 * 4).expect("dst");
    let slice_sh = Shape::new(&[2, 2]);
    let slice_st = Strides::new(&[3, 1]);
    ctx.run_fill_strided(&mut dst, &slice_sh, &slice_st, 1, DType::F32, 7.0)
        .expect("fill strided");
    assert_eq!(read_f32s(&dst), vec![0.0, 7.0, 7.0, 0.0, 7.0, 7.0]);

    let src_dense = ctx
        .alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
        .expect("src_dense");
    ctx.launch_copy_into_strided(&mut dst, &slice_sh, &slice_st, 1, 4, &src_dense, 0)
        .expect("copy_into strided");
    assert_eq!(read_f32s(&dst), vec![0.0, 1.0, 2.0, 0.0, 3.0, 4.0]);

    let rhs_sb = StorageBuffer::Cuda(src_dense);
    let rhs_st = Strides::contiguous(&slice_sh);
    let vrhs = TensorView {
        buf: &rhs_sb,
        shape: &slice_sh,
        strides: &rhs_st,
        offset: 0,
        dtype: DType::F32,
    };
    ctx.launch_axpy_strided(&mut dst, &slice_sh, &slice_st, 1, DType::F32, vrhs, 2.0)
        .expect("axpy strided");
    assert_eq!(read_f32s(&dst), vec![0.0, 3.0, 6.0, 0.0, 9.0, 12.0]);
}

#[test]
fn cuda_unscale_check_inf_batch_dtypes_offsets_readonly_overflow_and_overlap() -> FireResult<()> {
    use crate::cuda::ops_dispatch::grad_scaler::CUDA_GRAD_SCALER_UNSCALE_BATCH_SRC;
    assert_eq!(std::mem::size_of::<FireUnscaleBatch>(), 2048);
    assert_eq!(std::mem::align_of::<FireUnscaleBatch>(), 8);
    assert_eq!(std::mem::offset_of!(FireUnscaleBatch, ptr), 0);
    assert_eq!(std::mem::offset_of!(FireUnscaleBatch, offset), 512);
    assert_eq!(std::mem::offset_of!(FireUnscaleBatch, count), 1024);
    assert_eq!(std::mem::offset_of!(FireUnscaleBatch, first_block), 1536);
    assert_eq!(std::mem::offset_of!(FireUnscaleBatch, flags), 1792);
    assert!(!CUDA_GRAD_SCALER_UNSCALE_BATCH_SRC.contains("#include"));
    assert!(CUDA_GRAD_SCALER_UNSCALE_BATCH_SRC
        .contains("extern \"C\" __global__ void fire_cuda_unscale_check_inf_batch("));

    let ordinal = 919;
    let ctx = new_mock_cuda_context(ordinal)?;
    let _guard = MockCudaContextGuard::install(ordinal, ctx.clone());

    assert!(!crate::run_unscale_check_inf_cuda(&mut [], 0.5)?);
    assert!(matches!(
        crate::run_unscale_check_inf_cuda(&mut [], f32::NAN),
        Err(FireError::InvalidArgument(_))
    ));

    // Mixed F32, F16, BF16 with non-zero offset + read_only preservation in one batched call.
    let mut b_f32 =
        StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[99.0, 4.0, -8.0, 77.0]))?);
    let mut b_f16 = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f16_bytes(&[10.0, 2.0, -6.0]))?);
    let mut b_bf16 = StorageBuffer::Cuda(ctx.alloc_from_bytes(&bf16_bytes(&[8.0, -12.0]))?);
    let b_ro = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[16.0, -24.0]))?);

    // Reject Ref buffer when read_only == false.
    assert!(matches!(
        crate::run_unscale_check_inf_cuda(
            &mut [crate::UnscaleCudaItem {
                buf: crate::UnscaleCudaBuf::Ref(&b_ro),
                offset: 0,
                numel: 2,
                dtype: DType::F32,
                read_only: false,
            }],
            0.5
        ),
        Err(FireError::InvalidArgument(_))
    ));

    let found_inf = crate::run_unscale_check_inf_cuda(
        &mut [
            crate::UnscaleCudaItem {
                buf: crate::UnscaleCudaBuf::Mut(&mut b_f32),
                offset: 1,
                numel: 2,
                dtype: DType::F32,
                read_only: false,
            },
            crate::UnscaleCudaItem {
                buf: crate::UnscaleCudaBuf::Mut(&mut b_f16),
                offset: 1,
                numel: 2,
                dtype: DType::F16,
                read_only: false,
            },
            crate::UnscaleCudaItem {
                buf: crate::UnscaleCudaBuf::Mut(&mut b_bf16),
                offset: 0,
                numel: 2,
                dtype: DType::BF16,
                read_only: false,
            },
            crate::UnscaleCudaItem {
                buf: crate::UnscaleCudaBuf::Ref(&b_ro),
                offset: 0,
                numel: 2,
                dtype: DType::F32,
                read_only: true,
            },
        ],
        0.25,
    )?;
    assert!(!found_inf);
    assert_eq!(b_f32.copy_to_host_f32()?, vec![99.0, 1.0, -2.0, 77.0]);
    assert_eq!(read_f16s(&b_f16), vec![10.0, 0.5, -1.5]);
    assert_eq!(read_bf16s(&b_bf16), vec![2.0, -3.0]);
    assert_eq!(b_ro.copy_to_host_f32()?, vec![16.0, -24.0]);

    // F16 precision writeback overflow: 32768.0 * 2.0 = 65536.0 -> +Inf in FP16.
    let f16_ov_ro = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f16_bytes(&[1.0, 32768.0]))?);
    let inf_ro = crate::run_unscale_check_inf_cuda(
        &mut [crate::UnscaleCudaItem {
            buf: crate::UnscaleCudaBuf::Ref(&f16_ov_ro),
            offset: 0,
            numel: 2,
            dtype: DType::F16,
            read_only: true,
        }],
        2.0,
    )?;
    assert!(inf_ro);
    assert_eq!(read_f16s(&f16_ov_ro), vec![1.0, 32768.0]);

    let mut f16_ov_mut = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f16_bytes(&[1.0, 32768.0]))?);
    let inf_mut = crate::run_unscale_check_inf_cuda(
        &mut [crate::UnscaleCudaItem {
            buf: crate::UnscaleCudaBuf::Mut(&mut f16_ov_mut),
            offset: 0,
            numel: 2,
            dtype: DType::F16,
            read_only: false,
        }],
        2.0,
    )?;
    assert!(inf_mut);
    let f16_after = read_f16s(&f16_ov_mut);
    assert_eq!(f16_after[0], 2.0);
    assert!(f16_after[1].is_infinite());

    // NaN and Inf detection in read-only mode leaves buffers intact.
    let nan_buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0, f32::NAN]))?);
    let inf_buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[f32::NEG_INFINITY, 2.0]))?);
    assert!(crate::run_unscale_check_inf_cuda(
        &mut [crate::UnscaleCudaItem {
            buf: crate::UnscaleCudaBuf::Ref(&nan_buf),
            offset: 0,
            numel: 2,
            dtype: DType::F32,
            read_only: true,
        }],
        0.5
    )?);
    assert!(crate::run_unscale_check_inf_cuda(
        &mut [crate::UnscaleCudaItem {
            buf: crate::UnscaleCudaBuf::Ref(&inf_buf),
            offset: 0,
            numel: 2,
            dtype: DType::F32,
            read_only: true,
        }],
        0.5
    )?);

    // Distinct mutable + read-only buffers pack into 1 launch.
    let mut b_a = ctx.alloc_from_bytes(&f32_bytes(&[4.0, 8.0, 12.0, 16.0]))?;
    let b_b = ctx.alloc_from_bytes(&f32_bytes(&[2.0, 4.0]))?;
    let (ov_distinct, launches_distinct) = ctx.launch_unscale_check_inf(
        &mut [
            CudaUnscaleItem {
                buf: CudaUnscaleBuf::Mut(&mut b_a),
                offset: 0,
                numel: 4,
                dtype: DType::F32,
                read_only: false,
            },
            CudaUnscaleItem {
                buf: CudaUnscaleBuf::Ref(&b_b),
                offset: 0,
                numel: 2,
                dtype: DType::F32,
                read_only: true,
            },
        ],
        0.5,
    )?;
    assert!(!ov_distinct);
    assert_eq!(launches_distinct, 1);
    assert_eq!(read_f32s(&b_a), vec![2.0, 4.0, 6.0, 8.0]);

    // Overlapping read-only views on the same buffer stay in 1 launch.
    let (ov_ro_pair, launches_ro_pair) = ctx.launch_unscale_check_inf(
        &mut [
            CudaUnscaleItem {
                buf: CudaUnscaleBuf::Ref(&b_a),
                offset: 0,
                numel: 3,
                dtype: DType::F32,
                read_only: true,
            },
            CudaUnscaleItem {
                buf: CudaUnscaleBuf::Ref(&b_a),
                offset: 1,
                numel: 3,
                dtype: DType::F32,
                read_only: true,
            },
        ],
        0.5,
    )?;
    assert!(!ov_ro_pair);
    assert_eq!(launches_ro_pair, 1);
    assert_eq!(read_f32s(&b_a), vec![2.0, 4.0, 6.0, 8.0]);

    // 65 items exceed UNSCALE_MULTI_MAX_BATCH (64) and split across 2 launches while preserving
    // overflow detection from the second batch.
    let mut many_bufs = Vec::with_capacity(65);
    for idx in 0..65usize {
        let val = if idx == 64 { f32::INFINITY } else { 4.0f32 };
        many_bufs.push(ctx.alloc_from_bytes(&f32_bytes(&[val]))?);
    }
    let mut many_items: Vec<CudaUnscaleItem<'_>> = many_bufs
        .iter_mut()
        .map(|buf| CudaUnscaleItem {
            buf: CudaUnscaleBuf::Mut(buf),
            offset: 0,
            numel: 1,
            dtype: DType::F32,
            read_only: false,
        })
        .collect();
    let (many_inf, many_launches) = ctx.launch_unscale_check_inf(&mut many_items, 0.5)?;
    assert!(many_inf);
    assert_eq!(many_launches, 2);
    assert_eq!(read_f32s(&many_bufs[0]), vec![2.0]);
    assert!(read_f32s(&many_bufs[64])[0].is_infinite());

    Ok(())
}

#[test]
fn cuda_bf16_f16_f32_fused_residual_rms_weighted_bwd_mlp4_and_relu2_parity() -> FireResult<()> {
    let ordinal = 932;
    let ctx = new_mock_cuda_context(ordinal)?;
    let _guard = MockCudaContextGuard::install(ordinal, ctx.clone());

    let upload_typed = |vals: &[f32], dt: DType| -> FireResult<StorageBuffer> {
        let raw = match dt {
            DType::F32 => f32_bytes(vals),
            DType::F16 => f16_bytes(vals),
            DType::BF16 => bf16_bytes(vals),
            other => unreachable!("unexpected dtype {other}"),
        };
        ctx.alloc_from_bytes(&raw).map(StorageBuffer::Cuda)
    };
    let read_typed = |buf: &StorageBuffer, dt: DType| -> Vec<f32> {
        match dt {
            DType::F32 => buf.copy_to_host_f32().expect("d2h f32"),
            DType::F16 => read_f16s(buf),
            DType::BF16 => read_bf16s(buf),
            other => unreachable!("unexpected dtype {other}"),
        }
    };
    let quant = |v: f32, dt: DType| -> f32 {
        match dt {
            DType::F32 => v,
            DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(v)),
            DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v)),
            other => unreachable!("unexpected dtype {other}"),
        }
    };

    // 1-D [12] scale bank exercising non-zero element offsets (index 5 and index 9).
    let scale_bank: Vec<f32> = (0..12).map(|i| 0.25 + (i as f32) * 0.125).collect();
    let scalar_shape = Shape::scalar();
    let scalar_strides = Strides::contiguous(&scalar_shape);
    let scale_f32_sb = upload_typed(&scale_bank, DType::F32)?;
    let scale_bf16_sb = upload_typed(&scale_bank, DType::BF16)?;

    // 1. residual_rms768 (dim=768) & residual_rms_norm (dim=64) across BF16, F16, F32.
    for &(dim, x_dt, b_dt, norm_dt, tol) in &[
        (64usize, DType::BF16, DType::BF16, DType::BF16, 2e-2f32),
        (768usize, DType::BF16, DType::BF16, DType::BF16, 2e-2f32),
        (64usize, DType::F32, DType::BF16, DType::BF16, 2e-2f32),
        (768usize, DType::F32, DType::F16, DType::F16, 5e-3f32),
        (64usize, DType::F16, DType::F16, DType::F16, 5e-3f32),
        (64usize, DType::F32, DType::F32, DType::F32, 1e-5f32),
    ] {
        let rows = 2usize;
        let n = rows * dim;
        let shape = Shape::new(&[rows, dim]);
        let strides = Strides::contiguous(&shape);
        let x_vals: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
        let b_vals: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
        let x_sb = upload_typed(&x_vals, x_dt)?;
        let b_sb = upload_typed(&b_vals, b_dt)?;
        let vx = TensorView {
            buf: &x_sb,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: x_dt,
        };
        let vb = TensorView {
            buf: &b_sb,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: b_dt,
        };
        let (sx_buf, sx_dt) = if x_dt == DType::BF16 {
            (&scale_bf16_sb, DType::BF16)
        } else {
            (&scale_f32_sb, DType::F32)
        };
        let vsx = TensorView {
            buf: sx_buf,
            shape: &scalar_shape,
            strides: &scalar_strides,
            offset: 5,
            dtype: sx_dt,
        };
        let vsb = TensorView {
            buf: &scale_f32_sb,
            shape: &scalar_shape,
            strides: &scalar_strides,
            offset: 9,
            dtype: DType::F32,
        };

        let eps = 1e-5f32;
        let sa = quant(scale_bank[5], sx_dt);
        let sb_val = scale_bank[9];

        // Weighted forward
        let (res_w, norm_w) =
            crate::run_weighted_residual_rms768_cuda(vx, vb, eps, norm_dt, Some([vsx, vsb]))?;
        let got_res = read_typed(&res_w, x_dt);
        let got_norm = read_typed(&norm_w, norm_dt);
        for r in 0..rows {
            let base = r * dim;
            let mut ss = 0.0f32;
            let mut row_ref = vec![0.0f32; dim];
            for col in 0..dim {
                let val =
                    quant(x_vals[base + col], x_dt) * sa + quant(b_vals[base + col], b_dt) * sb_val;
                row_ref[col] = val;
                ss += val * val;
                assert!(
                    (got_res[base + col] - quant(val, x_dt)).abs() <= tol,
                    "res mismatch dim={dim} ({x_dt},{b_dt})[{col}]"
                );
            }
            let inv = 1.0f32 / (ss / (dim as f32) + eps).sqrt();
            for col in 0..dim {
                let exp_n = row_ref[col] * inv;
                assert!(
                    (got_norm[base + col] - exp_n).abs() <= tol,
                    "norm mismatch dim={dim} ({x_dt},{b_dt}->{norm_dt})[{col}]: {} vs {exp_n}",
                    got_norm[base + col]
                );
            }
        }

        // Unweighted forward
        let (res_u, norm_u) = crate::run_residual_rms768_cuda(vx, vb, eps, norm_dt)?;
        let got_res_u = read_typed(&res_u, x_dt);
        let got_norm_u = read_typed(&norm_u, norm_dt);
        for r in 0..rows {
            let base = r * dim;
            let mut ss = 0.0f32;
            let mut row_ref = vec![0.0f32; dim];
            for col in 0..dim {
                let val = quant(x_vals[base + col], x_dt) + quant(b_vals[base + col], b_dt);
                row_ref[col] = val;
                ss += val * val;
                assert!((got_res_u[base + col] - quant(val, x_dt)).abs() <= tol);
            }
            let inv = 1.0f32 / (ss / (dim as f32) + eps).sqrt();
            for col in 0..dim {
                assert!((got_norm_u[base + col] - row_ref[col] * inv).abs() <= tol);
            }
        }
    }

    // 2. fire_weighted_residual_bwd across BF16, F16, F32 with sliced scalar offsets.
    for &(grad_dt, x_dt, b_dt, tol) in &[
        (DType::BF16, DType::BF16, DType::BF16, 2e-2f32),
        (DType::F32, DType::F32, DType::F32, 1e-4f32),
        (DType::F16, DType::F16, DType::F16, 2e-2f32),
    ] {
        let sh = Shape::new(&[4, 16]);
        let st = Strides::contiguous(&sh);
        let n = 64usize;
        let g_vals: Vec<f32> = (0..n).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
        let x_vals: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.5).collect();
        let b_vals: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
        let g_sb = upload_typed(&g_vals, grad_dt)?;
        let x_sb = upload_typed(&x_vals, x_dt)?;
        let b_sb = upload_typed(&b_vals, b_dt)?;
        let vg = TensorView {
            buf: &g_sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: grad_dt,
        };
        let vx = TensorView {
            buf: &x_sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: x_dt,
        };
        let vb = TensorView {
            buf: &b_sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: b_dt,
        };
        let vsx = TensorView {
            buf: &scale_f32_sb,
            shape: &scalar_shape,
            strides: &scalar_strides,
            offset: 5,
            dtype: DType::F32,
        };
        let vsb = TensorView {
            buf: &scale_f32_sb,
            shape: &scalar_shape,
            strides: &scalar_strides,
            offset: 9,
            dtype: DType::F32,
        };
        let (dx, db, dsx, dsb) = crate::run_weighted_residual_bwd_cuda(
            vg,
            Some(vx),
            Some(vb),
            Some(vsx),
            Some(vsb),
            true,
            true,
            true,
            true,
            x_dt,
            b_dt,
        )?;
        let dx_v = read_typed(dx.as_ref().expect("dx"), x_dt);
        let db_v = read_typed(db.as_ref().expect("db"), b_dt);
        let dsx_v = dsx.as_ref().expect("dsx").copy_to_host_f32()?[0];
        let dsb_v = dsb.as_ref().expect("dsb").copy_to_host_f32()?[0];
        let mut exp_dsx = 0.0f32;
        let mut exp_dsb = 0.0f32;
        for i in 0..n {
            let gq = quant(g_vals[i], grad_dt);
            let xq = quant(x_vals[i], x_dt);
            let bq = quant(b_vals[i], b_dt);
            assert!((dx_v[i] - gq * scale_bank[5]).abs() <= tol);
            assert!((db_v[i] - gq * scale_bank[9]).abs() <= tol);
            exp_dsx += gq * xq;
            exp_dsb += gq * bq;
        }
        assert!((dsx_v - exp_dsx).abs() <= 1e-3, "dsx {dsx_v} vs {exp_dsx}");
        assert!((dsb_v - exp_dsb).abs() <= 1e-3, "dsb {dsb_v} vs {exp_dsb}");
    }

    // 3. fire_mlp_residual4 forward & backward across BF16, F16, F32.
    for &(s_dt, p_dt, tol) in &[
        (DType::BF16, DType::BF16, 2e-2f32),
        (DType::F32, DType::BF16, 2e-2f32),
        (DType::F32, DType::F16, 1e-2f32),
        (DType::F16, DType::F16, 2e-2f32),
    ] {
        let sh = Shape::new(&[2, 8]);
        let st = Strides::contiguous(&sh);
        let s_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.25).collect();
        let p_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 7.0) * 0.125).collect();
        let s_sb = upload_typed(&s_vals, s_dt)?;
        let p_sb = upload_typed(&p_vals, p_dt)?;
        let vs = TensorView {
            buf: &s_sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: s_dt,
        };
        let vp = TensorView {
            buf: &p_sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: p_dt,
        };
        let fwd = crate::run_mlp_residual4_cuda(vs, Some(vp), s_dt)?;
        let fwd_v = read_typed(&fwd, s_dt);
        let bwd = crate::run_mlp_residual4_cuda(vs, None, p_dt)?;
        let bwd_v = read_typed(&bwd, p_dt);
        for i in 0..16 {
            let exp_f = quant(s_vals[i], s_dt) + 4.0 * quant(p_vals[i], p_dt);
            let exp_b = 4.0 * quant(s_vals[i], s_dt);
            assert!((fwd_v[i] - exp_f).abs() <= tol);
            assert!((bwd_v[i] - exp_b).abs() <= tol);
        }
    }

    // 4. fire_scaled_relu2 (scale=0.5) & fire_relu2 (scale=1.0) across BF16, F16, F32 + NaN.
    for &(dt, tol) in &[
        (DType::BF16, 2e-2f32),
        (DType::F16, 2e-2f32),
        (DType::F32, 1e-5f32),
    ] {
        let sh = Shape::new(&[6]);
        let st = Strides::contiguous(&sh);
        let x_vals = [-3.0f32, -0.5, 0.0, 1.5, 4.0, f32::NAN];
        let g_vals = [1.0f32, 2.0, 3.0, 0.5, -1.25, 1.0];
        let x_sb = upload_typed(&x_vals, dt)?;
        let g_sb = upload_typed(&g_vals, dt)?;
        let vx = TensorView {
            buf: &x_sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: dt,
        };
        let vg = TensorView {
            buf: &g_sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: dt,
        };
        let sr_fwd = read_typed(&crate::run_scaled_relu2_cuda(vx, None)?, dt);
        let sr_bwd = read_typed(&crate::run_scaled_relu2_cuda(vx, Some(vg))?, dt);
        let r2_fwd = read_typed(&crate::run_relu2_cuda(vx, None)?, dt);
        let r2_bwd = read_typed(&crate::run_relu2_cuda(vx, Some(vg))?, dt);

        assert!(sr_fwd[5].is_nan() && sr_bwd[5].is_nan());
        assert!(r2_fwd[5].is_nan() && r2_bwd[5].is_nan());
        for i in 0..5 {
            let xq = quant(x_vals[i], dt);
            let gq = quant(g_vals[i], dt);
            let r = xq.max(0.0);
            assert!((sr_fwd[i] - (0.5 * r) * (0.5 * r)).abs() <= tol);
            assert!((sr_bwd[i] - 0.5 * r * gq).abs() <= tol);
            assert!((r2_fwd[i] - r * r).abs() <= tol);
            assert!((r2_bwd[i] - 2.0 * r * gq).abs() <= tol);
        }
    }

    Ok(())
}

#[test]
fn cuda_sigmoid_gated_add_fwd_bwd_dtypes_partial_empty_and_guards() -> FireResult<()> {
    let ordinal = 947;
    let ctx = new_mock_cuda_context(ordinal)?;
    let _guard = MockCudaContextGuard::install(ordinal, ctx.clone());

    let upload_typed = |vals: &[f32], dt: DType| -> FireResult<StorageBuffer> {
        let raw = match dt {
            DType::F32 => f32_bytes(vals),
            DType::F16 => f16_bytes(vals),
            DType::BF16 => bf16_bytes(vals),
            other => unreachable!("unexpected dtype {other}"),
        };
        ctx.alloc_from_bytes(&raw).map(StorageBuffer::Cuda)
    };
    let read_typed = |buf: &StorageBuffer, dt: DType| -> Vec<f32> {
        match dt {
            DType::F32 => buf.copy_to_host_f32().expect("d2h f32"),
            DType::F16 => read_f16s(buf),
            DType::BF16 => read_bf16s(buf),
            other => unreachable!("unexpected dtype {other}"),
        }
    };
    let quant = |v: f32, dt: DType| -> f32 {
        match dt {
            DType::F32 => v,
            DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(v)),
            DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v)),
            other => unreachable!("unexpected dtype {other}"),
        }
    };

    let shape = Shape::new(&[2, 3, 5]);
    let strides = Strides::contiguous(&shape);
    let gate_shape = Shape::new(&[2, 3]);
    let gate_strides = Strides::contiguous(&gate_shape);
    let rows = 6usize;
    let dim = 5usize;
    let n = rows * dim;
    let scale = 3.0f32;
    let v_vals: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
    let ve_vals: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
    let go_vals: Vec<f32> = (0..n).map(|i| ((i % 9) as f32 - 4.0) * 0.15).collect();
    let gate_vals: Vec<f32> = [-2.5, -0.75, 0.0, 0.5, 1.25, 3.0].to_vec();

    for &(dt, g_dt, tol) in &[
        (DType::F32, DType::F32, 1e-5f32),
        (DType::F16, DType::F16, 1e-2f32),
        (DType::BF16, DType::BF16, 4e-2f32),
        (DType::BF16, DType::F32, 4e-2f32),
        (DType::F16, DType::F32, 1e-2f32),
    ] {
        let v_sb = upload_typed(&v_vals, dt)?;
        let ve_sb = upload_typed(&ve_vals, dt)?;
        let go_sb = upload_typed(&go_vals, dt)?;
        let g_sb = upload_typed(&gate_vals, g_dt)?;
        let vv = TensorView {
            buf: &v_sb,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: dt,
        };
        let vve = TensorView {
            buf: &ve_sb,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: dt,
        };
        let vgo = TensorView {
            buf: &go_sb,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: dt,
        };
        let vg = TensorView {
            buf: &g_sb,
            shape: &gate_shape,
            strides: &gate_strides,
            offset: 0,
            dtype: g_dt,
        };

        let out_sb = crate::run_sigmoid_gated_add_fwd_cuda(vv, vve, vg, scale)?;
        let out_v = read_typed(&out_sb, dt);
        let (dve_sb, dg_sb) =
            crate::run_sigmoid_gated_add_bwd_cuda(vgo, Some(vve), vg, true, true, scale)?;
        let dve_v = read_typed(dve_sb.as_ref().expect("dve"), dt);
        let dg_v = read_typed(dg_sb.as_ref().expect("dgate"), g_dt);

        for r in 0..rows {
            let gl = quant(gate_vals[r], g_dt);
            let sig = 1.0f32 / (1.0f32 + (-gl).exp());
            let g = scale * sig;
            let mut dot = 0.0f32;
            for d in 0..dim {
                let i = r * dim + d;
                let vq = quant(v_vals[i], dt);
                let veq = quant(ve_vals[i], dt);
                let goq = quant(go_vals[i], dt);
                let exp_y = quant(vq + g * veq, dt);
                let exp_dve = quant(goq * g, dt);
                assert!(
                    (out_v[i] - exp_y).abs() <= tol,
                    "fwd mismatch ({dt},{g_dt})[{i}]: {} vs {exp_y}",
                    out_v[i]
                );
                assert!(
                    (dve_v[i] - exp_dve).abs() <= tol,
                    "dve mismatch ({dt},{g_dt})[{i}]: {} vs {exp_dve}",
                    dve_v[i]
                );
                dot += goq * veq;
            }
            let exp_dg = quant(dot * g * (1.0f32 - sig), g_dt);
            assert!(
                (dg_v[r] - exp_dg).abs() <= tol,
                "dgate mismatch ({dt},{g_dt})[{r}]: {} vs {exp_dg}",
                dg_v[r]
            );
        }

        // Partial backward masks: dve-only (without ve), dgate-only, and neither.
        let (dve_only, dg_none) =
            crate::run_sigmoid_gated_add_bwd_cuda(vgo, None, vg, true, false, scale)?;
        assert!(dg_none.is_none());
        assert_eq!(read_typed(dve_only.as_ref().expect("dve_only"), dt), dve_v);

        let (dve_none, dg_only) =
            crate::run_sigmoid_gated_add_bwd_cuda(vgo, Some(vve), vg, false, true, scale)?;
        assert!(dve_none.is_none());
        assert_eq!(read_typed(dg_only.as_ref().expect("dg_only"), g_dt), dg_v);

        let (n1, n2) = crate::run_sigmoid_gated_add_bwd_cuda(vgo, None, vg, false, false, scale)?;
        assert!(n1.is_none() && n2.is_none());
    }

    // Zero-row early return (`n == 0` with `dim >= 1`).
    let empty_sh = Shape::new(&[0, 4]);
    let empty_st = Strides::contiguous(&empty_sh);
    let empty_g_sh = Shape::new(&[0]);
    let empty_g_st = Strides::contiguous(&empty_g_sh);
    let empty_sb = StorageBuffer::Cuda(ctx.alloc_zeroed(0)?);
    let ve_empty = TensorView {
        buf: &empty_sb,
        shape: &empty_sh,
        strides: &empty_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vg_empty = TensorView {
        buf: &empty_sb,
        shape: &empty_g_sh,
        strides: &empty_g_st,
        offset: 0,
        dtype: DType::F32,
    };
    let out_empty = crate::run_sigmoid_gated_add_fwd_cuda(ve_empty, ve_empty, vg_empty, 3.0)?;
    assert_eq!(out_empty.byte_len(), 0);
    let (dve_e, dg_e) =
        crate::run_sigmoid_gated_add_bwd_cuda(ve_empty, Some(ve_empty), vg_empty, true, true, 3.0)?;
    assert_eq!(dve_e.expect("dve_e").byte_len(), 0);
    assert_eq!(dg_e.expect("dg_e").byte_len(), 0);

    // Shape, dtype, scale, and missing-ve guards.
    let v_ok_sb = upload_typed(&v_vals, DType::F32)?;
    let g_ok_sb = upload_typed(&gate_vals, DType::F32)?;
    let v_ok = TensorView {
        buf: &v_ok_sb,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };
    let g_ok = TensorView {
        buf: &g_ok_sb,
        shape: &gate_shape,
        strides: &gate_strides,
        offset: 0,
        dtype: DType::F32,
    };
    let v_bf16_sb = upload_typed(&v_vals, DType::BF16)?;
    let v_bf16 = TensorView {
        buf: &v_bf16_sb,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::BF16,
    };
    assert!(matches!(
        crate::run_sigmoid_gated_add_fwd_cuda(v_ok, v_bf16, g_ok, 3.0),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        crate::run_sigmoid_gated_add_fwd_cuda(v_ok, v_ok, g_ok, f32::NAN),
        Err(FireError::InvalidArgument(_))
    ));
    let bad_rank_sh = Shape::new(&[6]);
    let bad_rank_st = Strides::contiguous(&bad_rank_sh);
    let v_1d = TensorView {
        buf: &g_ok_sb,
        shape: &bad_rank_sh,
        strides: &bad_rank_st,
        offset: 0,
        dtype: DType::F32,
    };
    assert!(matches!(
        crate::run_sigmoid_gated_add_fwd_cuda(v_1d, v_1d, g_ok, 3.0),
        Err(FireError::ShapeMismatch(_))
    ));
    let zero_dim_sh = Shape::new(&[2, 0]);
    let zero_dim_st = Strides::contiguous(&zero_dim_sh);
    let g_2_sh = Shape::new(&[2]);
    let g_2_st = Strides::contiguous(&g_2_sh);
    let v_zdim = TensorView {
        buf: &empty_sb,
        shape: &zero_dim_sh,
        strides: &zero_dim_st,
        offset: 0,
        dtype: DType::F32,
    };
    let g_2 = TensorView {
        buf: &g_ok_sb,
        shape: &g_2_sh,
        strides: &g_2_st,
        offset: 0,
        dtype: DType::F32,
    };
    assert!(matches!(
        crate::run_sigmoid_gated_add_fwd_cuda(v_zdim, v_zdim, g_2, 3.0),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        crate::run_sigmoid_gated_add_fwd_cuda(v_ok, v_ok, g_2, 3.0),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        crate::run_sigmoid_gated_add_bwd_cuda(v_ok, None, g_ok, false, true, 3.0),
        Err(FireError::InvalidArgument(_))
    ));
    let f64_sb = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 8)?);
    let v_f64 = TensorView {
        buf: &f64_sb,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F64,
    };
    assert!(matches!(
        crate::run_sigmoid_gated_add_fwd_cuda(v_f64, v_f64, g_ok, 3.0),
        Err(FireError::DTypeMismatch(_))
    ));

    Ok(())
}
