use super::*;
use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};
use crate::dispatch_comp_tensor::CompIntBinaryOp;
use crate::rocm::ops_dispatch::{new_mock_rocm_context, MockRocmContextGuard};
use crate::{
    cpu, execution_stats, run_binary, run_matmul, run_reduce, run_softmax, run_unary, BinaryOp,
    ReduceOp, UnaryOp,
};
use fire_types::Strides;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32s(buf: &StorageBuffer) -> Vec<f32> {
    buf.copy_to_host_bytes()
        .expect("d2h")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[test]
fn mock_cuda_f32_trailing_l2_norm_avoids_full_size_temporary() -> FireResult<()> {
    let ord = 884;
    let dev = Device::Cuda(ord);
    let ctx = new_mock_cuda_context(ord)?;
    let _guard = MockCudaContextGuard::install(ord, ctx.clone());
    let shape = Shape::new(&[3, 64, 96]);
    let strides = Strides::contiguous(&shape);
    let offset = 64 * 96;
    let values: Vec<f32> = (0..shape.numel() + offset)
        .map(|i| ((i % 317) as f32 - 158.0) / 159.0)
        .collect();
    let buf = upload_to_discrete_gpu(dev, &f32_bytes(&values))?;
    let view = TensorView {
        buf: &buf,
        shape: &shape,
        strides: &strides,
        offset,
        dtype: DType::F32,
    };

    // Exercise the block-per-row kernel and the two-stage batch-of-matrices kernel.
    for axes in [&[2][..], &[1, 2][..]] {
        ctx.reset_peak_memory();
        let active = ctx.memory_stats().active_bytes;
        let (out_shape, actual) = run_cuda_lp_norm(ord, view, 2.0, axes, true)?;
        assert!(
            ctx.memory_stats().peak_active_bytes - active < shape.numel() * 4,
            "norm should avoid a full-sized temporary for {axes:?}"
        );
        let squares = upload_to_discrete_gpu(
            dev,
            &f32_bytes(&values[offset..].iter().map(|x| x * x).collect::<Vec<_>>()),
        )?;
        let (ref_shape, sums) = run_cuda_reduce_dims(
            ord,
            ReduceOp::Sum,
            TensorView {
                buf: &squares,
                offset: 0,
                ..view
            },
            axes,
            true,
        )?;
        let reference = read_f32s(&sums)
            .into_iter()
            .map(f32::sqrt)
            .collect::<Vec<_>>();
        assert_eq!(out_shape, ref_shape);
        assert_eq!(
            actual.copy_to_host_bytes()?,
            f32_bytes(&reference),
            "{axes:?}"
        );
    }
    Ok(())
}

fn assert_cuda_f32_strided_l2_norm(ord: usize) -> FireResult<()> {
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    let dev = Device::Cuda(ord);
    // Cover the serial cutoff, narrow columns, both tile tails, and uneven stride-256 loops.
    for (axis, inner) in [
        (63, 19),
        (64, 89),
        (159, 7),
        (159, 89),
        (257, 91),
        (768, 96),
    ] {
        let shape = Shape::new(&[3, axis, inner]);
        let strides = Strides::contiguous(&shape);
        let offset = 3;
        let values: Vec<f32> = (0..shape.numel() + offset)
            .map(|i| {
                let shift = (i % 23) as i32 - 12;
                ((i % 317) as f32 - 158.0) * 2.0f32.powi(shift)
            })
            .collect();
        let buf = upload_to_discrete_gpu(dev, &f32_bytes(&values))?;
        let view = TensorView {
            buf: &buf,
            shape: &shape,
            strides: &strides,
            offset,
            dtype: DType::F32,
        };
        for keepdim in [false, true] {
            ctx.reset_peak_memory();
            let active = ctx.memory_stats().active_bytes;
            let (actual_shape, actual) = crate::run_lp_norm(view, 2.0, &[1], keepdim)?;
            assert!(
                ctx.memory_stats().peak_active_bytes - active < shape.numel() * 4,
                "norm should avoid a full-sized temporary for {shape}"
            );

            let squares = run_unary(UnaryOp::Square, view)?;
            let (expected_shape, sums) = run_cuda_reduce_dims(
                ord,
                ReduceOp::Sum,
                TensorView {
                    buf: &squares,
                    offset: 0,
                    ..view
                },
                &[1],
                keepdim,
            )?;
            let expected_strides = Strides::contiguous(&expected_shape);
            let expected = run_unary(
                UnaryOp::Sqrt,
                TensorView {
                    buf: &sums,
                    shape: &expected_shape,
                    strides: &expected_strides,
                    offset: 0,
                    dtype: DType::F32,
                },
            )?;
            assert_eq!(actual_shape, expected_shape);
            assert_eq!(
                actual.copy_to_host_bytes()?,
                expected.copy_to_host_bytes()?,
                "{shape}, keepdim={keepdim}"
            );
        }
    }
    Ok(())
}

#[test]
fn mock_cuda_f32_strided_l2_norm_avoids_full_size_temporary() -> FireResult<()> {
    let ord = 885;
    let _guard = MockCudaContextGuard::install(ord, new_mock_cuda_context(ord)?);
    assert_cuda_f32_strided_l2_norm(ord)
}

#[test]
#[ignore = "requires a CUDA device and NVRTC"]
fn cuda_f32_strided_l2_norm_matches_separate_square_and_sum() -> FireResult<()> {
    assert_cuda_f32_strided_l2_norm(0)
}

#[test]
fn unavailable_discrete_gpu_returns_err_without_fallback() {
    assert!(matches!(
        ensure_discrete_gpu_ready(Device::Cuda(usize::MAX)),
        Err(FireError::BackendUnavailable(_))
    ));
    assert!(matches!(
        ensure_discrete_gpu_ready(Device::Rocm(usize::MAX)),
        Err(FireError::BackendUnavailable(_))
    ));
    assert!(matches!(
        run_cuda_or_rocm_precompile_fused(&[], 0, Device::Cuda(usize::MAX)),
        Err(FireError::BackendUnavailable(_))
    ));
    assert!(matches!(
        run_cuda_or_rocm_precompile_fused(&[], 0, Device::Rocm(usize::MAX)),
        Err(FireError::BackendUnavailable(_))
    ));
}

#[test]
fn mock_cuda_and_rocm_core_ops_dispatch_natively_without_fallback() {
    let cuda_ord = 778usize;
    let rocm_ord = 779usize;
    let cuda_ctx = new_mock_cuda_context(cuda_ord).expect("mock cuda");
    let rocm_ctx = new_mock_rocm_context(rocm_ord).expect("mock rocm");
    let _cuda_guard = MockCudaContextGuard::install(cuda_ord, cuda_ctx);
    let _rocm_guard = MockRocmContextGuard::install(rocm_ord, rocm_ctx);

    let before = execution_stats();
    for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
        let s22 = Shape::new(&[2, 2]);
        let st22 = Strides::contiguous(&s22);
        let a_buf = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, -2.0, 3.0, 4.0])).expect("a");
        let b_buf = upload_to_discrete_gpu(dev, &f32_bytes(&[5.0, 6.0, 7.0, 8.0])).expect("b");
        let a = TensorView {
            buf: &a_buf,
            shape: &s22,
            strides: &st22,
            offset: 0,
            dtype: DType::F32,
        };
        let b = TensorView {
            buf: &b_buf,
            shape: &s22,
            strides: &st22,
            offset: 0,
            dtype: DType::F32,
        };

        let u = run_unary(UnaryOp::Relu, a).expect("unary relu");
        assert_eq!(u.device(), dev);
        assert_eq!(read_f32s(&u), vec![1.0, 0.0, 3.0, 4.0]);

        let add = run_binary(BinaryOp::Add, a, b, &s22).expect("binary add");
        assert_eq!(add.device(), dev);
        assert_eq!(read_f32s(&add), vec![6.0, 4.0, 10.0, 12.0]);

        let (mm_shape, mm) = run_matmul(a, b).expect("matmul");
        assert_eq!(mm_shape, s22);
        assert_eq!(mm.device(), dev);
        assert_eq!(read_f32s(&mm), vec![-9.0, -10.0, 43.0, 50.0]);

        let (r_shape, red) = run_reduce(ReduceOp::Sum, b, 1, false).expect("reduce sum");
        assert_eq!(r_shape, Shape::new(&[2]));
        assert_eq!(read_f32s(&red), vec![11.0, 15.0]);

        let sm = run_softmax(b, 1, false).expect("softmax");
        let sm_vals = read_f32s(&sm);
        assert!((sm_vals[0] + sm_vals[1] - 1.0).abs() < 1e-5);
        assert!((sm_vals[2] + sm_vals[3] - 1.0).abs() < 1e-5);
    }

    let after = execution_stats();
    assert!(after.cuda_ops >= before.cuda_ops + 5);
    assert!(after.rocm_ops >= before.rocm_ops + 5);
    assert_eq!(
        after.cpu_fallback_ops, before.cpu_fallback_ops,
        "Discrete-GPU core op routing must incur zero CPU fallbacks"
    );
}

#[test]
fn mock_cuda_and_rocm_wave13_i16_and_strided_materialize_zero_fallback() {
    let cuda_ord = 780usize;
    let rocm_ord = 781usize;
    let _cuda_guard = MockCudaContextGuard::install(
        cuda_ord,
        new_mock_cuda_context(cuda_ord).expect("mock cuda"),
    );
    let _rocm_guard = MockRocmContextGuard::install(
        rocm_ord,
        new_mock_rocm_context(rocm_ord).expect("mock rocm"),
    );

    let i16_bytes =
        |vals: &[i16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let read_i16s = |buf: &StorageBuffer| -> Vec<i16> {
        let bytes = buf.copy_to_host_bytes().expect("d2h");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect()
    };

    let before = execution_stats();
    for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
        let s22 = Shape::new(&[2, 2]);
        let st22 = Strides::contiguous(&s22);
        let a_buf = upload_to_discrete_gpu(dev, &i16_bytes(&[-3, 4, -5, 6])).expect("a");
        let b_buf = upload_to_discrete_gpu(dev, &i16_bytes(&[10, 2, 3, -1])).expect("b");
        let a = TensorView {
            buf: &a_buf,
            shape: &s22,
            strides: &st22,
            offset: 0,
            dtype: DType::I16,
        };
        let b = TensorView {
            buf: &b_buf,
            shape: &s22,
            strides: &st22,
            offset: 0,
            dtype: DType::I16,
        };

        let neg = run_unary(UnaryOp::Neg, a).expect("i16 neg");
        assert_eq!(read_i16s(&neg), vec![3, -4, 5, -6]);

        let add = run_binary(BinaryOp::Add, a, b, &s22).expect("i16 add");
        assert_eq!(read_i16s(&add), vec![7, 6, -2, 5]);

        let (rsh, sum) = run_reduce(ReduceOp::Sum, b, 1, false).expect("i16 sum");
        assert_eq!(rsh, Shape::new(&[2]));
        assert_eq!(read_i16s(&sum), vec![12, 2]);

        let (_, band) = run_cuda_or_rocm_comp_int_binary(CompIntBinaryOp::BitwiseAnd, a, b, &s22)
            .expect("i16 bitwise_and");
        assert_eq!(read_i16s(&band), vec![-3 & 10, 4 & 2, -5 & 3, 6]);

        let bnot = run_cuda_or_rocm_bitwise_not(b).expect("i16 bitwise_not");
        assert_eq!(read_i16s(&bnot), vec![!10i16, !2i16, !3i16, !-1i16]);

        // Transposed strided materialize_contiguous (2x2 with strides [1, 2])
        let st_t = Strides::new(&[1, 2]);
        let transposed = TensorView {
            buf: &b_buf,
            shape: &s22,
            strides: &st_t,
            offset: 0,
            dtype: DType::I16,
        };
        let mat = run_cuda_or_rocm_materialize(transposed).expect("strided materialize");
        assert_eq!(read_i16s(&mat), vec![10, 3, 2, -1]);
    }

    let after = execution_stats();
    assert_eq!(
        after.cpu_fallback_ops, before.cpu_fallback_ops,
        "Wave 13 I16 & strided materialize routing must incur zero CPU fallbacks"
    );
}

#[test]
fn mock_cuda_nanochat_w3_zero_fallback_and_parity() {
    use crate::{
        run_addmm, run_apply_rope_backward_cuda, run_apply_rope_cuda, run_axpy_strided_cuda,
        run_cat, run_clamp, run_clamp_backward, run_copy_into_strided_cuda,
        run_count_valid_targets, run_cross_entropy, run_cross_entropy_backward,
        run_cross_entropy_ext, run_cross_entropy_ext_backward_scaled, run_embedding,
        run_embedding_backward, run_fill_pattern_strided_cuda, run_fill_strided_cuda,
        run_layer_norm, run_lerp_scalar, run_lerp_tensor, run_lp_norm, run_matmul_nd, run_outer,
        run_pow_cuda, run_reduce_dims, run_rms_norm_backward, run_rms_norm_opt, run_sdpa,
        run_sdpa_ext, run_sdpa_ext_backward, run_unary_backward, run_unary_backward_hp,
        CrossEntropyOpts, ReductionMode, SdpaOpts,
    };

    let ord = 883usize;
    let dev = Device::Cuda(ord);
    let _guard =
        MockCudaContextGuard::install(ord, new_mock_cuda_context(ord).expect("mock cuda 883"));

    let f16_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = vec![0u8; vals.len() * 2];
        for (i, &v) in vals.iter().enumerate() {
            cpu::write_float_at(&mut out, DType::F16, i, v).expect("write f16");
        }
        out
    };
    let read_f16s = |buf: &StorageBuffer| -> Vec<f32> {
        let raw = buf.copy_to_host_bytes().expect("d2h f16");
        (0..raw.len() / 2)
            .map(|i| cpu::read_float_at(&raw, DType::F16, i).expect("read f16"))
            .collect()
    };
    let i32_bytes =
        |vals: &[i32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let i64_bytes =
        |vals: &[i64]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let upload_f32 = |vals: &[f32]| -> StorageBuffer {
        upload_to_discrete_gpu(dev, &f32_bytes(vals)).expect("upload f32")
    };
    let cpu_f32 = |vals: &[f32]| -> StorageBuffer {
        StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(vals)).expect("cpu f32")
    };
    let assert_close = |actual: &[f32], expected: &[f32], tol: f32, label: &str| {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol || (a.is_nan() && e.is_nan()),
                "{label}[{idx}]: got {a}, expected {e} (tol={tol})"
            );
        }
    };

    let before = execution_stats();

    // 1. Universal CUDA matmul_nd (1D, 2D+T, ND@2D, 3D+mT, 4D broadcast, F16, empty)
    {
        // 1D @ 1D
        let s4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&s4);
        let a_g = upload_f32(&[1.0, 2.0, 3.0, 4.0]);
        let b_g = upload_f32(&[2.0, -1.0, 0.5, 3.0]);
        let (sh, out) = run_matmul_nd(
            TensorView {
                buf: &a_g,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &b_g,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("1d@1d");
        assert_eq!(sh, Shape::scalar());
        assert_close(&read_f32s(&out), &[13.5], 1e-5, "1d@1d");

        // 2D @ 2D.T (zero-copy NT)
        let s23 = Shape::new(&[2, 3]);
        let st23 = Strides::contiguous(&s23);
        let s32 = Shape::new(&[3, 2]);
        let st_t = Strides::new(&[1, 3]); // [2, 3] raw transposed to [3, 2]
        let m1_g = upload_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let m2_g = upload_f32(&[2.0, -1.0, 0.5, 1.0, 3.0, -2.0]);
        let m1_c = cpu_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let m2_c = cpu_f32(&[2.0, -1.0, 0.5, 1.0, 3.0, -2.0]);
        let (sh_g, out_g) = run_matmul_nd(
            TensorView {
                buf: &m1_g,
                shape: &s23,
                strides: &st23,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &m2_g,
                shape: &s32,
                strides: &st_t,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("2d@2d.T gpu");
        let (sh_c, out_c) = run_matmul_nd(
            TensorView {
                buf: &m1_c,
                shape: &s23,
                strides: &st23,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &m2_c,
                shape: &s32,
                strides: &st_t,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("2d@2d.T cpu");
        assert_eq!(sh_g, sh_c);
        assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-5, "2d@2d.T");

        // Flattened N-D @ 2D.T: [2, 2, 3] @ [3, 2] (transposed)
        let s223 = Shape::new(&[2, 2, 3]);
        let st223 = Strides::contiguous(&s223);
        let nd_vals: Vec<f32> = (1..=12).map(|v| v as f32 * 0.5).collect();
        let nd_g = upload_f32(&nd_vals);
        let nd_c = cpu_f32(&nd_vals);
        let (sh_g, out_g) = run_matmul_nd(
            TensorView {
                buf: &nd_g,
                shape: &s223,
                strides: &st223,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &m2_g,
                shape: &s32,
                strides: &st_t,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("nd@2d.T gpu");
        let (sh_c, out_c) = run_matmul_nd(
            TensorView {
                buf: &nd_c,
                shape: &s223,
                strides: &st223,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &m2_c,
                shape: &s32,
                strides: &st_t,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("nd@2d.T cpu");
        assert_eq!(sh_g, sh_c);
        assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-4, "nd@2d.T");

        // 3D @ 3D.mT (Muon-style batched NT): [2, 2, 3] @ [2, 3, 2] where B is [2, 2, 3].mT
        let s232 = Shape::new(&[2, 3, 2]);
        let st_mt = Strides::new(&[6, 1, 3]);
        let (sh_g, out_g) = run_matmul_nd(
            TensorView {
                buf: &nd_g,
                shape: &s223,
                strides: &st223,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &nd_g,
                shape: &s232,
                strides: &st_mt,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("3d@3d.mT gpu");
        let (sh_c, out_c) = run_matmul_nd(
            TensorView {
                buf: &nd_c,
                shape: &s223,
                strides: &st223,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &nd_c,
                shape: &s232,
                strides: &st_mt,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("3d@3d.mT cpu");
        assert_eq!(sh_g, sh_c);
        assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-4, "3d@3d.mT");

        // 4D @ 4D with batch broadcasting: [2, 3, 2, 3] @ [2, 1, 3, 2]
        let s4a = Shape::new(&[2, 3, 2, 3]);
        let st4a = Strides::contiguous(&s4a);
        let s4b = Shape::new(&[2, 1, 3, 2]);
        let st4b = Strides::contiguous(&s4b);
        let a4_vals: Vec<f32> = (0..36).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let b4_vals: Vec<f32> = (0..12).map(|i| ((i % 5) as f32 - 2.0) * 0.5).collect();
        let a4_g = upload_f32(&a4_vals);
        let b4_g = upload_f32(&b4_vals);
        let a4_c = cpu_f32(&a4_vals);
        let b4_c = cpu_f32(&b4_vals);
        let (sh_g, out_g) = run_matmul_nd(
            TensorView {
                buf: &a4_g,
                shape: &s4a,
                strides: &st4a,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &b4_g,
                shape: &s4b,
                strides: &st4b,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("4d broadcast gpu");
        let (sh_c, out_c) = run_matmul_nd(
            TensorView {
                buf: &a4_c,
                shape: &s4a,
                strides: &st4a,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &b4_c,
                shape: &s4b,
                strides: &st4b,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("4d broadcast cpu");
        assert_eq!(sh_g, sh_c);
        assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-4, "4d broadcast");

        // F16 2D @ 2D.T
        let f16_a = upload_to_discrete_gpu(dev, &f16_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("f16 a");
        let f16_b = upload_to_discrete_gpu(dev, &f16_bytes(&[2.0, -1.0, 0.5, 1.0, 3.0, -2.0]))
            .expect("f16 b");
        let (sh_h, out_h) = run_matmul_nd(
            TensorView {
                buf: &f16_a,
                shape: &s23,
                strides: &st23,
                offset: 0,
                dtype: DType::F16,
            },
            TensorView {
                buf: &f16_b,
                shape: &s32,
                strides: &st_t,
                offset: 0,
                dtype: DType::F16,
            },
        )
        .expect("f16 2d@2d.T");
        assert_eq!(sh_h, Shape::new(&[2, 2]));
        assert_close(
            &read_f16s(&out_h),
            &[1.5, 1.0, 6.0, 7.0],
            2e-2,
            "f16 2d@2d.T",
        );

        // addmm (broadcast 1D bias + beta=0 NaN guard) & outer
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let bias_g = upload_f32(&[10.0, -4.0]);
        let bias_c = cpu_f32(&[10.0, -4.0]);
        let (sh_g, out_g) = run_addmm(
            TensorView {
                buf: &bias_g,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &m1_g,
                shape: &s23,
                strides: &st23,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &m2_g,
                shape: &s32,
                strides: &st_t,
                offset: 0,
                dtype: DType::F32,
            },
            0.5,
            2.0,
        )
        .expect("addmm gpu");
        let (sh_c, out_c) = run_addmm(
            TensorView {
                buf: &bias_c,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &m1_c,
                shape: &s23,
                strides: &st23,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &m2_c,
                shape: &s32,
                strides: &st_t,
                offset: 0,
                dtype: DType::F32,
            },
            0.5,
            2.0,
        )
        .expect("addmm cpu");
        assert_eq!(sh_g, sh_c);
        assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-4, "addmm");

        let nan_bias = upload_f32(&[f32::NAN, f32::INFINITY]);
        let (_, out_b0) = run_addmm(
            TensorView {
                buf: &nan_bias,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &m1_g,
                shape: &s23,
                strides: &st23,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &m2_g,
                shape: &s32,
                strides: &st_t,
                offset: 0,
                dtype: DType::F32,
            },
            0.0,
            1.0,
        )
        .expect("addmm beta=0");
        assert_close(
            &read_f32s(&out_b0),
            &[1.5, 1.0, 6.0, 7.0],
            1e-4,
            "addmm beta=0",
        );

        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let oa_g = upload_f32(&[1.0, -2.0, 3.0]);
        let ob_g = upload_f32(&[4.0, 5.0]);
        let (sh_o, out_o) = run_outer(
            TensorView {
                buf: &oa_g,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &ob_g,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("outer");
        assert_eq!(sh_o, Shape::new(&[3, 2]));
        assert_close(
            &read_f32s(&out_o),
            &[4.0, 5.0, -8.0, -10.0, 12.0, 15.0],
            1e-5,
            "outer",
        );
    }

    // 2. SDPA (`run_sdpa`, `run_sdpa_ext`, `run_sdpa_ext_backward`: causal, GQA, sliding window)
    {
        let sq = Shape::new(&[1, 4, 4, 4]);
        let stq = Strides::contiguous(&sq);
        let skv = Shape::new(&[1, 2, 4, 4]);
        let stkv = Strides::contiguous(&skv);
        let slse = Shape::new(&[1, 4, 4]);
        let stlse = Strides::contiguous(&slse);
        let q_vals: Vec<f32> = (0..64)
            .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.15)
            .collect();
        let k_vals: Vec<f32> = (0..32)
            .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.15)
            .collect();
        let v_vals: Vec<f32> = (0..32).map(|i| ((i * 3 % 9) as f32 - 4.0) * 0.2).collect();
        let go_vals: Vec<f32> = (0..64).map(|i| ((i * 11 % 7) as f32 - 3.0) * 0.1).collect();

        let q_g = upload_f32(&q_vals);
        let k_g = upload_f32(&k_vals);
        let v_g = upload_f32(&v_vals);
        let go_g = upload_f32(&go_vals);
        let q_c = cpu_f32(&q_vals);
        let k_c = cpu_f32(&k_vals);
        let v_c = cpu_f32(&v_vals);
        let go_c = cpu_f32(&go_vals);

        // Non-ext run_sdpa (same heads: [1, 2, 4, 4])
        let sdpa_g = run_sdpa(
            TensorView {
                buf: &k_g,
                shape: &skv,
                strides: &stkv,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &k_g,
                shape: &skv,
                strides: &stkv,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &v_g,
                shape: &skv,
                strides: &stkv,
                offset: 0,
                dtype: DType::F32,
            },
            true,
        )
        .expect("sdpa gpu");
        let sdpa_c = run_sdpa(
            TensorView {
                buf: &k_c,
                shape: &skv,
                strides: &stkv,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &k_c,
                shape: &skv,
                strides: &stkv,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &v_c,
                shape: &skv,
                strides: &stkv,
                offset: 0,
                dtype: DType::F32,
            },
            true,
        )
        .expect("sdpa cpu");
        assert_close(&read_f32s(&sdpa_g), &read_f32s(&sdpa_c), 1e-4, "sdpa");

        for opts in [
            SdpaOpts {
                is_causal: true,
                enable_gqa: true,
                window_size: None,
                scale: None,
            },
            SdpaOpts {
                is_causal: true,
                enable_gqa: true,
                window_size: Some(2),
                scale: Some(0.4),
            },
        ] {
            let (out_g, lse_g) = run_sdpa_ext(
                TensorView {
                    buf: &q_g,
                    shape: &sq,
                    strides: &stq,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &k_g,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &v_g,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                opts,
            )
            .expect("sdpa_ext gpu");
            let (out_c, lse_c) = run_sdpa_ext(
                TensorView {
                    buf: &q_c,
                    shape: &sq,
                    strides: &stq,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &k_c,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &v_c,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                opts,
            )
            .expect("sdpa_ext cpu");
            assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-4, "sdpa_ext out");
            assert_close(&read_f32s(&lse_g), &read_f32s(&lse_c), 1e-4, "sdpa_ext lse");

            let (dq_g, dk_g, dv_g) = run_sdpa_ext_backward(
                TensorView {
                    buf: &go_g,
                    shape: &sq,
                    strides: &stq,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &q_g,
                    shape: &sq,
                    strides: &stq,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &k_g,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &v_g,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &out_g,
                    shape: &sq,
                    strides: &stq,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &lse_g,
                    shape: &slse,
                    strides: &stlse,
                    offset: 0,
                    dtype: DType::F32,
                },
                opts,
            )
            .expect("sdpa_ext_bwd gpu");
            let (dq_c, dk_c, dv_c) = run_sdpa_ext_backward(
                TensorView {
                    buf: &go_c,
                    shape: &sq,
                    strides: &stq,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &q_c,
                    shape: &sq,
                    strides: &stq,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &k_c,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &v_c,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &out_c,
                    shape: &sq,
                    strides: &stq,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &lse_c,
                    shape: &slse,
                    strides: &stlse,
                    offset: 0,
                    dtype: DType::F32,
                },
                opts,
            )
            .expect("sdpa_ext_bwd cpu");
            assert_close(
                &read_f32s(&dq_g),
                &read_f32s(&dq_c),
                1e-4,
                "sdpa_ext_bwd dq",
            );
            assert_close(
                &read_f32s(&dk_g),
                &read_f32s(&dk_c),
                1e-4,
                "sdpa_ext_bwd dk",
            );
            assert_close(
                &read_f32s(&dv_g),
                &read_f32s(&dv_c),
                1e-4,
                "sdpa_ext_bwd dv",
            );
        }
    }

    // 3. Broadcast binary, strided unary/reduce/softmax/norm, clamp, reduce_dims, lp_norm, lerp
    {
        let sa = Shape::new(&[2, 1, 3]);
        let sta = Strides::contiguous(&sa);
        let sb = Shape::new(&[1, 2, 3]);
        let stb = Strides::contiguous(&sb);
        let so = Shape::new(&[2, 2, 3]);
        let sto = Strides::contiguous(&so);
        let a_g = upload_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b_g = upload_f32(&[10.0, 20.0, 30.0, -1.0, -2.0, -3.0]);
        let a_c = cpu_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b_c = cpu_f32(&[10.0, 20.0, 30.0, -1.0, -2.0, -3.0]);

        let bin_g = run_binary(
            BinaryOp::Add,
            TensorView {
                buf: &a_g,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &b_g,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: DType::F32,
            },
            &so,
        )
        .expect("bcast binary gpu");
        let bin_c = run_binary(
            BinaryOp::Add,
            TensorView {
                buf: &a_c,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &b_c,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: DType::F32,
            },
            &so,
        )
        .expect("bcast binary cpu");
        assert_close(&read_f32s(&bin_g), &read_f32s(&bin_c), 1e-5, "bcast binary");

        // Strided (transposed [3, 2]) unary, reduce, softmax, rms_norm, layer_norm
        let s32 = Shape::new(&[3, 2]);
        let st_t = Strides::new(&[1, 3]);
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let w_g = upload_f32(&[1.2, 0.8]);
        let bi_g = upload_f32(&[0.1, -0.2]);
        let w_c = cpu_f32(&[1.2, 0.8]);
        let bi_c = cpu_f32(&[0.1, -0.2]);
        let vt_g = TensorView {
            buf: &a_g,
            shape: &s32,
            strides: &st_t,
            offset: 0,
            dtype: DType::F32,
        };
        let vt_c = TensorView {
            buf: &a_c,
            shape: &s32,
            strides: &st_t,
            offset: 0,
            dtype: DType::F32,
        };

        assert_close(
            &read_f32s(&run_unary(UnaryOp::Silu, vt_g).expect("strided unary gpu")),
            &read_f32s(&run_unary(UnaryOp::Silu, vt_c).expect("strided unary cpu")),
            1e-5,
            "strided unary",
        );
        assert_close(
            &read_f32s(
                &run_reduce(ReduceOp::Mean, vt_g, 1, false)
                    .expect("strided red gpu")
                    .1,
            ),
            &read_f32s(
                &run_reduce(ReduceOp::Mean, vt_c, 1, false)
                    .expect("strided red cpu")
                    .1,
            ),
            1e-5,
            "strided reduce",
        );
        assert_close(
            &read_f32s(&run_softmax(vt_g, 1, true).expect("strided log_softmax gpu")),
            &read_f32s(&run_softmax(vt_c, 1, true).expect("strided log_softmax cpu")),
            1e-5,
            "strided log_softmax",
        );
        let rms_g = run_rms_norm_opt(
            vt_g,
            Some(TensorView {
                buf: &w_g,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::F32,
            }),
            1e-5,
        )
        .expect("strided rms gpu");
        let rms_c = run_rms_norm_opt(
            vt_c,
            Some(TensorView {
                buf: &w_c,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::F32,
            }),
            1e-5,
        )
        .expect("strided rms cpu");
        assert_close(
            &read_f32s(&rms_g),
            &read_f32s(&rms_c),
            1e-4,
            "strided rms_norm",
        );

        let ln_g = run_layer_norm(
            vt_g,
            TensorView {
                buf: &w_g,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &bi_g,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::F32,
            },
            1e-5,
        )
        .expect("strided ln gpu");
        let ln_c = run_layer_norm(
            vt_c,
            TensorView {
                buf: &w_c,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &bi_c,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::F32,
            },
            1e-5,
        )
        .expect("strided ln cpu");
        assert_close(
            &read_f32s(&ln_g),
            &read_f32s(&ln_c),
            1e-4,
            "strided layer_norm",
        );

        // clamp & clamp_backward
        let go6_g = upload_f32(&[0.5, 1.5, -2.0, 3.0, -1.0, 2.5]);
        let go6_c = cpu_f32(&[0.5, 1.5, -2.0, 3.0, -1.0, 2.5]);
        assert_close(
            &read_f32s(&run_clamp(vt_g, Some(2.0), Some(5.0)).expect("clamp gpu")),
            &read_f32s(&run_clamp(vt_c, Some(2.0), Some(5.0)).expect("clamp cpu")),
            1e-5,
            "clamp",
        );
        assert_close(
            &read_f32s(
                &run_clamp_backward(
                    TensorView {
                        buf: &go6_g,
                        shape: &s32,
                        strides: &Strides::contiguous(&s32),
                        offset: 0,
                        dtype: DType::F32,
                    },
                    vt_g,
                    Some(2.0),
                    Some(5.0),
                )
                .expect("clamp_bwd gpu"),
            ),
            &read_f32s(
                &run_clamp_backward(
                    TensorView {
                        buf: &go6_c,
                        shape: &s32,
                        strides: &Strides::contiguous(&s32),
                        offset: 0,
                        dtype: DType::F32,
                    },
                    vt_c,
                    Some(2.0),
                    Some(5.0),
                )
                .expect("clamp_bwd cpu"),
            ),
            1e-5,
            "clamp_backward",
        );

        // reduce_dims (multi-axis + global, including Var) & lp_norm (L2, L1, +inf, -inf)
        let v12_g = TensorView {
            buf: &bin_g,
            shape: &so,
            strides: &sto,
            offset: 0,
            dtype: DType::F32,
        };
        let v12_c = TensorView {
            buf: &bin_c,
            shape: &so,
            strides: &sto,
            offset: 0,
            dtype: DType::F32,
        };
        for op in [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max, ReduceOp::Var] {
            let (sh_g, r_g) = run_reduce_dims(op, v12_g, &[0, 2], true).expect("reduce_dims gpu");
            let (sh_c, r_c) = run_reduce_dims(op, v12_c, &[0, 2], true).expect("reduce_dims cpu");
            assert_eq!(sh_g, sh_c);
            assert_close(
                &read_f32s(&r_g),
                &read_f32s(&r_c),
                1e-4,
                "reduce_dims multi",
            );

            let (sh_g, r_g) = run_reduce_dims(op, v12_g, &[], false).expect("reduce_dims all gpu");
            let (sh_c, r_c) = run_reduce_dims(op, v12_c, &[], false).expect("reduce_dims all cpu");
            assert_eq!(sh_g, sh_c);
            assert_close(&read_f32s(&r_g), &read_f32s(&r_c), 1e-3, "reduce_dims all");
        }
        for lp_ord in [2.0, 1.0, f64::INFINITY, f64::NEG_INFINITY] {
            let (sh_g, n_g) = run_lp_norm(v12_g, lp_ord, &[0, 2], false).expect("lp_norm gpu");
            let (sh_c, n_c) = run_lp_norm(v12_c, lp_ord, &[0, 2], false).expect("lp_norm cpu");
            assert_eq!(sh_g, sh_c);
            assert_close(&read_f32s(&n_g), &read_f32s(&n_c), 1e-4, "lp_norm");
        }

        // lerp_scalar & lerp_tensor (broadcasted)
        let w3_g = upload_f32(&[0.25, 0.5, 0.75]);
        let w3_c = cpu_f32(&[0.25, 0.5, 0.75]);
        let s113 = Shape::new(&[1, 1, 3]);
        let st113 = Strides::contiguous(&s113);
        let ls_g = run_lerp_scalar(
            TensorView {
                buf: &a_g,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &b_g,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: DType::F32,
            },
            0.3,
        )
        .expect("lerp_scalar gpu");
        let ls_c = run_lerp_scalar(
            TensorView {
                buf: &a_c,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &b_c,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: DType::F32,
            },
            0.3,
        )
        .expect("lerp_scalar cpu");
        assert_close(&read_f32s(&ls_g), &read_f32s(&ls_c), 1e-4, "lerp_scalar");

        let lt_g = run_lerp_tensor(
            TensorView {
                buf: &a_g,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &b_g,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &w3_g,
                shape: &s113,
                strides: &st113,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("lerp_tensor gpu");
        let lt_c = run_lerp_tensor(
            TensorView {
                buf: &a_c,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &b_c,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &w3_c,
                shape: &s113,
                strides: &st113,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("lerp_tensor cpu");
        assert_close(&read_f32s(&lt_g), &read_f32s(&lt_c), 1e-4, "lerp_tensor");
    }

    // 4. Cross-entropy (core + ext + backward_scaled + count_valid_targets), rms_norm_bwd,
    //    unary_bwd, unary_bwd_hp, embedding (+ bwd), cat
    {
        let s34 = Shape::new(&[3, 4]);
        let st34 = Strides::contiguous(&s34);
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let ssc = Shape::scalar();
        let stsc = Strides::contiguous(&ssc);
        let logits_vals = [
            1.0, 2.0, -0.5, 0.3, -1.2, 0.4, 2.5, 0.0, 0.2, -0.8, 0.9, 1.7,
        ];
        let l_g = upload_f32(&logits_vals);
        let l_c = cpu_f32(&logits_vals);
        let t32_g = upload_to_discrete_gpu(dev, &i32_bytes(&[1, 2, 3])).expect("t32 gpu");
        let t32_c =
            StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&[1, 2, 3])).expect("t32 cpu");
        let t64_g = upload_to_discrete_gpu(dev, &i64_bytes(&[1, -100, 3])).expect("t64 gpu");
        let t64_c =
            StorageBuffer::from_bytes(Device::Cpu, &i64_bytes(&[1, -100, 3])).expect("t64 cpu");

        let ce_g = run_cross_entropy(
            TensorView {
                buf: &l_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &t32_g,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I32,
            },
        )
        .expect("ce gpu");
        let ce_c = run_cross_entropy(
            TensorView {
                buf: &l_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &t32_c,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I32,
            },
        )
        .expect("ce cpu");
        assert!((ce_g - ce_c).abs() < 1e-4, "ce: {ce_g} vs {ce_c}");

        let ceb_g = run_cross_entropy_backward(
            TensorView {
                buf: &l_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &t32_g,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I32,
            },
            0.75,
        )
        .expect("ce_bwd gpu");
        let ceb_c = run_cross_entropy_backward(
            TensorView {
                buf: &l_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &t32_c,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I32,
            },
            0.75,
        )
        .expect("ce_bwd cpu");
        assert_close(&read_f32s(&ceb_g), &read_f32s(&ceb_c), 1e-4, "ce_bwd");

        let ce_opts = CrossEntropyOpts {
            ignore_index: -100,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.1,
        };
        let (_, cee_g) = run_cross_entropy_ext(
            TensorView {
                buf: &l_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &t64_g,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I64,
            },
            ce_opts,
        )
        .expect("ce_ext gpu");
        let (_, cee_c) = run_cross_entropy_ext(
            TensorView {
                buf: &l_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &t64_c,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I64,
            },
            ce_opts,
        )
        .expect("ce_ext cpu");
        assert_close(&read_f32s(&cee_g), &read_f32s(&cee_c), 1e-4, "ce_ext");

        let go1_g = upload_f32(&[1.5]);
        let go1_c = cpu_f32(&[1.5]);
        let ceeb_g = run_cross_entropy_ext_backward_scaled(
            TensorView {
                buf: &go1_g,
                shape: &ssc,
                strides: &stsc,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &l_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &t64_g,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I64,
            },
            ce_opts,
            0.25,
        )
        .expect("ce_ext_bwd gpu");
        let ceeb_c = run_cross_entropy_ext_backward_scaled(
            TensorView {
                buf: &go1_c,
                shape: &ssc,
                strides: &stsc,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &l_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &t64_c,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I64,
            },
            ce_opts,
            0.25,
        )
        .expect("ce_ext_bwd cpu");
        assert_close(&read_f32s(&ceeb_g), &read_f32s(&ceeb_c), 1e-4, "ce_ext_bwd");

        let valid = run_count_valid_targets(
            TensorView {
                buf: &t64_g,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I64,
            },
            -100,
        )
        .expect("count_valid_targets");
        assert_eq!(valid, 2);

        // rms_norm_backward
        let s4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&s4);
        let rw_g = upload_f32(&[1.0, 0.5, 1.5, 2.0]);
        let rw_c = cpu_f32(&[1.0, 0.5, 1.5, 2.0]);
        let rgo_vals: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.2).collect();
        let rgo_g = upload_f32(&rgo_vals);
        let rgo_c = cpu_f32(&rgo_vals);
        let (gx_g, gw_g) = run_rms_norm_backward(
            TensorView {
                buf: &rgo_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &l_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            Some(TensorView {
                buf: &rw_g,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::F32,
            }),
            1e-5,
        )
        .expect("rms_bwd gpu");
        let (gx_c, gw_c) = run_rms_norm_backward(
            TensorView {
                buf: &rgo_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &l_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            Some(TensorView {
                buf: &rw_c,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::F32,
            }),
            1e-5,
        )
        .expect("rms_bwd cpu");
        assert_close(&read_f32s(&gx_g), &read_f32s(&gx_c), 1e-4, "rms_bwd gx");
        assert_close(
            &read_f32s(gw_g.as_ref().expect("gw gpu")),
            &read_f32s(gw_c.as_ref().expect("gw cpu")),
            1e-4,
            "rms_bwd gw",
        );

        // unary_backward & unary_backward_hp
        let ub_g = run_unary_backward(
            UnaryOp::Gelu,
            TensorView {
                buf: &rgo_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &l_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("unary_bwd gpu");
        let ub_c = run_unary_backward(
            UnaryOp::Gelu,
            TensorView {
                buf: &rgo_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &l_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("unary_bwd cpu");
        assert_close(&read_f32s(&ub_g), &read_f32s(&ub_c), 1e-4, "unary_bwd gelu");

        let ubhp_g = run_unary_backward_hp(
            UnaryOp::Erf,
            TensorView {
                buf: &rgo_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &l_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("unary_bwd_hp gpu");
        let ubhp_c = run_unary_backward_hp(
            UnaryOp::Erf,
            TensorView {
                buf: &rgo_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &l_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("unary_bwd_hp cpu");
        assert_close(
            &read_f32s(&ubhp_g),
            &read_f32s(&ubhp_c),
            1e-4,
            "unary_bwd_hp erf",
        );

        // embedding & embedding_backward (duplicate index 1)
        let emb_idx_g = upload_to_discrete_gpu(dev, &i32_bytes(&[1, 0, 1])).expect("emb idx gpu");
        let emb_idx_c =
            StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&[1, 0, 1])).expect("emb idx cpu");
        let (esh_g, emb_g) = run_embedding(
            TensorView {
                buf: &l_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &emb_idx_g,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I32,
            },
        )
        .expect("emb gpu");
        let (esh_c, emb_c) = run_embedding(
            TensorView {
                buf: &l_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &emb_idx_c,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I32,
            },
        )
        .expect("emb cpu");
        assert_eq!(esh_g, esh_c);
        assert_close(&read_f32s(&emb_g), &read_f32s(&emb_c), 1e-5, "embedding");

        let eb_g = run_embedding_backward(
            TensorView {
                buf: &rgo_g,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &emb_idx_g,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I32,
            },
            3,
            4,
        )
        .expect("emb_bwd gpu");
        let eb_c = run_embedding_backward(
            TensorView {
                buf: &rgo_c,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &emb_idx_c,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::I32,
            },
            3,
            4,
        )
        .expect("emb_bwd cpu");
        assert_close(
            &read_f32s(&eb_g),
            &read_f32s(&eb_c),
            1e-5,
            "embedding_backward",
        );

        // cat (dense + transposed view)
        let s22 = Shape::new(&[2, 2]);
        let st22 = Strides::contiguous(&s22);
        let st22_t = Strides::new(&[1, 2]);
        let c1_g = upload_f32(&[1.0, 2.0, 3.0, 4.0]);
        let c2_g = upload_f32(&[5.0, 6.0, 7.0, 8.0]);
        let c1_c = cpu_f32(&[1.0, 2.0, 3.0, 4.0]);
        let c2_c = cpu_f32(&[5.0, 6.0, 7.0, 8.0]);
        let (csh_g, cat_g) = run_cat(
            &[
                TensorView {
                    buf: &c1_g,
                    shape: &s22,
                    strides: &st22,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &c2_g,
                    shape: &s22,
                    strides: &st22_t,
                    offset: 0,
                    dtype: DType::F32,
                },
            ],
            1,
        )
        .expect("cat gpu");
        let (csh_c, cat_c) = run_cat(
            &[
                TensorView {
                    buf: &c1_c,
                    shape: &s22,
                    strides: &st22,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &c2_c,
                    shape: &s22,
                    strides: &st22_t,
                    offset: 0,
                    dtype: DType::F32,
                },
            ],
            1,
        )
        .expect("cat cpu");
        assert_eq!(csh_g, csh_c);
        assert_close(&read_f32s(&cat_g), &read_f32s(&cat_c), 1e-5, "cat");
    }

    // 5. Exported CUDA helpers: RoPE fwd/bwd, fill/fill_pattern/copy_into/axpy strided, pow
    {
        let sr = Shape::new(&[1, 2, 3, 4]);
        let str_r = Strides::contiguous(&sr);
        let r_vals: Vec<f32> = (0..24).map(|i| (i as f32 - 10.0) * 0.25).collect();
        let r_g = upload_f32(&r_vals);
        let rope_fwd = run_apply_rope_cuda(
            TensorView {
                buf: &r_g,
                shape: &sr,
                strides: &str_r,
                offset: 0,
                dtype: DType::F32,
            },
            10_000.0,
            5,
        )
        .expect("rope fwd");
        let rope_inv = run_apply_rope_backward_cuda(
            TensorView {
                buf: &rope_fwd,
                shape: &sr,
                strides: &str_r,
                offset: 0,
                dtype: DType::F32,
            },
            10_000.0,
            5,
        )
        .expect("rope bwd");
        assert_close(
            &read_f32s(&rope_inv),
            &r_vals,
            1e-4,
            "rope orthogonal roundtrip",
        );

        let s23 = Shape::new(&[2, 3]);
        let mut dst = upload_f32(&[0.0; 6]);
        let col_sh = Shape::new(&[2, 1]);
        let col_st = Strides::new(&[3, 1]);
        run_fill_strided_cuda(&mut dst, &col_sh, &col_st, 1, DType::F32, 7.5)
            .expect("fill_strided");
        assert_close(
            &read_f32s(&dst),
            &[0.0, 7.5, 0.0, 0.0, 7.5, 0.0],
            1e-6,
            "fill_strided",
        );

        let mut pat = [0u8; 16];
        pat[..4].copy_from_slice(&(-3.25f32).to_le_bytes());
        run_fill_pattern_strided_cuda(&mut dst, &col_sh, &col_st, 2, pat, 4).expect("fill_pattern");
        assert_close(
            &read_f32s(&dst),
            &[0.0, 7.5, -3.25, 0.0, 7.5, -3.25],
            1e-6,
            "fill_pattern",
        );

        let src_col = upload_f32(&[11.0, 22.0]);
        run_copy_into_strided_cuda(&mut dst, &col_sh, &col_st, 0, DType::F32, &src_col)
            .expect("copy_into_strided");
        assert_close(
            &read_f32s(&dst),
            &[11.0, 7.5, -3.25, 22.0, 7.5, -3.25],
            1e-6,
            "copy_into_strided",
        );

        let rhs = upload_f32(&[1.0, 2.0, 3.0]);
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        run_axpy_strided_cuda(
            &mut dst,
            &s23,
            &Strides::contiguous(&s23),
            0,
            DType::F32,
            TensorView {
                buf: &rhs,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::F32,
            },
            2.0,
        )
        .expect("axpy_strided");
        assert_close(
            &read_f32s(&dst),
            &[13.0, 11.5, 2.75, 24.0, 11.5, 2.75],
            1e-5,
            "axpy_strided",
        );

        let pa = upload_f32(&[2.0, 3.0]);
        let pb = upload_f32(&[1.0, 2.0, 3.0]);
        let s21 = Shape::new(&[2, 1]);
        let s13 = Shape::new(&[1, 3]);
        let pow_out = run_pow_cuda(
            TensorView {
                buf: &pa,
                shape: &s21,
                strides: &Strides::contiguous(&s21),
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &pb,
                shape: &s13,
                strides: &Strides::contiguous(&s13),
                offset: 0,
                dtype: DType::F32,
            },
            &s23,
        )
        .expect("pow_cuda");
        assert_close(
            &read_f32s(&pow_out),
            &[2.0, 4.0, 8.0, 3.0, 9.0, 27.0],
            1e-4,
            "pow_cuda",
        );
    }

    let after = execution_stats();
    assert!(after.cuda_ops > before.cuda_ops + 30);
    assert_eq!(
        after.cpu_fallback_ops, before.cpu_fallback_ops,
        "All Slice W3 CUDA ops MUST execute with cpu_fallback_ops == 0"
    );
}
