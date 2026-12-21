use fire_types::{DType, Device, FireResult, Shape, Strides};

use super::super::{run_cuda_lp_norm, run_cuda_reduce_dims, upload_to_discrete_gpu};
use super::{assert_close, cpu_f32, f32_bytes, read_f32s};
use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};
use crate::{
    cpu, cuda, run_addmm, run_matmul_nd, run_outer, run_sdpa, run_sdpa_ext, run_sdpa_ext_backward,
    run_unary, ReduceOp, SdpaOpts, StorageBuffer, TensorView, UnaryOp,
};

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

pub(super) fn verify_nanochat_w3_matmul_and_sdpa(dev: Device) {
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
    let upload_f32 = |vals: &[f32]| -> StorageBuffer { super::upload_f32(dev, vals) };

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
}
