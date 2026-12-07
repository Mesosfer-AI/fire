//! Isolated integration test for Group 25 extended discrete-GPU (`Device::Cuda` / `Device::Rocm`)
//! routing across `cpu/fft.rs`, `cpu/linalg_decomp.rs`, `cpu/linalg_complex.rs`, and
//! `cpu/spatial_ext.rs`.
//!
//! Kept in its own integration-test binary so discrete-GPU host-fallback telemetry assertions
//! never race with parallel OpenCL iGPU zero-fallback unit tests in `fire-backend --lib`.

use fire_backend::cpu::fft::{
    dispatch_complex_pack_or_polar, dispatch_complex_unary, dispatch_irfft_1d, dispatch_rfft_1d,
    ComplexUnaryOp, FftNorm,
};
use fire_backend::cpu::linalg_complex::{run_complex_det, run_complex_matmul, run_eig};
use fire_backend::cpu::linalg_decomp::{run_cholesky, run_det, run_qr, run_solve, QrMode};
use fire_backend::cpu::spatial_ext::{
    run_adaptive_avg_pool2d, run_conv3d, run_conv3d_backward, run_csr_spmm_dispatch,
    run_embedding_bag, Conv3dParams, EmbeddingBagMode,
};
use fire_backend::cuda::ops_dispatch::{
    install_test_cuda_context, new_mock_cuda_context, remove_test_cuda_context,
};
use fire_backend::rocm::ops_dispatch::{
    install_test_rocm_context, new_mock_rocm_context, remove_test_rocm_context,
};
use fire_backend::{execution_stats, StorageBuffer, TensorView};
use fire_types::{DType, Device, FireError, Shape, Strides};

struct MockCudaGuard(usize);
impl Drop for MockCudaGuard {
    fn drop(&mut self) {
        remove_test_cuda_context(self.0);
    }
}

struct MockRocmGuard(usize);
impl Drop for MockRocmGuard {
    fn drop(&mut self) {
        remove_test_rocm_context(self.0);
    }
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i64_bytes(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn c64_bytes(vals: &[(f32, f32)]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&(re, im)| re.to_le_bytes().into_iter().chain(im.to_le_bytes()))
        .collect()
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
fn mock_cuda_and_rocm_extended_dispatchers_route_and_reject_unmocked() {
    let cuda_ord = 780usize;
    let rocm_ord = 781usize;

    let s4 = Shape::new(&[4]);
    let st4 = Strides::contiguous(&s4);
    let s2 = Shape::new(&[2]);
    let st2 = Strides::contiguous(&s2);
    let s22 = Shape::new(&[2, 2]);
    let st22 = Strides::contiguous(&s22);
    let s21 = Shape::new(&[2, 1]);
    let st21 = Strides::contiguous(&s21);
    let s5d = Shape::new(&[1, 1, 2, 2, 2]);
    let st5d = Strides::contiguous(&s5d);
    let s5d_out = Shape::new(&[1, 1, 1, 1, 1]);
    let st5d_out = Strides::contiguous(&s5d_out);
    let s1 = Shape::new(&[1]);
    let st1 = Strides::contiguous(&s1);
    let s4d = Shape::new(&[1, 1, 2, 2]);
    let st4d = Strides::contiguous(&s4d);
    let s32 = Shape::new(&[3, 2]);
    let st32 = Strides::contiguous(&s32);
    let s3 = Shape::new(&[3]);
    let st3 = Strides::contiguous(&s3);

    let mut unmocked_samples: Vec<(StorageBuffer, StorageBuffer, StorageBuffer)> = Vec::new();

    {
        let cuda_ctx = new_mock_cuda_context(cuda_ord).expect("mock cuda");
        let rocm_ctx = new_mock_rocm_context(rocm_ord).expect("mock rocm");
        let _prev_c = install_test_cuda_context(cuda_ord, cuda_ctx);
        let _prev_r = install_test_rocm_context(rocm_ord, rocm_ctx);
        let _cuda_guard = MockCudaGuard(cuda_ord);
        let _rocm_guard = MockRocmGuard(rocm_ord);

        let stats_before = execution_stats();

        for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
            // 1. cpu/fft.rs: rfft -> irfft roundtrip, complex pack + abs
            let sig = [1.0f32, 2.0, 3.0, 4.0];
            let sig_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&sig)).expect("sig");
            let v_sig = TensorView {
                buf: &sig_buf,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::F32,
            };
            let (rfft_s, rfft_dt, rfft_buf) =
                dispatch_rfft_1d(v_sig, 4, 0, FftNorm::Ortho).expect("rfft");
            assert_eq!(rfft_s, Shape::new(&[3]));
            assert_eq!(rfft_dt, DType::Complex64);
            assert_eq!(rfft_buf.device(), dev);
            let rfft_st = Strides::contiguous(&rfft_s);
            let v_rfft = TensorView {
                buf: &rfft_buf,
                shape: &rfft_s,
                strides: &rfft_st,
                offset: 0,
                dtype: DType::Complex64,
            };
            let (irfft_s, irfft_dt, irfft_buf) =
                dispatch_irfft_1d(v_rfft, 4, 0, FftNorm::Ortho).expect("irfft");
            assert_eq!(irfft_s, s4);
            assert_eq!(irfft_dt, DType::F32);
            assert_eq!(irfft_buf.device(), dev);
            for (got, exp) in read_f32s(&irfft_buf).into_iter().zip(sig) {
                assert!((got - exp).abs() < 1e-5, "irfft mismatch: {got} vs {exp}");
            }

            let re_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&[3.0, 0.0])).expect("re");
            let im_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&[4.0, -5.0])).expect("im");
            let (c_dt, c_packed) = dispatch_complex_pack_or_polar(
                TensorView {
                    buf: &re_buf,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &im_buf,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
                false,
            )
            .expect("complex pack");
            assert_eq!(c_dt, DType::Complex64);
            assert_eq!(c_packed.device(), dev);
            let (abs_dt, abs_buf) = dispatch_complex_unary(
                ComplexUnaryOp::Abs,
                TensorView {
                    buf: &c_packed,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::Complex64,
                },
            )
            .expect("complex abs");
            assert_eq!(abs_dt, DType::F32);
            assert_eq!(abs_buf.device(), dev);
            for (got, exp) in read_f32s(&abs_buf).into_iter().zip([5.0f32, 5.0]) {
                assert!((got - exp).abs() < 1e-5);
            }

            // 2. cpu/linalg_decomp.rs: cholesky, det, qr, solve
            let a_buf =
                StorageBuffer::from_bytes(dev, &f32_bytes(&[4.0, 2.0, 2.0, 5.0])).expect("a");
            let b_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&[8.0, 12.0])).expect("b");
            let va = TensorView {
                buf: &a_buf,
                shape: &s22,
                strides: &st22,
                offset: 0,
                dtype: DType::F32,
            };
            let vb = TensorView {
                buf: &b_buf,
                shape: &s21,
                strides: &st21,
                offset: 0,
                dtype: DType::F32,
            };

            let (chol_s, chol_buf) = run_cholesky(va, false).expect("cholesky");
            assert_eq!(chol_s, s22);
            assert_eq!(chol_buf.device(), dev);
            for (got, exp) in read_f32s(&chol_buf)
                .into_iter()
                .zip([2.0f32, 0.0, 1.0, 2.0])
            {
                assert!((got - exp).abs() < 1e-5);
            }

            let det_out = run_det(va).expect("det");
            assert_eq!(det_out.det.1.device(), dev);
            assert_eq!(det_out.lu.1.device(), dev);
            assert_eq!(det_out.pivots.1.device(), dev);
            assert!((read_f32s(&det_out.det.1)[0] - 16.0).abs() < 1e-4);

            let (q_s, q_buf, r_s, r_buf) = run_qr(va, QrMode::Reduced).expect("qr");
            assert_eq!(q_s, s22);
            assert_eq!(r_s, s22);
            assert_eq!(q_buf.device(), dev);
            assert_eq!(r_buf.device(), dev);

            let sol_out = run_solve(va, vb).expect("solve");
            assert_eq!(sol_out.solution.1.device(), dev);
            for (got, exp) in read_f32s(&sol_out.solution.1)
                .into_iter()
                .zip([1.0f32, 2.0])
            {
                assert!((got - exp).abs() < 1e-5);
            }

            // 3. cpu/linalg_complex.rs: complex_matmul, complex_det, eig
            let c_buf = StorageBuffer::from_bytes(
                dev,
                &c64_bytes(&[(2.0, 1.0), (0.0, 0.0), (0.0, 0.0), (1.0, -1.0)]),
            )
            .expect("c");
            let vc = TensorView {
                buf: &c_buf,
                shape: &s22,
                strides: &st22,
                offset: 0,
                dtype: DType::Complex64,
            };
            let (cm_s, cm_buf) = run_complex_matmul(vc, vc).expect("complex_matmul");
            assert_eq!(cm_s, s22);
            assert_eq!(cm_buf.device(), dev);
            for (got, exp) in read_f32s(&cm_buf)
                .into_iter()
                .zip([3.0f32, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0])
            {
                assert!((got - exp).abs() < 1e-5);
            }

            let cdet_buf = run_complex_det(vc).expect("complex_det");
            assert_eq!(cdet_buf.device(), dev);
            for (got, exp) in read_f32s(&cdet_buf).into_iter().zip([3.0f32, -1.0]) {
                assert!((got - exp).abs() < 1e-5);
            }

            let (eig_w, eig_v) = run_eig(vc, false).expect("eigvals");
            assert_eq!(eig_w.device(), dev);
            assert!(eig_v.is_none());

            // 4. cpu/spatial_ext.rs: conv3d (+ backward), adaptive_avg_pool2d,
            //    embedding_bag, csr_spmm
            let x3_buf = StorageBuffer::from_bytes(
                dev,
                &f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            )
            .expect("x3");
            let w3_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&[1.0; 8])).expect("w3");
            let b3_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&[0.5])).expect("b3");
            let vx3 = TensorView {
                buf: &x3_buf,
                shape: &s5d,
                strides: &st5d,
                offset: 0,
                dtype: DType::F32,
            };
            let vw3 = TensorView {
                buf: &w3_buf,
                shape: &s5d,
                strides: &st5d,
                offset: 0,
                dtype: DType::F32,
            };
            let vb3 = TensorView {
                buf: &b3_buf,
                shape: &s1,
                strides: &st1,
                offset: 0,
                dtype: DType::F32,
            };
            let (c3_s, c3_buf) =
                run_conv3d(vx3, vw3, Some(vb3), Conv3dParams::default()).expect("conv3d");
            assert_eq!(c3_s, s5d_out);
            assert_eq!(c3_buf.device(), dev);
            assert!((read_f32s(&c3_buf)[0] - 36.5).abs() < 1e-4);

            let go3_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&[2.0])).expect("go3");
            let vgo3 = TensorView {
                buf: &go3_buf,
                shape: &s5d_out,
                strides: &st5d_out,
                offset: 0,
                dtype: DType::F32,
            };
            let (gx3, gw3, gb3) =
                run_conv3d_backward(vgo3, vx3, vw3, true, Conv3dParams::default())
                    .expect("conv3d_backward");
            assert_eq!(gx3.device(), dev);
            assert_eq!(gw3.device(), dev);
            let gb3_buf = gb3.expect("conv3d grad bias");
            assert_eq!(gb3_buf.device(), dev);
            assert!((read_f32s(&gb3_buf)[0] - 2.0).abs() < 1e-5);

            let (ap_s, ap_buf) = run_adaptive_avg_pool2d(
                TensorView {
                    buf: &sig_buf,
                    shape: &s4d,
                    strides: &st4d,
                    offset: 0,
                    dtype: DType::F32,
                },
                [1, 1],
            )
            .expect("adaptive_avg_pool2d");
            assert_eq!(ap_s, Shape::new(&[1, 1, 1, 1]));
            assert_eq!(ap_buf.device(), dev);
            assert!((read_f32s(&ap_buf)[0] - 2.5).abs() < 1e-5);

            let emb_w = StorageBuffer::from_bytes(dev, &f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
                .expect("emb_w");
            let emb_idx = StorageBuffer::from_bytes(dev, &i64_bytes(&[0, 2])).expect("emb_idx");
            let emb_off = StorageBuffer::from_bytes(dev, &i64_bytes(&[0])).expect("emb_off");
            let (eb_s, eb_buf, eb_max) = run_embedding_bag(
                TensorView {
                    buf: &emb_w,
                    shape: &s32,
                    strides: &st32,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &emb_idx,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::I64,
                },
                Some(TensorView {
                    buf: &emb_off,
                    shape: &s1,
                    strides: &st1,
                    offset: 0,
                    dtype: DType::I64,
                }),
                EmbeddingBagMode::Sum,
                None,
                None,
            )
            .expect("embedding_bag");
            assert_eq!(eb_s, Shape::new(&[1, 2]));
            assert_eq!(eb_buf.device(), dev);
            assert!(eb_max.is_none());
            assert_eq!(read_f32s(&eb_buf), vec![6.0, 8.0]);

            let crow_buf = StorageBuffer::from_bytes(dev, &i64_bytes(&[0, 1, 2])).expect("crow");
            let col_buf = StorageBuffer::from_bytes(dev, &i64_bytes(&[0, 1])).expect("col");
            let vals_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&[2.0, 3.0])).expect("vals");
            let spmm_buf = run_csr_spmm_dispatch(
                TensorView {
                    buf: &crow_buf,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I64,
                },
                TensorView {
                    buf: &col_buf,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::I64,
                },
                TensorView {
                    buf: &vals_buf,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &sig_buf,
                    shape: &s22,
                    strides: &st22,
                    offset: 0,
                    dtype: DType::F32,
                },
                2,
                2,
                2,
            )
            .expect("csr_spmm");
            assert_eq!(spmm_buf.device(), dev);
            assert_eq!(read_f32s(&spmm_buf), vec![2.0, 4.0, 9.0, 12.0]);

            unmocked_samples.push((a_buf, c_buf, x3_buf));
        }

        let stats_after = execution_stats();
        let native_cuda = stats_after.cuda_ops.saturating_sub(stats_before.cuda_ops);
        let native_rocm = stats_after.rocm_ops.saturating_sub(stats_before.rocm_ops);
        let fallback_ops = stats_after
            .cpu_fallback_ops
            .saturating_sub(stats_before.cpu_fallback_ops);
        assert!(
            native_cuda > 0 && native_rocm > 0,
            "expected native Wave 12 CUDA/ROCm ops (cuda={native_cuda}, rocm={native_rocm})"
        );
        assert!(
            native_cuda + native_rocm + fallback_ops >= 32,
            "expected at least 32 recorded GPU + fallback ops across CUDA and ROCm"
        );
    }

    // RAII guards dropped: with mocks uninstalled, all 4 modules must fail gracefully
    // with BackendUnavailable without mutating fallback telemetry.
    let fb_before_unmocked = execution_stats().cpu_fallback_ops;
    for (a_buf, c_buf, x3_buf) in &unmocked_samples {
        let va_1d = TensorView {
            buf: a_buf,
            shape: &s4,
            strides: &st4,
            offset: 0,
            dtype: DType::F32,
        };
        let va_2d = TensorView {
            buf: a_buf,
            shape: &s22,
            strides: &st22,
            offset: 0,
            dtype: DType::F32,
        };
        let vc_2d = TensorView {
            buf: c_buf,
            shape: &s22,
            strides: &st22,
            offset: 0,
            dtype: DType::Complex64,
        };
        let vx3 = TensorView {
            buf: x3_buf,
            shape: &s5d,
            strides: &st5d,
            offset: 0,
            dtype: DType::F32,
        };
        assert!(matches!(
            dispatch_rfft_1d(va_1d, 4, 0, FftNorm::Ortho),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            run_qr(va_2d, QrMode::Reduced),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            run_complex_matmul(vc_2d, vc_2d),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            run_conv3d(vx3, vx3, None, Conv3dParams::default()),
            Err(FireError::BackendUnavailable(_))
        ));
    }
    assert_eq!(execution_stats().cpu_fallback_ops, fb_before_unmocked);
}
