//! Unit tests for zero-copy views, storage versioning, autograd, and activation checkpointing.

use fire_types::{DType, Device, FireError, FireResult};

use crate::{checkpoint, is_grad_enabled, no_grad, NoGradGuard, Tensor};

#[test]
fn linear_fp32_grad_requires_cuda() -> FireResult<()> {
    let x = Tensor::ones(&[2, 3], DType::F16, Device::Cpu)?;
    let w = Tensor::ones(&[1, 3], DType::F32, Device::Cpu)?;
    assert!(matches!(
        x.linear_fp32_grad(&w, false),
        Err(FireError::DeviceMismatch(_))
    ));
    Ok(())
}

#[test]
#[ignore = "requires CUDA and cuBLAS"]
fn linear_fp32_grad_preserves_weight_sums_between_half_values() -> FireResult<()> {
    let dev = Device::Cuda(0);
    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&[2048., 2., 1., 3.], &[2, 2], dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&[1., 2.], &[1, 2], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::F16 });
        assert_eq!(y.to_f32_vec()?, vec![2052., 7.]);
        y.backward_with_grad(Tensor::ones(&[2, 1], y.dtype(), dev)?)?;
        let dx = x.grad().expect("activation gradient");
        let dw = w.grad().expect("weight gradient");
        assert_eq!(dx.dtype(), DType::F16);
        assert_eq!(dx.to_f32_vec()?, vec![1., 2., 1., 2.]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_eq!(dw.to_f32_vec()?, vec![2049., 5.]);
    }
    Ok(())
}

struct MockCudaGuard {
    ordinal: usize,
}

impl MockCudaGuard {
    fn install(ordinal: usize) -> FireResult<Self> {
        let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ordinal)?;
        let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ordinal, ctx);
        Ok(Self { ordinal })
    }
}

impl Drop for MockCudaGuard {
    fn drop(&mut self) {
        let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.ordinal);
    }
}

struct LinearRefOut {
    y: Vec<f32>,
    dx: Vec<f32>,
    dw: Vec<f32>,
}

fn linear_ref(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    rows: usize,
    in_f: usize,
    out_f: usize,
) -> LinearRefOut {
    let mut y = vec![0.0f32; rows * out_f];
    let mut dx = vec![0.0f32; rows * in_f];
    let mut dw = vec![0.0f32; out_f * in_f];
    for r in 0..rows {
        for m in 0..out_f {
            let mut acc = 0.0f32;
            for k in 0..in_f {
                acc += x[r * in_f + k] * w[m * in_f + k];
            }
            y[r * out_f + m] = acc;
        }
    }
    for r in 0..rows {
        for k in 0..in_f {
            let mut acc = 0.0f32;
            for m in 0..out_f {
                acc += dy[r * out_f + m] * w[m * in_f + k];
            }
            dx[r * in_f + k] = acc;
        }
    }
    for m in 0..out_f {
        for k in 0..in_f {
            let mut acc = 0.0f32;
            for r in 0..rows {
                acc += dy[r * out_f + m] * x[r * in_f + k];
            }
            dw[m * in_f + k] = acc;
        }
    }
    LinearRefOut { y, dx, dw }
}

fn assert_close_slice(got: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label} length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= tol,
            "{label}[{i}] mismatch: got {g}, expected {e} (tol {tol})"
        );
    }
}

#[test]
fn linear_fp32_grad_1d_forward_and_backward_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(701)?;
    let dev = Device::Cuda(701);
    let (in_f, out_f) = (16usize, 6usize);
    let x_vals: Vec<f32> = (0..in_f).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
        .collect();
    let dy_vals: Vec<f32> = (0..out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let expected = linear_ref(&x_vals, &w_vals, &dy_vals, 1, in_f, out_f);

    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&x_vals, &[in_f], dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dims(), &[out_f]);
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::F16 });
        assert_close_slice(&y.to_f32_vec()?, &expected.y, 1e-4, "1d y");

        let dy = Tensor::from_f32(&dy_vals, &[out_f], dev)?.to_dtype(y.dtype())?;
        y.backward_with_grad(dy)?;

        let dx = x.grad().expect("1D activation gradient");
        let dw = w.grad().expect("1D weight gradient");
        assert_eq!(dx.dims(), &[in_f]);
        assert_eq!(dx.dtype(), DType::F16);
        assert_close_slice(&dx.to_f32_vec()?, &expected.dx, 1e-4, "1d dx");
        assert_eq!(dw.dims(), &[out_f, in_f]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_close_slice(&dw.to_f32_vec()?, &expected.dw, 1e-4, "1d dw");
    }
    Ok(())
}

#[test]
fn linear_fp32_grad_3d_forward_and_backward_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(702)?;
    let dev = Device::Cuda(702);
    let (batch, seq, in_f, out_f) = (2usize, 5usize, 16usize, 6usize);
    let rows = batch * seq;
    let x_vals: Vec<f32> = (0..rows * in_f)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
        .collect();
    let dy_vals: Vec<f32> = (0..rows * out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let expected = linear_ref(&x_vals, &w_vals, &dy_vals, rows, in_f, out_f);

    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&x_vals, &[batch, seq, in_f], dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dims(), &[batch, seq, out_f]);
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::F16 });
        assert_close_slice(&y.to_f32_vec()?, &expected.y, 1e-4, "3d y");

        let dy = Tensor::from_f32(&dy_vals, &[batch, seq, out_f], dev)?.to_dtype(y.dtype())?;
        y.backward_with_grad(dy)?;

        let dx = x.grad().expect("3D activation gradient");
        let dw = w.grad().expect("3D weight gradient");
        assert_eq!(dx.dims(), &[batch, seq, in_f]);
        assert_eq!(dx.dtype(), DType::F16);
        assert_close_slice(&dx.to_f32_vec()?, &expected.dx, 1e-4, "3d dx");
        assert_eq!(dw.dims(), &[out_f, in_f]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_close_slice(&dw.to_f32_vec()?, &expected.dw, 1e-4, "3d dw");
    }
    Ok(())
}

#[test]
fn linear_fp32_grad_non_contiguous_3d_forward_and_backward_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(703)?;
    let dev = Device::Cuda(703);
    let (batch, seq, in_f, out_f) = (2usize, 5usize, 16usize, 6usize);
    let rows = batch * seq;
    let base_vals: Vec<f32> = (0..batch * in_f * seq)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let mut x_logical = vec![0.0f32; rows * in_f];
    for b in 0..batch {
        for t in 0..seq {
            for k in 0..in_f {
                x_logical[(b * seq + t) * in_f + k] = base_vals[(b * in_f + k) * seq + t];
            }
        }
    }
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
        .collect();
    let dy_vals: Vec<f32> = (0..rows * out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let expected = linear_ref(&x_logical, &w_vals, &dy_vals, rows, in_f, out_f);
    let mut expected_dx_base = vec![0.0f32; batch * in_f * seq];
    for b in 0..batch {
        for t in 0..seq {
            for k in 0..in_f {
                expected_dx_base[(b * in_f + k) * seq + t] = expected.dx[(b * seq + t) * in_f + k];
            }
        }
    }

    for fp32_out in [false, true] {
        let base = Tensor::from_f32(&base_vals, &[batch, in_f, seq], dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let x = base.transpose(1, 2)?;
        assert_eq!(x.dims(), &[batch, seq, in_f]);
        assert!(!x.is_contiguous());

        let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dims(), &[batch, seq, out_f]);
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::F16 });
        assert_close_slice(&y.to_f32_vec()?, &expected.y, 1e-4, "transposed 3d y");

        let dy = Tensor::from_f32(&dy_vals, &[batch, seq, out_f], dev)?.to_dtype(y.dtype())?;
        y.backward_with_grad(dy)?;

        let dx_base = base.grad().expect("transposed 3D base gradient");
        let dw = w.grad().expect("transposed 3D weight gradient");
        assert_eq!(dx_base.dims(), &[batch, in_f, seq]);
        assert_eq!(dx_base.dtype(), DType::F16);
        assert_close_slice(
            &dx_base.to_f32_vec()?,
            &expected_dx_base,
            1e-4,
            "transposed 3d dx_base",
        );
        assert_eq!(dw.dims(), &[out_f, in_f]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_close_slice(&dw.to_f32_vec()?, &expected.dw, 1e-4, "transposed 3d dw");
    }
    Ok(())
}

#[test]
fn linear_fp32_grad_rejects_invalid_shapes_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(704)?;
    let dev = Device::Cuda(704);

    let x_3d = Tensor::zeros(&[2, 5, 16], DType::F16, dev)?;
    let w_bad_k = Tensor::zeros(&[6, 8], DType::F32, dev)?;
    assert!(matches!(
        x_3d.linear_fp32_grad(&w_bad_k, false),
        Err(FireError::ShapeMismatch(_))
    ));

    let x_0d = Tensor::zeros(&[], DType::F16, dev)?;
    let w_ok = Tensor::zeros(&[6, 16], DType::F32, dev)?;
    assert!(matches!(
        x_0d.linear_fp32_grad(&w_ok, false),
        Err(FireError::ShapeMismatch(_))
    ));

    let x_2d = Tensor::zeros(&[2, 16], DType::F16, dev)?;
    let w_1d = Tensor::zeros(&[16], DType::F32, dev)?;
    assert!(matches!(
        x_2d.linear_fp32_grad(&w_1d, false),
        Err(FireError::ShapeMismatch(_))
    ));

    let w_3d = Tensor::zeros(&[2, 6, 16], DType::F32, dev)?;
    assert!(matches!(
        x_2d.linear_fp32_grad(&w_3d, false),
        Err(FireError::ShapeMismatch(_))
    ));

    Ok(())
}

#[test]
fn linear_fp32_grad_bf16_1d_2d_3d_and_non_contiguous_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(721)?;
    let dev = Device::Cuda(721);
    let (batch, seq, in_f, out_f) = (2usize, 5usize, 16usize, 6usize);
    let rows = batch * seq;
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
        .collect();

    // 1D
    let x1_vals: Vec<f32> = (0..in_f).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    let dy1_vals: Vec<f32> = (0..out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let exp1 = linear_ref(&x1_vals, &w_vals, &dy1_vals, 1, in_f, out_f);
    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&x1_vals, &[in_f], dev)?
            .to_dtype(DType::BF16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dims(), &[out_f]);
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::BF16 });
        assert_close_slice(&y.to_f32_vec()?, &exp1.y, 1e-4, "bf16 1d y");

        let dy = Tensor::from_f32(&dy1_vals, &[out_f], dev)?.to_dtype(y.dtype())?;
        y.backward_with_grad(dy)?;

        let dx = x.grad().expect("BF16 1D activation gradient");
        let dw = w.grad().expect("BF16 1D weight gradient");
        assert_eq!(dx.dims(), &[in_f]);
        assert_eq!(dx.dtype(), DType::BF16);
        assert_close_slice(&dx.to_f32_vec()?, &exp1.dx, 1e-4, "bf16 1d dx");
        assert_eq!(dw.dims(), &[out_f, in_f]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_close_slice(&dw.to_f32_vec()?, &exp1.dw, 1e-4, "bf16 1d dw");
    }

    // 2D
    let x2_rows = 4usize;
    let x2_vals: Vec<f32> = (0..x2_rows * in_f)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let dy2_vals: Vec<f32> = (0..x2_rows * out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let exp2 = linear_ref(&x2_vals, &w_vals, &dy2_vals, x2_rows, in_f, out_f);
    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&x2_vals, &[x2_rows, in_f], dev)?
            .to_dtype(DType::BF16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dims(), &[x2_rows, out_f]);
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::BF16 });
        assert_close_slice(&y.to_f32_vec()?, &exp2.y, 1e-4, "bf16 2d y");

        let dy = Tensor::from_f32(&dy2_vals, &[x2_rows, out_f], dev)?.to_dtype(y.dtype())?;
        y.backward_with_grad(dy)?;

        let dx = x.grad().expect("BF16 2D activation gradient");
        let dw = w.grad().expect("BF16 2D weight gradient");
        assert_eq!(dx.dims(), &[x2_rows, in_f]);
        assert_eq!(dx.dtype(), DType::BF16);
        assert_close_slice(&dx.to_f32_vec()?, &exp2.dx, 1e-4, "bf16 2d dx");
        assert_eq!(dw.dims(), &[out_f, in_f]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_close_slice(&dw.to_f32_vec()?, &exp2.dw, 1e-4, "bf16 2d dw");
    }

    // 3D contiguous
    let x3_vals: Vec<f32> = (0..rows * in_f)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let dy3_vals: Vec<f32> = (0..rows * out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let exp3 = linear_ref(&x3_vals, &w_vals, &dy3_vals, rows, in_f, out_f);
    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&x3_vals, &[batch, seq, in_f], dev)?
            .to_dtype(DType::BF16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dims(), &[batch, seq, out_f]);
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::BF16 });
        assert_close_slice(&y.to_f32_vec()?, &exp3.y, 1e-4, "bf16 3d y");

        let dy = Tensor::from_f32(&dy3_vals, &[batch, seq, out_f], dev)?.to_dtype(y.dtype())?;
        y.backward_with_grad(dy)?;

        let dx = x.grad().expect("BF16 3D activation gradient");
        let dw = w.grad().expect("BF16 3D weight gradient");
        assert_eq!(dx.dims(), &[batch, seq, in_f]);
        assert_eq!(dx.dtype(), DType::BF16);
        assert_close_slice(&dx.to_f32_vec()?, &exp3.dx, 1e-4, "bf16 3d dx");
        assert_eq!(dw.dims(), &[out_f, in_f]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_close_slice(&dw.to_f32_vec()?, &exp3.dw, 1e-4, "bf16 3d dw");
    }

    // 3D non-contiguous (transposed)
    let base_vals: Vec<f32> = (0..batch * in_f * seq)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let mut x_logical = vec![0.0f32; rows * in_f];
    for b in 0..batch {
        for t in 0..seq {
            for k in 0..in_f {
                x_logical[(b * seq + t) * in_f + k] = base_vals[(b * in_f + k) * seq + t];
            }
        }
    }
    let exp_nc = linear_ref(&x_logical, &w_vals, &dy3_vals, rows, in_f, out_f);
    let mut expected_dx_base = vec![0.0f32; batch * in_f * seq];
    for b in 0..batch {
        for t in 0..seq {
            for k in 0..in_f {
                expected_dx_base[(b * in_f + k) * seq + t] = exp_nc.dx[(b * seq + t) * in_f + k];
            }
        }
    }
    for fp32_out in [false, true] {
        let base = Tensor::from_f32(&base_vals, &[batch, in_f, seq], dev)?
            .to_dtype(DType::BF16)?
            .with_requires_grad(true);
        let x = base.transpose(1, 2)?;
        assert_eq!(x.dims(), &[batch, seq, in_f]);
        assert!(!x.is_contiguous());

        let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dims(), &[batch, seq, out_f]);
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::BF16 });
        assert_close_slice(&y.to_f32_vec()?, &exp_nc.y, 1e-4, "bf16 nc 3d y");

        let dy = Tensor::from_f32(&dy3_vals, &[batch, seq, out_f], dev)?.to_dtype(y.dtype())?;
        y.backward_with_grad(dy)?;

        let dx_base = base.grad().expect("BF16 transposed 3D base gradient");
        let dw = w.grad().expect("BF16 transposed 3D weight gradient");
        assert_eq!(dx_base.dims(), &[batch, in_f, seq]);
        assert_eq!(dx_base.dtype(), DType::BF16);
        assert_close_slice(
            &dx_base.to_f32_vec()?,
            &expected_dx_base,
            1e-4,
            "bf16 nc 3d dx_base",
        );
        assert_eq!(dw.dims(), &[out_f, in_f]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_close_slice(&dw.to_f32_vec()?, &exp_nc.dw, 1e-4, "bf16 nc 3d dw");
    }

    Ok(())
}

#[test]
fn linear_fp32_grad_bf16_preserves_fp32_weight_grad_precision_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(722)?;
    let dev = Device::Cuda(722);

    // 257.0 sits halfway between adjacent BF16 values 256.0 and 258.0.
    assert_eq!(
        DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(257.0)),
        256.0
    );

    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&[256., 2., 1., 3.], &[2, 2], dev)?
            .to_dtype(DType::BF16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&[1., 2.], &[1, 2], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::BF16 });
        assert_eq!(y.to_f32_vec()?, vec![260., 7.]);

        y.backward_with_grad(Tensor::ones(&[2, 1], y.dtype(), dev)?)?;
        let dx = x.grad().expect("BF16 activation gradient");
        let dw = w.grad().expect("BF16 weight gradient");
        assert_eq!(dx.dtype(), DType::BF16);
        assert_eq!(dx.to_f32_vec()?, vec![1., 2., 1., 2.]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_eq!(dw.to_f32_vec()?, vec![257., 5.]);
    }

    // Verify fp32_out retains FP32 forward values between adjacent BF16 representable numbers.
    let x_prec = Tensor::from_f32(&[256., 1.], &[1, 2], dev)?.to_dtype(DType::BF16)?;
    let w_prec = Tensor::from_f32(&[1., 1.], &[1, 2], dev)?;
    assert_eq!(
        x_prec.linear_fp32_grad(&w_prec, false)?.to_f32_vec()?,
        vec![256.]
    );
    assert_eq!(
        x_prec.linear_fp32_grad(&w_prec, true)?.to_f32_vec()?,
        vec![257.]
    );

    // Verify selective requires_grad (input-only and weight-only) and higher-order AD dtypes.
    let x_only = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75], &[2, 2], dev)?
        .to_dtype(DType::BF16)?
        .with_requires_grad(true);
    let w_frozen = Tensor::from_f32(&[0.5, -1.0], &[1, 2], dev)?;
    let y_x_only = x_only.linear_fp32_grad(&w_frozen, false)?;
    y_x_only.backward_with_grad(Tensor::ones(&[2, 1], DType::BF16, dev)?)?;
    assert_eq!(x_only.grad().expect("input-only dx").dtype(), DType::BF16);
    assert!(w_frozen.grad().is_none());

    let x_frozen =
        Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75], &[2, 2], dev)?.to_dtype(DType::BF16)?;
    let w_only = Tensor::from_f32(&[0.5, -1.0], &[1, 2], dev)?.with_requires_grad(true);
    let y_w_only = x_frozen.linear_fp32_grad(&w_only, false)?;
    y_w_only.backward_with_grad(Tensor::ones(&[2, 1], DType::BF16, dev)?)?;
    assert!(x_frozen.grad().is_none());
    assert_eq!(w_only.grad().expect("weight-only dw").dtype(), DType::F32);

    let x_ho = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75], &[2, 2], dev)?
        .to_dtype(DType::BF16)?
        .with_requires_grad(true);
    let w_ho = Tensor::from_f32(&[0.5, -1.0], &[1, 2], dev)?.with_requires_grad(true);
    let y_ho = x_ho.linear_fp32_grad(&w_ho, true)?;
    let loss_ho = y_ho.mul(&y_ho)?.sum_dims(&[], false)?;
    let g1 = crate::autograd::grad_ext(
        &[loss_ho],
        &[x_ho.clone(), w_ho.clone()],
        None,
        false,
        true,
        false,
    )?;
    let gx1 = g1[0].as_ref().expect("BF16 1st-order dx");
    let gw1 = g1[1].as_ref().expect("BF16 1st-order dw");
    assert_eq!(gx1.dtype(), DType::BF16);
    assert_eq!(gw1.dtype(), DType::F32);
    assert!(gx1.requires_grad() && gw1.requires_grad());
    let g2 = crate::autograd::grad_ext(
        &[gw1.sum_dims(&[], false)?],
        &[x_ho, w_ho],
        None,
        false,
        false,
        false,
    )?;
    assert_eq!(g2[0].as_ref().expect("2nd-order dx").dtype(), DType::BF16);
    assert_eq!(g2[1].as_ref().expect("2nd-order dw").dtype(), DType::F32);

    // Reject invalid input/weight dtype pairs.
    let x_f32 = Tensor::zeros(&[2, 2], DType::F32, dev)?;
    let w_bf16 = Tensor::zeros(&[1, 2], DType::BF16, dev)?;
    assert!(matches!(
        x_f32.linear_fp32_grad(&w_prec, false),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        x_prec.linear_fp32_grad(&w_bf16, false),
        Err(FireError::DTypeMismatch(_))
    ));
    Ok(())
}

#[test]
fn linear_fp32_grad_caches_low_w_in_first_order_and_respects_recast_opt_out() -> FireResult<()> {
    let ordinal = 724usize;
    let _guard = MockCudaGuard::install(ordinal)?;
    let dev = Device::Cuda(ordinal);
    let ctx = fire_backend::cuda::ops_dispatch::cuda_context_for_ordinal(ordinal)?;

    let (rows, in_f, out_f) = (4usize, 16usize, 6usize);
    let x_vals: Vec<f32> = (0..rows * in_f)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
        .collect();
    let dy_vals: Vec<f32> = (0..rows * out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let expected = linear_ref(&x_vals, &w_vals, &dy_vals, rows, in_f, out_f);

    struct RunOut {
        y: Vec<f32>,
        dx: Vec<f32>,
        dw: Vec<f32>,
        active_after_fwd: usize,
        active_after_bwd: usize,
        bwd_allocs: u64,
        bwd_launches: usize,
    }

    for act_dt in [DType::BF16, DType::F16] {
        let low_w_bytes = out_f * in_f * act_dt.byte_size();
        for fp32_out in [false, true] {
            let run_once = |recast_bwd: bool| -> FireResult<RunOut> {
                let x = Tensor::from_f32(&x_vals, &[rows, in_f], dev)?
                    .to_dtype(act_dt)?
                    .with_requires_grad(true);
                let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
                let base_active = ctx.memory_stats().active_bytes;

                let y = x.linear_fp32_grad_2d_with_recast(&w, fp32_out, recast_bwd)?;
                let active_after_fwd = ctx.memory_stats().active_bytes - base_active;
                let dy = Tensor::from_f32(&dy_vals, &[rows, out_f], dev)?.to_dtype(y.dtype())?;
                let allocs_before_bwd = ctx.memory_stats().alloc_calls;
                let launches_before_bwd =
                    fire_backend::cuda::ops_dispatch::mock_cuda_launch_count();

                y.backward_with_grad(dy)?;

                let bwd_launches = fire_backend::cuda::ops_dispatch::mock_cuda_launch_count()
                    - launches_before_bwd;
                let bwd_allocs = ctx.memory_stats().alloc_calls - allocs_before_bwd;
                let active_after_bwd = ctx.memory_stats().active_bytes - base_active;

                let dx = x.grad().expect("activation gradient");
                let dw = w.grad().expect("weight gradient");
                assert_eq!(dx.dtype(), act_dt);
                assert_eq!(dw.dtype(), DType::F32);
                Ok(RunOut {
                    y: y.to_f32_vec()?,
                    dx: dx.to_f32_vec()?,
                    dw: dw.to_f32_vec()?,
                    active_after_fwd,
                    active_after_bwd,
                    bwd_allocs,
                    bwd_launches,
                })
            };

            let cached = run_once(false)?;
            let recast = run_once(true)?;

            assert_eq!(cached.y, recast.y);
            assert_eq!(cached.dx, recast.dx);
            assert_eq!(cached.dw, recast.dw);
            assert_close_slice(&cached.y, &expected.y, 1e-4, "cached y");
            assert_close_slice(&cached.dx, &expected.dx, 1e-4, "cached dx");
            assert_close_slice(&cached.dw, &expected.dw, 1e-4, "cached dw");

            // Cached mode holds `low_w` between forward and backward, skips re-allocating it
            // in backward, and releases it immediately via `release_variables()`.
            assert_eq!(
                cached.active_after_fwd,
                recast.active_after_fwd + low_w_bytes
            );
            assert_eq!(recast.bwd_allocs, cached.bwd_allocs + 1);
            assert_eq!(cached.active_after_bwd, recast.active_after_bwd);

            // Take the minimum single-backward launch delta across trials so concurrent mock
            // CUDA tests (which can only add >= 0 to the global counter) cannot cause flakiness.
            let mut min_cached_launches = usize::MAX;
            let mut min_recast_launches = usize::MAX;
            for _ in 0..16 {
                min_cached_launches = min_cached_launches.min(run_once(false)?.bwd_launches);
                min_recast_launches = min_recast_launches.min(run_once(true)?.bwd_launches);
            }
            assert!(
                min_cached_launches < min_recast_launches,
                "expected cached backward launches ({min_cached_launches}) < recast launches ({min_recast_launches}) for {act_dt:?}, fp32_out={fp32_out}"
            );
        }

        // When `x` does not require grad, `low_w` is dropped immediately even in cached mode.
        let x_frozen = Tensor::from_f32(&x_vals, &[rows, in_f], dev)?.to_dtype(act_dt)?;
        let w_only = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let base_active = ctx.memory_stats().active_bytes;
        let y_cached = x_frozen.linear_fp32_grad_2d_with_recast(&w_only, false, false)?;
        let active_cached = ctx.memory_stats().active_bytes - base_active;
        drop(y_cached);
        let y_recast = x_frozen.linear_fp32_grad_2d_with_recast(&w_only, false, true)?;
        let active_recast = ctx.memory_stats().active_bytes - base_active;
        assert_eq!(active_cached, active_recast);
        y_recast.backward_with_grad(
            Tensor::from_f32(&dy_vals, &[rows, out_f], dev)?.to_dtype(act_dt)?,
        )?;
        assert!(x_frozen.grad().is_none());
        assert_close_slice(
            &w_only.grad().expect("weight-only dw").to_f32_vec()?,
            &expected.dw,
            1e-4,
            "weight-only dw",
        );

        // Cached mode must still detect in-place mutations to the FP32 master weight.
        let x_ver = Tensor::from_f32(&x_vals, &[rows, in_f], dev)?
            .to_dtype(act_dt)?
            .with_requires_grad(true);
        let w_ver = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y_ver = x_ver.linear_fp32_grad_2d_with_recast(&w_ver, false, false)?;
        w_ver.add_scaled_(&Tensor::ones(&[out_f, in_f], DType::F32, dev)?, 0.25)?;
        let dy_ver = Tensor::ones(&[rows, out_f], act_dt, dev)?;
        assert!(matches!(
            y_ver.backward_with_grad(dy_ver),
            Err(FireError::VersionMismatch(_))
        ));

        // Higher-order AD (`create_graph = true`) with `recast_bwd = false` must differentiate
        // through the FP32 master weight, not the detached `saved_low_w`.
        let x_ho1 = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75], &[2, 2], dev)?
            .to_dtype(act_dt)?
            .with_requires_grad(true);
        let w_ho1 = Tensor::from_f32(&[0.5, -1.0], &[1, 2], dev)?.with_requires_grad(true);
        let y_ho1 = x_ho1.linear_fp32_grad_2d_with_recast(&w_ho1, false, false)?;
        let gx1_only = crate::autograd::grad_ext(
            &[y_ho1.sum_dims(&[], false)?],
            std::slice::from_ref(&x_ho1),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("1st-order dx with create_graph");
        // For loss = sum(y), dy = 1 and dx = 1 @ W, so d(sum(dx))/dW = [rows, rows] = [2, 2].
        let d_dx_dw = crate::autograd::grad_ext(
            &[gx1_only.sum_dims(&[], false)?],
            std::slice::from_ref(&w_ho1),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("2nd-order d(sum(dx))/dw");
        assert_eq!(d_dx_dw.dtype(), DType::F32);
        assert_eq!(d_dx_dw.to_f32_vec()?, vec![2.0, 2.0]);

        // Full quadratic 2nd-order AD (`loss = sum(y^2)`) must match recast mode and exact math.
        let run_ho_quad = |recast_bwd: bool| -> FireResult<[Vec<f32>; 4]> {
            let x_ho = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75], &[2, 2], dev)?
                .to_dtype(act_dt)?
                .with_requires_grad(true);
            let w_ho = Tensor::from_f32(&[0.5, -1.0], &[1, 2], dev)?.with_requires_grad(true);
            let y_ho = x_ho.linear_fp32_grad_2d_with_recast(&w_ho, true, recast_bwd)?;
            let loss_ho = y_ho.mul(&y_ho)?.sum_dims(&[], false)?;
            let g1 = crate::autograd::grad_ext(
                &[loss_ho],
                &[x_ho.clone(), w_ho.clone()],
                None,
                false,
                true,
                false,
            )?;
            let gx1 = g1[0].as_ref().expect("1st-order dx");
            let gw1 = g1[1].as_ref().expect("1st-order dw");
            let g2_from_dx = crate::autograd::grad_ext(
                &[gx1.sum_dims(&[], false)?],
                &[x_ho.clone(), w_ho.clone()],
                None,
                true,
                false,
                false,
            )?;
            let g2_from_dw = crate::autograd::grad_ext(
                &[gw1.sum_dims(&[], false)?],
                &[x_ho, w_ho],
                None,
                false,
                false,
                false,
            )?;
            let dx_dw = g2_from_dx[1].as_ref().expect("d(sum(dx))/dw");
            let dw_dw = g2_from_dw[1].as_ref().expect("d(sum(dw))/dw");
            assert_eq!(dx_dw.dtype(), DType::F32);
            assert_eq!(dw_dw.dtype(), DType::F32);
            Ok([
                g2_from_dx[0]
                    .as_ref()
                    .expect("d(sum(dx))/dx")
                    .to_f32_vec()?,
                dx_dw.to_f32_vec()?,
                g2_from_dw[0]
                    .as_ref()
                    .expect("d(sum(dw))/dx")
                    .to_f32_vec()?,
                dw_dw.to_f32_vec()?,
            ])
        };

        let ho_cached = run_ho_quad(false)?;
        let ho_recast = run_ho_quad(true)?;
        assert_eq!(ho_cached, ho_recast);
        // X_sum = [1.25, 0.25], W = [0.5, -1.0]:
        //   sum(W) = -0.5, X_sum . W = 0.375
        //   d(sum(dx))/dW_k = 2 * X_sum_k * sum(W) + 2 * (X_sum . W) = [-0.5, 0.5]
        assert_close_slice(&ho_cached[1], &[-0.5, 0.5], 1e-4, "2nd-order d(sum(dx))/dw");
    }

    Ok(())
}

#[test]
fn matmul_fp32_out_bf16_and_dtype_guards_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(723)?;
    let dev = Device::Cuda(723);

    let a = Tensor::from_f32(&[256.0, 1.0, 2.0, 3.0], &[2, 2], dev)?
        .to_dtype(DType::BF16)?
        .with_requires_grad(true);
    let b = Tensor::from_f32(&[1.0, 0.5, 1.0, -0.25], &[2, 2], dev)?
        .to_dtype(DType::BF16)?
        .with_requires_grad(true);

    let c = a.matmul_fp32_out(&b)?;
    assert_eq!(c.dims(), &[2, 2]);
    assert_eq!(c.dtype(), DType::F32);
    assert_eq!(c.to_f32_vec()?, vec![257.0, 127.75, 5.0, 0.25]);

    let grad_out = Tensor::from_f32(&[1.0, 0.5, -0.5, 1.0], &[2, 2], dev)?;
    c.backward_with_grad(grad_out)?;
    let da = a.grad().expect("BF16 matmul_fp32_out lhs grad");
    let db = b.grad().expect("BF16 matmul_fp32_out rhs grad");
    assert_eq!(da.dtype(), DType::BF16);
    assert_eq!(db.dtype(), DType::BF16);
    assert_eq!(da.to_f32_vec()?, vec![1.25, 0.875, 0.0, -0.75]);
    assert_eq!(db.to_f32_vec()?, vec![255.0, 130.0, -0.5, 3.5]);

    let f16 = Tensor::ones(&[2, 2], DType::F16, dev)?;
    let bf16 = Tensor::ones(&[2, 2], DType::BF16, dev)?;
    let f32_t = Tensor::ones(&[2, 2], DType::F32, dev)?;
    assert!(matches!(
        f16.matmul_fp32_out(&bf16),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        bf16.matmul_fp32_out(&f16),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        f32_t.matmul_fp32_out(&f32_t),
        Err(FireError::DTypeMismatch(_))
    ));
    Ok(())
}

#[test]
fn copy_from_cpu_to_mock_cuda_dense_h2d_zero_fallback() -> FireResult<()> {
    let _guard = MockCudaGuard::install(705)?;
    let dev = Device::Cuda(705);

    let host_full = Tensor::from_i64(&[11, 22, 33, 44, 55, 66, 77, 88], &[8], Device::Cpu)?;
    let host_pinned = host_full.pin_memory()?;
    let gpu_full = Tensor::zeros(&[8], DType::I64, dev)?;
    let v0 = gpu_full.storage_version();

    let before_full = fire_backend::execution_stats();
    gpu_full.copy_(&host_pinned)?;
    let after_full = fire_backend::execution_stats();
    assert_eq!(gpu_full.storage_version(), v0 + 1);
    assert_eq!(gpu_full.to_i64_vec()?, vec![11, 22, 33, 44, 55, 66, 77, 88]);
    assert_eq!(
        after_full.cpu_fallback_ops - before_full.cpu_fallback_ops,
        0,
        "Expected zero CPU fallbacks for dense pinned CPU->CUDA copy_"
    );

    // Contiguous slice with non-zero storage_offset should also copy directly without fallback.
    let host_slice = host_full.narrow(0, 2, 4)?;
    assert_eq!(host_slice.storage_offset(), 2);
    assert!(host_slice.is_contiguous());
    let gpu_slice = Tensor::zeros(&[4], DType::I64, dev)?;
    let before_slice = fire_backend::execution_stats();
    gpu_slice.copy_(&host_slice)?;
    let after_slice = fire_backend::execution_stats();
    assert_eq!(gpu_slice.to_i64_vec()?, vec![33, 44, 55, 66]);
    assert_eq!(
        after_slice.cpu_fallback_ops - before_slice.cpu_fallback_ops,
        0,
        "Expected zero CPU fallbacks for offset CPU->CUDA copy_"
    );
    Ok(())
}

#[test]
fn view_aliasing_and_bounds() -> FireResult<()> {
    let base = Tensor::from_f32(
        &(0..12).map(|i| i as f32).collect::<Vec<_>>(),
        &[4, 3],
        Device::Cpu,
    )?;
    assert!(!base.is_view());
    assert!(base.is_contiguous());
    assert_eq!(base.storage_numel(), 12);

    let narrowed = base.narrow(0, 1, 2)?;
    assert!(narrowed.is_view());
    assert_eq!(narrowed.storage_id(), base.storage_id());
    assert_eq!(narrowed.storage_offset(), 3);
    assert_eq!(narrowed.dims(), &[2, 3]);
    assert_eq!(narrowed.strides().as_slice(), &[3, 1]);
    assert!(narrowed.is_contiguous());
    assert_eq!(narrowed.to_f32_vec()?, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

    let reshaped = narrowed.reshape(&[6])?;
    assert!(reshaped.is_view());
    assert_eq!(reshaped.storage_id(), base.storage_id());
    assert_eq!(reshaped.storage_offset(), 3);

    let transposed = base.transpose(0, 1)?;
    assert!(transposed.is_view());
    assert!(!transposed.is_contiguous());
    assert_eq!(transposed.storage_id(), base.storage_id());
    assert_eq!(transposed.strides().as_slice(), &[1, 3]);

    let expanded = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], Device::Cpu)?.expand(&[4, 3])?;
    assert!(expanded.is_view());
    assert_eq!(expanded.strides().as_slice(), &[0, 1]);
    assert_eq!(expanded.storage_numel(), 3);

    let err = base.narrow(0, 3, 2).expect_err("expected OutOfBounds");
    assert!(matches!(err, FireError::OutOfBounds(_)));
    Ok(())
}

#[test]
fn storage_version_mismatch_via_aliased_view() -> FireResult<()> {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let view = x.narrow(0, 0, 1)?;
    let y = x.mul(&x)?;
    let loss = y.sum_dim(0, false)?.sum_dim(0, false)?;

    let delta = Tensor::ones(&[1, 2], DType::F32, Device::Cpu)?;
    view.add_scaled_(&delta, 0.5)?;
    assert_eq!(x.storage_version(), 1);
    assert_eq!(view.storage_version(), 1);

    let err = loss.backward().expect_err("expected VersionMismatch");
    assert!(matches!(err, FireError::VersionMismatch(_)));
    Ok(())
}

#[test]
fn no_grad_guard_nesting() -> FireResult<()> {
    assert!(is_grad_enabled());
    let x = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let y = no_grad(|| {
        assert!(!is_grad_enabled());
        let _nested = NoGradGuard::new();
        assert!(!is_grad_enabled());
        x.mul(&x)
    })?;
    assert!(is_grad_enabled());
    assert!(!y.requires_grad());
    Ok(())
}

#[test]
fn autograd_mlp_checkpoint_matches_eager() -> FireResult<()> {
    let make_inputs = || -> FireResult<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let x = Tensor::deterministic_sin(&[2, 4], 1.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let w1 =
            Tensor::deterministic_sin(&[6, 4], 2.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let b1 = Tensor::deterministic_sin(&[6], 3.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let nw = Tensor::ones(&[6], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let w2 =
            Tensor::deterministic_sin(&[3, 6], 4.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let targets = Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?;
        Ok((x, w1, b1, nw, w2, targets))
    };

    let (x1, w1_a, b1_a, nw_a, w2_a, tgt_a) = make_inputs()?;
    let h1 = x1.matmul(&w1_a.t()?)?.add(&b1_a)?;
    let h2 = h1.silu()?.rms_norm(&nw_a, 1e-5)?;
    let loss_a = h2.matmul(&w2_a.t()?)?.cross_entropy(&tgt_a)?;
    loss_a.backward()?;

    let (x2, w1_b, b1_b, nw_b, w2_b, tgt_b) = make_inputs()?;
    let h2_ckpt = checkpoint(
        |ins| {
            let h = ins[0].matmul(&ins[1].t()?)?.add(&ins[2])?;
            h.silu()?.rms_norm(&ins[3], 1e-5)
        },
        &[x2.clone(), w1_b.clone(), b1_b.clone(), nw_b.clone()],
    )?;
    let loss_b = h2_ckpt.matmul(&w2_b.t()?)?.cross_entropy(&tgt_b)?;
    loss_b.backward()?;

    assert!((loss_a.item_f32()? - loss_b.item_f32()?).abs() < 1e-6);
    for (ga, gb) in [
        (x1.grad(), x2.grad()),
        (w1_a.grad(), w1_b.grad()),
        (b1_a.grad(), b1_b.grad()),
        (nw_a.grad(), nw_b.grad()),
        (w2_a.grad(), w2_b.grad()),
    ] {
        let va = ga.expect("eager grad missing").to_f32_vec()?;
        let vb = gb.expect("checkpoint grad missing").to_f32_vec()?;
        assert_eq!(va.len(), vb.len());
        for (a, b) in va.iter().zip(&vb) {
            assert!((a - b).abs() < 1e-5, "grad mismatch: {a} vs {b}");
        }
    }
    Ok(())
}

#[test]
fn dtype_f16_bf16_roundtrip_and_meta_dry_run() -> FireResult<()> {
    let vals = [0.0f32, 1.5, -2.25, 0.125];
    let t = Tensor::from_f32(&vals, &[2, 2], Device::Cpu)?;
    let f16_back = t.to_dtype(DType::F16)?.to_f32_vec()?;
    let bf16_back = t.to_dtype(DType::BF16)?.to_f32_vec()?;
    for ((&orig, &h), &b) in vals.iter().zip(&f16_back).zip(&bf16_back) {
        assert!((orig - h).abs() < 1e-3);
        assert!((orig - b).abs() < 1e-2);
    }

    let mx = Tensor::zeros(&[4, 8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let mw = Tensor::ones(&[8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let mb = Tensor::zeros(&[8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let my = mx
        .layer_norm(&mw, &mb, 1e-5)?
        .sum_dim(1, false)?
        .sum_dim(0, false)?;
    my.backward()?;
    assert!(mx.grad().is_some());
    assert!(mw.grad().is_some());
    assert!(mb.grad().is_some());
    Ok(())
}

#[test]
fn consumed_graph_tracker_cascading_gc_drains_dead_chains_and_keeps_live_siblings() -> FireResult<()>
{
    let x = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let one = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;

    // 1. Live sibling branch `c = a + x` where `a` is consumed via `b.backward()`.
    let a = x.mul(&x)?;
    let a_id = a.id();
    let b = a.sum_dims(&[], false)?;
    let b_id = b.id();
    let c = a.add(&x)?;
    b.backward()?;
    drop(b);
    drop(a);

    // 2. Deep 40-op consumed chain + partial `grad(&[&loss], &[&mid])` chain across an unconsumed bridge.
    let mut dead_ids: Vec<u64> = vec![b_id];
    for _ in 0..120 {
        let mut cur = x.add(&one)?;
        dead_ids.push(cur.id());
        for _ in 0..39 {
            cur = cur.add(&one)?;
            dead_ids.push(cur.id());
        }
        let loss = cur.sum_dims(&[], false)?;
        dead_ids.push(loss.id());
        loss.backward()?;
    }

    // Partial-graph `grad` stopping at `mid` (unconsumed upstream bridge above `x`).
    {
        let u1 = x.mul(&x)?;
        let mid = u1.add(&one)?;
        let h1 = mid.mul(&mid)?;
        let h2 = h1.add(&one)?;
        dead_ids.push(h1.id());
        dead_ids.push(h2.id());
        let g = crate::autograd::grad(&[&h2], &[&mid], None, false, false)?;
        assert!(g[0].is_some());
    }

    // Force cascading GC while `c` is still alive: all dead chains drain completely, while `a` stays tracked.
    let live_after_gc = crate::autograd::debug_force_consumed_gc_and_len();
    for id in &dead_ids {
        assert!(
            !crate::autograd::debug_consumed_tracker_has_id(*id),
            "Dead consumed node {id} leaked across cascading GC"
        );
    }
    assert!(
        crate::autograd::debug_consumed_tracker_has_id(a_id),
        "Consumed node `a` referenced by live sibling `c` must remain tracked"
    );
    assert!(crate::autograd::grad(&[&c], &[&x], None, false, false).is_err());

    // Dropping `c` releases the final reference to `a`; cascading GC removes `a` too.
    drop(c);
    let after_drop_c = crate::autograd::debug_force_consumed_gc_and_len();
    assert!(
        !crate::autograd::debug_consumed_tracker_has_id(a_id),
        "Consumed node `a` leaked after live sibling `c` was dropped"
    );
    // Other parallel unit tests share the process-global consumed tracker, so exact
    // monotonic equality `after_drop_c <= live_after_gc` is racy under parallel test runs.
    // Every dead node (`dead_ids`, >4,900 entries) and `a_id` was explicitly verified absent above,
    // and checking `< 512` confirms global tracker cardinality stays bounded far below `dead_ids.len()`.
    assert!(
        live_after_gc < 512 && after_drop_c < 512,
        "Unexpected consumed tracker size after GC: before={live_after_gc}, after={after_drop_c}"
    );
    Ok(())
}

#[test]
fn softcap15_cross_entropy_autograd_parity_cpu_and_mock_cuda() -> FireResult<()> {
    use fire_backend::{CrossEntropyOpts, ReductionMode};

    let _guard = MockCudaGuard::install(761)?;
    let raw_vals = [
        12.0f32, -8.5, 3.25, 19.0, -1.5, 0.75, // row 0
        -4.0, 22.0, 1.0, -11.0, 6.5, 2.0, // row 1 (ignored)
        0.5, -0.25, 7.0, -3.5, 14.0, -6.0, // row 2
        -2.0, 5.0, -9.0, 4.5, 1.25, 8.5, // row 3
    ];
    let tgt_vals = [3i64, -100, 4, 0];

    for (dev, dtypes) in [
        (Device::Cpu, vec![DType::F32, DType::F16, DType::BF16]),
        (Device::Cuda(761), vec![DType::F16, DType::BF16]),
    ] {
        let targets = Tensor::from_i64(&tgt_vals, &[4], dev)?;
        for dt in dtypes {
            let tol = match dt {
                DType::F32 => 1e-4,
                DType::F16 => 2e-2,
                DType::BF16 => 6e-2,
                _ => unreachable!(),
            };
            for &smooth in &[0.0f32, 0.1f32] {
                for &red in &[ReductionMode::Mean, ReductionMode::Sum, ReductionMode::None] {
                    let opts = CrossEntropyOpts {
                        ignore_index: -100,
                        label_smoothing: smooth,
                        reduction: red,
                    };
                    let x_fused = Tensor::from_f32(&raw_vals, &[4, 6], dev)?
                        .to_dtype(dt)?
                        .detach()
                        .with_requires_grad(true);
                    let x_ref = x_fused.detach().clone_tensor()?.with_requires_grad(true);

                    let loss_fused = x_fused.softcap15_cross_entropy(&targets, opts)?;
                    let cap = Tensor::full(&[1], 15.0, dev)?;
                    let capped_ref = x_ref.to_dtype(DType::F32)?.div(&cap)?.tanh()?.mul(&cap)?;
                    let loss_ref = capped_ref.cross_entropy_ext(&targets, opts)?;

                    assert_eq!(loss_fused.dtype(), DType::F32);
                    assert_close_slice(
                        &loss_fused.to_f32_vec()?,
                        &loss_ref.to_f32_vec()?,
                        1e-3,
                        "softcap15_ce fwd",
                    );

                    if red == ReductionMode::None {
                        let w = Tensor::from_f32(&[0.5, 1.25, -0.75, 2.0], &[4], dev)?;
                        loss_fused.mul(&w)?.sum_dims(&[], false)?.backward()?;
                        loss_ref.mul(&w)?.sum_dims(&[], false)?.backward()?;
                    } else {
                        loss_fused.backward()?;
                        loss_ref.backward()?;
                    }

                    let gf = x_fused.grad().expect("fused grad");
                    let gr = x_ref.grad().expect("ref grad");
                    assert_eq!(gf.dtype(), dt);
                    let gf_vec = gf.to_f32_vec()?;
                    assert!(gf_vec[6..12].iter().all(|&v| v == 0.0));
                    assert_close_slice(&gf_vec, &gr.to_f32_vec()?, tol, "softcap15_ce bwd");
                }
            }
        }
    }

    // Validation errors.
    let bad_opts = CrossEntropyOpts {
        ignore_index: -100,
        label_smoothing: 1.5,
        reduction: ReductionMode::Mean,
    };
    let x_ok = Tensor::zeros(&[2, 4], DType::F32, Device::Cpu)?;
    let t_ok = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
    assert!(matches!(
        x_ok.softcap15_cross_entropy(&t_ok, bad_opts),
        Err(FireError::InvalidArgument(_))
    ));
    let t_bad = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?;
    assert!(matches!(
        x_ok.softcap15_cross_entropy(&t_bad, CrossEntropyOpts::default()),
        Err(FireError::DTypeMismatch(_))
    ));
    Ok(())
}

#[test]
fn embedding_cast_preserves_fp32_master_grad_cpu_and_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(762)?;
    let (vocab, dim) = (8usize, 16usize);
    let idx_vals = [2i64, 5, 2, 0, 7, 5];

    for dev in [Device::Cpu, Device::Cuda(762)] {
        let idx = Tensor::from_i64(&idx_vals, &[2, 3], dev)?;
        let go_cpu = Tensor::deterministic_sin(&[2, 3, dim], 9.0, 0.5, Device::Cpu)?;
        let go = if dev == Device::Cpu {
            go_cpu
        } else {
            go_cpu.to_device(dev)?
        };
        let w_cpu = Tensor::deterministic_sin(&[vocab, dim], 3.0, 0.4, Device::Cpu)?;

        for (out_dt, tol) in [(DType::F16, 5e-3f32), (DType::BF16, 4e-2f32)] {
            let w_fused = (if dev == Device::Cpu {
                w_cpu.clone_tensor()?
            } else {
                w_cpu.to_device(dev)?
            })
            .detach()
            .with_requires_grad(true);
            let w_ref = w_fused.detach().clone_tensor()?.with_requires_grad(true);

            let y_fused = w_fused.embedding_cast(&idx, out_dt)?;
            let y_ref = w_ref.embedding(&idx)?.to_dtype(out_dt)?;
            assert_eq!(y_fused.dtype(), out_dt);
            assert_close_slice(
                &y_fused.to_f32_vec()?,
                &y_ref.to_f32_vec()?,
                tol,
                "embed_cast fwd",
            );

            let go_dt = go.to_dtype(out_dt)?;
            y_fused.backward_with_grad(go_dt.clone_tensor()?)?;
            y_ref.backward_with_grad(go_dt)?;

            let gw_fused = w_fused.grad().expect("fused weight grad");
            let gw_ref = w_ref.grad().expect("ref weight grad");
            assert_eq!(gw_fused.dtype(), DType::F32);
            assert_close_slice(
                &gw_fused.to_f32_vec()?,
                &gw_ref.to_f32_vec()?,
                tol,
                "embed_cast bwd",
            );
        }
    }
    Ok(())
}

#[test]
fn qkv_linear_fp32_grad_matches_three_separate_linears_and_partial_grads() -> FireResult<()> {
    let _guard = MockCudaGuard::install(763)?;
    let dev = Device::Cuda(763);
    let (b, t, d, dq, dk, dv) = (2usize, 3usize, 16usize, 12usize, 8usize, 8usize);

    let x_cpu = Tensor::deterministic_sin(&[b, t, d], 1.0, 0.5, Device::Cpu)?;
    let wq_cpu = Tensor::deterministic_sin(&[dq, d], 2.0, 0.4, Device::Cpu)?;
    let wk_cpu = Tensor::deterministic_sin(&[dk, d], 3.0, 0.4, Device::Cpu)?;
    let wv_cpu = Tensor::deterministic_sin(&[dv, d], 4.0, 0.4, Device::Cpu)?;
    let gq_cpu = Tensor::deterministic_sin(&[b, t, dq], 5.0, 0.3, Device::Cpu)?;
    let gk_cpu = Tensor::deterministic_sin(&[b, t, dk], 6.0, 0.3, Device::Cpu)?;
    let gv_cpu = Tensor::deterministic_sin(&[b, t, dv], 7.0, 0.3, Device::Cpu)?;

    // CPU rejects qkv_linear_fp32_grad cleanly.
    assert!(matches!(
        x_cpu
            .to_dtype(DType::F16)?
            .qkv_linear_fp32_grad(&wq_cpu, &wk_cpu, &wv_cpu),
        Err(FireError::DeviceMismatch(_))
    ));

    for (act_dt, tol) in [(DType::F16, 2e-2f32), (DType::BF16, 6e-2f32)] {
        let x1 = x_cpu
            .to_device(dev)?
            .to_dtype(act_dt)?
            .detach()
            .with_requires_grad(true);
        let wq1 = wq_cpu.to_device(dev)?.detach().with_requires_grad(true);
        let wk1 = wk_cpu.to_device(dev)?.detach().with_requires_grad(true);
        let wv1 = wv_cpu.to_device(dev)?.detach().with_requires_grad(true);

        let x2 = x1.detach().clone_tensor()?.with_requires_grad(true);
        let wq2 = wq1.detach().clone_tensor()?.with_requires_grad(true);
        let wk2 = wk1.detach().clone_tensor()?.with_requires_grad(true);
        let wv2 = wv1.detach().clone_tensor()?.with_requires_grad(true);

        let (q1, k1, v1) = x1.qkv_linear_fp32_grad(&wq1, &wk1, &wv1)?;
        let q2 = x2.linear_fp32_grad(&wq2, false)?;
        let k2 = x2.linear_fp32_grad(&wk2, false)?;
        let v2 = x2.linear_fp32_grad(&wv2, false)?;

        assert_eq!(
            (q1.dtype(), k1.dtype(), v1.dtype()),
            (act_dt, act_dt, act_dt)
        );
        assert_close_slice(&q1.to_f32_vec()?, &q2.to_f32_vec()?, tol, "qkv fwd q");
        assert_close_slice(&k1.to_f32_vec()?, &k2.to_f32_vec()?, tol, "qkv fwd k");
        assert_close_slice(&v1.to_f32_vec()?, &v2.to_f32_vec()?, tol, "qkv fwd v");

        let gq = gq_cpu.to_device(dev)?.to_dtype(act_dt)?;
        let gk = gk_cpu.to_device(dev)?.to_dtype(act_dt)?;
        let gv = gv_cpu.to_device(dev)?.to_dtype(act_dt)?;
        let loss1 = q1
            .mul(&gq)?
            .to_dtype(DType::F32)?
            .sum_dims(&[], false)?
            .add(&k1.mul(&gk)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
            .add(&v1.mul(&gv)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?;
        let loss2 = q2
            .mul(&gq)?
            .to_dtype(DType::F32)?
            .sum_dims(&[], false)?
            .add(&k2.mul(&gk)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
            .add(&v2.mul(&gv)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?;
        loss1.backward()?;
        loss2.backward()?;

        assert_eq!(x1.grad().as_ref().unwrap().dtype(), act_dt);
        assert_eq!(wq1.grad().as_ref().unwrap().dtype(), DType::F32);
        assert_eq!(wk1.grad().as_ref().unwrap().dtype(), DType::F32);
        assert_eq!(wv1.grad().as_ref().unwrap().dtype(), DType::F32);
        assert_close_slice(
            &x1.grad().unwrap().to_f32_vec()?,
            &x2.grad().unwrap().to_f32_vec()?,
            tol,
            "qkv dx",
        );
        assert_close_slice(
            &wq1.grad().unwrap().to_f32_vec()?,
            &wq2.grad().unwrap().to_f32_vec()?,
            tol,
            "qkv dwq",
        );
        assert_close_slice(
            &wk1.grad().unwrap().to_f32_vec()?,
            &wk2.grad().unwrap().to_f32_vec()?,
            tol,
            "qkv dwk",
        );
        assert_close_slice(
            &wv1.grad().unwrap().to_f32_vec()?,
            &wv2.grad().unwrap().to_f32_vec()?,
            tol,
            "qkv dwv",
        );
    }

    // Partial requires_grad + zero-grad branch (loss uses only Q and V; K branch is unused).
    let xp1 = x_cpu
        .to_device(dev)?
        .to_dtype(DType::F16)?
        .detach()
        .with_requires_grad(true);
    let wqp1 = wq_cpu.to_device(dev)?.detach().with_requires_grad(true);
    let wkp1 = wk_cpu.to_device(dev)?.detach(); // requires_grad = false
    let wvp1 = wv_cpu.to_device(dev)?.detach().with_requires_grad(true);
    let xp2 = xp1.detach().clone_tensor()?.with_requires_grad(true);
    let wqp2 = wqp1.detach().clone_tensor()?.with_requires_grad(true);
    let wvp2 = wvp1.detach().clone_tensor()?.with_requires_grad(true);

    let (qp1, _kp1, vp1) = xp1.qkv_linear_fp32_grad(&wqp1, &wkp1, &wvp1)?;
    let qp2 = xp2.linear_fp32_grad(&wqp2, false)?;
    let vp2 = xp2.linear_fp32_grad(&wvp2, false)?;

    let gq16 = gq_cpu.to_device(dev)?.to_dtype(DType::F16)?;
    let gv16 = gv_cpu.to_device(dev)?.to_dtype(DType::F16)?;
    qp1.mul(&gq16)?
        .to_dtype(DType::F32)?
        .sum_dims(&[], false)?
        .add(&vp1.mul(&gv16)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
        .backward()?;
    qp2.mul(&gq16)?
        .to_dtype(DType::F32)?
        .sum_dims(&[], false)?
        .add(&vp2.mul(&gv16)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
        .backward()?;

    assert!(wkp1.grad().is_none());
    assert_close_slice(
        &xp1.grad().unwrap().to_f32_vec()?,
        &xp2.grad().unwrap().to_f32_vec()?,
        2e-2,
        "partial dx",
    );
    assert_close_slice(
        &wqp1.grad().unwrap().to_f32_vec()?,
        &wqp2.grad().unwrap().to_f32_vec()?,
        2e-2,
        "partial dwq",
    );
    assert_close_slice(
        &wvp1.grad().unwrap().to_f32_vec()?,
        &wvp2.grad().unwrap().to_f32_vec()?,
        2e-2,
        "partial dwv",
    );
    Ok(())
}

#[test]
fn qk_rope_rms_norm_autograd_parity_gqa_and_conj_cpu_and_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(764)?;
    let (b, t, hq, hk, d) = (2usize, 3usize, 6usize, 2usize, 128usize);

    let q_cpu = Tensor::deterministic_sin(&[b, t, hq, d], 11.0, 0.5, Device::Cpu)?;
    let k_cpu = Tensor::deterministic_sin(&[b, t, hk, d], 17.0, 0.5, Device::Cpu)?;
    let cos_cpu = Tensor::deterministic_sin(&[1, t + 2, 1, d / 2], 23.0, 0.7, Device::Cpu)?;
    let sin_cpu = Tensor::deterministic_sin(&[1, t + 2, 1, d / 2], 29.0, 0.7, Device::Cpu)?;
    let gq_cpu = Tensor::deterministic_sin(&[b, t, hq, d], 31.0, 0.4, Device::Cpu)?;
    let gk_cpu = Tensor::deterministic_sin(&[b, t, hk, d], 37.0, 0.4, Device::Cpu)?;

    for (dev, dtypes) in [
        (Device::Cpu, vec![DType::F32, DType::F16]),
        (Device::Cuda(764), vec![DType::F32, DType::F16, DType::BF16]),
    ] {
        for dt in dtypes {
            let tol = match dt {
                DType::F32 => 1e-5,
                DType::F16 => 5e-3,
                DType::BF16 => 3e-2,
                _ => unreachable!(),
            };
            let cos = (if dev == Device::Cpu {
                cos_cpu.clone_tensor()?
            } else {
                cos_cpu.to_device(dev)?
            })
            .to_dtype(dt)?
            .narrow(1, 2, t)?;
            let sin = (if dev == Device::Cpu {
                sin_cpu.clone_tensor()?
            } else {
                sin_cpu.to_device(dev)?
            })
            .to_dtype(dt)?
            .narrow(1, 2, t)?;
            let gq = (if dev == Device::Cpu {
                gq_cpu.clone_tensor()?
            } else {
                gq_cpu.to_device(dev)?
            })
            .to_dtype(dt)?;
            let gk = (if dev == Device::Cpu {
                gk_cpu.clone_tensor()?
            } else {
                gk_cpu.to_device(dev)?
            })
            .to_dtype(dt)?;

            for conj in [false, true] {
                let q1 = (if dev == Device::Cpu {
                    q_cpu.clone_tensor()?
                } else {
                    q_cpu.to_device(dev)?
                })
                .to_dtype(dt)?
                .detach()
                .with_requires_grad(true);
                let k1 = (if dev == Device::Cpu {
                    k_cpu.clone_tensor()?
                } else {
                    k_cpu.to_device(dev)?
                })
                .to_dtype(dt)?
                .detach()
                .with_requires_grad(true);
                let q2 = q1.detach().clone_tensor()?.with_requires_grad(true);
                let k2 = k1.detach().clone_tensor()?.with_requires_grad(true);

                let (yq1, yk1) = q1.qk_rope_rms_norm(&k1, &cos, &sin, 1e-6, 1.15, 0.85, conj)?;
                let yq2 = q2.rope_rms_norm(&cos, &sin, 1e-6, 1.15, conj)?;
                let yk2 = k2.rope_rms_norm(&cos, &sin, 1e-6, 0.85, conj)?;

                assert_close_slice(&yq1.to_f32_vec()?, &yq2.to_f32_vec()?, tol, "qk_rope fwd q");
                assert_close_slice(&yk1.to_f32_vec()?, &yk2.to_f32_vec()?, tol, "qk_rope fwd k");

                yq1.mul(&gq)?
                    .to_dtype(DType::F32)?
                    .sum_dims(&[], false)?
                    .add(&yk1.mul(&gk)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
                    .backward()?;
                yq2.mul(&gq)?
                    .to_dtype(DType::F32)?
                    .sum_dims(&[], false)?
                    .add(&yk2.mul(&gk)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
                    .backward()?;

                assert_close_slice(
                    &q1.grad().unwrap().to_f32_vec()?,
                    &q2.grad().unwrap().to_f32_vec()?,
                    tol,
                    "qk_rope dq",
                );
                assert_close_slice(
                    &k1.grad().unwrap().to_f32_vec()?,
                    &k2.grad().unwrap().to_f32_vec()?,
                    tol,
                    "qk_rope dk",
                );
            }
        }
    }
    Ok(())
}

#[test]
fn fp8_quantize_and_scaled_mm_device_scales_cpu_mock_cuda_and_validation() -> FireResult<()> {
    let _guard = MockCudaGuard::install(765)?;
    let a_cpu = Tensor::deterministic_sin(&[4, 6], 5.0, 2.5, Device::Cpu)?;
    let w_cpu = Tensor::deterministic_sin(&[5, 6], 9.0, 2.0, Device::Cpu)?;
    let bias_cpu = Tensor::from_f32(&[0.25, -0.5, 0.75, 1.0, -0.25], &[5], Device::Cpu)?;

    for dev in [Device::Cpu, Device::Cuda(765)] {
        let a = if dev == Device::Cpu {
            a_cpu.clone_tensor()?
        } else {
            a_cpu.to_device(dev)?
        };
        let w = if dev == Device::Cpu {
            w_cpu.clone_tensor()?
        } else {
            w_cpu.to_device(dev)?
        };
        let bias = if dev == Device::Cpu {
            bias_cpu.clone_tensor()?
        } else {
            bias_cpu.to_device(dev)?
        };

        for fp8_dt in [DType::F8E4M3Fn, DType::F8E5M2] {
            let (aq, sa) = a.fp8_quantize(fp8_dt, false)?;
            let (bt_q, sb) = w.fp8_quantize(fp8_dt, true)?;
            assert_eq!(aq.dims(), &[4, 6]);
            assert_eq!(aq.dtype(), fp8_dt);
            assert_eq!(bt_q.dims(), &[6, 5]);
            assert_eq!(bt_q.dtype(), fp8_dt);
            assert_eq!(sa.dims(), &[1]);
            assert_eq!(sa.dtype(), DType::F32);

            let (wt_q, sb2) = w.t()?.fp8_quantize(fp8_dt, false)?;
            assert_eq!(bt_q.to_f32_vec()?, wt_q.to_f32_vec()?);
            assert_eq!(sb.to_f32_vec()?, sb2.to_f32_vec()?);

            let out_dev =
                aq.scaled_mm_device_scales(&bt_q, &sa, &sb, Some(&bias), DType::F32, false)?;
            let out_host = Tensor::scaled_mm(
                &aq,
                &bt_q,
                sa.item_f32()?,
                sb.item_f32()?,
                Some(&bias),
                DType::F32,
                false,
            )?;
            assert_close_slice(
                &out_dev.to_f32_vec()?,
                &out_host.to_f32_vec()?,
                1e-4,
                "scaled_mm_dev",
            );
        }
    }

    // Shape and dtype validation errors.
    let v1d = Tensor::ones(&[6], DType::F32, Device::Cpu)?;
    assert!(matches!(
        v1d.fp8_quantize(DType::F8E4M3Fn, true),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        a_cpu.fp8_quantize(DType::F16, false),
        Err(FireError::DTypeMismatch(_))
    ));

    let (aq, sa) = a_cpu.fp8_quantize(DType::F8E4M3Fn, false)?;
    let (bq, sb) = w_cpu.fp8_quantize(DType::F8E4M3Fn, true)?;
    let bad_scale_shape = Tensor::ones(&[2], DType::F32, Device::Cpu)?;
    let bad_scale_dt = Tensor::ones(&[1], DType::F16, Device::Cpu)?;
    let bad_bias = Tensor::ones(&[9], DType::F32, Device::Cpu)?;
    assert!(matches!(
        aq.scaled_mm_device_scales(&bq, &bad_scale_shape, &sb, None, DType::F32, false),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        aq.scaled_mm_device_scales(&bq, &bad_scale_dt, &sb, None, DType::F32, false),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        aq.scaled_mm_device_scales(&bq, &sa, &sb, Some(&bad_bias), DType::F32, false),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        aq.scaled_mm_device_scales(&bq, &sa, &sb, None, DType::I32, false),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        a_cpu.scaled_mm_device_scales(&bq, &sa, &sb, None, DType::F32, false),
        Err(FireError::DTypeMismatch(_))
    ));
    Ok(())
}
