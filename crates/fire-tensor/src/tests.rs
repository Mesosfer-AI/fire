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
