use fire_types::{DType, Device, FireError, FireResult};

use super::{assert_close_slice, linear_ref, MockCudaGuard};
use crate::Tensor;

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

#[test]
fn mock_cuda_v020b7_utility_ops_and_int_inplace_end_to_end() -> FireResult<()> {
    let ord = 950usize;
    let _guard = super::MockCudaGuard::install(ord)?;
    let dev = Device::Cuda(ord);

    let cb = fire_backend::execution_stats().cuda_ops;

    // 1. max_all / min_all / max_dim / min_dim (+ backward & integer dtypes)
    let x =
        Tensor::from_f32(&[1.0, 5.0, 2.0, 4.0, -3.0, 5.0], &[2, 3], dev)?.with_requires_grad(true);
    let mx_all = x.max_all()?;
    let mn_all = x.min_all()?;
    assert_eq!(mx_all.dims(), &[] as &[usize]);
    assert_eq!(mn_all.dims(), &[] as &[usize]);
    assert_eq!(mx_all.to_f32_vec()?, vec![5.0]);
    assert_eq!(mn_all.to_f32_vec()?, vec![-3.0]);
    mx_all.backward()?;
    let gx = x.grad().expect("max_all grad").to_f32_vec()?;
    assert_eq!(gx, vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);

    let xi = Tensor::from_i32(&[7, -2, 9, 4], &[2, 2], dev)?;
    assert_eq!(xi.max_all()?.to_i32_vec()?, vec![9]);
    assert_eq!(xi.min_all()?.to_i32_vec()?, vec![-2]);
    let (mn_v, mn_i) = xi.min_dim(1, false)?;
    assert_eq!(mn_v.to_i32_vec()?, vec![-2, 4]);
    assert_eq!(mn_i.to_i64_vec()?, vec![1, 1]);
    let (mx_v, mx_i) = xi.max_dim_with_indices(1, false)?;
    assert_eq!(mx_v.to_i32_vec()?, vec![7, 9]);
    assert_eq!(mx_i.to_i64_vec()?, vec![0, 0]);

    // 2. isin (exact i64 > 2^53)
    let big = (1i64 << 55) + 3;
    let elems = Tensor::from_i64(&[big, big + 1, 7], &[3], dev)?;
    let test_e = Tensor::from_i64(&[big, 7], &[2], dev)?;
    assert_eq!(
        elems.isin(&test_e, false, false)?.to_bool_vec()?,
        vec![true, false, true]
    );

    // 3. cumsum (+ backward & cumsum_)
    let c_in = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dev)?.with_requires_grad(true);
    let c_out = c_in.cumsum(1)?;
    assert_eq!(c_out.to_f32_vec()?, vec![1.0, 3.0, 3.0, 7.0]);
    c_out.sum_dims(&[], false)?.backward()?;
    assert_eq!(
        c_in.grad().expect("cumsum grad").to_f32_vec()?,
        vec![2.0, 1.0, 2.0, 1.0]
    );
    let ci = Tensor::from_i32(&[1, 2, 3], &[3], dev)?;
    ci.cumsum_(0)?;
    assert_eq!(ci.to_i32_vec()?, vec![1, 3, 6]);

    // 4. tril / triu (+ tril_ / triu_ & backward)
    let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dev)?.with_requires_grad(true);
    let ml = m.tril(0)?;
    assert_eq!(ml.to_f32_vec()?, vec![1.0, 0.0, 3.0, 4.0]);
    ml.sum_dims(&[], false)?.backward()?;
    assert_eq!(
        m.grad().expect("tril grad").to_f32_vec()?,
        vec![1.0, 0.0, 1.0, 1.0]
    );
    let mu = Tensor::from_i32(&[1, 2, 3, 4], &[2, 2], dev)?;
    mu.triu_(0)?;
    assert_eq!(mu.to_i32_vec()?, vec![1, 2, 0, 4]);

    // 5. any / all / any_tensor / all_tensor / any_dim / all_dim
    let f = Tensor::from_f32(&[-0.0, 0.0, 0.0, 2.0], &[2, 2], dev)?;
    assert!(f.any()?);
    assert!(!f.all()?);
    assert_eq!(f.any_tensor()?.to_bool_vec()?, vec![true]);
    assert_eq!(f.all_tensor()?.to_bool_vec()?, vec![false]);
    assert_eq!(f.any_dim(1, false)?.to_bool_vec()?, vec![false, true]);
    assert_eq!(f.all_dim(1, false)?.to_bool_vec()?, vec![false, false]);

    // 6. index_fill & index_fill_ (+ backward)
    let src = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dev)?.with_requires_grad(true);
    let idx = Tensor::from_i32(&[-1], &[1], dev)?;
    let filled = src.index_fill(1, &idx, 9.0)?;
    assert_eq!(filled.to_f32_vec()?, vec![1.0, 9.0, 3.0, 9.0]);
    filled.sum_dims(&[], false)?.backward()?;
    assert_eq!(
        src.grad().expect("index_fill grad").to_f32_vec()?,
        vec![1.0, 0.0, 1.0, 0.0]
    );
    let dst_ip = Tensor::from_i32(&[1, 2, 3, 4], &[2, 2], dev)?;
    dst_ip.index_fill_(0, &idx, -7.0)?;
    assert_eq!(dst_ip.to_i32_vec()?, vec![1, 2, -7, -7]);

    // 7. i32 & exact i64 (> 2^53) scalar in-place add_/sub_/mul_ + 9-D dense tensor
    let seqlens = Tensor::from_i32(&[4, 8], &[2], dev)?;
    seqlens.add_scalar_i64_(3)?;
    assert_eq!(seqlens.to_i32_vec()?, vec![7, 11]);
    let big_t = Tensor::from_i64(&[1i64 << 55], &[1], dev)?;
    big_t.add_scalar_i64_(1)?;
    assert_eq!(big_t.to_i64_vec()?, vec![(1i64 << 55) + 1]);
    big_t.sub_scalar_i64_(1)?;
    assert_eq!(big_t.to_i64_vec()?, vec![1i64 << 55]);
    let t9d = Tensor::from_i32(&[1, 2], &[1, 1, 1, 1, 1, 1, 1, 1, 2], dev)?;
    t9d.add_scalar_i64_(5)?;
    let step_0d = Tensor::from_i32(&[3], &[], dev)?;
    t9d.add_(&step_0d, 2.0)?;
    assert_eq!(t9d.to_i32_vec()?, vec![12, 13]);

    // 8. cross_entropy (fwd + bwd) with I64 targets uses native CUDA run_cross_entropy_ext
    let ce_logits_cpu = Tensor::from_f32(&[1.0, 2.0, 0.5, -1.0, 0.25, 1.5], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let ce_targets_cpu = Tensor::from_i64(&[1, 2], &[2], Device::Cpu)?;
    let ce_loss_cpu = ce_logits_cpu.cross_entropy(&ce_targets_cpu)?;
    ce_loss_cpu.backward()?;
    let ce_logits_cuda =
        Tensor::from_f32(&[1.0, 2.0, 0.5, -1.0, 0.25, 1.5], &[2, 3], dev)?.with_requires_grad(true);
    let ce_targets_cuda = Tensor::from_i64(&[1, 2], &[2], dev)?;
    let ce_fb_before = fire_backend::execution_stats().cpu_fallback_ops;
    let ce_cuda_before = fire_backend::execution_stats().cuda_ops;
    let ce_loss_cuda = ce_logits_cuda.cross_entropy(&ce_targets_cuda)?;
    ce_loss_cuda.backward()?;
    assert_eq!(
        fire_backend::execution_stats().cpu_fallback_ops,
        ce_fb_before,
        "cross_entropy with I64 targets must not trigger CPU fallback on CUDA"
    );
    assert!(
        fire_backend::execution_stats().cuda_ops >= ce_cuda_before + 2,
        "cross_entropy fwd+bwd with I64 targets must execute native CUDA ops"
    );
    assert!((ce_loss_cuda.to_f32_vec()?[0] - ce_loss_cpu.to_f32_vec()?[0]).abs() < 1e-5);
    for (g_cu, g_cpu) in ce_logits_cuda
        .grad()
        .expect("ce cuda grad")
        .to_f32_vec()?
        .iter()
        .zip(ce_logits_cpu.grad().expect("ce cpu grad").to_f32_vec()?)
    {
        assert!((g_cu - g_cpu).abs() < 1e-5);
    }

    let ca = fire_backend::execution_stats().cuda_ops;
    assert!(
        ca > cb + 15,
        "expected native CUDA ops recorded, delta={}",
        ca - cb
    );
    Ok(())
}
