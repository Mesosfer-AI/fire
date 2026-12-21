use fire_types::{DType, Device, FireError, FireResult};

use crate::{no_grad, Tensor};

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "mismatch at {i}: actual={a}, expected={e}"
        );
    }
}

fn weighted_loss(t: &Tensor) -> FireResult<Tensor> {
    let w: Vec<f32> = (0..t.numel())
        .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
        .collect();
    let wt = Tensor::from_f32(&w, t.dims(), t.device())?;
    t.mul(&wt)?.sum_dims(&[], false)
}

#[test]
fn scatter_and_scatter_scalar_forward_backward_and_oob() -> FireResult<()> {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let idx = Tensor::from_i32(&[2, 0, 1, 2], &[2, 2], Device::Cpu)?;
    let src =
        Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);

    let y = x.scatter(1, &idx, &src)?;
    assert_eq!(y.to_f32_vec()?, vec![20.0, 2.0, 10.0, 4.0, 30.0, 40.0]);
    let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
    y.mul(&w)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        &x.grad().unwrap().to_f32_vec()?,
        &[0.0, 2.0, 0.0, 4.0, 0.0, 0.0],
        1e-5,
    );
    assert_close(
        &src.grad().unwrap().to_f32_vec()?,
        &[3.0, 1.0, 5.0, 6.0],
        1e-5,
    );

    let x2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let y2 = x2.scatter_scalar(1, &idx, -5.0)?;
    assert_eq!(y2.to_f32_vec()?, vec![-5.0, 2.0, -5.0, 4.0, -5.0, -5.0]);
    y2.mul(&w)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        &x2.grad().unwrap().to_f32_vec()?,
        &[0.0, 2.0, 0.0, 4.0, 0.0, 0.0],
        1e-5,
    );

    let bad_idx = Tensor::from_i32(&[0, 5], &[2, 1], Device::Cpu)?;
    let bad_src = Tensor::from_f32(&[1.0, 2.0], &[2, 1], Device::Cpu)?;
    assert!(matches!(
        x.scatter(1, &bad_idx, &bad_src),
        Err(FireError::OutOfBounds(_))
    ));
    Ok(())
}

#[test]
fn take_along_dim_negative_and_broadcast_backward() -> FireResult<()> {
    // Broadcast along non-dim axis 0 ([1, 4] x [2, 3]) with negative indices and duplicates.
    let x =
        Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[1, 4], Device::Cpu)?.with_requires_grad(true);
    let idx = Tensor::from_i32(&[-1, 0, -1, 1, 2, -4], &[2, 3], Device::Cpu)?;
    let y = x.take_along_dim(&idx, 1)?;
    assert_eq!(y.dims(), &[2, 3]);
    assert_eq!(y.to_f32_vec()?, vec![40.0, 10.0, 40.0, 20.0, 30.0, 10.0]);
    let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
    y.mul(&w)?.sum_dims(&[], false)?.backward()?;
    // col 0 gets w[0,1]+w[1,2] = 2+6 = 8; col 1 gets 4; col 2 gets 5; col 3 gets 1+3 = 4
    assert_close(
        &x.grad().unwrap().to_f32_vec()?,
        &[8.0, 4.0, 5.0, 4.0],
        1e-5,
    );
    Ok(())
}

#[test]
fn index_add_copy_fill_forward_and_backward() -> FireResult<()> {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let idx = Tensor::from_i32(&[0, 2, 0], &[3], Device::Cpu)?;
    let src = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let y = x.index_add(0, &idx, &src, 0.5)?;
    assert_close(&y.to_f32_vec()?, &[31.0, 42.0, 3.0, 4.0, 20.0, 26.0], 1e-5);
    let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?;
    y.mul(&w)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        &x.grad().unwrap().to_f32_vec()?,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        1e-5,
    );
    assert_close(
        &src.grad().unwrap().to_f32_vec()?,
        &[0.5, 1.0, 2.5, 3.0, 0.5, 1.0],
        1e-5,
    );

    let x_c = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let idx_c = Tensor::from_i32(&[2, 0], &[2], Device::Cpu)?;
    let src_c =
        Tensor::from_f32(&[7.0, 8.0, 9.0, 10.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let y_c = x_c.index_copy(0, &idx_c, &src_c)?;
    assert_close(&y_c.to_f32_vec()?, &[9.0, 10.0, 3.0, 4.0, 7.0, 8.0], 1e-5);
    y_c.mul(&w)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        &x_c.grad().unwrap().to_f32_vec()?,
        &[0.0, 0.0, 3.0, 4.0, 0.0, 0.0],
        1e-5,
    );
    assert_close(
        &src_c.grad().unwrap().to_f32_vec()?,
        &[5.0, 6.0, 1.0, 2.0],
        1e-5,
    );

    let x_f = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let y_f = x_f.index_fill(0, &idx_c, -2.5)?;
    assert_close(
        &y_f.to_f32_vec()?,
        &[-2.5, -2.5, 3.0, 4.0, -2.5, -2.5],
        1e-5,
    );
    y_f.mul(&w)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        &x_f.grad().unwrap().to_f32_vec()?,
        &[0.0, 0.0, 3.0, 4.0, 0.0, 0.0],
        1e-5,
    );
    Ok(())
}

#[test]
fn adv_index_and_adv_index_put_bcast_duplicates_and_oob() -> FireResult<()> {
    let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let x = Tensor::from_f32(&data, &[3, 4, 2], Device::Cpu)?.with_requires_grad(true);
    let i0 = Tensor::from_i32(&[0, 2], &[2, 1], Device::Cpu)?;
    let i1 = Tensor::from_i32(&[1, 3, -1], &[1, 3], Device::Cpu)?;
    let y = x.adv_index(&[i0.clone(), i1.clone()])?;
    assert_eq!(y.dims(), &[2, 3, 2]);
    // (0,1)->[2,3], (0,3)->[6,7], (0,3)->[6,7], (2,1)->[18,19], (2,3)->[22,23], (2,3)->[22,23]
    assert_eq!(
        y.to_f32_vec()?,
        vec![2.0, 3.0, 6.0, 7.0, 6.0, 7.0, 18.0, 19.0, 22.0, 23.0, 22.0, 23.0]
    );
    y.sum_dims(&[], false)?.backward()?;
    let gx = x.grad().unwrap().to_f32_vec()?;
    // (0,1) hit once, (0,3) hit twice, (2,1) hit once, (2,3) hit twice
    assert_close(&gx[2..4], &[1.0, 1.0], 1e-5);
    assert_close(&gx[6..8], &[2.0, 2.0], 1e-5);
    assert_close(&gx[18..20], &[1.0, 1.0], 1e-5);
    assert_close(&gx[22..24], &[2.0, 2.0], 1e-5);

    // adv_index_put accumulate=true and accumulate=false with broadcast values
    let x_p = Tensor::zeros(&[3, 4], DType::F32, Device::Cpu)?.with_requires_grad(true);
    let pi0 = Tensor::from_i32(&[0, 2, 0, 1], &[4], Device::Cpu)?;
    let pi1 = Tensor::from_i32(&[1, 3, 1, 0], &[4], Device::Cpu)?;
    let vals =
        Tensor::from_f32(&[0.5, -1.0, 0.25, 2.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let out_acc = x_p.adv_index_put(&[pi0.clone(), pi1.clone()], &vals, true)?;
    let expected_acc = vec![
        0.0, 0.75, 0.0, 0.0, // row 0: (0,1) = 0.5 + 0.25
        2.0, 0.0, 0.0, 0.0, // row 1: (1,0) = 2.0
        0.0, 0.0, 0.0, -1.0, // row 2: (2,3) = -1.0
    ];
    assert_close(&out_acc.to_f32_vec()?, &expected_acc, 1e-5);
    weighted_loss(&out_acc)?.backward()?;
    assert!(x_p.grad().is_some());
    assert!(vals.grad().is_some());

    let x_ow = Tensor::ones(&[3, 4], DType::F32, Device::Cpu)?.with_requires_grad(true);
    let scalar_v = Tensor::from_f32(&[5.0], &[], Device::Cpu)?.with_requires_grad(true);
    let out_ow = x_ow.adv_index_put(&[pi0.clone(), pi1.clone()], &scalar_v, false)?;
    let ow_vec = out_ow.to_f32_vec()?;
    assert_eq!(ow_vec[1], 5.0);
    assert_eq!(ow_vec[4], 5.0);
    assert_eq!(ow_vec[11], 5.0);
    assert_eq!(ow_vec[0], 1.0);
    out_ow.sum_dims(&[], false)?.backward()?;
    let gx_ow = x_ow.grad().unwrap().to_f32_vec()?;
    assert_eq!(gx_ow[1], 0.0);
    assert_eq!(gx_ow[4], 0.0);
    assert_eq!(gx_ow[11], 0.0);
    assert_eq!(gx_ow[0], 1.0);
    // grad_values reduces [1, 1, 1, 1] -> scalar 4.0
    assert_close(&scalar_v.grad().unwrap().to_f32_vec()?, &[4.0], 1e-5);

    // OOB error check
    let oob = Tensor::from_i32(&[0, 3], &[2], Device::Cpu)?;
    assert!(matches!(
        x.adv_index(&[oob]),
        Err(FireError::OutOfBounds(_))
    ));
    Ok(())
}

#[test]
fn inplace_variants_leaf_guard_and_version_bump() -> FireResult<()> {
    let leaf =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let idx = Tensor::from_i32(&[0, 1], &[2, 1], Device::Cpu)?;
    let src = Tensor::from_f32(&[9.0, 8.0], &[2, 1], Device::Cpu)?;
    let end = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu)?;

    // Leaf-with-grad guard rejects in-place mutation when grad is enabled
    assert!(matches!(
        leaf.scatter_(1, &idx, &src),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        leaf.scatter_scalar_(1, &idx, 0.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        leaf.scatter_add_(1, &idx, &src),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        leaf.lerp_scalar_(&end, 0.5),
        Err(FireError::InvalidArgument(_))
    ));

    // Inside no_grad, in-place mutation succeeds and bumps storage version
    let v0 = leaf.storage_version();
    no_grad(|| leaf.lerp_scalar_(&end, 0.5))?;
    assert_eq!(leaf.storage_version(), v0 + 1);
    assert_close(&leaf.to_f32_vec()?, &[3.0, 4.0, 5.0, 6.0], 1e-5);

    let t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let idx1 = Tensor::from_i32(&[1], &[1], Device::Cpu)?;
    let row = Tensor::from_f32(&[10.0, 20.0], &[1, 2], Device::Cpu)?;
    t.index_add_(0, &idx1, &row, 0.5)?;
    assert_close(&t.to_f32_vec()?, &[1.0, 2.0, 8.0, 14.0], 1e-5);
    t.index_copy_(0, &idx1, &row)?;
    assert_close(&t.to_f32_vec()?, &[1.0, 2.0, 10.0, 20.0], 1e-5);
    t.index_fill_(0, &idx1, -1.0)?;
    assert_close(&t.to_f32_vec()?, &[1.0, 2.0, -1.0, -1.0], 1e-5);

    let a0 = Tensor::from_i32(&[0, 1], &[2], Device::Cpu)?;
    let a1 = Tensor::from_i32(&[1, 0], &[2], Device::Cpu)?;
    let av = Tensor::from_f32(&[100.0, 200.0], &[2], Device::Cpu)?;
    t.adv_index_put_(&[a0, a1], &av, false)?;
    assert_close(&t.to_f32_vec()?, &[1.0, 100.0, 200.0, -1.0], 1e-5);

    let w = Tensor::from_f32(&[0.5, 0.25, 0.5, 0.0], &[2, 2], Device::Cpu)?;
    let target = Tensor::from_f32(&[11.0, 104.0, 210.0, 99.0], &[2, 2], Device::Cpu)?;
    t.lerp_tensor_(&target, &w)?;
    assert_close(&t.to_f32_vec()?, &[6.0, 101.0, 205.0, -1.0], 1e-5);
    Ok(())
}

#[test]
fn igpu_zero_fallback_scatter_index_and_inplace() -> FireResult<()> {
    if !fire_backend::igpu_is_available() {
        return Ok(());
    }
    let dev = Device::Igpu;
    let x =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?.with_requires_grad(true);
    let idx = Tensor::from_i32(&[2, 0, 1, 2], &[2, 2], dev)?;
    let src = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], dev)?.with_requires_grad(true);
    let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?;

    let fb_before = fire_backend::execution_stats().cpu_fallback_ops;
    let y = x.scatter(1, &idx, &src)?;
    y.mul(&w)?.sum_dims(&[], false)?.backward()?;

    let x2 =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?.with_requires_grad(true);
    let s2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dev)?.with_requires_grad(true);
    let y2 = x2.scatter_add(1, &idx, &s2)?;
    y2.mul(&w)?.sum_dims(&[], false)?.backward()?;

    let idx1 = Tensor::from_i32(&[0, 1, 0], &[3], dev)?;
    let src1 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[3, 3], dev)?
        .with_requires_grad(true);
    let x3 = Tensor::ones(&[2, 3], DType::F32, dev)?.with_requires_grad(true);
    let y3 = x3.index_add(0, &idx1, &src1, 0.5)?;
    y3.mul(&w)?.sum_dims(&[], false)?.backward()?;

    let t = Tensor::ones(&[2, 3], DType::F32, dev)?;
    t.scatter_(1, &idx, &src)?;
    t.scatter_add_(1, &idx, &src)?;
    t.index_add_(0, &idx1, &src1, 0.5)?;
    t.index_fill_(0, &idx1, 2.0)?;
    let end = Tensor::full(&[2, 3], 6.0, dev)?;
    t.lerp_scalar_(&end, 0.5)?;

    let fb_after = fire_backend::execution_stats().cpu_fallback_ops;
    assert_eq!(
        fb_after - fb_before,
        0,
        "expected zero iGPU host fallbacks for scatter/index/inplace ops"
    );
    assert_close(&t.to_f32_vec()?, &[4.0; 6], 1e-4);
    Ok(())
}

#[test]
fn inplace_rejects_leaf_view_non_leaf_and_inference_tensor() -> FireResult<()> {
    use crate::autograd::inference_mode;

    let leaf =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let leaf_view = leaf.narrow(0, 0, 1)?;
    let non_leaf = leaf.mul(&leaf)?;
    let end_view = Tensor::ones(&[1, 2], DType::F32, Device::Cpu)?;
    let end_full = Tensor::ones(&[2, 2], DType::F32, Device::Cpu)?;
    let idx_view = Tensor::from_i32(&[0], &[1, 1], Device::Cpu)?;
    let idx_full = Tensor::from_i32(&[0, 1], &[2, 1], Device::Cpu)?;

    // Leaf-view and non-leaf tensors requiring grad must be rejected while grad is enabled.
    assert!(matches!(
        leaf_view.lerp_scalar_(&end_view, 0.5),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        leaf_view.scatter_scalar_(1, &idx_view, 0.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        non_leaf.lerp_scalar_(&end_full, 0.5),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        non_leaf.scatter_scalar_(1, &idx_full, 0.0),
        Err(FireError::InvalidArgument(_))
    ));

    // Inference tensor mutated outside inference_mode must be rejected.
    let inf_t = inference_mode(|| Tensor::ones(&[2, 2], DType::F32, Device::Cpu))?;
    assert!(matches!(
        inf_t.lerp_scalar_(&end_full, 0.5),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn empty_index_scatter_backward_and_shape_validation() -> FireResult<()> {
    use crate::autograd::grad_ext;

    // 1. Valid empty index [2, 0] on dst [2, 3], src [2, 2]: backward returns exact zeros for src.
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let src =
        Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let empty_idx = Tensor::zeros(&[2, 0], DType::I32, Device::Cpu)?;

    let y = x.scatter(1, &empty_idx, &src)?;
    y.sum_dims(&[], false)?.backward()?;
    assert_close(&x.grad().expect("gx").to_f32_vec()?, &[1.0; 6], 1e-5);
    assert_close(&src.grad().expect("gsrc").to_f32_vec()?, &[0.0; 4], 1e-5);

    let x2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let src2 =
        Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let y2 = x2.scatter_add(1, &empty_idx, &src2)?;
    y2.sum_dims(&[], false)?.backward()?;
    assert_close(&x2.grad().expect("gx2").to_f32_vec()?, &[1.0; 6], 1e-5);
    assert_close(&src2.grad().expect("gsrc2").to_f32_vec()?, &[0.0; 4], 1e-5);

    let x3 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let y3 = x3.scatter_scalar(1, &empty_idx, 9.0)?;
    y3.sum_dims(&[], false)?.backward()?;
    assert_close(&x3.grad().expect("gx3").to_f32_vec()?, &[1.0; 6], 1e-5);

    // 2. Empty index with invalid non-dim size [0, 5] vs dst [2, 3] (dim=0) rejected consistently.
    let bad_empty_idx = Tensor::zeros(&[0, 5], DType::I32, Device::Cpu)?;
    assert!(matches!(
        x.scatter(0, &bad_empty_idx, &src),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        x.scatter_scalar(0, &bad_empty_idx, 0.0),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        x.scatter_add(0, &bad_empty_idx, &src),
        Err(FireError::ShapeMismatch(_))
    ));

    // 3. `pad_prefix_zeros` via native `pad` preserves `create_graph = true` when src > idx.
    let x4 = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu)?.with_requires_grad(true);
    let src4 =
        Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let idx4 = Tensor::from_i32(&[1], &[1, 1], Device::Cpu)?;
    // y4[0, 1] = src4[0, 0]^2 => d/d(src4)[0, 0] = 2*src4[0, 0] (padded into [2, 2])
    let y4 = x4.scatter_add(1, &idx4, &src4.mul(&src4)?)?;
    let g1 = grad_ext(
        &[y4.sum_dims(&[], false)?],
        std::slice::from_ref(&src4),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("g1");
    assert!(g1.requires_grad());
    assert_close(&g1.to_f32_vec()?, &[4.0, 0.0, 0.0, 0.0], 1e-5);
    let g2 = grad_ext(
        &[g1.sum_dims(&[], false)?],
        &[src4],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("g2");
    assert_close(&g2.to_f32_vec()?, &[2.0, 0.0, 0.0, 0.0], 1e-5);
    Ok(())
}
