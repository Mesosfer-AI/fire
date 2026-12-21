use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::autograd::{inference_mode, no_grad};
use crate::tensor::Tensor;

fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

#[test]
fn inplace_binary_scalar_clamp_and_chaining() -> FireResult<()> {
    let x = Tensor::from_f32(&[1.0, -2.0, 3.0, 0.5, 4.0, -1.5], &[2, 3], Device::Cpu)?;
    let y = Tensor::from_f32(&[0.4, -0.6, 0.8], &[1, 3], Device::Cpu)?;
    let v0 = x.storage_version();
    x.add_(&y, 2.5)?;
    assert_eq!(x.storage_version(), v0 + 1);
    assert_close(
        "add_",
        &x.to_f32_vec()?,
        &[2.0, -3.5, 5.0, 1.5, 2.5, 0.5],
        1e-5,
    );

    x.sub_scalar_(0.5)?.mul_scalar_(2.0)?.div_scalar_(2.0)?;
    assert_eq!(x.storage_version(), v0 + 4);
    assert_close(
        "chained_scalar",
        &x.to_f32_vec()?,
        &[1.5, -4.0, 4.5, 1.0, 2.0, 0.0],
        1e-5,
    );

    x.clamp_(Some(-1.0), Some(2.0))?;
    assert_close(
        "clamp_",
        &x.to_f32_vec()?,
        &[1.5, -1.0, 2.0, 1.0, 2.0, 0.0],
        1e-5,
    );
    x.clamp_min_(0.5)?.clamp_max_(1.5)?;
    assert_close(
        "clamp_min_max_",
        &x.to_f32_vec()?,
        &[1.5, 0.5, 1.5, 1.0, 1.5, 0.5],
        1e-5,
    );

    // Broadcast expansion must fail with ShapeMismatch without bumping version.
    let small = Tensor::from_f32(&[1.0, 2.0], &[2, 1], Device::Cpu)?;
    let big = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
    let sv = small.storage_version();
    assert!(matches!(
        small.add_(&big, 1.0),
        Err(FireError::ShapeMismatch(_))
    ));
    assert_eq!(small.storage_version(), sv);
    Ok(())
}

#[test]
fn inplace_leaf_non_leaf_no_grad_and_strided_views() -> FireResult<()> {
    let leaf = Tensor::from_f32(&[1.0, -0.5, 2.0], &[3], Device::Cpu)?.with_requires_grad(true);
    assert!(matches!(
        leaf.add_scalar_(1.0),
        Err(FireError::InvalidArgument(_))
    ));

    // Leaf view also rejected while grad is enabled.
    let leaf_view = leaf.narrow(0, 0, 2)?;
    assert!(matches!(
        leaf_view.add_scalar_(1.0),
        Err(FireError::InvalidArgument(_))
    ));

    // Non-leaf mutation succeeds and bumps version by exactly 1.
    let two = Tensor::full(&[1], 2.0, Device::Cpu)?;
    let y = leaf.mul(&two)?;
    let v0 = y.storage_version();
    y.add_scalar_(1.5)?;
    assert_eq!(y.storage_version(), v0 + 1);
    assert_close("non_leaf", &y.to_f32_vec()?, &[3.5, 0.5, 5.5], 1e-5);

    // Leaf mutation under no_grad succeeds and bumps version by 1.
    let lv0 = leaf.storage_version();
    no_grad(|| leaf.add_scalar_(-0.75))?;
    assert_eq!(leaf.storage_version(), lv0 + 1);
    assert_close("no_grad", &leaf.to_f32_vec()?, &[0.25, -1.25, 1.25], 1e-5);

    // Strided view mutation updates base storage cleanly.
    let base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let transposed = base.t()?;
    let col_add = Tensor::from_f32(&[10.0, 20.0], &[1, 2], Device::Cpu)?;
    transposed.add_(&col_add, 1.0)?;
    assert_close(
        "strided_base",
        &base.to_f32_vec()?,
        &[11.0, 12.0, 23.0, 24.0],
        1e-5,
    );

    // detach_ mutates binding in place while sharing storage.
    let mut tracked = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let sid = tracked.storage_id();
    tracked.detach_();
    assert!(!tracked.requires_grad());
    assert_eq!(tracked.storage_id(), sid);
    tracked.mul_scalar_(3.0)?;
    assert_close("detached_mul", &tracked.to_f32_vec()?, &[3.0, 6.0], 1e-5);
    Ok(())
}

#[test]
fn inplace_unary_fused_index_put_and_stochastic() -> FireResult<()> {
    // Unary spot checks across smooth, rounding, inverse hyperbolic, and sign.
    let u = Tensor::from_f32(&[-1.5, 0.5, 2.0], &[3], Device::Cpu)?;
    u.abs_()?.square_()?.sqrt_()?.neg_()?.sign_()?;
    assert_close("unary_chain", &u.to_f32_vec()?, &[-1.0, -1.0, -1.0], 1e-5);

    let hyp = Tensor::from_f32(&[0.5, 1.2], &[2], Device::Cpu)?;
    hyp.sinh_()?.asinh_()?;
    assert_close("sinh_asinh", &hyp.to_f32_vec()?, &[0.5, 1.2], 1e-4);

    let hyp2 = Tensor::from_f32(&[1.5, 2.5], &[2], Device::Cpu)?;
    hyp2.acosh_()?.cosh_()?;
    assert_close("acosh_cosh", &hyp2.to_f32_vec()?, &[1.5, 2.5], 1e-4);

    let hyp3 = Tensor::from_f32(&[-0.4, 0.4], &[2], Device::Cpu)?;
    hyp3.atanh_()?.tanh_()?;
    assert_close("atanh_tanh", &hyp3.to_f32_vec()?, &[-0.4, 0.4], 1e-4);

    // Fused addcmul_ / addcdiv_
    let f = Tensor::from_f32(&[1.0, 2.0, -1.0, 0.5], &[2, 2], Device::Cpu)?;
    let t1 = Tensor::from_f32(&[0.4, -1.2, 2.0, 0.8], &[2, 2], Device::Cpu)?;
    let t2 = Tensor::from_f32(&[1.5, -0.5], &[1, 2], Device::Cpu)?;
    f.addcmul_(&t1, &t2, 0.5)?;
    assert_close("addcmul_", &f.to_f32_vec()?, &[1.3, 2.3, 0.5, 0.3], 1e-5);

    let f2 = Tensor::from_f32(&[1.0, -1.0, 0.5, 2.5], &[2, 2], Device::Cpu)?;
    let d1 = Tensor::from_f32(&[1.2, -0.8, 0.6, 1.8], &[2, 2], Device::Cpu)?;
    let d2 = Tensor::from_f32(&[0.8, 1.5], &[1, 2], Device::Cpu)?;
    f2.addcdiv_(&d1, &d2, 2.0)?;
    assert_close(
        "addcdiv_",
        &f2.to_f32_vec()?,
        &[4.0, -1.0 - 2.0 * 0.8 / 1.5, 2.0, 4.9],
        1e-4,
    );

    // index_put / index_put_
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?;
    let i0 = Tensor::from_i32(&[0, 0, 2, 1], &[4], Device::Cpu)?;
    let i1 = Tensor::from_i32(&[1, 1, 0, 0], &[4], Device::Cpu)?;
    let vals = Tensor::from_f32(&[0.5, 1.2, -2.0, 3.3], &[4], Device::Cpu)?;
    let oop = x.index_put(&[i0.clone(), i1.clone()], &vals, true)?;
    assert_close(
        "index_put",
        &oop.to_f32_vec()?,
        &[1.0, 3.7, 6.3, 4.0, 3.0, 6.0],
        1e-5,
    );
    x.index_put_(&[i0, i1], &vals, true)?;
    assert_close(
        "index_put_",
        &x.to_f32_vec()?,
        &[1.0, 3.7, 6.3, 4.0, 3.0, 6.0],
        1e-5,
    );

    // Stochastic fills determinism & domain validation
    let mut g1 = Generator::new(42);
    let mut g2 = Generator::new(42);
    let s1 = Tensor::zeros(&[8], DType::F32, Device::Cpu)?;
    let s2 = Tensor::zeros(&[8], DType::F32, Device::Cpu)?;
    s1.bernoulli_(0.4, Some(&mut g1))?;
    s2.bernoulli_(0.4, Some(&mut g2))?;
    assert_eq!(s1.to_f32_vec()?, s2.to_f32_vec()?);
    assert!(s1.to_f32_vec()?.iter().all(|&v| v == 0.0 || v == 1.0));
    assert!(matches!(
        s1.bernoulli_(1.5, Some(&mut g1)),
        Err(FireError::InvalidArgument(_))
    ));

    s1.exponential_(2.0, Some(&mut g1))?;
    assert!(s1.to_f32_vec()?.iter().all(|&v| v.is_finite() && v > 0.0));
    assert!(matches!(
        s1.exponential_(0.0, Some(&mut g1)),
        Err(FireError::InvalidArgument(_))
    ));

    s1.cauchy_(1.0, 0.5, Some(&mut g1))?;
    assert!(s1.to_f32_vec()?.iter().all(|v| v.is_finite()));
    assert!(matches!(
        s1.cauchy_(0.0, -1.0, Some(&mut g1)),
        Err(FireError::InvalidArgument(_))
    ));

    s1.log_normal_(0.0, 0.25, Some(&mut g1))?;
    assert!(s1.to_f32_vec()?.iter().all(|&v| v.is_finite() && v > 0.0));
    assert!(matches!(
        s1.log_normal_(0.0, -0.1, Some(&mut g1)),
        Err(FireError::InvalidArgument(_))
    ));

    s1.geometric_(0.5, Some(&mut g1))?;
    assert!(s1
        .to_f32_vec()?
        .iter()
        .all(|&v| v >= 1.0 && v.fract() == 0.0));
    s1.geometric_(1.0, Some(&mut g1))?;
    assert_close("geom_p1", &s1.to_f32_vec()?, &[1.0; 8], 0.0);
    assert!(matches!(
        s1.geometric_(0.0, Some(&mut g1)),
        Err(FireError::InvalidArgument(_))
    ));

    let ri = Tensor::zeros(&[16], DType::I32, Device::Cpu)?;
    ri.random_(-3, Some(5), Some(&mut g1))?;
    assert!(ri.to_i32_vec()?.iter().all(|&v| (-3..5).contains(&v)));
    assert!(matches!(
        ri.random_(5, Some(5), Some(&mut g1)),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn inplace_leaf_view_guard_survives_backward_and_deep_view_chain() -> FireResult<()> {
    let leaf =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);

    // View of leaf must still reject in-place mutation after backward(retain_graph=false)
    // releases the view GradNode's saved input edge.
    let view = leaf.narrow(0, 0, 1)?;
    view.sum_dims(&[], false)?.backward()?;
    assert!(matches!(
        view.add_scalar_(1.0),
        Err(FireError::InvalidArgument(_))
    ));

    // View chain of depth 70 (> previous 64-hop limit) must still reject in-place mutation,
    // both before and after backward(retain_graph=false).
    let mut deep = leaf.t()?;
    for _ in 0..69 {
        deep = deep.t()?;
    }
    assert!(matches!(
        deep.add_scalar_(1.0),
        Err(FireError::InvalidArgument(_))
    ));
    deep.sum_dims(&[], false)?.backward()?;
    assert!(matches!(
        deep.add_scalar_(1.0),
        Err(FireError::InvalidArgument(_))
    ));

    // Non-leaf views remain mutable in place.
    let two = Tensor::full(&[1], 2.0, Device::Cpu)?;
    let non_leaf_view = leaf.mul(&two)?.t()?;
    non_leaf_view.add_scalar_(1.0)?;
    assert_close(
        "non_leaf_view",
        &non_leaf_view.to_f32_vec()?,
        &[3.0, 7.0, 5.0, 9.0],
        1e-5,
    );
    Ok(())
}

#[test]
fn inplace_int_clamp_bounds_and_narrow_dtypes() -> FireResult<()> {
    // U8: out-of-range bounds saturate instead of wrapping, and fractional bounds use ceil/floor.
    let u = Tensor::from_bytes(&[0u8, 1, 2, 10, 255], &[5], DType::U8, Device::Cpu)?;
    u.clamp_(Some(1.5), Some(200.5))?;
    assert_eq!(u.to_bytes()?, vec![2u8, 2, 2, 10, 200]);

    let u_hi = Tensor::from_bytes(&[0u8, 10, 255], &[3], DType::U8, Device::Cpu)?;
    u_hi.clamp_min_(300.0)?;
    assert_eq!(u_hi.to_bytes()?, vec![255u8, 255, 255]);

    let u_lo = Tensor::from_bytes(&[0u8, 10, 255], &[3], DType::U8, Device::Cpu)?;
    u_lo.clamp_max_(-10.0)?;
    assert_eq!(u_lo.to_bytes()?, vec![0u8, 0, 0]);

    let u_inf = Tensor::from_bytes(&[0u8, 42, 255], &[3], DType::U8, Device::Cpu)?;
    u_inf.clamp_(Some(f64::NEG_INFINITY), Some(f64::INFINITY))?;
    assert_eq!(u_inf.to_bytes()?, vec![0u8, 42, 255]);
    u_inf.clamp_min_(f64::INFINITY)?;
    assert_eq!(u_inf.to_bytes()?, vec![255u8, 255, 255]);
    u_inf.clamp_max_(f64::NEG_INFINITY)?;
    assert_eq!(u_inf.to_bytes()?, vec![0u8, 0, 0]);

    // I8: negative & positive fractional bounds + out-of-range & ±inf bounds.
    let i8_t = Tensor::from_i8(&[-128, -2, -1, 0, 1, 2, 127], &[7], Device::Cpu)?;
    i8_t.clamp_(Some(-1.5), Some(1.5))?;
    assert_eq!(i8_t.to_i8_vec()?, vec![-1i8, -1, -1, 0, 1, 1, 1]);

    let i8_max = Tensor::from_i8(&[-100, 0, 100], &[3], Device::Cpu)?;
    i8_max.clamp_min_(200.0)?;
    assert_eq!(i8_max.to_i8_vec()?, vec![127i8, 127, 127]);
    i8_max.clamp_max_(-200.0)?;
    assert_eq!(i8_max.to_i8_vec()?, vec![-128i8, -128, -128]);

    let i8_inf = Tensor::from_i8(&[-50, 0, 50], &[3], Device::Cpu)?;
    i8_inf.clamp_(Some(f64::NEG_INFINITY), Some(f64::INFINITY))?;
    assert_eq!(i8_inf.to_i8_vec()?, vec![-50i8, 0, 50]);

    // I32: out-of-range, ±inf, and fractional bounds (1.5, -1.5).
    let i32_t = Tensor::from_i32(&[-10, -2, -1, 0, 1, 2, 10], &[7], Device::Cpu)?;
    i32_t.clamp_min_(-1.5)?;
    assert_eq!(i32_t.to_i32_vec()?, vec![-1, -1, -1, 0, 1, 2, 10]);
    i32_t.clamp_max_(1.5)?;
    assert_eq!(i32_t.to_i32_vec()?, vec![-1, -1, -1, 0, 1, 1, 1]);

    let i32_neg_hi = Tensor::from_i32(&[-3, -2, -1, 0], &[4], Device::Cpu)?;
    i32_neg_hi.clamp_max_(-1.5)?;
    assert_eq!(i32_neg_hi.to_i32_vec()?, vec![-3, -2, -2, -2]);

    let i32_oor = Tensor::from_i32(&[-5, 0, 5], &[3], Device::Cpu)?;
    i32_oor.clamp_min_(3_000_000_000.0)?;
    assert_eq!(i32_oor.to_i32_vec()?, vec![i32::MAX, i32::MAX, i32::MAX]);
    i32_oor.clamp_max_(-3_000_000_000.0)?;
    assert_eq!(i32_oor.to_i32_vec()?, vec![i32::MIN, i32::MIN, i32::MIN]);
    i32_oor.clamp_(Some(f64::NEG_INFINITY), Some(f64::INFINITY))?;
    assert_eq!(i32_oor.to_i32_vec()?, vec![i32::MIN, i32::MIN, i32::MIN]);
    Ok(())
}

#[test]
fn inplace_int_geometric_clamps_narrow_dtype() -> FireResult<()> {
    let mut rng = Generator::new(12345);
    let t = Tensor::zeros(&[256], DType::I8, Device::Cpu)?;
    t.geometric_(0.01, Some(&mut rng))?;
    let vals = t.to_i8_vec()?;
    assert!(
        vals.iter().all(|&v| v >= 1),
        "geometric_(0.01) on I8 must saturate at i8::MAX instead of wrapping negative: {vals:?}"
    );
    Ok(())
}

#[test]
fn inplace_int_addcmul_and_scalar_range_validation() -> FireResult<()> {
    let x = Tensor::from_i32(&[1, 2, 3, 4], &[2, 2], Device::Cpu)?;
    let t1 = Tensor::from_i32(&[2, -3, 4, 5], &[2, 2], Device::Cpu)?;
    let t2 = Tensor::from_i32(&[3, 2], &[1, 2], Device::Cpu)?;
    let v0 = x.storage_version();
    x.addcmul_(&t1, &t2, 2.0)?;
    assert_eq!(x.storage_version(), v0 + 1);
    assert_eq!(x.to_i32_vec()?, vec![13, -10, 27, 24]);

    // Non-integer and out-of-range finite scalars rejected cleanly.
    assert!(matches!(
        x.addcmul_(&t1, &t2, 0.5),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        x.addcmul_(&t1, &t2, 1e30),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x.add_(&t1, 1e30),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x.add_scalar_(1e30),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x.sub_(&t1, -1e30),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x.sub_scalar_(9_223_372_036_854_775_808.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x.mul_scalar_(1e30),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x.add_scalar_(1.5),
        Err(FireError::DTypeMismatch(_))
    ));
    Ok(())
}

#[test]
fn inplace_complex_inverse_hyperbolic() -> FireResult<()> {
    let re = Tensor::from_f32(&[0.5, 0.0], &[2], Device::Cpu)?;
    let im = Tensor::from_f32(&[0.75, 0.5], &[2], Device::Cpu)?;
    let z = crate::ops::complex_fft::complex(&re, &im)?;
    let expected = z.asinh()?;
    let v0 = z.storage_version();
    z.asinh_()?;
    assert_eq!(z.storage_version(), v0 + 1);
    assert_close(
        "complex_asinh_real",
        &z.real()?.to_f32_vec()?,
        &expected.real()?.to_f32_vec()?,
        1e-5,
    );
    assert_close(
        "complex_asinh_imag",
        &z.imag()?.to_f32_vec()?,
        &expected.imag()?.to_f32_vec()?,
        1e-5,
    );
    // Analytical check: asinh(0 + 0.5i) = 0 + (pi/6)i.
    assert_close(
        "complex_asinh_analytical",
        &[z.real()?.to_f32_vec()?[1], z.imag()?.to_f32_vec()?[1]],
        &[0.0, std::f32::consts::FRAC_PI_6],
        1e-5,
    );

    let z2 = crate::ops::complex_fft::complex(
        &Tensor::from_f32(&[1.5, 0.2], &[2], Device::Cpu)?,
        &Tensor::from_f32(&[0.5, 0.3], &[2], Device::Cpu)?,
    )?;
    let exp_acosh = z2.acosh()?;
    z2.acosh_()?;
    assert_close(
        "complex_acosh_real",
        &z2.real()?.to_f32_vec()?,
        &exp_acosh.real()?.to_f32_vec()?,
        1e-5,
    );
    assert_close(
        "complex_acosh_imag",
        &z2.imag()?.to_f32_vec()?,
        &exp_acosh.imag()?.to_f32_vec()?,
        1e-5,
    );

    let z3 = crate::ops::complex_fft::complex(
        &Tensor::from_f32(&[0.2, -0.3], &[2], Device::Cpu)?,
        &Tensor::from_f32(&[0.4, 0.1], &[2], Device::Cpu)?,
    )?;
    let exp_atanh = z3.atanh()?;
    z3.atanh_()?;
    assert_close(
        "complex_atanh_real",
        &z3.real()?.to_f32_vec()?,
        &exp_atanh.real()?.to_f32_vec()?,
        1e-5,
    );
    assert_close(
        "complex_atanh_imag",
        &z3.imag()?.to_f32_vec()?,
        &exp_atanh.imag()?.to_f32_vec()?,
        1e-5,
    );
    Ok(())
}

#[test]
fn inplace_complex_view_guards_and_inference_metadata() -> FireResult<()> {
    // 1. Complex64 leaf (requires_grad=true): view_as_real tracks leaf-view metadata
    //    and rejects in-place mutation while grad is enabled.
    let z =
        Tensor::from_c64(&[(1.0, 2.0), (-0.5, 0.25)], &[2], Device::Cpu)?.with_requires_grad(true);
    let z_real = z.view_as_real()?;
    assert!(z_real.is_view());
    assert!(z_real.requires_grad());
    let z_ver = z.storage_version();
    assert!(matches!(
        z_real.add_scalar_(1.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(z.storage_version(), z_ver);

    // Non-leaf Complex64 control: view_as_real succeeds in-place.
    let z_non_leaf = z.conj()?;
    let z_nl_real = z_non_leaf.view_as_real()?;
    assert!(z_nl_real.is_view());
    assert!(z_nl_real.requires_grad());
    let nl_ver = z_non_leaf.storage_version();
    z_nl_real.add_scalar_(1.0)?;
    assert_eq!(z_non_leaf.storage_version(), nl_ver + 1);
    assert_close(
        "non_leaf_view_as_real",
        &z_nl_real.to_f32_vec()?,
        &[2.0, -1.0, 0.5, 0.75],
        1e-5,
    );

    // no_grad control on leaf view_as_real succeeds and bumps storage version.
    no_grad(|| z_real.add_scalar_(1.0))?;
    assert_eq!(z.storage_version(), z_ver + 1);
    assert_close(
        "no_grad_view_as_real",
        &z_real.to_f32_vec()?,
        &[2.0, 3.0, 0.5, 1.25],
        1e-5,
    );

    // 2. Contiguous [2, 2] F32 leaf (requires_grad=true): view_as_complex tracks leaf-view
    //    metadata and rejects in-place mutation while grad is enabled.
    let x =
        Tensor::from_f32(&[0.5, 0.75, 0.0, 0.5], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let x_cplx = x.view_as_complex()?;
    assert!(x_cplx.is_view());
    assert!(x_cplx.requires_grad());
    let x_ver = x.storage_version();
    assert!(matches!(
        x_cplx.asinh_(),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(x.storage_version(), x_ver);

    // Non-leaf F32 control: view_as_complex succeeds in-place.
    let two = Tensor::full(&[1], 2.0, Device::Cpu)?;
    let x_non_leaf = x.mul(&two)?;
    let x_nl_cplx = x_non_leaf.view_as_complex()?;
    assert!(x_nl_cplx.is_view());
    assert!(x_nl_cplx.requires_grad());
    let x_nl_ver = x_non_leaf.storage_version();
    x_nl_cplx.asinh_()?;
    assert_eq!(x_non_leaf.storage_version(), x_nl_ver + 1);

    // Non-zero-copy materialized view_as_complex is not a view of the leaf.
    let x_mat_cplx = x.t()?.view_as_complex()?;
    assert!(!x_mat_cplx.is_view());
    assert_ne!(x_mat_cplx.storage_id(), x.storage_id());
    assert!(x_mat_cplx.requires_grad());
    x_mat_cplx.asinh_()?;
    assert_eq!(x.storage_version(), x_ver);

    // Transposed [2, 1] -> [1, 2] has `is_dense_packed() == true` with odd stride 1:
    // `!zero_copy_ok` must allocate fresh storage rather than aliasing leaf or inference storage.
    let x_2x1 = Tensor::from_f32(&[0.5, 0.75], &[2, 1], Device::Cpu)?.with_requires_grad(true);
    let x_2x1_ver = x_2x1.storage_version();
    let c_2x1 = x_2x1.t()?.view_as_complex()?;
    assert!(!c_2x1.is_view());
    assert_ne!(c_2x1.storage_id(), x_2x1.storage_id());
    assert_eq!(c_2x1.strides().as_slice(), &[1]);
    c_2x1.asinh_()?;
    assert_eq!(x_2x1.storage_version(), x_2x1_ver);

    let x_2x1_inf = inference_mode(|| Tensor::from_f32(&[0.5, 0.75], &[2, 1], Device::Cpu))?;
    let x_2x1_inf_ver = x_2x1_inf.storage_version();
    let c_2x1_inf = x_2x1_inf.t()?.view_as_complex()?;
    assert_ne!(c_2x1_inf.storage_id(), x_2x1_inf.storage_id());
    c_2x1_inf.asinh_()?;
    assert_eq!(x_2x1_inf.storage_version(), x_2x1_inf_ver);

    // no_grad control on leaf view_as_complex succeeds and bumps storage version.
    no_grad(|| x_cplx.asinh_())?;
    assert_eq!(x.storage_version(), x_ver + 1);

    // 3. Inference-mode Complex64 tensor preserves is_inference across view_as_real
    //    (both viewing an inference tensor outside inference_mode and viewing inside).
    let z_inf = inference_mode(|| Tensor::from_c64(&[(1.0, -1.0)], &[1], Device::Cpu))?;
    assert!(z_inf.is_inference());
    let z_inf_real = z_inf.view_as_real()?;
    assert!(z_inf_real.is_view());
    assert!(z_inf_real.is_inference());
    assert!(matches!(
        z_inf_real.add_scalar_(1.0),
        Err(FireError::InvalidArgument(_))
    ));

    let z_plain = Tensor::from_c64(&[(2.0, 3.0)], &[1], Device::Cpu)?;
    let z_plain_inf_real = inference_mode(|| z_plain.view_as_real())?;
    assert!(z_plain_inf_real.is_view());
    assert!(z_plain_inf_real.is_inference());
    assert!(matches!(
        z_plain_inf_real.add_scalar_(1.0),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn inplace_meta_overlap_rejected_without_version_bump() -> FireResult<()> {
    // Expanded Meta float tensor: bernoulli_, geometric_, random_ reject without bumping version.
    let base_f = Tensor::zeros(&[1, 4], DType::F32, Device::Meta)?;
    let exp_f = base_f.expand(&[3, 4])?;
    assert!(exp_f.has_internal_overlap());
    let vf0 = exp_f.storage_version();
    assert!(matches!(
        exp_f.bernoulli_(0.5, None),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(exp_f.storage_version(), vf0);
    assert!(matches!(
        exp_f.geometric_(0.5, None),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(exp_f.storage_version(), vf0);
    assert!(matches!(
        exp_f.random_(0, Some(10), None),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(exp_f.storage_version(), vf0);

    // Expanded Meta integer tensor: int_unary_inplace (add_scalar_) and int_binary_inplace
    // (add_) reject without bumping version.
    let base_i = Tensor::zeros(&[1, 4], DType::I64, Device::Meta)?;
    let exp_i = base_i.expand(&[3, 4])?;
    let rhs_i = Tensor::zeros(&[3, 4], DType::I64, Device::Meta)?;
    let vi0 = exp_i.storage_version();
    assert!(matches!(
        exp_i.add_scalar_(1.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(exp_i.storage_version(), vi0);
    assert!(matches!(
        exp_i.add_(&rhs_i, 1.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(exp_i.storage_version(), vi0);

    // Non-overlapping transposed Meta tensors still succeed and bump version.
    let non_ov_f = Tensor::zeros(&[4, 3], DType::F32, Device::Meta)?.t()?;
    let nvf0 = non_ov_f.storage_version();
    non_ov_f.bernoulli_(0.5, None)?;
    non_ov_f.geometric_(0.5, None)?;
    non_ov_f.random_(0, Some(10), None)?;
    assert_eq!(non_ov_f.storage_version(), nvf0 + 3);

    let non_ov_i = Tensor::zeros(&[4, 3], DType::I64, Device::Meta)?.t()?;
    let nvi0 = non_ov_i.storage_version();
    non_ov_i.add_scalar_(1.0)?;
    non_ov_i.add_(&rhs_i, 1.0)?;
    assert_eq!(non_ov_i.storage_version(), nvi0 + 2);
    Ok(())
}
