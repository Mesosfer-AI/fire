use fire_types::{DType, Device, FireError, FireResult};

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
fn view_mutators_semantics_version_and_autograd() -> FireResult<()> {
    let mut x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 2, 1, 3], Device::Cpu)?;
    let sid = x.storage_id();
    let v0 = x.storage_version();

    x.squeeze_(Some(0))?;
    assert_eq!(x.dims(), &[2, 1, 3]);
    assert_eq!(x.storage_id(), sid);
    assert_eq!(x.storage_version(), v0 + 1);

    x.squeeze_(None)?;
    assert_eq!(x.dims(), &[2, 3]);
    assert_eq!(x.storage_version(), v0 + 2);

    x.unsqueeze_(1)?;
    assert_eq!(x.dims(), &[2, 1, 3]);
    assert_eq!(x.storage_version(), v0 + 3);

    x.transpose_(0, 2)?;
    assert_eq!(x.dims(), &[3, 1, 2]);
    assert_eq!(x.storage_version(), v0 + 4);

    x.swapaxes_(0, 2)?;
    assert_eq!(x.dims(), &[2, 1, 3]);
    assert_eq!(x.storage_version(), v0 + 5);

    x.swapdims_(0, 1)?;
    assert_eq!(x.dims(), &[1, 2, 3]);
    assert_eq!(x.storage_version(), v0 + 6);

    // t_ rejects rank > 2 without bumping version.
    let v_err = x.storage_version();
    assert!(matches!(x.t_(), Err(FireError::ShapeMismatch(_))));
    assert_eq!(x.storage_version(), v_err);

    x.squeeze_(Some(0))?;
    x.t_()?;
    assert_eq!(x.dims(), &[3, 2]);
    assert_close(
        "t_",
        &x.to_f32_vec()?,
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        1e-6,
    );

    // Leaf requires_grad rejected under grad enabled.
    let mut leaf =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let lv0 = leaf.storage_version();
    assert!(matches!(leaf.t_(), Err(FireError::InvalidArgument(_))));
    assert_eq!(leaf.dims(), &[2, 2]);
    assert_eq!(leaf.storage_version(), lv0);

    // View of leaf requires_grad rejected under grad enabled.
    let mut leaf_view = leaf.narrow(0, 0, 1)?;
    assert!(matches!(
        leaf_view.squeeze_(Some(0)),
        Err(FireError::InvalidArgument(_))
    ));

    // Non-leaf requires_grad succeeds, preserves grad_fn, and flows backward accurately.
    let weights = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let mut y = leaf.mul(&weights)?;
    let yv0 = y.storage_version();
    y.transpose_(0, 1)?;
    assert_eq!(y.storage_version(), yv0 + 1);
    assert!(y.requires_grad());
    assert!(y.has_grad_fn());
    let mask = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?;
    y.mul(&mask)?.sum_dims(&[], false)?.backward()?;
    let grad = leaf
        .grad()
        .ok_or_else(|| FireError::InvalidArgument("missing grad".into()))?;
    // y_T = [[1*l00, 3*l10], [2*l01, 4*l11]]; mask = [[10, 20], [30, 40]]
    // dl00 = 10, dl01 = 60, dl10 = 60, dl11 = 160
    assert_close(
        "view_mutator_grad",
        &grad.to_f32_vec()?,
        &[10.0, 60.0, 60.0, 160.0],
        1e-5,
    );

    // Inference tensor rejected outside inference_mode, allowed inside.
    let mut inf_t = inference_mode(|| Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu))?;
    assert!(matches!(
        inf_t.squeeze_(None),
        Err(FireError::InvalidArgument(_))
    ));
    inference_mode(|| inf_t.squeeze_(None))?;
    assert_eq!(inf_t.dims(), &[2]);
    Ok(())
}

#[test]
fn structural_scan_indexing_and_renorm_inplace() -> FireResult<()> {
    let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    m.tril_(0)?;
    assert_close("tril_", &m.to_f32_vec()?, &[1.0, 0.0, 3.0, 4.0], 1e-6);
    m.triu_(0)?;
    assert_close("triu_", &m.to_f32_vec()?, &[1.0, 0.0, 0.0, 4.0], 1e-6);

    let c = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    c.cumsum_(1)?;
    assert_close("cumsum_", &c.to_f32_vec()?, &[1.0, 3.0, 3.0, 7.0], 1e-6);
    c.cumprod_(0)?;
    assert_close("cumprod_", &c.to_f32_vec()?, &[1.0, 3.0, 3.0, 21.0], 1e-6);

    let r = Tensor::from_f32(
        &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0],
        &[3, 3],
        Device::Cpu,
    )?;
    r.renorm_(1.0, 0, 5.0)?;
    assert_close(
        "renorm_",
        &r.to_f32_vec()?,
        &[
            1.0,
            1.0,
            1.0,
            5.0 / 3.0,
            5.0 / 3.0,
            5.0 / 3.0,
            5.0 / 3.0,
            5.0 / 3.0,
            5.0 / 3.0,
        ],
        1e-5,
    );

    let n = Tensor::from_f32(
        &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.0],
        &[4],
        Device::Cpu,
    )?;
    n.nan_to_num_(Some(-1.0), Some(10.0), Some(-10.0))?;
    assert_close(
        "nan_to_num_",
        &n.to_f32_vec()?,
        &[-1.0, 10.0, -10.0, 2.0],
        1e-6,
    );

    let ms = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let mask = Tensor::from_bool(&[true, false, false, true], &[2, 2], Device::Cpu)?;
    let src = Tensor::from_f32(&[9.0, 8.0], &[2], Device::Cpu)?;
    ms.masked_scatter_(&mask, &src)?;
    assert_close(
        "masked_scatter_",
        &ms.to_f32_vec()?,
        &[9.0, 2.0, 3.0, 8.0],
        1e-6,
    );

    let sr = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
    let idx = Tensor::from_i32(&[0, 0, 2, 2], &[4], Device::Cpu)?;
    let ssrc = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu)?;
    sr.scatter_reduce_(0, &idx, &ssrc, "sum", true)?;
    assert_close(
        "scatter_reduce_",
        &sr.to_f32_vec()?,
        &[31.0, 2.0, 73.0, 4.0],
        1e-5,
    );
    assert!(matches!(
        sr.scatter_reduce_(0, &idx, &ssrc, "invalid", true),
        Err(FireError::InvalidArgument(_))
    ));

    let ir = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let iidx = Tensor::from_i32(&[0, 0], &[2], Device::Cpu)?;
    let isrc = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu)?;
    ir.index_reduce_(0, &iidx, &isrc, "sum", true)?;
    assert_close(
        "index_reduce_",
        &ir.to_f32_vec()?,
        &[13.0, 16.0, 3.0, 4.0],
        1e-5,
    );
    Ok(())
}

#[test]
fn bitwise_compare_and_logical_inplace() -> FireResult<()> {
    let b = Tensor::from_i32(&[0b1100, 0b1010], &[2], Device::Cpu)?;
    let o = Tensor::from_i32(&[0b1010, 0b1100], &[2], Device::Cpu)?;
    b.bitwise_and_(&o)?;
    assert_eq!(b.to_i32_vec()?, vec![0b1000, 0b1000]);
    b.bitwise_or_scalar_(0b0011)?;
    assert_eq!(b.to_i32_vec()?, vec![0b1011, 0b1011]);
    b.bitwise_xor_scalar_(0b0001)?;
    assert_eq!(b.to_i32_vec()?, vec![0b1010, 0b1010]);
    b.bitwise_left_shift_scalar_(1)?;
    assert_eq!(b.to_i32_vec()?, vec![0b10100, 0b10100]);
    b.bitwise_right_shift_scalar_(2)?;
    assert_eq!(b.to_i32_vec()?, vec![0b101, 0b101]);
    b.bitwise_not_()?;
    assert_eq!(b.to_i32_vec()?, vec![!0b101, !0b101]);

    // Comparisons write 0/1 in self.dtype().
    let f = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
    let g = Tensor::from_f32(&[2.0, 2.0, 1.0], &[3], Device::Cpu)?;
    f.lt_(&g)?;
    assert_eq!(f.dtype(), DType::F32);
    assert_close("lt_", &f.to_f32_vec()?, &[1.0, 0.0, 0.0], 0.0);
    f.eq_scalar_(1.0)?;
    assert_close("eq_scalar_", &f.to_f32_vec()?, &[1.0, 0.0, 0.0], 0.0);

    // Logical ops write 0/1 in self.dtype().
    let l1 = Tensor::from_f32(&[1.0, 0.0, 2.0, 0.0], &[4], Device::Cpu)?;
    let l2 = Tensor::from_f32(&[0.0, 1.0, 3.0, 0.0], &[4], Device::Cpu)?;
    l1.logical_xor_(&l2)?;
    assert_eq!(l1.dtype(), DType::F32);
    assert_close(
        "logical_xor_",
        &l1.to_f32_vec()?,
        &[1.0, 1.0, 0.0, 0.0],
        0.0,
    );
    l1.logical_not_()?;
    assert_close(
        "logical_not_",
        &l1.to_f32_vec()?,
        &[0.0, 0.0, 1.0, 1.0],
        0.0,
    );

    // Broadcast expansion rejected without bumping version.
    let small = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;
    let big = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
    let sv = small.storage_version();
    assert!(matches!(small.eq_(&big), Err(FireError::ShapeMismatch(_))));
    assert_eq!(small.storage_version(), sv);
    Ok(())
}

#[test]
fn float_special_and_blas_inplace() -> FireResult<()> {
    let a = Tensor::from_f32(&[3.0, 5.0], &[2], Device::Cpu)?;
    let b = Tensor::from_f32(&[4.0, 12.0], &[2], Device::Cpu)?;
    a.hypot_(&b)?;
    assert_close("hypot_", &a.to_f32_vec()?, &[5.0, 13.0], 1e-5);

    let e = Tensor::from_f32(&[-0.5, 0.0, 0.5], &[3], Device::Cpu)?;
    e.erfinv_()?;
    let back = e.erf()?;
    assert_close(
        "erfinv_roundtrip",
        &back.to_f32_vec()?,
        &[-0.5, 0.0, 0.5],
        1e-5,
    );

    let pg = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
    assert!(matches!(
        pg.polygamma_(-1),
        Err(FireError::InvalidArgument(_))
    ));
    pg.polygamma_(0)?;
    let expected_dg = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
    expected_dg.digamma_()?;
    assert_close(
        "polygamma_digamma",
        &pg.to_f32_vec()?,
        &expected_dg.to_f32_vec()?,
        1e-5,
    );

    // Self-aliasing addmm_ and shape expansion guard.
    let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    m.addmm_(&m, &m, 0.5, 1.0)?;
    // 0.5 * [[1,2],[3,4]] + [[7,10],[15,22]] = [[7.5, 11.0], [16.5, 24.0]]
    assert_close(
        "addmm_self_alias",
        &m.to_f32_vec()?,
        &[7.5, 11.0, 16.5, 24.0],
        1e-5,
    );

    let small_bias = Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu)?;
    let sv = small_bias.storage_version();
    assert!(matches!(
        small_bias.addmm_(&m, &m, 1.0, 1.0),
        Err(FireError::ShapeMismatch(_))
    ));
    assert_eq!(small_bias.storage_version(), sv);

    // addmv_, addbmm_, baddbmm_, addr_
    let v = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
    let mat = Tensor::from_f32(&[1.0, 0.0, 0.0, 2.0], &[2, 2], Device::Cpu)?;
    let vec = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)?;
    v.addmv_(&mat, &vec, 1.0, 2.0)?;
    assert_close("addmv_", &v.to_f32_vec()?, &[7.0, 18.0], 1e-5);

    let out_addr = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let v1 = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
    let v2 = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)?;
    out_addr.addr_(&v1, &v2, 1.0, 1.0)?;
    assert_close(
        "addr_",
        &out_addr.to_f32_vec()?,
        &[4.0, 6.0, 9.0, 12.0],
        1e-5,
    );

    // Leaf mutation under no_grad succeeds.
    let leaf = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    assert!(matches!(leaf.i0_(), Err(FireError::InvalidArgument(_))));
    no_grad(|| leaf.i0_())?;
    assert!(leaf.to_f32_vec()?[0] > 1.26 && leaf.to_f32_vec()?[0] < 1.27);
    Ok(())
}

#[test]
fn wave13_remediation_guards_view_metadata_overlap_complex_amp_and_minors() -> FireResult<()> {
    // 1. CRITICAL-1: non-leaf requires_grad rejected on value mutators, and requires_grad RHS rejected.
    let leaf =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let non_leaf = leaf.mul(&leaf)?;
    assert!(matches!(
        non_leaf.tril_(0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(non_leaf.i0_(), Err(FireError::InvalidArgument(_))));

    let dst = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?;
    let rhs_grad = Tensor::ones(&[2, 2], DType::F32, Device::Cpu)?.with_requires_grad(true);
    let rhs_plain = Tensor::ones(&[2, 2], DType::F32, Device::Cpu)?;
    assert!(matches!(
        dst.atan2_(&rhs_grad),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        dst.addmm_(&rhs_grad, &rhs_plain, 1.0, 1.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        dst.addmm_(&rhs_plain, &rhs_grad, 1.0, 1.0),
        Err(FireError::InvalidArgument(_))
    ));
    no_grad(|| dst.addmm_(&rhs_grad, &rhs_plain, 1.0, 1.0))?;
    assert_close(
        "no_grad addmm_ rhs",
        &dst.to_f32_vec()?,
        &[2.0, 2.0, 2.0, 2.0],
        1e-5,
    );

    // 2. MAJOR-2 & MAJOR-3: view mutators preserve is_view, is_inference, requires_grad/grad/id/hooks,
    //    and retains_grad.
    let mut normal = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    assert!(!normal.is_view());
    assert!(!normal.is_inference());
    inference_mode(|| normal.transpose_(0, 1))?;
    assert!(!normal.is_view());
    assert!(!normal.is_inference());
    normal.i0_()?; // still writable outside inference_mode

    let mut leaf_ng =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let orig_id = leaf_ng.id();
    leaf_ng.mul(&leaf_ng)?.sum_dims(&[], false)?.backward()?;
    assert!(leaf_ng.grad().is_some());
    no_grad(|| leaf_ng.transpose_(0, 1))?;
    assert_eq!(leaf_ng.id(), orig_id);
    assert!(leaf_ng.requires_grad());
    assert!(leaf_ng.is_leaf());
    assert!(!leaf_ng.is_view());
    assert!(leaf_ng.grad().is_some());

    // retain_grad survives non-leaf view mutator under grad mode.
    let x_rg =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let w_rg = Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], &[2, 2], Device::Cpu)?;
    let mut y_rg = x_rg.mul(&w_rg)?;
    y_rg.retain_grad()?;
    y_rg.transpose_(0, 1)?;
    assert!(y_rg.retains_grad());
    assert!(!y_rg.is_view());
    let mask_rg = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?;
    y_rg.mul(&mask_rg)?.sum_dims(&[], false)?.backward()?;
    let y_grad = y_rg.grad().expect("retained grad on transposed non-leaf");
    assert_eq!(y_grad.dims(), &[2, 2]);
    assert_close(
        "y_rg.grad",
        &y_grad.to_f32_vec()?,
        &[10.0, 20.0, 30.0, 40.0],
        1e-5,
    );

    // 3. MAJOR-4: no_grad view of requires_grad leaf rejected under grad mode across all guards.
    let ng_view = no_grad(|| leaf.narrow(0, 0, 1))?;
    assert!(!ng_view.requires_grad());
    assert!(ng_view.is_view() && ng_view.view_base_is_leaf_req_grad());
    assert!(matches!(
        ng_view.add_scalar_(1.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(ng_view.i0_(), Err(FireError::InvalidArgument(_))));
    let mut ng_view_mut = ng_view.clone();
    assert!(matches!(
        ng_view_mut.squeeze_(Some(0)),
        Err(FireError::InvalidArgument(_))
    ));

    // 4. MAJOR-5: overlapping destination rejected in copy_ without bumping version.
    let base_ov = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], Device::Cpu)?;
    let exp_ov = base_ov.expand(&[2, 3])?;
    let v_ov = base_ov.storage_version();
    let src_ov = Tensor::ones(&[2, 3], DType::F32, Device::Cpu)?;
    assert!(matches!(
        exp_ov.copy_(&src_ov),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(base_ov.storage_version(), v_ov);

    let uf_base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?;
    let uf_ov = uf_base.unfold(0, 3, 1)?;
    let v_uf = uf_base.storage_version();
    assert!(matches!(
        uf_ov.copy_(&Tensor::zeros(&[3, 3], DType::F32, Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(uf_base.storage_version(), v_uf);

    // 5. MAJOR-6: nan_to_num_ on Complex64 & Complex128.
    let c64 = crate::ops::complex_fft::complex(
        &Tensor::from_f32(&[f32::NAN, f32::INFINITY, 1.5], &[3], Device::Cpu)?,
        &Tensor::from_f32(&[f32::NEG_INFINITY, f32::NAN, -2.5], &[3], Device::Cpu)?,
    )?;
    let vc = c64.storage_version();
    c64.nan_to_num_(Some(-1.0), Some(10.0), Some(-10.0))?;
    assert_eq!(c64.storage_version(), vc + 1);
    assert_close(
        "c64 nan_to_num_ re",
        &c64.real()?.to_f32_vec()?,
        &[-1.0, 10.0, 1.5],
        1e-6,
    );
    assert_close(
        "c64 nan_to_num_ im",
        &c64.imag()?.to_f32_vec()?,
        &[-10.0, -1.0, -2.5],
        1e-6,
    );

    // 6. MAJOR-7: complex eq_/lt_/logical_not_ in-place.
    let cmp_c = crate::ops::complex_fft::complex(
        &Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?,
        &Tensor::from_f32(&[1.0, 1.0], &[2], Device::Cpu)?,
    )?;
    assert!(matches!(
        cmp_c.lt_scalar_(1.0),
        Err(FireError::DTypeMismatch(_))
    ));
    cmp_c.logical_not_()?;
    assert_close(
        "complex logical_not_ re",
        &cmp_c.real()?.to_f32_vec()?,
        &[0.0, 0.0],
        1e-6,
    );
    assert_close(
        "complex logical_not_ im",
        &cmp_c.imag()?.to_f32_vec()?,
        &[0.0, 0.0],
        1e-6,
    );

    // 7. MAJOR-8: BLAS in-place mutators preserve F32 precision inside autocast(BF16).
    let precision_val = 1.000_122_1_f32;
    let a_amp = Tensor::from_f32(&[0.0, 0.0, 0.0, 0.0], &[2, 2], Device::Cpu)?;
    let m1_amp = Tensor::from_f32(
        &[precision_val, 0.0, 0.0, precision_val],
        &[2, 2],
        Device::Cpu,
    )?;
    let m2_amp = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], Device::Cpu)?;
    crate::ops::amp::autocast(DType::BF16, || a_amp.addmm_(&m1_amp, &m2_amp, 0.0, 1.0))??;
    assert!((a_amp.to_f32_vec()?[0] - precision_val).abs() < 1e-6);

    // 8. Minors: bitwise bool scalar check, float fmod_/remainder_ with Bool RHS, cumsum_/cumprod_ Bool reject.
    let b_t = Tensor::from_bool(&[true, false], &[2], Device::Cpu)?;
    assert!(matches!(
        b_t.bitwise_and_scalar_(2),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        b_t.bitwise_or_scalar_(-1),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        b_t.bitwise_xor_scalar_(3),
        Err(FireError::DTypeMismatch(_))
    ));
    b_t.bitwise_and_scalar_(1)?;
    assert_eq!(b_t.to_bool_vec()?, vec![true, false]);

    assert!(matches!(b_t.cumsum_(0), Err(FireError::DTypeMismatch(_))));
    assert!(matches!(b_t.cumprod_(0), Err(FireError::DTypeMismatch(_))));

    let flt_fmod = Tensor::from_f32(&[3.5, -2.25], &[2], Device::Cpu)?;
    let bool_rhs = Tensor::from_bool(&[true, true], &[2], Device::Cpu)?;
    flt_fmod.fmod_(&bool_rhs)?;
    assert_close(
        "float fmod_ bool",
        &flt_fmod.to_f32_vec()?,
        &[0.5, -0.25],
        1e-6,
    );
    let flt_rem = Tensor::from_f32(&[3.5, -2.25], &[2], Device::Cpu)?;
    flt_rem.remainder_(&bool_rhs)?;
    assert_close(
        "float remainder_ bool",
        &flt_rem.to_f32_vec()?,
        &[0.5, 0.75],
        1e-6,
    );

    Ok(())
}
