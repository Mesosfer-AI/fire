use fire_types::{DType, Device, FireError, FireResult};

use super::*;
use crate::autograd::grad_ext;
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::tensor::Tensor;

fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

#[test]
fn scatter_reduce_and_index_reduce_all_modes_gradcheck() -> FireResult<()> {
    let x = Tensor::from_f64(&[1.2, -0.7, 0.5, 2.1, -1.3, 0.9], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let src = Tensor::from_f64(&[0.6, 1.5, -0.4, 2.3, 0.8, -1.1], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let idx = Tensor::from_i32(&[0, 2, 0, 1, 1, 2], &[2, 3], Device::Cpu)?;
    let cfg = GradcheckConfig::default();

    for mode in [
        ScatterReduceMode::Sum,
        ScatterReduceMode::Prod,
        ScatterReduceMode::Mean,
        ScatterReduceMode::Amax,
        ScatterReduceMode::Amin,
    ] {
        for include_self in [true, false] {
            gradcheck(
                |ins| ins[0].scatter_reduce(1, &idx, &ins[1], mode, include_self),
                &[&x, &src],
                cfg,
            )?;
        }
    }

    // index_reduce with 1-D index [3] along dim 0 into [3, 2]
    let x2 = Tensor::from_f64(&[1.0, 2.0, -0.5, 0.8, 1.5, -1.2], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let src2 = Tensor::from_f64(&[0.4, -0.9, 1.3, 0.7, -0.2, 2.1], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let idx1d = Tensor::from_i32(&[0, 2, 0], &[3], Device::Cpu)?;
    for mode in [
        ScatterReduceMode::Sum,
        ScatterReduceMode::Prod,
        ScatterReduceMode::Mean,
        ScatterReduceMode::Amax,
        ScatterReduceMode::Amin,
    ] {
        gradcheck(
            |ins| ins[0].index_reduce(0, &idx1d, &ins[1], mode, true),
            &[&x2, &src2],
            cfg,
        )?;
    }

    // Validation errors
    let bad_idx_2d = Tensor::zeros(&[2, 2], DType::I32, Device::Cpu)?;
    assert!(matches!(
        x2.index_reduce(0, &bad_idx_2d, &src2, ScatterReduceMode::Sum, true),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}

#[test]
fn segment_reduce_lengths_and_offsets_gradcheck() -> FireResult<()> {
    let data = Tensor::from_f64(
        &[1.2, -0.4, 2.1, 0.7, -1.5, 0.9, 1.8, -0.6, 0.3, 2.4],
        &[5, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let lengths = Tensor::from_i32(&[2, 1, 2], &[3], Device::Cpu)?;
    let offsets = Tensor::from_i64(&[0, 2, 3, 5], &[4], Device::Cpu)?;
    let cfg = GradcheckConfig::default();

    for mode in [
        SegmentReduceMode::Sum,
        SegmentReduceMode::Prod,
        SegmentReduceMode::Mean,
        SegmentReduceMode::Max,
        SegmentReduceMode::Min,
    ] {
        let out_len = data.segment_reduce(mode, Some(&lengths), None, 0, None)?;
        let out_off = data.segment_reduce(mode, None, Some(&offsets), 0, None)?;
        assert_eq!(out_len.dims(), &[3, 2]);
        assert_close_f64(
            "segment_reduce.len_vs_off",
            &out_len.to_f64_vec()?,
            &out_off.to_f64_vec()?,
            1e-12,
        );
        gradcheck(
            |ins| ins[0].segment_reduce(mode, Some(&lengths), None, 0, None),
            &[&data],
            cfg,
        )?;
        gradcheck(
            |ins| ins[0].segment_reduce(mode, None, Some(&offsets), 0, Some(0.25)),
            &[&data],
            cfg,
        )?;
    }

    // Validation: neither or both lengths & offsets rejected; non-monotonic offsets rejected.
    assert!(matches!(
        data.segment_reduce(SegmentReduceMode::Sum, None, None, 0, None),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        data.segment_reduce(
            SegmentReduceMode::Sum,
            Some(&lengths),
            Some(&offsets),
            0,
            None
        ),
        Err(FireError::InvalidArgument(_))
    ));
    let bad_off = Tensor::from_i32(&[0, 3, 2, 5], &[4], Device::Cpu)?;
    assert!(matches!(
        data.segment_reduce(SegmentReduceMode::Sum, None, Some(&bad_off), 0, None),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn take_put_put_inplace_and_masked_scatter_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();
    let x = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let idx = Tensor::from_i32(&[-1, 0, 2, -6], &[2, 2], Device::Cpu)?;
    let taken = x.take(&idx)?;
    assert_eq!(taken.dims(), &[2, 2]);
    assert_close_f64("take", &taken.to_f64_vec()?, &[6.0, 1.0, 3.0, 1.0], 1e-12);
    gradcheck(|ins| ins[0].take(&idx), &[&x], cfg)?;

    // put accumulate=true & accumulate=false (including duplicate indices & negative indices)
    let src =
        Tensor::from_f64(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let put_acc = x.put(&idx, &src, true)?;
    // -1 -> 5 (+10), 0 -> 0 (+20+40), 2 -> 2 (+30)
    assert_close_f64(
        "put.acc",
        &put_acc.to_f64_vec()?,
        &[61.0, 2.0, 33.0, 4.0, 5.0, 16.0],
        1e-12,
    );
    gradcheck(|ins| ins[0].put(&idx, &ins[1], true), &[&x, &src], cfg)?;

    let put_ow = x.put(&idx, &src, false)?;
    // pos 0 overwritten by src[1]=20 then src[3]=40 (40 wins); pos 2 -> 30; pos 5 -> 10
    assert_close_f64(
        "put.ow",
        &put_ow.to_f64_vec()?,
        &[40.0, 2.0, 30.0, 4.0, 5.0, 10.0],
        1e-12,
    );
    gradcheck(|ins| ins[0].put(&idx, &ins[1], false), &[&x, &src], cfg)?;

    // In-place put_
    let mut x_mut = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
    let v0 = x_mut.storage_version();
    x_mut.put_(&idx, &src, true)?;
    assert_eq!(x_mut.storage_version(), v0 + 1);
    assert_close_f64(
        "put_",
        &x_mut.to_f64_vec()?,
        &[61.0, 2.0, 33.0, 4.0, 5.0, 16.0],
        1e-12,
    );

    // OOB index error
    let oob = Tensor::from_i32(&[6], &[1], Device::Cpu)?;
    assert!(matches!(x.take(&oob), Err(FireError::OutOfBounds(_))));
    let one_src = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?;
    assert!(matches!(
        x.put(&oob, &one_src, false),
        Err(FireError::OutOfBounds(_))
    ));

    // masked_scatter with broadcast mask and extra source elements
    let mask = Tensor::from_bool(&[true, false, true], &[1, 3], Device::Cpu)?;
    let msrc = Tensor::from_f64(&[10.0, 20.0, 30.0, 40.0, 50.0], &[5], Device::Cpu)?
        .with_requires_grad(true);
    let ms_out = x.masked_scatter(&mask, &msrc)?;
    assert_close_f64(
        "masked_scatter",
        &ms_out.to_f64_vec()?,
        &[10.0, 2.0, 20.0, 30.0, 5.0, 40.0],
        1e-12,
    );
    gradcheck(
        |ins| ins[0].masked_scatter(&mask, &ins[1]),
        &[&x, &msrc],
        cfg,
    )?;

    // Insufficient source elements error
    let short_src = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
    assert!(matches!(
        x.masked_scatter(&mask, &short_src),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn unique_consecutive_flat_dim_and_nan() -> FireResult<()> {
    let a = Tensor::from_i32(&[1, 1, 2, 2, 3, 1, 1, 2], &[8], Device::Cpu)?;
    let (vals, inv, cnt) = a.unique_consecutive(true, true, None)?;
    assert_eq!(vals.to_i32_vec()?, vec![1, 2, 3, 1, 2]);
    assert_eq!(
        inv.ok_or_else(|| FireError::BackendError("missing inv".into()))?
            .to_i64_vec()?,
        vec![0, 0, 1, 1, 2, 3, 3, 4]
    );
    assert_eq!(
        cnt.ok_or_else(|| FireError::BackendError("missing cnt".into()))?
            .to_i64_vec()?,
        vec![2, 2, 1, 2, 1]
    );

    // Consecutive NaNs stay distinct; -0.0 and +0.0 collapse.
    let f = Tensor::from_f32(&[f32::NAN, f32::NAN, -0.0, 0.0, 1.0], &[5], Device::Cpu)?;
    let (fv, finv, fcnt) = f.unique_consecutive(true, true, None)?;
    assert_eq!(fv.dims(), &[4]);
    let f_out = fv.to_f32_vec()?;
    assert!(f_out[0].is_nan() && f_out[1].is_nan() && f_out[2] == 0.0 && f_out[3] == 1.0);
    assert_eq!(
        finv.ok_or_else(|| FireError::BackendError("missing finv".into()))?
            .to_i64_vec()?,
        vec![0, 1, 2, 2, 3]
    );
    assert_eq!(
        fcnt.ok_or_else(|| FireError::BackendError("missing fcnt".into()))?
            .to_i64_vec()?,
        vec![1, 1, 2, 1]
    );

    // Along dim = 0
    let m = Tensor::from_i32(&[1, 2, 1, 2, 3, 4, 1, 2], &[4, 2], Device::Cpu)?;
    let (mv, minv, mcnt) = m.unique_consecutive(true, true, Some(0))?;
    assert_eq!(mv.dims(), &[3, 2]);
    assert_eq!(mv.to_i32_vec()?, vec![1, 2, 3, 4, 1, 2]);
    assert_eq!(
        minv.ok_or_else(|| FireError::BackendError("missing minv".into()))?
            .to_i64_vec()?,
        vec![0, 0, 1, 2]
    );
    assert_eq!(
        mcnt.ok_or_else(|| FireError::BackendError("missing mcnt".into()))?
            .to_i64_vec()?,
        vec![2, 1, 1]
    );
    Ok(())
}

#[test]
fn view_scatters_select_slice_diagonal_gradcheck_and_create_graph() -> FireResult<()> {
    let cfg = GradcheckConfig::default();
    let x = Tensor::from_f64(
        &(0..12).map(|i| (i as f64) * 0.5 - 2.0).collect::<Vec<_>>(),
        &[3, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);

    // select_scatter
    let s_row =
        Tensor::from_f64(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let y_sel = x.select_scatter(&s_row, 0, -2)?;
    assert_close_f64(
        "select_scatter.row1",
        &y_sel.select(0, 1)?.to_f64_vec()?,
        &[10.0, 20.0, 30.0, 40.0],
        1e-12,
    );
    gradcheck(
        |ins| ins[0].select_scatter(&ins[1], 0, -2),
        &[&x, &s_row],
        cfg,
    )?;

    // slice_scatter step == 1 and step == 2
    let s_s1 = Tensor::from_f64(&[1.1, 2.2, 3.3, 4.4, 5.5, 6.6], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let y_s1 = x.slice_scatter(&s_s1, 1, Some(1), Some(3), 1)?;
    assert_eq!(y_s1.dims(), &[3, 4]);
    gradcheck(
        |ins| ins[0].slice_scatter(&ins[1], 1, Some(1), Some(3), 1),
        &[&x, &s_s1],
        cfg,
    )?;

    let y_s2 = x.slice_scatter(&s_s1, 1, Some(0), Some(4), 2)?;
    assert_eq!(y_s2.dims(), &[3, 4]);
    gradcheck(
        |ins| ins[0].slice_scatter(&ins[1], 1, Some(0), Some(4), 2),
        &[&x, &s_s1],
        cfg,
    )?;

    // diagonal_scatter with offset = 1
    let d_src = Tensor::from_f64(&[9.0, 8.0, 7.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let y_diag = x.diagonal_scatter(&d_src, 1, 0, 1)?;
    assert_close_f64(
        "diagonal_scatter",
        &y_diag.diagonal(1, 0, 1)?.to_f64_vec()?,
        &[9.0, 8.0, 7.0],
        1e-12,
    );
    gradcheck(
        |ins| ins[0].diagonal_scatter(&ins[1], 1, 0, 1),
        &[&x, &d_src],
        cfg,
    )?;

    // Higher-order `create_graph = true` on diagonal_scatter: y = diagonal_scatter(x^2, d^2)
    let sq = x.mul(&x)?.diagonal_scatter(&d_src.mul(&d_src)?, 1, 0, 1)?;
    let g1 = grad_ext(
        &[sq.sum_dims(&[], false)?],
        std::slice::from_ref(&d_src),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing g1".into()))?;
    assert!(g1.requires_grad());
    let g2 = grad_ext(
        &[g1.sum_dims(&[], false)?],
        std::slice::from_ref(&d_src),
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing g2".into()))?;
    assert_close_f64("diagonal_scatter.g2", &g2.to_f64_vec()?, &[2.0; 3], 1e-10);
    Ok(())
}

#[test]
fn blas_contractions_complex_vdot_nan_beta_and_pdist_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // bmm & baddbmm (including beta == 0.0 NaN guard)
    let b1 = Tensor::from_f64(
        &(0..12).map(|i| (i as f64) * 0.2 - 1.0).collect::<Vec<_>>(),
        &[2, 2, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let b2 = Tensor::from_f64(
        &(0..12).map(|i| (i as f64) * 0.15 - 0.5).collect::<Vec<_>>(),
        &[2, 3, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let bias =
        Tensor::from_f64(&[0.5, -0.3, 0.7, 0.2], &[1, 2, 2], Device::Cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].bmm(&ins[1]), &[&b1, &b2], cfg)?;
    gradcheck(
        |ins| ins[0].baddbmm(&ins[1], &ins[2], 1.5, 0.75),
        &[&bias, &b1, &b2],
        cfg,
    )?;
    let nan_bias = Tensor::full_with_dtype(&[2, 2, 2], f64::NAN, DType::F64, Device::Cpu)?;
    let no_nan = nan_bias.baddbmm(&b1, &b2, 0.0, 2.0)?;
    assert!(no_nan.to_f64_vec()?.iter().all(|v| v.is_finite()));

    // Strict rank & batch mismatch rejections for bmm/mm/mv
    let bad_batch = Tensor::zeros(&[1, 3, 2], DType::F64, Device::Cpu)?;
    assert!(matches!(
        b1.bmm(&bad_batch),
        Err(FireError::ShapeMismatch(_))
    ));

    // mm & mv
    let m1 = Tensor::from_f64(&[1.0, 2.0, 3.0, -1.0, 0.5, 2.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let m2 = Tensor::from_f64(&[0.5, -1.0, 2.0, 1.5, -0.5, 0.25], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let v = Tensor::from_f64(&[1.0, -2.0, 0.5], &[3], Device::Cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].mm(&ins[1]), &[&m1, &m2], cfg)?;
    let mv_out = m1.mv(&v)?;
    assert_eq!(mv_out.dims(), &[2]);
    gradcheck(|ins| ins[0].mv(&ins[1]), &[&m1, &v], cfg)?;

    // dot & vdot (real and Complex128 verifying conj difference)
    let v2 = Tensor::from_f64(&[0.4, 1.2, -0.8], &[3], Device::Cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].dot(&ins[1]), &[&v, &v2], cfg)?;
    gradcheck(|ins| ins[0].vdot(&ins[1]), &[&v, &v2], cfg)?;

    let c1 = Tensor::from_c128(&[(1.0, 2.0), (3.0, -1.0)], &[2], Device::Cpu)?;
    let c2 = Tensor::from_c128(&[(2.0, 1.0), (0.0, 4.0)], &[2], Device::Cpu)?;
    // dot: (1+2i)(2+i) + (3-i)(4i) = (0+5i) + (4+12i) = 4 + 17i
    let cdot = c1.dot(&c2)?.to_c128_vec()?;
    assert!((cdot[0].0 - 4.0).abs() < 1e-12 && (cdot[0].1 - 17.0).abs() < 1e-12);
    // vdot: (1-2i)(2+i) + (3+i)(4i) = (4-3i) + (-4+12i) = 0 + 9i
    let cvdot = c1.vdot(&c2)?.to_c128_vec()?;
    assert!((cvdot[0].0 - 0.0).abs() < 1e-12 && (cvdot[0].1 - 9.0).abs() < 1e-12);

    // inner (matrix-matrix and scalar-matrix)
    let m3 = Tensor::from_f64(&[0.3, -0.7, 1.1, 0.9, 0.2, -0.5], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(|ins| ins[0].inner(&ins[1]), &[&m1, &m3], cfg)?;
    let s0 = Tensor::from_f64(&[2.5], &[], Device::Cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].inner(&ins[1]), &[&s0, &m1], cfg)?;

    // addr (including beta == 0.0 NaN guard)
    let a_in = Tensor::from_f64(&[0.2, -0.4, 0.6], &[1, 3], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| ins[0].addr(&ins[1], &ins[2], 0.5, 1.5),
        &[&a_in, &v, &v2],
        cfg,
    )?;
    let nan_mat = Tensor::full_with_dtype(&[3, 3], f64::NAN, DType::F64, Device::Cpu)?;
    let addr_clean = nan_mat.addr(&v, &v2, 0.0, 1.0)?;
    assert!(addr_clean.to_f64_vec()?.iter().all(|x| x.is_finite()));

    // pdist (p = 1.0, 2.0, 1.5, inf)
    let pts = Tensor::from_f64(
        &[
            0.2, -0.8, 1.1, 1.5, 0.4, -0.3, -0.7, 1.3, 0.5, 2.0, -1.1, 0.9,
        ],
        &[4, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let pd2 = pts.pdist(2.0)?;
    assert_eq!(pd2.dims(), &[6]);
    for p in [1.0, 2.0, 1.5, f64::INFINITY] {
        gradcheck(|ins| ins[0].pdist(p), &[&pts], cfg)?;
    }
    assert!(matches!(
        pts.pdist(-1.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(v.pdist(2.0), Err(FireError::ShapeMismatch(_))));
    Ok(())
}

#[test]
fn igpu_zero_fallback_dropin_scatter_blas() -> FireResult<()> {
    if !fire_backend::igpu_is_available() {
        return Ok(());
    }
    let dev = Device::Igpu;
    let x =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?.with_requires_grad(true);
    let idx = Tensor::from_i32(&[0, 2, 1, 0, 1, 2], &[2, 3], dev)?;
    let src = Tensor::from_f32(&[0.5, 1.5, -0.5, 2.0, -1.0, 0.25], &[2, 3], dev)?
        .with_requires_grad(true);
    let seg_data = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[4, 2], dev)?
        .with_requires_grad(true);
    let seg_off = Tensor::from_i32(&[0, 2, 4], &[3], dev)?;
    let flat_idx = Tensor::from_i32(&[-1, 0, 2], &[3], dev)?;
    let flat_src = Tensor::from_f32(&[9.0, 8.0, 7.0], &[3], dev)?.with_requires_grad(true);
    let mask = Tensor::from_bool(&[true, false, true, false, true, false], &[2, 3], dev)?;
    let row = Tensor::from_f32(&[10.0, 20.0, 30.0], &[3], dev)?.with_requires_grad(true);
    let slice_s = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dev)?.with_requires_grad(true);
    let diag_s = Tensor::from_f32(&[9.0, 8.0], &[2], dev)?.with_requires_grad(true);
    let b1 = Tensor::from_f32(&[1.0; 12], &[2, 2, 3], dev)?.with_requires_grad(true);
    let b2 = Tensor::from_f32(&[0.5; 12], &[2, 3, 2], dev)?.with_requires_grad(true);
    let bias = Tensor::from_f32(&[0.1; 4], &[1, 2, 2], dev)?.with_requires_grad(true);
    let pts =
        Tensor::from_f32(&[0.1, 0.5, 1.2, -0.4, 2.0, 0.8], &[3, 2], dev)?.with_requires_grad(true);

    let fb_before = fire_backend::execution_stats().cpu_fallback_ops;

    let sr = x.scatter_reduce(1, &idx, &src, ScatterReduceMode::Sum, true)?;
    sr.sum_dims(&[], false)?.backward()?;

    let seg = seg_data.segment_reduce(SegmentReduceMode::Mean, None, Some(&seg_off), 0, None)?;
    seg.sum_dims(&[], false)?.backward()?;

    let tk = x.take(&flat_idx)?;
    tk.sum_dims(&[], false)?.backward()?;

    let pt = x.put(&flat_idx, &flat_src, false)?;
    pt.sum_dims(&[], false)?.backward()?;

    let ms = x.masked_scatter(&mask, &flat_src)?;
    ms.sum_dims(&[], false)?.backward()?;

    let ss = x.select_scatter(&row, 0, 1)?;
    ss.sum_dims(&[], false)?.backward()?;

    let sl = x.slice_scatter(&slice_s, 1, Some(0), Some(3), 2)?;
    sl.sum_dims(&[], false)?.backward()?;

    let ds = x.diagonal_scatter(&diag_s, 0, 0, 1)?;
    ds.sum_dims(&[], false)?.backward()?;

    let bb = bias.baddbmm(&b1, &b2, 1.0, 0.5)?;
    bb.sum_dims(&[], false)?.backward()?;

    let pd = pts.pdist(2.0)?;
    pd.sum_dims(&[], false)?.backward()?;

    let fb_after = fire_backend::execution_stats().cpu_fallback_ops;
    assert_eq!(
        fb_after - fb_before,
        0,
        "expected zero iGPU host fallbacks for Wave 11 Group 24B ops"
    );
    assert_close_f32(
        "igpu.diag",
        &ds.diagonal(0, 0, 1)?.to_f32_vec()?,
        &[9.0, 8.0],
        1e-4,
    );
    Ok(())
}

#[test]
fn wave11_remediation_offsets_overflow_beta0_grad_unique_empty_and_int_inner() -> FireResult<()> {
    // C1: crafted I64 offsets [0, i64::MAX, i64::MIN, 5] must error cleanly without panic/wrap
    let seg_data = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?;
    for bad_raw in [
        vec![0i64, i64::MAX, i64::MIN, 5],
        vec![0i64, 6, 5],
        vec![0i64, -1, 5],
    ] {
        let bad_off = Tensor::from_i64(&bad_raw, &[bad_raw.len()], Device::Cpu)?;
        assert!(
            matches!(
                seg_data.segment_reduce(SegmentReduceMode::Sum, None, Some(&bad_off), 0, None,),
                Err(FireError::InvalidArgument(_))
            ),
            "expected InvalidArgument for offsets {bad_raw:?}"
        );
    }

    // M4: baddbmm and addr preserve input in autograd when beta == 0.0 (even with NaN input)
    let nan_bias = Tensor::full_with_dtype(&[1, 2, 2], f64::NAN, DType::F64, Device::Cpu)?
        .with_requires_grad(true);
    let b1 = Tensor::ones(&[2, 2, 2], DType::F64, Device::Cpu)?.with_requires_grad(true);
    let b2 = Tensor::ones(&[2, 2, 2], DType::F64, Device::Cpu)?.with_requires_grad(true);
    let y_bb = nan_bias.baddbmm(&b1, &b2, 0.0, 2.0)?;
    assert!(y_bb.to_f64_vec()?.iter().all(|&v| (v - 4.0).abs() < 1e-12));
    let grads_bb = grad_ext(
        &[y_bb.sum_dims(&[], false)?],
        &[nan_bias.clone(), b1.clone(), b2.clone()],
        None,
        false,
        false,
        false,
    )?;
    let g_bias = grads_bb[0]
        .as_ref()
        .ok_or_else(|| FireError::BackendError("baddbmm beta=0 dropped bias grad".into()))?;
    assert_eq!(g_bias.dims(), &[1, 2, 2]);
    assert_close_f64(
        "baddbmm.beta0.g_bias",
        &g_bias.to_f64_vec()?,
        &[0.0; 4],
        0.0,
    );
    let g_b1 = grads_bb[1]
        .as_ref()
        .ok_or_else(|| FireError::BackendError("baddbmm beta=0 dropped b1 grad".into()))?;
    assert_close_f64("baddbmm.beta0.g_b1", &g_b1.to_f64_vec()?, &[4.0; 8], 1e-12);

    // When ONLY bias requires_grad and rhs does not, output still tracks bias with zero grad
    let b1_ng = Tensor::ones(&[2, 2, 2], DType::F64, Device::Cpu)?;
    let b2_ng = Tensor::ones(&[2, 2, 2], DType::F64, Device::Cpu)?;
    let y_bb_only = nan_bias.baddbmm(&b1_ng, &b2_ng, 0.0, 1.0)?;
    assert!(y_bb_only.requires_grad());
    let g_only = grad_ext(
        &[y_bb_only.sum_dims(&[], false)?],
        std::slice::from_ref(&nan_bias),
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing bias-only grad".into()))?;
    assert_close_f64(
        "baddbmm.beta0.bias_only",
        &g_only.to_f64_vec()?,
        &[0.0; 4],
        0.0,
    );

    let nan_addr =
        Tensor::full_with_dtype(&[2], f64::NAN, DType::F64, Device::Cpu)?.with_requires_grad(true);
    let v1 = Tensor::ones(&[2], DType::F64, Device::Cpu)?.with_requires_grad(true);
    let v2 = Tensor::ones(&[2], DType::F64, Device::Cpu)?.with_requires_grad(true);
    let y_addr = nan_addr.addr(&v1, &v2, 0.0, 2.0)?;
    assert!(y_addr
        .to_f64_vec()?
        .iter()
        .all(|&v| (v - 2.0).abs() < 1e-12));
    let grads_addr = grad_ext(
        &[y_addr.sum_dims(&[], false)?],
        &[nan_addr.clone(), v1.clone(), v2.clone()],
        None,
        false,
        false,
        false,
    )?;
    let g_addr_in = grads_addr[0]
        .as_ref()
        .ok_or_else(|| FireError::BackendError("addr beta=0 dropped input grad".into()))?;
    assert_eq!(g_addr_in.dims(), &[2]);
    assert_close_f64("addr.beta0.g_in", &g_addr_in.to_f64_vec()?, &[0.0; 2], 0.0);
    let g_v1 = grads_addr[1]
        .as_ref()
        .ok_or_else(|| FireError::BackendError("addr beta=0 dropped v1 grad".into()))?;
    assert_close_f64("addr.beta0.g_v1", &g_v1.to_f64_vec()?, &[4.0; 2], 1e-12);

    // Minor #6: unique_consecutive rejects unselected zero-sized dimensions
    let e_3_0 = Tensor::zeros(&[3, 0], DType::F32, Device::Cpu)?;
    assert!(matches!(
        e_3_0.unique_consecutive(true, true, Some(0)),
        Err(FireError::InvalidArgument(_))
    ));
    let (u_ok, _, _) = e_3_0.unique_consecutive(true, true, Some(1))?;
    assert_eq!(u_ok.dims(), &[3, 0]);
    let e_0_0 = Tensor::zeros(&[0, 0], DType::F32, Device::Cpu)?;
    assert!(matches!(
        e_0_0.unique_consecutive(true, true, Some(0)),
        Err(FireError::InvalidArgument(_))
    ));

    // Minor #5: inner supports integer dtypes (2D x 1D, 1D x 1D, 0D x 2D, and empty K=0)
    let ia = Tensor::from_i64(&[1, 2, 3, 4], &[2, 2], Device::Cpu)?;
    let ib = Tensor::from_i64(&[5, 6], &[2], Device::Cpu)?;
    let ic = ia.inner(&ib)?;
    assert_eq!(ic.dtype(), DType::I64);
    assert_eq!(ic.dims(), &[2]);
    assert_eq!(ic.to_i64_vec()?, vec![17, 39]);

    let i1 = Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?;
    let i2 = Tensor::from_i32(&[3, 4], &[2], Device::Cpu)?;
    let idot = i1.inner(&i2)?;
    assert_eq!(idot.dims(), &[] as &[usize]);
    assert_eq!(idot.to_i32_vec()?, vec![11]);

    let i0 = Tensor::from_i64(&[2], &[], Device::Cpu)?;
    let iscaled = i0.inner(&ia)?;
    assert_eq!(iscaled.dims(), &[2, 2]);
    assert_eq!(iscaled.to_i64_vec()?, vec![2, 4, 6, 8]);

    let ik0_a = Tensor::zeros(&[2, 0], DType::I64, Device::Cpu)?;
    let ik0_b = Tensor::zeros(&[3, 0], DType::I64, Device::Cpu)?;
    let ik0_out = ik0_a.inner(&ik0_b)?;
    assert_eq!(ik0_out.dims(), &[2, 3]);
    assert_eq!(ik0_out.to_i64_vec()?, vec![0; 6]);
    Ok(())
}
