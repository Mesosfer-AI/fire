use fire_types::{DType, Device, FireResult};

use super::*;
use crate::autograd::grad_ext;
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::tensor::Tensor;

fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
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
fn cdist_forward_norms_and_gradcheck_f64() -> FireResult<()> {
    let x1 = Tensor::from_f64(
        &[0.3, -1.2, 0.7, 1.5, 0.4, -0.6, -0.8, 1.1, 0.2],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let x2 = Tensor::from_f64(&[-0.5, 0.9, -0.4, 2.1, -0.3, 1.3], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);

    // Verify analytical values for p = 0, 1, 2, inf.
    let d0 = cdist(&x1, &x2, 0.0)?;
    assert_eq!(d0.dims(), &[3, 2]);
    assert_close_f64("cdist.p0", &d0.to_f64_vec()?, &[3.0; 6], 1e-12);

    let d2 = cdist(&x1, &x2, 2.0)?;
    let expected_d2_00 =
        ((0.3f64 + 0.5).powi(2) + (-1.2f64 - 0.9).powi(2) + (0.7f64 + 0.4).powi(2)).sqrt();
    assert!((d2.to_f64_vec()?[0] - expected_d2_00).abs() < 1e-12);

    let cfg = GradcheckConfig::default();
    for p in [1.0, 2.0, 1.5, 3.0, f64::INFINITY] {
        gradcheck(|ins| cdist(&ins[0], &ins[1], p), &[&x1, &x2], cfg)?;
    }

    // Batched broadcast gradcheck: [2, 1, 3, 2] x [1, 3, 2, 2] -> [2, 3, 3, 2]
    let bx1 = Tensor::from_f64(
        &[
            0.2, -0.7, 1.3, 0.4, -0.9, 1.1, -0.3, 0.8, 0.5, -1.4, 1.7, 0.1,
        ],
        &[2, 1, 3, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let bx2 = Tensor::from_f64(
        &[
            -1.1, 0.6, 0.9, -0.2, -0.4, 1.5, 1.8, -0.8, 0.1, 0.3, -1.2, -0.5,
        ],
        &[1, 3, 2, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let bd = cdist(&bx1, &bx2, 2.0)?;
    assert_eq!(bd.dims(), &[2, 3, 3, 2]);
    gradcheck(|ins| cdist(&ins[0], &ins[1], 2.0), &[&bx1, &bx2], cfg)?;

    // Self-distance with zero diagonal must produce finite zero-guarded gradients.
    let sx =
        Tensor::from_f64(&[0.0, 1.0, 2.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let sd = cdist(&sx, &sx, 2.0)?;
    sd.sum_dims(&[], false)?.backward()?;
    let sg = sx.grad().expect("self cdist grad").to_f64_vec()?;
    assert!(
        sg.iter().all(|v| v.is_finite()),
        "non-finite self-cdist grad: {sg:?}"
    );

    // Higher-order `create_graph = true` verification for cdist (p = 2.0, 1.5, 3.0)
    // Verify 2nd derivative via central finite difference of first-order gradients.
    for p in [2.0, 1.5, 3.0] {
        let hx1 = Tensor::from_f64(&[0.4, -0.9, 1.2, -0.3], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let hx2 = Tensor::from_f64(&[-0.6, 0.5, 0.2, -1.1], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let w = Tensor::from_f64(&[1.1, -0.7, 0.5, 1.3], &[2, 2], Device::Cpu)?;
        let g1 = grad_ext(
            &[cdist(&hx1, &hx2, p)?.mul(&w)?.sum_dims(&[], false)?],
            &[hx1.clone(), hx2.clone()],
            None,
            false,
            true,
            false,
        )?;
        let g1_x1 = g1[0].clone().expect("cdist g1_x1");
        assert!(g1_x1.requires_grad(), "cdist(p={p}) g1 must require grad");
        let v = Tensor::from_f64(&[0.8, -0.4, 1.2, 0.6], &[2, 2], Device::Cpu)?;
        let g2 = grad_ext(
            &[g1_x1.mul(&v)?.sum_dims(&[], false)?],
            std::slice::from_ref(&hx1),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("cdist g2_x1")
            .to_f64_vec()?;

        // Finite-difference check on scalar functional f(x1) = <dL/dx1(x1), v>.
        let eps = 1e-6_f64;
        let base = hx1.to_f64_vec()?;
        let mut num_g2 = vec![0.0_f64; 4];
        for idx in 0..4 {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[idx] += eps;
            minus[idx] -= eps;
            let eval_f = |vals: &[f64]| -> FireResult<f64> {
                let tx1 = Tensor::from_f64(vals, &[2, 2], Device::Cpu)?.with_requires_grad(true);
                let tx2 = hx2.detach();
                let g = grad_ext(
                    &[cdist(&tx1, &tx2, p)?.mul(&w)?.sum_dims(&[], false)?],
                    std::slice::from_ref(&tx1),
                    None,
                    false,
                    false,
                    false,
                )?[0]
                    .clone()
                    .expect("fd g1");
                Ok(g.mul(&v)?.sum_dims(&[], false)?.to_f64_vec()?[0])
            };
            num_g2[idx] = (eval_f(&plus)? - eval_f(&minus)?) / (2.0 * eps);
        }
        assert_close_f64(&format!("cdist(p={p}).create_graph.g2"), &g2, &num_g2, 1e-5);
    }

    // Meta device shape inference.
    let m1 = Tensor::zeros(&[2, 1, 4, 3], DType::F32, Device::Meta)?;
    let m2 = Tensor::zeros(&[1, 5, 7, 3], DType::F32, Device::Meta)?;
    let mout = cdist(&m1, &m2, 2.0)?;
    assert_eq!(mout.dims(), &[2, 5, 4, 7]);
    assert_eq!(mout.device(), Device::Meta);
    Ok(())
}

#[test]
fn tensordot_modes_edge_cases_and_gradcheck_f64() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // Standard count = 2 contraction: [2, 3, 4] x [3, 4, 5] -> [2, 5]
    let a = Tensor::from_f64(
        &(0..24).map(|i| (i as f64) * 0.13 - 1.1).collect::<Vec<_>>(),
        &[2, 3, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let b = Tensor::from_f64(
        &(0..60).map(|i| (i as f64) * 0.07 - 1.5).collect::<Vec<_>>(),
        &[3, 4, 5],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let out = tensordot(&a, &b, TensordotDims::Count(2))?;
    let ref_ein = crate::ops::scan_einsum::einsum("ijk,jkl->il", &[&a, &b])?;
    assert_eq!(out.dims(), &[2, 5]);
    assert_close_f64(
        "tensordot.count2",
        &out.to_f64_vec()?,
        &ref_ein.to_f64_vec()?,
        1e-11,
    );
    gradcheck(
        |ins| tensordot(&ins[0], &ins[1], TensordotDims::Count(2)),
        &[&a, &b],
        cfg,
    )?;

    // Explicit negative & reordered axes: [2, 3, 4] x [4, 2, 5] contracting (2, 0) with (0, 1) -> [3, 5]
    let c = Tensor::from_f64(
        &(0..40).map(|i| (i as f64) * 0.11 - 0.8).collect::<Vec<_>>(),
        &[4, 2, 5],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let out_ax = tensordot(&a, &c, TensordotDims::Axes(vec![-1, 0], vec![0, -2]))?;
    let ref_ax = crate::ops::scan_einsum::einsum("ijk,kil->jl", &[&a, &c])?;
    assert_eq!(out_ax.dims(), &[3, 5]);
    assert_close_f64(
        "tensordot.axes",
        &out_ax.to_f64_vec()?,
        &ref_ax.to_f64_vec()?,
        1e-11,
    );
    gradcheck(
        |ins| {
            tensordot(
                &ins[0],
                &ins[1],
                TensordotDims::Axes(vec![-1, 0], vec![0, -2]),
            )
        },
        &[&a, &c],
        cfg,
    )?;

    // Outer product (Count(0)): [2, 3] x [4] -> [2, 3, 4]
    let u = Tensor::from_f64(&[1.0, -2.0, 0.5, 3.0, -1.5, 2.5], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let v = Tensor::from_f64(&[0.5, -1.0, 2.0, 1.5], &[4], Device::Cpu)?.with_requires_grad(true);
    let outer = tensordot(&u, &v, TensordotDims::Count(0))?;
    let ref_outer = crate::ops::scan_einsum::einsum("ij,k->ijk", &[&u, &v])?;
    assert_eq!(outer.dims(), &[2, 3, 4]);
    assert_close_f64(
        "tensordot.outer",
        &outer.to_f64_vec()?,
        &ref_outer.to_f64_vec()?,
        1e-12,
    );
    gradcheck(
        |ins| tensordot(&ins[0], &ins[1], TensordotDims::Count(0)),
        &[&u, &v],
        cfg,
    )?;

    // Full contraction to 0-D scalar: [2, 3] x [2, 3] -> []
    let w = Tensor::from_f64(&[0.4, 1.2, -0.7, 0.3, 2.1, -0.5], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let scalar = tensordot(&u, &w, TensordotDims::Count(2))?;
    assert_eq!(scalar.dims(), &[] as &[usize]);
    gradcheck(
        |ins| tensordot(&ins[0], &ins[1], TensordotDims::Count(2)),
        &[&u, &w],
        cfg,
    )?;

    // Error checks: duplicate dim, shape mismatch, rank overflow, mismatched axes lengths.
    assert!(tensordot(&a, &b, TensordotDims::Axes(vec![0, 0], vec![0, 1])).is_err());
    assert!(tensordot(&a, &b, TensordotDims::Axes(vec![0], vec![0, 1])).is_err());
    assert!(tensordot(&a, &b, TensordotDims::Count(4)).is_err());
    assert!(tensordot(&a, &b, TensordotDims::Count(1)).is_err()); // 4 != 3
    Ok(())
}

#[test]
fn searchsorted_and_bucketize_edge_cases() -> FireResult<()> {
    let seq = Tensor::from_f32(&[1.0, 3.0, 5.0, 7.0], &[4], Device::Cpu)?;
    let vals = Tensor::from_f32(&[0.0, 1.0, 3.0, 4.0, 7.0, 9.0, f32::NAN], &[7], Device::Cpu)?;

    let left_i64 = searchsorted(&seq, &vals, false, false)?;
    assert_eq!(left_i64.dtype(), DType::I64);
    assert_eq!(left_i64.to_i64_vec()?, vec![0, 0, 1, 2, 3, 4, 4]);

    let right_i32 = searchsorted(&seq, &vals, true, true)?;
    assert_eq!(right_i32.dtype(), DType::I32);
    assert_eq!(right_i32.to_i32_vec()?, vec![0, 1, 2, 2, 4, 4, 4]);

    // 2-D batched searchsorted.
    let seq2d = Tensor::from_f32(&[1.0, 3.0, 5.0, 2.0, 4.0, 6.0], &[2, 3], Device::Cpu)?;
    let vals2d = Tensor::from_f32(&[3.0, 0.0, 4.0, 7.0], &[2, 2], Device::Cpu)?;
    let out2d = searchsorted(&seq2d, &vals2d, false, false)?;
    assert_eq!(out2d.dims(), &[2, 2]);
    assert_eq!(out2d.to_i64_vec()?, vec![1, 0, 1, 3]);

    // bucketize delegates to 1-D searchsorted and rejects 2-D boundaries.
    let b_out = bucketize(&vals, &seq, true, true)?;
    assert_eq!(b_out.dtype(), DType::I32);
    assert_eq!(b_out.to_i32_vec()?, vec![0, 1, 2, 2, 4, 4, 4]);
    assert!(bucketize(&vals2d, &seq2d, false, false).is_err());

    // Meta device.
    let m_seq = Tensor::zeros(&[5], DType::F32, Device::Meta)?;
    let m_val = Tensor::zeros(&[2, 3], DType::F32, Device::Meta)?;
    let m_res = bucketize(&m_val, &m_seq, true, false)?;
    assert_eq!(m_res.dims(), &[2, 3]);
    assert_eq!(m_res.dtype(), DType::I32);
    Ok(())
}

#[test]
fn histc_and_histogram_modes_and_errors() -> FireResult<()> {
    let x = Tensor::from_f32(&[1.0, 2.0, 1.0, 4.0], &[4], Device::Cpu)?;
    let hc = histc(&x, 4, 0.0, 4.0)?;
    assert_eq!(hc.dims(), &[4]);
    assert_close_f32("histc", &hc.to_f32_vec()?, &[0.0, 2.0, 1.0, 1.0], 1e-6);

    // Auto-range histc when min == max == 0.0.
    let hc_auto = histc(&x, 3, 0.0, 0.0)?;
    assert_close_f32("histc.auto", &hc_auto.to_f32_vec()?, &[2.0, 1.0, 1.0], 1e-6);

    // General histogram with uniform bins, weights, and density.
    let weights = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
    let (h_w, edges) = histogram(
        &x,
        HistogramBins::Count(2),
        Some((0.0, 4.0)),
        Some(&weights),
        false,
    )?;
    assert_eq!(h_w.dims(), &[2]);
    assert_eq!(edges.dims(), &[3]);
    assert_close_f32(
        "histogram.edges",
        &edges.to_f32_vec()?,
        &[0.0, 2.0, 4.0],
        1e-6,
    );
    assert_close_f32("histogram.weighted", &h_w.to_f32_vec()?, &[4.0, 6.0], 1e-6);

    // Explicit non-uniform bin_edges with density = true (integral = 1.0).
    let custom_edges = Tensor::from_f32(&[0.0, 1.5, 4.0], &[3], Device::Cpu)?;
    let (h_d, e_d) = histogram(&x, HistogramBins::Edges(&custom_edges), None, None, true)?;
    assert_close_f32(
        "histogram.custom_edges",
        &e_d.to_f32_vec()?,
        &[0.0, 1.5, 4.0],
        1e-6,
    );
    let hd_vals = h_d.to_f32_vec()?;
    let integral = hd_vals[0] * 1.5 + hd_vals[1] * 2.5;
    assert!((integral - 1.0).abs() < 1e-5, "density integral={integral}");

    // Invalid range + explicit edges rejected.
    assert!(histogram(
        &x,
        HistogramBins::Edges(&custom_edges),
        Some((0.0, 4.0)),
        None,
        false
    )
    .is_err());
    assert!(histc(&x, 0, 0.0, 1.0).is_err());
    Ok(())
}

#[test]
fn isin_normal_invert_empty_and_nan() -> FireResult<()> {
    let elems = Tensor::from_i32(&[1, 2, 3, 4, 5, 6], &[2, 3], Device::Cpu)?;
    let test = Tensor::from_i32(&[2, 4, 6], &[3], Device::Cpu)?;

    let mask = isin(&elems, &test, false, false)?;
    assert_eq!(mask.dtype(), DType::Bool);
    assert_eq!(mask.dims(), &[2, 3]);
    assert_eq!(
        mask.to_bool_vec()?,
        vec![false, true, false, true, false, true]
    );

    let inv = isin(&elems, &test, true, true)?;
    assert_eq!(
        inv.to_bool_vec()?,
        vec![true, false, true, false, true, false]
    );

    let empty_test = Tensor::zeros(&[0], DType::I32, Device::Cpu)?;
    assert_eq!(
        isin(&elems, &empty_test, false, false)?.to_bool_vec()?,
        vec![false; 6]
    );
    assert_eq!(
        isin(&elems, &empty_test, false, true)?.to_bool_vec()?,
        vec![true; 6]
    );

    // NaN != NaN per IEEE-754 / PyTorch parity.
    let f_elems = Tensor::from_f32(&[f32::NAN, -0.0, 2.0], &[3], Device::Cpu)?;
    let f_test = Tensor::from_f32(&[f32::NAN, 0.0], &[2], Device::Cpu)?;
    assert_eq!(
        isin(&f_elems, &f_test, false, false)?.to_bool_vec()?,
        vec![false, true, false]
    );
    Ok(())
}

#[test]
fn meshgrid_and_cartesian_prod_zero_copy_and_gradcheck() -> FireResult<()> {
    let x = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let y = Tensor::from_f64(&[4.0, 5.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let z = Tensor::from_f64(&[6.0, 7.0], &[2], Device::Cpu)?.with_requires_grad(true);

    let ij = meshgrid(&[&x, &y], MeshgridIndexing::Ij)?;
    assert_eq!(ij.len(), 2);
    assert_eq!(ij[0].dims(), &[3, 2]);
    assert_eq!(ij[1].dims(), &[3, 2]);
    assert!(ij[0].is_view() && ij[0].storage_id() == x.storage_id());
    assert!(ij[1].is_view() && ij[1].storage_id() == y.storage_id());
    assert_close_f64(
        "meshgrid.ij.0",
        &ij[0].to_f64_vec()?,
        &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        1e-12,
    );
    assert_close_f64(
        "meshgrid.ij.1",
        &ij[1].to_f64_vec()?,
        &[4.0, 5.0, 4.0, 5.0, 4.0, 5.0],
        1e-12,
    );

    let xy = meshgrid(&[&x, &y, &z], MeshgridIndexing::Xy)?;
    assert_eq!(xy[0].dims(), &[2, 3, 2]);
    assert_eq!(xy[1].dims(), &[2, 3, 2]);
    assert_eq!(xy[2].dims(), &[2, 3, 2]);

    // Single tensor meshgrid (even with Xy) has shape [3].
    let single = meshgrid(&[&x], MeshgridIndexing::Xy)?;
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].dims(), &[3]);

    let cfg = GradcheckConfig::default();
    gradcheck(
        |ins| {
            let gs = meshgrid(&[&ins[0], &ins[1]], MeshgridIndexing::Xy)?;
            gs[0].mul(&gs[1])
        },
        &[&x, &y],
        cfg,
    )?;

    // cartesian_prod: 1 tensor -> clone [N]; 2 tensors -> [N*M, 2].
    let cp1 = cartesian_prod(&[&x])?;
    assert_eq!(cp1.dims(), &[3]);
    assert_ne!(cp1.storage_id(), x.storage_id());
    assert_close_f64(
        "cartesian_prod.1",
        &cp1.to_f64_vec()?,
        &[1.0, 2.0, 3.0],
        1e-12,
    );

    let cp2 = cartesian_prod(&[&x, &y])?;
    assert_eq!(cp2.dims(), &[6, 2]);
    assert_close_f64(
        "cartesian_prod.2",
        &cp2.to_f64_vec()?,
        &[1.0, 4.0, 1.0, 5.0, 2.0, 4.0, 2.0, 5.0, 3.0, 4.0, 3.0, 5.0],
        1e-12,
    );
    gradcheck(|ins| cartesian_prod(&[&ins[0], &ins[1]]), &[&x, &y], cfg)?;

    // A10-B M6: 0-D scalar inputs accepted by meshgrid (normalized via unsqueeze(0)),
    // while cartesian_prod still rejects 0-D inputs cleanly.
    let s0 = Tensor::from_f64(&[9.0], &[], Device::Cpu)?.with_requires_grad(true);
    let mg0_single = meshgrid(&[&s0], MeshgridIndexing::Ij)?;
    assert_eq!(mg0_single.len(), 1);
    assert_eq!(mg0_single[0].dims(), &[1]);
    assert_close_f64(
        "meshgrid.0d.single",
        &mg0_single[0].to_f64_vec()?,
        &[9.0],
        1e-12,
    );

    let mg0_ij = meshgrid(&[&s0, &y], MeshgridIndexing::Ij)?;
    assert_eq!(mg0_ij[0].dims(), &[1, 2]);
    assert_eq!(mg0_ij[1].dims(), &[1, 2]);
    assert_close_f64(
        "meshgrid.0d.ij.0",
        &mg0_ij[0].to_f64_vec()?,
        &[9.0, 9.0],
        1e-12,
    );
    assert_close_f64(
        "meshgrid.0d.ij.1",
        &mg0_ij[1].to_f64_vec()?,
        &[4.0, 5.0],
        1e-12,
    );

    let mg0_xy = meshgrid(&[&s0, &y], MeshgridIndexing::Xy)?;
    assert_eq!(mg0_xy[0].dims(), &[2, 1]);
    assert_eq!(mg0_xy[1].dims(), &[2, 1]);
    gradcheck(
        |ins| {
            let gs = meshgrid(&[&ins[0], &ins[1]], MeshgridIndexing::Ij)?;
            gs[0].mul(&gs[1])
        },
        &[&s0, &y],
        cfg,
    )?;
    assert!(cartesian_prod(&[&s0, &y]).is_err());

    // Error checks: empty list, non-1D input.
    assert!(meshgrid(&[], MeshgridIndexing::Ij).is_err());
    assert!(cartesian_prod(&[]).is_err());
    let mat = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?;
    assert!(meshgrid(&[&mat], MeshgridIndexing::Ij).is_err());
    assert!(cartesian_prod(&[&mat]).is_err());
    Ok(())
}

#[test]
fn block_diag_0d_1d_2d_empty_and_gradcheck() -> FireResult<()> {
    let empty = block_diag(&[])?;
    assert_eq!(empty.dims(), &[1, 0]);
    assert_eq!(empty.dtype(), DType::F32);

    let s0 = Tensor::from_f64(&[5.0], &[], Device::Cpu)?.with_requires_grad(true);
    let v1 = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let m2 =
        Tensor::from_f64(&[3.0, 4.0, 6.0, 7.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);

    let bd = block_diag(&[&s0, &v1, &m2])?;
    assert_eq!(bd.dims(), &[4, 5]);
    let expected = [
        5.0, 0.0, 0.0, 0.0, 0.0, // s0 -> [1, 1]
        0.0, 1.0, 2.0, 0.0, 0.0, // v1 -> [1, 2]
        0.0, 0.0, 0.0, 3.0, 4.0, // m2 row 0
        0.0, 0.0, 0.0, 6.0, 7.0, // m2 row 1
    ];
    assert_close_f64("block_diag.mixed", &bd.to_f64_vec()?, &expected, 1e-12);

    let cfg = GradcheckConfig::default();
    gradcheck(
        |ins| block_diag(&[&ins[0], &ins[1], &ins[2]]),
        &[&s0, &v1, &m2],
        cfg,
    )?;

    // Higher-order autograd (`create_graph = true`).
    let x2 = Tensor::from_f64(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let bd2 = block_diag(&[&x2, &x2])?;
    let loss = bd2.mul(&bd2)?.sum_dims(&[], false)?; // 2 * (x0^2 + x1^2)
    let g1 = grad_ext(&[loss], std::slice::from_ref(&x2), None, false, true, false)?[0]
        .clone()
        .expect("g1");
    assert_close_f64("block_diag.g1", &g1.to_f64_vec()?, &[8.0, 12.0], 1e-10);
    let g2 = grad_ext(
        &[g1.sum_dims(&[], false)?],
        &[x2],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("g2");
    assert_close_f64("block_diag.g2", &g2.to_f64_vec()?, &[4.0, 4.0], 1e-10);

    // A10-B M4: Complex64 / Complex128 & mixed float+complex preserve autograd
    let re1 = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let im1 = Tensor::from_f32(&[3.0, -4.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let c64 = crate::ops::complex_fft::complex(&re1, &im1)?;
    let f32_blk = Tensor::from_f32(&[5.0, 6.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
    let bd_c = block_diag(&[&c64, &f32_blk])?;
    assert_eq!(bd_c.dtype(), DType::Complex64);
    assert_eq!(bd_c.dims(), &[2, 4]);
    assert!(bd_c.requires_grad());
    bd_c.real()?.sum_dims(&[], false)?.backward()?;
    assert_close_f32(
        "block_diag.c64.re",
        &re1.grad().expect("re1 grad").to_f32_vec()?,
        &[1.0, 1.0],
        1e-6,
    );
    assert_close_f32(
        "block_diag.c64.im",
        &im1.grad().expect("im1 grad").to_f32_vec()?,
        &[0.0, 0.0],
        1e-6,
    );
    assert_close_f32(
        "block_diag.c64.f32",
        &f32_blk.grad().expect("f32_blk grad").to_f32_vec()?,
        &[1.0, 1.0],
        1e-6,
    );

    let re2 = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let im2 = Tensor::from_f64(&[-3.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let c128 = crate::ops::complex_fft::complex(&re2, &im2)?;
    let bd_c128 = block_diag(&[&c128])?;
    assert_eq!(bd_c128.dtype(), DType::Complex128);
    assert!(bd_c128.requires_grad());
    bd_c128.imag()?.sum_dims(&[], false)?.backward()?;
    assert_close_f64(
        "block_diag.c128.im",
        &im2.grad().expect("im2 grad").to_f64_vec()?,
        &[1.0],
        1e-12,
    );

    // 3-D tensor rejected.
    let t3 = Tensor::zeros(&[2, 2, 2], DType::F32, Device::Cpu)?;
    assert!(block_diag(&[&t3]).is_err());
    Ok(())
}

#[test]
fn vander_increasing_decreasing_int_zero_and_gradcheck() -> FireResult<()> {
    let x = Tensor::from_f64(&[-2.0, 0.0, 1.5, 3.0], &[4], Device::Cpu)?.with_requires_grad(true);

    // Default N = M = 4, decreasing.
    let v_dec = vander(&x, None, false)?;
    assert_eq!(v_dec.dims(), &[4, 4]);
    assert_close_f64(
        "vander.dec",
        &v_dec.to_f64_vec()?,
        &[
            -8.0, 4.0, -2.0, 1.0, // (-2)^3..0
            0.0, 0.0, 0.0, 1.0, // 0^3..0 (0^0 = 1)
            3.375, 2.25, 1.5, 1.0, // 1.5^3..0
            27.0, 9.0, 3.0, 1.0, // 3^3..0
        ],
        1e-12,
    );

    // Explicit N = 5, increasing.
    let v_inc = vander(&x, Some(5), true)?;
    assert_eq!(v_inc.dims(), &[4, 5]);
    assert_close_f64(
        "vander.inc.row0",
        &v_inc.to_f64_vec()?[..5],
        &[1.0, -2.0, 4.0, -8.0, 16.0],
        1e-12,
    );

    let cfg = GradcheckConfig::default();
    gradcheck(|ins| vander(&ins[0], None, false), &[&x], cfg)?;
    gradcheck(|ins| vander(&ins[0], Some(5), true), &[&x], cfg)?;
    gradcheck(|ins| vander(&ins[0], Some(1), false), &[&x], cfg)?;

    // Edge cases: N = 0, empty input, integer input, non-1D rejected.
    let v0 = vander(&x, Some(0), false)?;
    assert_eq!(v0.dims(), &[4, 0]);
    let empty = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
    assert_eq!(vander(&empty, Some(3), true)?.dims(), &[0, 3]);

    let xi = Tensor::from_i64(&[1, 2, 3], &[3], Device::Cpu)?;
    let vi = vander(&xi, Some(3), false)?;
    assert_eq!(vi.dtype(), DType::I64);
    assert_eq!(vi.to_i64_vec()?, vec![1, 1, 1, 4, 2, 1, 9, 3, 1]);

    // A10-B M5: All integer/bool inputs (I8, U8, I32, I64, Bool) promote to I64
    let xi8 = Tensor::from_i8(&[10, 20], &[2], Device::Cpu)?;
    let vi8 = vander(&xi8, Some(3), false)?;
    assert_eq!(vi8.dtype(), DType::I64);
    assert_eq!(vi8.to_i64_vec()?, vec![100, 10, 1, 400, 20, 1]);

    let xu8 = Tensor::from_bytes(&[16u8, 20u8], &[2], DType::U8, Device::Cpu)?;
    let vu8 = vander(&xu8, Some(3), true)?;
    assert_eq!(vu8.dtype(), DType::I64);
    assert_eq!(vu8.to_i64_vec()?, vec![1, 16, 256, 1, 20, 400]);

    let xi32 = Tensor::from_i32(&[1000, 2000], &[2], Device::Cpu)?;
    let vi32 = vander(&xi32, Some(4), false)?;
    assert_eq!(vi32.dtype(), DType::I64);
    assert_eq!(
        vi32.to_i64_vec()?,
        vec![
            1_000_000_000,
            1_000_000,
            1000,
            1,
            8_000_000_000,
            4_000_000,
            2000,
            1
        ]
    );

    let xb = Tensor::from_bool(&[false, true], &[2], Device::Cpu)?;
    let vb = vander(&xb, Some(3), true)?;
    assert_eq!(vb.dtype(), DType::I64);
    assert_eq!(vb.to_i64_vec()?, vec![1, 0, 0, 1, 1, 1]);

    let m2d = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?;
    assert!(vander(&m2d, None, false).is_err());
    Ok(())
}

#[test]
fn group20_search_grid_ops_igpu_zero_fallback() -> FireResult<()> {
    if !fire_backend::igpu_is_available() {
        return Ok(());
    }
    let dev = Device::Igpu;

    let x1_cpu = Tensor::from_f32(&[0.5, -1.0, 2.0, 1.5, 0.25, -0.5], &[2, 3], Device::Cpu)?;
    let x2_cpu = Tensor::from_f32(&[-0.5, 0.5, 1.0, 2.5, -1.5, 0.0], &[2, 3], Device::Cpu)?;
    let a_cpu = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
    let b_cpu = Tensor::from_f32(&[0.5, -1.0, 2.0, 1.5, -0.5, 1.0], &[3, 2], Device::Cpu)?;
    let seq_cpu = Tensor::from_f32(&[1.0, 3.0, 5.0, 7.0], &[4], Device::Cpu)?;
    let vals_cpu = Tensor::from_f32(&[0.5, 3.0, 5.5, 8.0], &[4], Device::Cpu)?;
    let hist_in_cpu = Tensor::from_f32(&[0.5, 1.5, 1.7, 3.9], &[4], Device::Cpu)?;
    let test_set_cpu = Tensor::from_f32(&[1.0, 3.0, 7.0], &[3], Device::Cpu)?;
    let g1_cpu = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
    let g2_cpu = Tensor::from_f32(&[4.0, 5.0], &[2], Device::Cpu)?;

    let x1_gpu = x1_cpu.to_device(dev)?.with_requires_grad(true);
    let x2_gpu = x2_cpu.to_device(dev)?.with_requires_grad(true);
    let a_gpu = a_cpu.to_device(dev)?.with_requires_grad(true);
    let b_gpu = b_cpu.to_device(dev)?.with_requires_grad(true);
    let seq_gpu = seq_cpu.to_device(dev)?;
    let vals_gpu = vals_cpu.to_device(dev)?;
    let hist_in_gpu = hist_in_cpu.to_device(dev)?;
    let test_set_gpu = test_set_cpu.to_device(dev)?;
    let g1_gpu = g1_cpu.to_device(dev)?.with_requires_grad(true);
    let g2_gpu = g2_cpu.to_device(dev)?.with_requires_grad(true);

    let fb_before = fire_backend::execution_stats().cpu_fallback_ops;

    // 1. cdist forward + backward + create_graph = true (p = 2.0 and p = 1.5)
    let d_gpu = cdist(&x1_gpu, &x2_gpu, 2.0)?;
    d_gpu.sum_dims(&[], false)?.backward()?;
    let cdist_g1_gpu = grad_ext(
        &[cdist(&x1_gpu, &x2_gpu, 1.5)?.sum_dims(&[], false)?],
        std::slice::from_ref(&x1_gpu),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("igpu cdist g1");
    let _cdist_g2_gpu = grad_ext(
        &[cdist_g1_gpu.sum_dims(&[], false)?],
        std::slice::from_ref(&x1_gpu),
        None,
        false,
        false,
        false,
    )?;

    // 2. tensordot forward + backward
    let td_gpu = tensordot(&a_gpu, &b_gpu, TensordotDims::Count(1))?;
    td_gpu.sum_dims(&[], false)?.backward()?;

    // 3. searchsorted & bucketize
    let ss_gpu = searchsorted(&seq_gpu, &vals_gpu, false, false)?;
    let bk_gpu = bucketize(&vals_gpu, &seq_gpu, true, true)?;

    // 4. histc & histogram
    let hc_gpu = histc(&hist_in_gpu, 4, 0.0, 4.0)?;
    let (hg_gpu, he_gpu) = histogram(
        &hist_in_gpu,
        HistogramBins::Count(4),
        Some((0.0, 4.0)),
        None,
        false,
    )?;

    // 5. isin
    let isin_gpu = isin(&vals_gpu, &test_set_gpu, false, false)?;

    // 6. meshgrid & cartesian_prod
    let mg_gpu = meshgrid(&[&g1_gpu, &g2_gpu], MeshgridIndexing::Xy)?;
    let cp_gpu = cartesian_prod(&[&g1_gpu, &g2_gpu])?;

    // 7. block_diag forward + backward
    let bd_gpu = block_diag(&[&g1_gpu, &a_gpu])?;
    bd_gpu.sum_dims(&[], false)?.backward()?;

    // 8. vander forward + backward
    let vd_gpu = vander(&g1_gpu, Some(4), false)?;
    vd_gpu.sum_dims(&[], false)?.backward()?;

    let fb_after = fire_backend::execution_stats().cpu_fallback_ops;
    assert_eq!(
        fb_after - fb_before,
        0,
        "expected zero OpenCL iGPU CPU fallbacks across all Group 20 search/grid/distance ops"
    );

    // Verify numerical parity against CPU.
    assert_close_f32(
        "igpu.cdist",
        &d_gpu.to_f32_vec()?,
        &cdist(&x1_cpu, &x2_cpu, 2.0)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu.tensordot",
        &td_gpu.to_f32_vec()?,
        &tensordot(&a_cpu, &b_cpu, TensordotDims::Count(1))?.to_f32_vec()?,
        1e-4,
    );
    assert_eq!(
        ss_gpu.to_i64_vec()?,
        searchsorted(&seq_cpu, &vals_cpu, false, false)?.to_i64_vec()?
    );
    assert_eq!(
        bk_gpu.to_i32_vec()?,
        bucketize(&vals_cpu, &seq_cpu, true, true)?.to_i32_vec()?
    );
    assert_close_f32(
        "igpu.histc",
        &hc_gpu.to_f32_vec()?,
        &histc(&hist_in_cpu, 4, 0.0, 4.0)?.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "igpu.histogram",
        &hg_gpu.to_f32_vec()?,
        &histogram(
            &hist_in_cpu,
            HistogramBins::Count(4),
            Some((0.0, 4.0)),
            None,
            false,
        )?
        .0
        .to_f32_vec()?,
        1e-5,
    );
    assert_eq!(he_gpu.dims(), &[5]);
    assert_eq!(
        isin_gpu.to_bool_vec()?,
        isin(&vals_cpu, &test_set_cpu, false, false)?.to_bool_vec()?
    );
    assert_eq!(mg_gpu[0].dims(), &[2, 3]);
    assert_close_f32(
        "igpu.cartesian_prod",
        &cp_gpu.to_f32_vec()?,
        &cartesian_prod(&[&g1_cpu, &g2_cpu])?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "igpu.block_diag",
        &bd_gpu.to_f32_vec()?,
        &block_diag(&[&g1_cpu, &a_cpu])?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "igpu.vander",
        &vd_gpu.to_f32_vec()?,
        &vander(&g1_cpu, Some(4), false)?.to_f32_vec()?,
        1e-5,
    );
    Ok(())
}
