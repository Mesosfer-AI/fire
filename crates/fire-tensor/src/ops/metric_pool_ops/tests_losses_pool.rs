use fire_types::{DType, Device, FireError};

use super::*;
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::tensor::Tensor;

pub(super) fn f64_t(data: &[f64], shape: &[usize], req_grad: bool) -> Tensor {
    Tensor::from_f64(data, shape, Device::Cpu)
        .unwrap()
        .with_requires_grad(req_grad)
}

pub(super) fn f32_t(data: &[f32], shape: &[usize], dev: Device, req_grad: bool) -> Tensor {
    Tensor::from_f32(data, shape, dev)
        .unwrap()
        .with_requires_grad(req_grad)
}

pub(super) fn seq_f64(len: usize, start: f64, step: f64) -> Vec<f64> {
    (0..len).map(|i| start + (i as f64) * step).collect()
}

pub(super) fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={}",
            (a - e).abs()
        );
    }
}

pub(super) fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={}",
            (a - e).abs()
        );
    }
}

#[test]
fn test_cosine_similarity_parity_zero_broadcast_and_gradcheck() {
    let x1 = f64_t(&[1.0, 2.0, -1.0, 0.5, -1.5, 2.0], &[2, 3], true);
    let x2 = f64_t(&[3.0, -1.0, 2.0, -0.5, 1.0, 1.5], &[2, 3], true);
    let out = x1.cosine_similarity(&x2, 1, 1e-8).unwrap();
    assert_eq!(out.dims(), &[2]);
    let r0 = (3.0 - 2.0 - 2.0) / (6.0_f64.sqrt() * 14.0_f64.sqrt());
    let r1 = (-0.25 - 1.5 + 3.0) / (6.5_f64.sqrt() * 3.5_f64.sqrt());
    assert_close_f64(&out.to_f64_vec().unwrap(), &[r0, r1], 1e-12, "cos_sim");

    // Negative dim and broadcasting ([3] vs [2, 3])
    let b1 = f64_t(&[1.0, 2.0, -1.0], &[3], true);
    let out_b = b1.cosine_similarity(&x2, -1, 1e-8).unwrap();
    assert_eq!(out_b.dims(), &[2]);
    gradcheck(
        |ins| ins[0].cosine_similarity(&ins[1], -1, 1e-8),
        &[&b1, &x2],
        GradcheckConfig::default(),
    )
    .unwrap();

    // Zero vectors must produce finite zero output and zero gradients (no NaN)
    let z1 = f64_t(&[0.0, 0.0, 1.0, 2.0], &[2, 2], true);
    let z2 = f64_t(&[0.0, 0.0, 3.0, -1.0], &[2, 2], true);
    let zy = z1.cosine_similarity(&z2, 1, 1e-8).unwrap();
    zy.sum_dims(&[], false).unwrap().backward().unwrap();
    let gz1 = z1.grad().unwrap().to_f64_vec().unwrap();
    let gz2 = z2.grad().unwrap().to_f64_vec().unwrap();
    assert!(gz1.iter().all(|v| v.is_finite()));
    assert!(gz2.iter().all(|v| v.is_finite()));
    assert_close_f64(&gz1[..2], &[0.0, 0.0], 1e-12, "cos_sim zero gx1");
    assert_close_f64(&gz2[..2], &[0.0, 0.0], 1e-12, "cos_sim zero gx2");

    // Error contract: negative eps
    assert!(matches!(
        x1.cosine_similarity(&x2, 1, -1e-5),
        Err(FireError::InvalidArgument(_))
    ));
}

#[test]
fn test_pairwise_distance_all_p_and_gradcheck() {
    let u = f64_t(&[1.2, -0.7, 2.3, -1.1, 0.5, 1.8], &[2, 3], true);
    let v = f64_t(&[-0.3, 1.4, 0.6, 0.4, -0.8, 0.2], &[2, 3], true);
    for p in [
        2.0,
        1.0,
        3.0,
        1.5,
        0.5,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        for keepdim in [false, true] {
            let d = u.pairwise_distance(&v, p, 1e-6, keepdim).unwrap();
            assert_eq!(d.dims(), if keepdim { &[2, 1][..] } else { &[2][..] });
            gradcheck(
                |ins| ins[0].pairwise_distance(&ins[1], p, 1e-6, keepdim),
                &[&u, &v],
                GradcheckConfig::default(),
            )
            .unwrap();
        }
    }

    // p == 0.0 counts non-zero elements in (u - v + eps)
    let d0 = u.pairwise_distance(&v, 0.0, 1e-6, false).unwrap();
    assert_close_f64(&d0.to_f64_vec().unwrap(), &[3.0, 3.0], 1e-12, "pdist p=0");

    // Identical inputs: ||0 + eps||_2 = sqrt(D) * eps (exact PyTorch +eps inside norm)
    let eq_a = f64_t(&[1.0, 2.0, 3.0], &[3], true);
    let eq_b = f64_t(&[1.0, 2.0, 3.0], &[3], true);
    let d_eq = eq_a.pairwise_distance(&eq_b, 2.0, 1e-6, false).unwrap();
    assert_eq!(d_eq.dims(), &[] as &[usize]);
    assert_close_f64(
        &d_eq.to_f64_vec().unwrap(),
        &[3.0_f64.sqrt() * 1e-6],
        1e-15,
        "pdist 1D equal +eps",
    );

    // 2D + 1D broadcast
    let v1 = f64_t(&[0.2, -0.4, 0.9], &[3], true);
    gradcheck(
        |ins| ins[0].pairwise_distance(&ins[1], 2.0, 1e-6, false),
        &[&u, &v1],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_triplet_margin_loss_parity_and_gradcheck() {
    let a = f64_t(&[0.5, -0.3, 1.1, -0.8, 0.4, 0.2], &[2, 3], true);
    let p = f64_t(&[1.2, 0.4, -0.1, 0.1, -0.5, 0.9], &[2, 3], true);
    let n = f64_t(&[0.6, -0.1, 0.8, -0.5, 0.2, 0.3], &[2, 3], true);

    for swap in [false, true] {
        for red in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
            gradcheck(
                |ins| ins[0].triplet_margin_loss(&ins[1], &ins[2], 1.5, 2.0, 1e-6, swap, red),
                &[&a, &p, &n],
                GradcheckConfig::default(),
            )
            .unwrap();
        }
    }
    assert!(matches!(
        a.triplet_margin_loss(&p, &n, 0.0, 2.0, 1e-6, false, LossReduction::Mean),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        a.triplet_margin_loss(&p, &n, 1.0, 2.0, 1e-6, false, LossReduction::BatchMean),
        Err(FireError::InvalidArgument(_))
    ));
}

#[test]
fn test_margin_ranking_and_hinge_embedding_loss_gradcheck() {
    let x1 = f64_t(&[0.2, 1.5, -0.4, 0.6], &[4], true);
    let x2 = f64_t(&[0.9, 0.1, -0.2, 1.3], &[4], true);
    let y = f64_t(&[1.0, -1.0, 1.0, -1.0], &[4], false);

    let mr = x1
        .margin_ranking_loss(&x2, &y, 0.5, LossReduction::None)
        .unwrap();
    // max(0, -y*(x1-x2)+0.5) = [1.2, 1.9, 0.7, 0.0] (element 3 raw = -0.2, off ReLU kink)
    assert_close_f64(
        &mr.to_f64_vec().unwrap(),
        &[1.2, 1.9, 0.7, 0.0],
        1e-12,
        "mr",
    );
    for red in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
        gradcheck(
            |ins| ins[0].margin_ranking_loss(&ins[1], &y, 0.5, red),
            &[&x1, &x2],
            GradcheckConfig::default(),
        )
        .unwrap();
    }
    assert!(matches!(
        x1.margin_ranking_loss(&x2, &y, 0.5, LossReduction::BatchMean),
        Err(FireError::InvalidArgument(_))
    ));

    let hx = f64_t(&[0.4, 0.3, -0.5, 1.6], &[4], true);
    let hy = f64_t(&[1.0, -1.0, 1.0, -1.0], &[4], false);
    let hl = hx
        .hinge_embedding_loss(&hy, 1.2, LossReduction::None)
        .unwrap();
    assert_close_f64(
        &hl.to_f64_vec().unwrap(),
        &[0.4, 0.9, -0.5, 0.0],
        1e-12,
        "hinge",
    );
    for red in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
        gradcheck(
            |ins| ins[0].hinge_embedding_loss(&hy, 1.2, red),
            &[&hx],
            GradcheckConfig::default(),
        )
        .unwrap();
    }
    assert!(matches!(
        hx.hinge_embedding_loss(&hy, 1.2, LossReduction::BatchMean),
        Err(FireError::InvalidArgument(_))
    ));
}

#[test]
fn test_poisson_and_gaussian_nll_loss_parity_and_gradcheck() {
    let inp = f64_t(&[0.5, 1.0, 1.5, 2.0], &[4], true);
    let tgt = f64_t(&[0.0, 0.5, 1.0, 2.5], &[4], false);

    let p_log_full = inp
        .poisson_nll_loss(&tgt, true, true, 1e-8, LossReduction::None)
        .unwrap();
    let expected_p = [
        0.5_f64.exp(),
        1.0_f64.exp() - 0.5,
        1.5_f64.exp() - 1.5,
        2.0_f64.exp() - 5.0 + (2.5 * 2.5_f64.ln() - 2.5 + 0.5 * (std::f64::consts::TAU * 2.5).ln()),
    ];
    assert_close_f64(
        &p_log_full.to_f64_vec().unwrap(),
        &expected_p,
        1e-12,
        "poisson full",
    );

    for log_input in [true, false] {
        for full in [false, true] {
            for red in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
                gradcheck(
                    |ins| ins[0].poisson_nll_loss(&tgt, log_input, full, 1e-8, red),
                    &[&inp],
                    GradcheckConfig::default(),
                )
                .unwrap();
            }
        }
    }
    assert!(matches!(
        inp.poisson_nll_loss(&tgt, true, false, 1e-8, LossReduction::BatchMean),
        Err(FireError::InvalidArgument(_))
    ));

    // Gaussian NLL (heteroscedastic [2, 3] and homoscedastic [2, 1] / [2])
    let gx = f64_t(&[0.5, -0.3, 1.2, -0.7, 0.9, 0.1], &[2, 3], true);
    let gt = f64_t(&[0.2, 0.4, 0.8, -0.1, 0.5, -0.4], &[2, 3], false);
    let gv_full = f64_t(&[0.4, 0.8, 1.2, 0.5, 0.7, 1.1], &[2, 3], true);
    let gv_homo = f64_t(&[0.6, 1.3], &[2], true);
    let gv_homo2 = f64_t(&[0.6, 1.3], &[2, 1], true);

    for full in [false, true] {
        for red in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
            gradcheck(
                |ins| ins[0].gaussian_nll_loss(&gt, &ins[1], full, 1e-6, red),
                &[&gx, &gv_full],
                GradcheckConfig::default(),
            )
            .unwrap();
        }
        gradcheck(
            |ins| ins[0].gaussian_nll_loss(&gt, &ins[1], full, 1e-6, LossReduction::Mean),
            &[&gx, &gv_homo],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| ins[0].gaussian_nll_loss(&gt, &ins[1], full, 1e-6, LossReduction::Sum),
            &[&gx, &gv_homo2],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // Error contracts: negative var, eps <= 0, bad var shape, BatchMean
    let neg_v = f64_t(&[0.5, -0.1], &[2], false);
    assert!(matches!(
        gx.gaussian_nll_loss(&gt, &neg_v, false, 1e-6, LossReduction::Mean),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        gx.gaussian_nll_loss(&gt, &gv_full, false, 0.0, LossReduction::Mean),
        Err(FireError::InvalidArgument(_))
    ));
    let bad_v = f64_t(&[1.0], &[1, 1], false);
    assert!(matches!(
        gx.gaussian_nll_loss(&gt, &bad_v, false, 1e-6, LossReduction::Mean),
        Err(FireError::ShapeMismatch(_))
    ));
    let gx3 = f64_t(&seq_f64(2 * 3 * 4, 0.1, 0.05), &[2, 3, 4], false);
    let gt3 = f64_t(&seq_f64(2 * 3 * 4, 0.0, 0.05), &[2, 3, 4], false);
    let bad_v3 = f64_t(&[], &[2, 0, 1], false);
    assert!(matches!(
        gx3.gaussian_nll_loss(&gt3, &bad_v3, false, 1e-6, LossReduction::Mean),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        gx.gaussian_nll_loss(&gt, &gv_full, false, 1e-6, LossReduction::BatchMean),
        Err(FireError::InvalidArgument(_))
    ));
}

#[test]
fn test_error_contracts_all_ops() {
    let s0 = f64_t(&[1.0], &[], false);
    assert!(matches!(
        s0.pairwise_distance(&s0, 2.0, 1e-6, false),
        Err(FireError::ShapeMismatch(_))
    ));

    let x2 = f64_t(&[1.0, 2.0, 3.0, 4.0], &[2, 2], false);
    let x1 = f64_t(&[1.0, 2.0], &[2], false);
    assert!(matches!(
        x2.triplet_margin_loss(&x1, &x2, 1.0, 2.0, 1e-6, false, LossReduction::Mean),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        x2.margin_ranking_loss(&x1, &x2, 0.5, LossReduction::Mean),
        Err(FireError::ShapeMismatch(_))
    ));

    // batch_norm3d / instance_norm3d rank & eval checks
    let x4 = f64_t(&[1.0; 16], &[2, 2, 2, 2], false);
    let x3 = f64_t(&[1.0; 8], &[2, 2, 2], false);
    assert!(matches!(
        x4.batch_norm3d(None, None, None, None, true, 0.1, 1e-5),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        x3.instance_norm3d(None, None, None, None, true, 0.1, 1e-5),
        Err(FireError::ShapeMismatch(_))
    ));

    // bilinear validation
    let w = f64_t(&[1.0; 12], &[2, 3, 2], false);
    let bad_b = f64_t(&[1.0; 3], &[3], false);
    let b1 = f64_t(&[1.0; 6], &[2, 3], false);
    let b2 = f64_t(&[1.0; 4], &[2, 2], false);
    let b2_bad = f64_t(&[1.0; 6], &[3, 2], false);
    assert!(matches!(
        b1.bilinear(&b2_bad, &w, None),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        b1.bilinear(&b2, &w, Some(&bad_b)),
        Err(FireError::ShapeMismatch(_))
    ));

    // pooling / unpool validation
    assert!(matches!(
        x1.max_pool1d(2, None, 0, 1, false),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        x3.max_pool1d(0, None, 0, 1, false),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x3.max_pool3d([2, 2, 2], None, [0, 0, 0], [1, 1, 1], false),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        x4.max_unpool2d(&x4, [2, 2], None, [0, 0], None),
        Err(FireError::DTypeMismatch(_))
    ));
}

#[test]
fn test_pool1d_and_pool3d_and_max_unpool2d_gradcheck() {
    let x1 = f64_t(&seq_f64(2 * 2 * 7, -1.3, 0.19), &[2, 2, 7], true);
    gradcheck(
        |ins| ins[0].max_pool1d(3, Some(2), 1, 1, false),
        &[&x1],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| ins[0].max_pool1d(2, Some(2), 0, 2, true),
        &[&x1],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| ins[0].avg_pool1d(3, Some(2), 1, false, true),
        &[&x1],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| ins[0].avg_pool1d(3, Some(2), 1, true, false),
        &[&x1],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| ins[0].adaptive_avg_pool1d(3),
        &[&x1],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| Ok(ins[0].adaptive_max_pool1d(3)?.0),
        &[&x1],
        GradcheckConfig::default(),
    )
    .unwrap();

    let x3 = f64_t(
        &seq_f64(2 * 2 * 3 * 4 * 4, -2.0, 0.043),
        &[2, 2, 3, 4, 4],
        true,
    );
    gradcheck(
        |ins| ins[0].max_pool3d([2, 2, 2], Some([1, 2, 2]), [0, 0, 0], [1, 1, 1], false),
        &[&x3],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| ins[0].avg_pool3d([2, 2, 2], Some([1, 2, 2]), [0, 1, 0], false, false),
        &[&x3],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| ins[0].adaptive_avg_pool3d([2, 2, 3]),
        &[&x3],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| Ok(ins[0].adaptive_max_pool3d([2, 2, 2])?.0),
        &[&x3],
        GradcheckConfig::default(),
    )
    .unwrap();

    // max_pool2d -> max_unpool2d roundtrip + gradcheck
    let x2 = f64_t(&seq_f64(2 * 2 * 4 * 5, -1.7, 0.089), &[2, 2, 4, 5], true);
    let (pv, pi) = x2.max_pool2d([2, 2], [2, 2], [0, 0]).unwrap();
    let pv_leaf = pv.detach().with_requires_grad(true);
    let unp = pv_leaf
        .max_unpool2d(&pi, [2, 2], Some([2, 2]), [0, 0], Some([4, 5]))
        .unwrap();
    assert_eq!(unp.dims(), &[2, 2, 4, 5]);
    gradcheck(
        |ins| ins[0].max_unpool2d(&pi, [2, 2], Some([2, 2]), [0, 0], Some([4, 5])),
        &[&pv_leaf],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_m3_gaussian_nll_and_cosine_similarity_eps_boundary_and_create_graph() {
    use crate::autograd::{grad, grad_ext};

    // 1) gaussian_nll_loss counterexample: x=[2.0], t=[1.0], eps=1e-6, var in {0.0, 1e-8, 1e-6}
    //    Exact dL/dvar = 0.5 * (1/eps - 1/eps^2) = -499_999_500_000.0 (~ -5e11)
    let expected_gv = 0.5 * (1.0 / 1e-6 - 1.0 / 1e-12);
    for v_val in [0.0f64, 1e-8, 1e-6] {
        let x = f64_t(&[2.0], &[1], false);
        let t = f64_t(&[1.0], &[1], false);
        let var = f64_t(&[v_val], &[1], true);
        let loss = x
            .gaussian_nll_loss(&t, &var, false, 1e-6, LossReduction::Sum)
            .unwrap();
        let g1 = grad(&[&loss], &[&var], None, true, false).unwrap()[0]
            .clone()
            .unwrap();
        let g2 = grad(&[&loss], &[&var], None, false, false).unwrap()[0]
            .clone()
            .unwrap();
        assert_close_f64(
            &g1.to_f64_vec().unwrap(),
            &[expected_gv],
            1e3,
            "m3 gnll retain_graph g1",
        );
        assert_close_f64(
            &g2.to_f64_vec().unwrap(),
            &[expected_gv],
            1e3,
            "m3 gnll retain_graph g2",
        );
    }

    // create_graph=true on gaussian_nll_loss at var=0.0
    {
        let x = f64_t(&[2.0], &[1], false);
        let t = f64_t(&[1.0], &[1], false);
        let var = f64_t(&[0.0], &[1], true);
        let loss = x
            .gaussian_nll_loss(&t, &var, false, 1e-6, LossReduction::Sum)
            .unwrap();
        let g1 = grad_ext(
            &[loss],
            std::slice::from_ref(&var),
            None,
            false,
            true,
            false,
        )
        .unwrap()[0]
            .clone()
            .unwrap();
        assert!(g1.requires_grad());
        assert_close_f64(
            &g1.to_f64_vec().unwrap(),
            &[expected_gv],
            1e3,
            "m3 gnll create_graph g1",
        );
        let g2 = grad_ext(&[g1], std::slice::from_ref(&var), None, false, false, false).unwrap()[0]
            .clone()
            .unwrap();
        // d^2L/dvar^2 = 0.5 * (-1/eps^2 + 2/eps^3)
        let expected_g2 = 0.5 * (-1.0 / 1e-12 + 2.0 / 1e-18);
        assert_close_f64(
            &g2.to_f64_vec().unwrap(),
            &[expected_g2],
            1e9,
            "m3 gnll create_graph g2",
        );
    }

    // 2) cosine_similarity counterexamples:
    //    x1=[1e-8, 0.0], x2=[1.0, 0.0], eps=1e-8 -> grad_x1=[0.0, 0.0]
    //    x1=[5e-9, 0.0], x2=[1.0, 0.0], eps=1e-8 -> grad_x1=[5e7, 0.0]
    {
        let x1_eq = f64_t(&[1e-8, 0.0], &[2], true);
        let x2 = f64_t(&[1.0, 0.0], &[2], false);
        let y_eq = x1_eq.cosine_similarity(&x2, 0, 1e-8).unwrap();
        y_eq.backward().unwrap();
        assert_close_f64(
            &x1_eq.grad().unwrap().to_f64_vec().unwrap(),
            &[0.0, 0.0],
            1e-6,
            "m3 cos_sim at eps",
        );

        let x1_lt = f64_t(&[5e-9, 0.0], &[2], true);
        let y_lt = x1_lt.cosine_similarity(&x2, 0, 1e-8).unwrap();
        let g1 = grad_ext(
            &[y_lt],
            std::slice::from_ref(&x1_lt),
            None,
            false,
            true,
            false,
        )
        .unwrap()[0]
            .clone()
            .unwrap();
        assert!(g1.requires_grad());
        assert_close_f64(
            &g1.to_f64_vec().unwrap(),
            &[5e7, 0.0],
            1e-2,
            "m3 cos_sim below eps",
        );
    }

    // Live iGPU zero-fallback verification for both counterexamples
    if fire_backend::igpu_is_available() {
        let before = fire_backend::execution_stats();
        let gx = f32_t(&[2.0], &[1], Device::Igpu, false);
        let gt = f32_t(&[1.0], &[1], Device::Igpu, false);
        let gv = f32_t(&[0.0], &[1], Device::Igpu, true);
        let gl = gx
            .gaussian_nll_loss(&gt, &gv, false, 1e-6, LossReduction::Sum)
            .unwrap();
        gl.backward().unwrap();

        let gc1_eq = f32_t(&[1e-8, 0.0], &[2], Device::Igpu, true);
        let gc1_lt = f32_t(&[5e-9, 0.0], &[2], Device::Igpu, true);
        let gc2 = f32_t(&[1.0, 0.0], &[2], Device::Igpu, false);
        gc1_eq
            .cosine_similarity(&gc2, 0, 1e-8)
            .unwrap()
            .backward()
            .unwrap();
        gc1_lt
            .cosine_similarity(&gc2, 0, 1e-8)
            .unwrap()
            .backward()
            .unwrap();
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "m3 igpu fallback"
        );
        let got_gv = gv.grad().unwrap().to_f32_vec().unwrap()[0];
        assert!(
            (got_gv - expected_gv as f32).abs() / (expected_gv.abs() as f32) < 1e-4,
            "m3 igpu gnll grad_var={got_gv}"
        );
        assert_close_f32(
            &gc1_eq.grad().unwrap().to_f32_vec().unwrap(),
            &[0.0, 0.0],
            1e-2,
            "m3 igpu cos_sim at eps",
        );
        let got_lt = gc1_lt.grad().unwrap().to_f32_vec().unwrap();
        assert!(
            (got_lt[0] - 5e7f32).abs() / 5e7f32 < 1e-4 && got_lt[1].abs() < 1e-2,
            "m3 igpu cos_sim below eps={got_lt:?}"
        );
    }
}

#[test]
fn test_m4_pairwise_distance_p0_autograd_and_neg_p_underflow() {
    let mut devs = vec![Device::Cpu];
    if fire_backend::igpu_is_available() {
        devs.push(Device::Igpu);
    }
    for dev in devs {
        let before = fire_backend::execution_stats();
        // p == 0.0 preserves requires_grad and produces zero gradients
        let a0 = f32_t(&[1.0, 2.0, 3.0], &[1, 3], dev, true);
        let b0 = f32_t(&[1.0, 0.0, 3.0], &[1, 3], dev, true);
        let d0 = a0.pairwise_distance(&b0, 0.0, 0.0, false).unwrap();
        assert!(d0.requires_grad());
        assert_close_f32(&d0.to_f32_vec().unwrap(), &[1.0], 1e-6, "m4 p=0 fwd");
        d0.sum_dims(&[], false).unwrap().backward().unwrap();
        assert_close_f32(
            &a0.grad().unwrap().to_f32_vec().unwrap(),
            &[0.0, 0.0, 0.0],
            1e-6,
            "m4 p=0 grad_a",
        );
        assert_close_f32(
            &b0.grad().unwrap().to_f32_vec().unwrap(),
            &[0.0, 0.0, 0.0],
            1e-6,
            "m4 p=0 grad_b",
        );

        // p == -2.0, eps == 0.0 underflow counterexample: diff = [1e-25_f32, 2.0]
        for p in [-2.0, -1.0, -0.5, -3.0] {
            let x1 = f32_t(&[1e-25_f32, 2.0], &[1, 2], dev, true);
            let x2 = f32_t(&[0.0, 0.0], &[1, 2], dev, true);
            let d = x1.pairwise_distance(&x2, p, 0.0, false).unwrap();
            d.sum_dims(&[], false).unwrap().backward().unwrap();
            let gx1 = x1.grad().unwrap().to_f32_vec().unwrap();
            let gx2 = x2.grad().unwrap().to_f32_vec().unwrap();
            assert!(
                gx1.iter().all(|v| v.is_finite()),
                "m4 p={p} {dev:?} grad_x1 non-finite: {gx1:?}"
            );
            assert!(
                gx2.iter().all(|v| v.is_finite()),
                "m4 p={p} {dev:?} grad_x2 non-finite: {gx2:?}"
            );
            if p == -2.0 {
                assert_close_f32(&d.to_f32_vec().unwrap(), &[0.0], 1e-6, "m4 p=-2 fwd");
                assert_close_f32(&gx1, &[0.0, 0.0], 1e-6, "m4 p=-2 grad_x1");
                assert_close_f32(&gx2, &[0.0, 0.0], 1e-6, "m4 p=-2 grad_x2");
            }
        }
        if dev == Device::Igpu {
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "m4 igpu fallback"
            );
        }
    }
}

#[test]
fn test_minor3_adaptive_max_pool_rejects_zero_channels() {
    for shape1d in [&[2usize, 0, 4][..], &[0usize, 4][..]] {
        let x = Tensor::zeros(shape1d, DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            x.adaptive_max_pool1d(2),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(x.adaptive_avg_pool1d(2).is_ok());
    }
    for shape3d in [&[2usize, 0, 2, 2, 2][..], &[0usize, 2, 2, 2][..]] {
        let x = Tensor::zeros(shape3d, DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            x.adaptive_max_pool3d([1, 1, 1]),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(x.adaptive_avg_pool3d([1, 1, 1]).is_ok());
    }
}
