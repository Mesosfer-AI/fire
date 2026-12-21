use fire_types::{DType, Device, FireError};

use super::tests_losses_pool::{assert_close_f32, assert_close_f64, f32_t, f64_t, seq_f64};
use super::*;
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::tensor::Tensor;

fn weighted_backward(y: &Tensor) {
    let proj_vals: Vec<f32> = (0..y.numel())
        .map(|i| ((i as f32 + 1.0) * 0.713).sin() + 0.35)
        .collect();
    let proj = Tensor::from_f32(&proj_vals, y.dims(), y.device()).unwrap();
    y.mul(&proj)
        .unwrap()
        .sum_dims(&[], false)
        .unwrap()
        .backward()
        .unwrap();
}

#[test]
fn test_batch_norm3d_and_instance_norm3d_gradcheck() {
    let x = f64_t(
        &seq_f64(2 * 3 * 2 * 2 * 2, -1.2, 0.07),
        &[2, 3, 2, 2, 2],
        true,
    );
    let w = f64_t(&[1.1, 0.8, 1.3], &[3], true);
    let b = f64_t(&[-0.2, 0.3, 0.1], &[3], true);
    let rm = f64_t(&[0.0, 0.0, 0.0], &[3], false);
    let rv = f64_t(&[1.0, 1.0, 1.0], &[3], false);

    // Training mode updates running_mean/running_var in place
    let y_bn = x
        .batch_norm3d(Some(&rm), Some(&rv), Some(&w), Some(&b), true, 0.1, 1e-5)
        .unwrap();
    assert_eq!(y_bn.dims(), &[2, 3, 2, 2, 2]);
    assert!(rm.to_f64_vec().unwrap().iter().any(|&v| v.abs() > 1e-6));

    gradcheck(
        |ins| ins[0].batch_norm3d(None, None, Some(&ins[1]), Some(&ins[2]), true, 0.1, 1e-5),
        &[&x, &w, &b],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| {
            ins[0].batch_norm3d(
                Some(&rm),
                Some(&rv),
                Some(&ins[1]),
                Some(&ins[2]),
                false,
                0.1,
                1e-5,
            )
        },
        &[&x, &w, &b],
        GradcheckConfig::default(),
    )
    .unwrap();

    // instance_norm3d (5D and unbatched 4D)
    let irm = f64_t(&[0.0, 0.0, 0.0], &[3], false);
    let irv = f64_t(&[1.0, 1.0, 1.0], &[3], false);
    let y_in5 = x
        .instance_norm3d(Some(&irm), Some(&irv), Some(&w), Some(&b), true, 0.1, 1e-5)
        .unwrap();
    assert_eq!(y_in5.dims(), &[2, 3, 2, 2, 2]);
    gradcheck(
        |ins| ins[0].instance_norm3d(None, None, Some(&ins[1]), Some(&ins[2]), true, 0.1, 1e-5),
        &[&x, &w, &b],
        GradcheckConfig::default(),
    )
    .unwrap();

    let x4 = f64_t(&seq_f64(3 * 2 * 2 * 2, -0.9, 0.09), &[3, 2, 2, 2], true);
    let y_in4 = x4
        .instance_norm3d(Some(&irm), Some(&irv), Some(&w), Some(&b), false, 0.1, 1e-5)
        .unwrap();
    assert_eq!(y_in4.dims(), &[3, 2, 2, 2]);
    gradcheck(
        |ins| ins[0].instance_norm3d(None, None, Some(&ins[1]), Some(&ins[2]), true, 0.1, 1e-5),
        &[&x4, &w, &b],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_local_response_norm_channel_shuffle_and_bilinear_gradcheck() {
    // LRN on 3D, 4D, 5D with odd and even sizes
    for shape in [&[2, 4, 3][..], &[2, 5, 2, 2][..], &[1, 4, 2, 2, 2][..]] {
        let numel: usize = shape.iter().copied().product();
        let x = f64_t(&seq_f64(numel, -0.8, 0.07), shape, true);
        for sz in [1, 2, 3, 4] {
            gradcheck(
                |ins| ins[0].local_response_norm(sz, 0.25, 0.75, 1.0),
                &[&x],
                GradcheckConfig::default(),
            )
            .unwrap();
        }
    }
    let x2d = f64_t(&[1.0, 2.0, 3.0, 4.0], &[2, 2], false);
    assert!(matches!(
        x2d.local_response_norm(3, 1e-4, 0.75, 1.0),
        Err(FireError::ShapeMismatch(_))
    ));
    let x3d = f64_t(&[1.0; 8], &[2, 2, 2], false);
    assert!(matches!(
        x3d.local_response_norm(0, 1e-4, 0.75, 1.0),
        Err(FireError::InvalidArgument(_))
    ));

    // channel_shuffle
    let cs_x = f64_t(&seq_f64(2 * 6 * 2 * 2, 0.0, 1.0), &[2, 6, 2, 2], true);
    let cs_y = cs_x.channel_shuffle(3).unwrap();
    assert_eq!(cs_y.dims(), &[2, 6, 2, 2]);
    // Applying channel_shuffle(c/g) after channel_shuffle(g) restores input
    let cs_inv = cs_y.channel_shuffle(2).unwrap();
    assert_close_f64(
        &cs_inv.to_f64_vec().unwrap(),
        &cs_x.to_f64_vec().unwrap(),
        1e-12,
        "channel_shuffle inverse",
    );
    gradcheck(
        |ins| ins[0].channel_shuffle(3),
        &[&cs_x],
        GradcheckConfig::default(),
    )
    .unwrap();
    assert!(matches!(
        cs_x.channel_shuffle(4),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        cs_x.channel_shuffle(0),
        Err(FireError::InvalidArgument(_))
    ));

    // bilinear (1D, 2D, 3D batch, with and without bias)
    let w = f64_t(&seq_f64(4 * 3 * 2, -0.5, 0.06), &[4, 3, 2], true);
    let b = f64_t(&[0.1, -0.2, 0.3, -0.4], &[4], true);
    let bx1 = f64_t(&seq_f64(2 * 3, -0.4, 0.21), &[2, 3], true);
    let bx2 = f64_t(&seq_f64(2 * 2, 0.3, -0.27), &[2, 2], true);
    gradcheck(
        |ins| ins[0].bilinear(&ins[1], &ins[2], Some(&ins[3])),
        &[&bx1, &bx2, &w, &b],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| ins[0].bilinear(&ins[1], &ins[2], None),
        &[&bx1, &bx2, &w],
        GradcheckConfig::default(),
    )
    .unwrap();
    let bx1_3d = f64_t(&seq_f64(2 * 2 * 3, -0.3, 0.11), &[2, 2, 3], true);
    let bx2_3d = f64_t(&seq_f64(2 * 2 * 2, 0.5, -0.13), &[2, 2, 2], true);
    let by_3d = bx1_3d.bilinear(&bx2_3d, &w, Some(&b)).unwrap();
    assert_eq!(by_3d.dims(), &[2, 2, 4]);
}

#[test]
fn test_live_igpu_zero_fallback_all_metric_pool_ops() {
    if !fire_backend::igpu_is_available() {
        return;
    }

    // 1) cosine_similarity, pairwise_distance (p=2, p=3, p=+inf), triplet, margin_ranking,
    //    hinge_embedding, poisson_nll, gaussian_nll
    {
        let av = vec![0.4f32, -0.8, 1.3, -0.5, 0.7, 0.2];
        let bv = vec![-0.3f32, 0.9, 0.4, 0.8, -0.2, 1.1];
        let cv = vec![0.6f32, -0.2, 0.9, -0.3, 0.5, -0.7];
        let yv = vec![1.0f32, -1.0, 1.0, -1.0, 1.0, -1.0];
        let tv = vec![0.0f32, 0.5, 1.0, 2.5, 3.0, 0.2];
        let vv = vec![0.4f32, 0.9, 1.2, 0.7, 0.5, 1.4];

        let ca = f32_t(&av, &[2, 3], Device::Cpu, true);
        let cb = f32_t(&bv, &[2, 3], Device::Cpu, true);
        let cc = f32_t(&cv, &[2, 3], Device::Cpu, true);
        let cy = f32_t(&yv, &[2, 3], Device::Cpu, false);
        let ct = f32_t(&tv, &[2, 3], Device::Cpu, false);
        let cvt = f32_t(&vv, &[2, 3], Device::Cpu, true);

        let c_loss = ca
            .cosine_similarity(&cb, 1, 1e-8)
            .unwrap()
            .sum_dims(&[], false)
            .unwrap()
            .add(
                &ca.pairwise_distance(&cb, 2.0, 1e-6, false)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ca.pairwise_distance(&cb, 3.0, 1e-6, false)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ca.pairwise_distance(&cb, f64::INFINITY, 1e-6, false)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ca.triplet_margin_loss(&cb, &cc, 1.5, 2.0, 1e-6, true, LossReduction::Mean)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ca.margin_ranking_loss(&cb, &cy, 0.5, LossReduction::Mean)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ca.hinge_embedding_loss(&cy, 1.0, LossReduction::Mean)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ca.poisson_nll_loss(&ct, true, true, 1e-8, LossReduction::Mean)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ca.gaussian_nll_loss(&cb, &cvt, true, 1e-6, LossReduction::Mean)
                    .unwrap(),
            )
            .unwrap();
        c_loss.backward().unwrap();

        let ga = f32_t(&av, &[2, 3], Device::Igpu, true);
        let gb = f32_t(&bv, &[2, 3], Device::Igpu, true);
        let gc = f32_t(&cv, &[2, 3], Device::Igpu, true);
        let gy = f32_t(&yv, &[2, 3], Device::Igpu, false);
        let gt = f32_t(&tv, &[2, 3], Device::Igpu, false);
        let gvt = f32_t(&vv, &[2, 3], Device::Igpu, true);

        let before = fire_backend::execution_stats();
        let g_loss = ga
            .cosine_similarity(&gb, 1, 1e-8)
            .unwrap()
            .sum_dims(&[], false)
            .unwrap()
            .add(
                &ga.pairwise_distance(&gb, 2.0, 1e-6, false)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ga.pairwise_distance(&gb, 3.0, 1e-6, false)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ga.pairwise_distance(&gb, f64::INFINITY, 1e-6, false)
                    .unwrap()
                    .sum_dims(&[], false)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ga.triplet_margin_loss(&gb, &gc, 1.5, 2.0, 1e-6, true, LossReduction::Mean)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ga.margin_ranking_loss(&gb, &gy, 0.5, LossReduction::Mean)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ga.hinge_embedding_loss(&gy, 1.0, LossReduction::Mean)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ga.poisson_nll_loss(&gt, true, true, 1e-8, LossReduction::Mean)
                    .unwrap(),
            )
            .unwrap()
            .add(
                &ga.gaussian_nll_loss(&gb, &gvt, true, 1e-6, LossReduction::Mean)
                    .unwrap(),
            )
            .unwrap();
        g_loss.backward().unwrap();
        let after = fire_backend::execution_stats();

        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "metric/ranking/NLL losses triggered CPU fallback on iGPU"
        );
        assert!(after.igpu_ops > before.igpu_ops);
        assert_close_f32(
            &g_loss.to_f32_vec().unwrap(),
            &c_loss.to_f32_vec().unwrap(),
            1e-3,
            "metric losses fwd",
        );
        assert_close_f32(
            &ga.grad().unwrap().to_f32_vec().unwrap(),
            &ca.grad().unwrap().to_f32_vec().unwrap(),
            1e-3,
            "metric losses grad_a",
        );
        assert_close_f32(
            &gvt.grad().unwrap().to_f32_vec().unwrap(),
            &cvt.grad().unwrap().to_f32_vec().unwrap(),
            1e-3,
            "metric losses grad_var",
        );
    }

    // 2) 1D/3D pooling + max_unpool2d on live iGPU
    {
        let v1: Vec<f32> = (0..2 * 2 * 8).map(|i| (i as f32) * 0.13 - 1.5).collect();
        let cx1 = f32_t(&v1, &[2, 2, 8], Device::Cpu, true);
        let cy1 = cx1
            .max_pool1d(2, Some(2), 0, 1, false)
            .unwrap()
            .add(&cx1.avg_pool1d(2, Some(2), 0, false, true).unwrap())
            .unwrap()
            .add(&cx1.adaptive_avg_pool1d(4).unwrap())
            .unwrap()
            .add(&cx1.adaptive_max_pool1d(4).unwrap().0)
            .unwrap();
        weighted_backward(&cy1);

        let gx1 = f32_t(&v1, &[2, 2, 8], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy1 = gx1
            .max_pool1d(2, Some(2), 0, 1, false)
            .unwrap()
            .add(&gx1.avg_pool1d(2, Some(2), 0, false, true).unwrap())
            .unwrap()
            .add(&gx1.adaptive_avg_pool1d(4).unwrap())
            .unwrap()
            .add(&gx1.adaptive_max_pool1d(4).unwrap().0)
            .unwrap();
        weighted_backward(&gy1);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "pool1d ops triggered CPU fallback on iGPU"
        );
        assert_close_f32(
            &gy1.to_f32_vec().unwrap(),
            &cy1.to_f32_vec().unwrap(),
            1e-4,
            "pool1d fwd",
        );
        assert_close_f32(
            &gx1.grad().unwrap().to_f32_vec().unwrap(),
            &cx1.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "pool1d bwd",
        );

        let v3: Vec<f32> = (0..2 * 2 * 4 * 4 * 4)
            .map(|i| (i as f32) * 0.03 - 1.1)
            .collect();
        let cx3 = f32_t(&v3, &[2, 2, 4, 4, 4], Device::Cpu, true);
        let cy3 = cx3
            .max_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], [1, 1, 1], false)
            .unwrap()
            .add(
                &cx3.avg_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], false, true)
                    .unwrap(),
            )
            .unwrap()
            .add(&cx3.adaptive_avg_pool3d([2, 2, 2]).unwrap())
            .unwrap()
            .add(&cx3.adaptive_max_pool3d([2, 2, 2]).unwrap().0)
            .unwrap();
        weighted_backward(&cy3);

        let gx3 = f32_t(&v3, &[2, 2, 4, 4, 4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy3 = gx3
            .max_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], [1, 1, 1], false)
            .unwrap()
            .add(
                &gx3.avg_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], false, true)
                    .unwrap(),
            )
            .unwrap()
            .add(&gx3.adaptive_avg_pool3d([2, 2, 2]).unwrap())
            .unwrap()
            .add(&gx3.adaptive_max_pool3d([2, 2, 2]).unwrap().0)
            .unwrap();
        weighted_backward(&gy3);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "pool3d ops triggered CPU fallback on iGPU"
        );
        assert_close_f32(
            &gy3.to_f32_vec().unwrap(),
            &cy3.to_f32_vec().unwrap(),
            1e-4,
            "pool3d fwd",
        );
        assert_close_f32(
            &gx3.grad().unwrap().to_f32_vec().unwrap(),
            &cx3.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "pool3d bwd",
        );

        // max_unpool2d on live iGPU
        let v2: Vec<f32> = (0..2 * 2 * 4 * 4)
            .map(|i| (i as f32) * 0.11 - 2.0)
            .collect();
        let cx2 = f32_t(&v2, &[2, 2, 4, 4], Device::Cpu, true);
        let (cpv, cpi) = cx2.max_pool2d([2, 2], [2, 2], [0, 0]).unwrap();
        let cunp = cpv
            .max_unpool2d(&cpi, [2, 2], Some([2, 2]), [0, 0], None)
            .unwrap();
        weighted_backward(&cunp);

        let gx2 = f32_t(&v2, &[2, 2, 4, 4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let (gpv, gpi) = gx2.max_pool2d([2, 2], [2, 2], [0, 0]).unwrap();
        let gunp = gpv
            .max_unpool2d(&gpi, [2, 2], Some([2, 2]), [0, 0], None)
            .unwrap();
        weighted_backward(&gunp);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "max_unpool2d triggered CPU fallback on iGPU"
        );
        assert_close_f32(
            &gunp.to_f32_vec().unwrap(),
            &cunp.to_f32_vec().unwrap(),
            1e-4,
            "max_unpool2d fwd",
        );
        assert_close_f32(
            &gx2.grad().unwrap().to_f32_vec().unwrap(),
            &cx2.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "max_unpool2d bwd",
        );
    }

    // 3) batch_norm3d, instance_norm3d, local_response_norm, channel_shuffle, bilinear
    {
        let v5: Vec<f32> = (0..2 * 4 * 2 * 2 * 2)
            .map(|i| (i as f32) * 0.05 - 1.2)
            .collect();
        let wv = vec![1.1f32, 0.9, 1.3, 0.7];
        let bv = vec![-0.1f32, 0.2, -0.3, 0.4];

        let cx = f32_t(&v5, &[2, 4, 2, 2, 2], Device::Cpu, true);
        let cw = f32_t(&wv, &[4], Device::Cpu, true);
        let cb = f32_t(&bv, &[4], Device::Cpu, true);
        let crm = f32_t(&[0.0; 4], &[4], Device::Cpu, false);
        let crv = f32_t(&[1.0; 4], &[4], Device::Cpu, false);
        let cy = cx
            .batch_norm3d(
                Some(&crm),
                Some(&crv),
                Some(&cw),
                Some(&cb),
                true,
                0.1,
                1e-5,
            )
            .unwrap()
            .instance_norm3d(None, None, Some(&cw), Some(&cb), true, 0.1, 1e-5)
            .unwrap()
            .local_response_norm(3, 0.2, 0.75, 1.0)
            .unwrap()
            .channel_shuffle(2)
            .unwrap();
        weighted_backward(&cy);

        let gx = f32_t(&v5, &[2, 4, 2, 2, 2], Device::Igpu, true);
        let gw = f32_t(&wv, &[4], Device::Igpu, true);
        let gb = f32_t(&bv, &[4], Device::Igpu, true);
        let grm = f32_t(&[0.0; 4], &[4], Device::Igpu, false);
        let grv = f32_t(&[1.0; 4], &[4], Device::Igpu, false);
        let before = fire_backend::execution_stats();
        let gy = gx
            .batch_norm3d(
                Some(&grm),
                Some(&grv),
                Some(&gw),
                Some(&gb),
                true,
                0.1,
                1e-5,
            )
            .unwrap()
            .instance_norm3d(None, None, Some(&gw), Some(&gb), true, 0.1, 1e-5)
            .unwrap()
            .local_response_norm(3, 0.2, 0.75, 1.0)
            .unwrap()
            .channel_shuffle(2)
            .unwrap();
        weighted_backward(&gy);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "bn3d/in3d/lrn/channel_shuffle triggered CPU fallback on iGPU"
        );
        assert_close_f32(
            &gy.to_f32_vec().unwrap(),
            &cy.to_f32_vec().unwrap(),
            1e-3,
            "norm/lrn/shuffle fwd",
        );
        assert_close_f32(
            &gx.grad().unwrap().to_f32_vec().unwrap(),
            &cx.grad().unwrap().to_f32_vec().unwrap(),
            1e-3,
            "norm/lrn/shuffle gx",
        );

        // bilinear on live iGPU
        let b1v = vec![0.3f32, -0.5, 0.8, 1.1, -0.2, 0.6];
        let b2v = vec![-0.4f32, 0.7, 0.2, -0.9];
        let bwv: Vec<f32> = (0..4 * 3 * 2).map(|i| (i as f32) * 0.08 - 0.9).collect();
        let bbv = vec![0.1f32, -0.2, 0.3, -0.4];
        let cb1 = f32_t(&b1v, &[2, 3], Device::Cpu, true);
        let cb2 = f32_t(&b2v, &[2, 2], Device::Cpu, true);
        let cbw = f32_t(&bwv, &[4, 3, 2], Device::Cpu, true);
        let cbb = f32_t(&bbv, &[4], Device::Cpu, true);
        let cby = cb1.bilinear(&cb2, &cbw, Some(&cbb)).unwrap();
        weighted_backward(&cby);

        let gb1 = f32_t(&b1v, &[2, 3], Device::Igpu, true);
        let gb2 = f32_t(&b2v, &[2, 2], Device::Igpu, true);
        let gbw = f32_t(&bwv, &[4, 3, 2], Device::Igpu, true);
        let gbb = f32_t(&bbv, &[4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gby = gb1.bilinear(&gb2, &gbw, Some(&gbb)).unwrap();
        weighted_backward(&gby);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "bilinear triggered CPU fallback on iGPU"
        );
        assert_close_f32(
            &gby.to_f32_vec().unwrap(),
            &cby.to_f32_vec().unwrap(),
            1e-4,
            "bilinear fwd",
        );
        assert_close_f32(
            &gbw.grad().unwrap().to_f32_vec().unwrap(),
            &cbw.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "bilinear gw",
        );
    }
}

#[test]
fn test_m5_bilinear_zero_sized_dims_autograd() {
    use crate::autograd::grad;

    let mut devs = vec![Device::Cpu];
    if fire_backend::igpu_is_available() {
        devs.push(Device::Igpu);
    }
    for dev in devs {
        let before = fire_backend::execution_stats();

        // 1) batch == 0
        let x1 = Tensor::zeros(&[0, 3], DType::F32, dev)
            .unwrap()
            .with_requires_grad(true);
        let x2 = Tensor::zeros(&[0, 2], DType::F32, dev)
            .unwrap()
            .with_requires_grad(true);
        let w = f32_t(&[1.0; 24], &[4, 3, 2], dev, true);
        let b = f32_t(&[0.5; 4], &[4], dev, true);
        let y = x1.bilinear(&x2, &w, Some(&b)).unwrap();
        assert_eq!(y.dims(), &[0, 4]);
        assert!(y.requires_grad());
        let go = Tensor::zeros(&[0, 4], DType::F32, dev).unwrap();
        let gs = grad(&[&y], &[&x1, &x2, &w, &b], Some(&[go]), false, false).unwrap();
        assert_eq!(gs[0].as_ref().unwrap().dims(), &[0, 3]);
        assert_eq!(gs[1].as_ref().unwrap().dims(), &[0, 2]);
        assert_close_f32(
            &gs[2].as_ref().unwrap().to_f32_vec().unwrap(),
            &[0.0; 24],
            1e-6,
            "m5 batch=0 gw",
        );
        assert_close_f32(
            &gs[3].as_ref().unwrap().to_f32_vec().unwrap(),
            &[0.0; 4],
            1e-6,
            "m5 batch=0 gb",
        );

        // 2) out_features == 0
        let x1o = f32_t(&[1.0; 6], &[2, 3], dev, true);
        let x2o = f32_t(&[2.0; 4], &[2, 2], dev, true);
        let wo = Tensor::zeros(&[0, 3, 2], DType::F32, dev)
            .unwrap()
            .with_requires_grad(true);
        let bo = Tensor::zeros(&[0], DType::F32, dev)
            .unwrap()
            .with_requires_grad(true);
        let yo = x1o.bilinear(&x2o, &wo, Some(&bo)).unwrap();
        assert_eq!(yo.dims(), &[2, 0]);
        assert!(yo.requires_grad());
        let goo = Tensor::zeros(&[2, 0], DType::F32, dev).unwrap();
        let gso = grad(&[&yo], &[&x1o, &x2o, &wo, &bo], Some(&[goo]), false, false).unwrap();
        assert_close_f32(
            &gso[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &[0.0; 6],
            1e-6,
            "m5 out=0 gx1",
        );
        assert_close_f32(
            &gso[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &[0.0; 4],
            1e-6,
            "m5 out=0 gx2",
        );
        assert_eq!(gso[2].as_ref().unwrap().dims(), &[0, 3, 2]);
        assert_eq!(gso[3].as_ref().unwrap().dims(), &[0]);

        // 3) in1 == 0 with 3D batch [2, 3, 0] and bias [5] (plus retain_graph=true)
        let x1z = Tensor::zeros(&[2, 3, 0], DType::F32, dev)
            .unwrap()
            .with_requires_grad(true);
        let x2z = f32_t(&[1.0; 24], &[2, 3, 4], dev, true);
        let wz = Tensor::zeros(&[5, 0, 4], DType::F32, dev)
            .unwrap()
            .with_requires_grad(true);
        let bz = f32_t(&[0.1, 0.2, 0.3, 0.4, 0.5], &[5], dev, true);
        let yz = x1z.bilinear(&x2z, &wz, Some(&bz)).unwrap();
        assert_eq!(yz.dims(), &[2, 3, 5]);
        assert!(yz.requires_grad());
        let goz_vals: Vec<f32> = (0..30).map(|i| (i as f32) * 0.5 + 1.0).collect();
        let goz = f32_t(&goz_vals, &[2, 3, 5], dev, false);
        let gsz1 = grad(
            &[&yz],
            &[&x1z, &x2z, &wz, &bz],
            Some(std::slice::from_ref(&goz)),
            true,
            false,
        )
        .unwrap();
        let gsz2 = grad(&[&yz], &[&x1z, &x2z, &wz, &bz], Some(&[goz]), false, false).unwrap();
        let mut expected_gb = [0.0f32; 5];
        for (idx, &v) in goz_vals.iter().enumerate() {
            expected_gb[idx % 5] += v;
        }
        for gsz in [&gsz1, &gsz2] {
            assert_eq!(gsz[0].as_ref().unwrap().dims(), &[2, 3, 0]);
            assert_close_f32(
                &gsz[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &[0.0; 24],
                1e-6,
                "m5 in1=0 gx2",
            );
            assert_eq!(gsz[2].as_ref().unwrap().dims(), &[5, 0, 4]);
            assert_close_f32(
                &gsz[3].as_ref().unwrap().to_f32_vec().unwrap(),
                &expected_gb,
                1e-5,
                "m5 in1=0 gb",
            );
        }

        if dev == Device::Igpu {
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "m5 igpu fallback"
            );
        }
    }
}
