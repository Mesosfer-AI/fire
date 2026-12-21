use fire_backend::cpu::spatial_ext as be;
use fire_types::{DType, Device};

use super::tests_conv_pool::{assert_close_f64, f32_tensor, f64_tensor, i32_tensor, seq_f64};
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

fn i64_tensor(data: &[i64], shape: &[usize], dev: Device) -> Tensor {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tensor::from_bytes(&bytes, shape, DType::I64, dev).unwrap()
}

fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={}",
            (a - e).abs()
        );
    }
}

#[test]
fn test_batch_norm1d_and_instance_norm_parity_and_gradcheck() {
    // BatchNorm1d 2D [3, 2]
    let x2 = f64_tensor(&[1.0, 10.0, 2.0, 20.0, 3.0, 30.0], &[3, 2], true);
    let rm = f64_tensor(&[0.0, 0.0], &[2], false);
    let rv = f64_tensor(&[1.0, 1.0], &[2], false);
    let w = f64_tensor(&[1.5, 0.5], &[2], true);
    let b = f64_tensor(&[0.1, -0.2], &[2], true);

    let y2 = batch_norm1d(
        &x2,
        Some(&rm),
        Some(&rv),
        Some(&w),
        Some(&b),
        true,
        0.1,
        1e-5,
    )
    .unwrap();
    assert_eq!(y2.dims(), &[3, 2]);
    // Channel 0: vals [1,2,3], mean=2, unbiased_var=1.0 => rm=0.2, rv=0.9*1+0.1*1=1.0
    // Channel 1: vals [10,20,30], mean=20, unbiased_var=100.0 => rm=2.0, rv=0.9*1+0.1*100=10.9
    assert_close_f64(
        &rm.to_f64_vec().unwrap(),
        &[0.2, 2.0],
        1e-12,
        "bn1d running_mean",
    );
    assert_close_f64(
        &rv.to_f64_vec().unwrap(),
        &[1.0, 10.9],
        1e-12,
        "bn1d running_var",
    );

    // Gradcheck BatchNorm1d 2D train & eval, and 3D train
    gradcheck(
        |ins| {
            batch_norm1d(
                &ins[0],
                None,
                None,
                Some(&ins[1]),
                Some(&ins[2]),
                true,
                0.1,
                1e-5,
            )
        },
        &[&x2, &w, &b],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| {
            batch_norm1d(
                &ins[0],
                Some(&rm),
                Some(&rv),
                Some(&ins[1]),
                Some(&ins[2]),
                false,
                0.1,
                1e-5,
            )
        },
        &[&x2, &w, &b],
        GradcheckConfig::default(),
    )
    .unwrap();

    let x3 = f64_tensor(&seq_f64(2 * 3 * 4, -0.5, 0.11), &[2, 3, 4], true);
    let w3 = f64_tensor(&[1.2, 0.8, -0.5], &[3], true);
    let b3 = f64_tensor(&[0.05, -0.1, 0.2], &[3], true);
    gradcheck(
        |ins| {
            batch_norm1d(
                &ins[0],
                None,
                None,
                Some(&ins[1]),
                Some(&ins[2]),
                true,
                0.1,
                1e-5,
            )
        },
        &[&x3, &w3, &b3],
        GradcheckConfig::default(),
    )
    .unwrap();

    // InstanceNorm 1D [2, 2, 3] running stats check
    // Sample 0 ch 0: [1, 2, 3] -> mean=2, unbiased_var=1
    // Sample 1 ch 0: [4, 5, 6] -> mean=5, unbiased_var=1 => batch mean_c=3.5, var_c=1.0
    // Sample 0 ch 1: [0, 2, 4] -> mean=2, unbiased_var=4
    // Sample 1 ch 1: [0, 4, 8] -> mean=4, unbiased_var=16 => batch mean_c=3.0, var_c=10.0
    let ix = f64_tensor(
        &[1.0, 2.0, 3.0, 0.0, 2.0, 4.0, 4.0, 5.0, 6.0, 0.0, 4.0, 8.0],
        &[2, 2, 3],
        true,
    );
    let irm = f64_tensor(&[0.0, 0.0], &[2], false);
    let irv = f64_tensor(&[1.0, 1.0], &[2], false);
    let iw = f64_tensor(&[1.1, 0.9], &[2], true);
    let ib = f64_tensor(&[0.2, -0.3], &[2], true);
    let _iy = instance_norm(
        &ix,
        Some(&irm),
        Some(&irv),
        Some(&iw),
        Some(&ib),
        true,
        0.2,
        1e-5,
    )
    .unwrap();
    assert_close_f64(
        &irm.to_f64_vec().unwrap(),
        &[0.7, 0.6],
        1e-12,
        "inorm running_mean",
    );
    assert_close_f64(
        &irv.to_f64_vec().unwrap(),
        &[1.0, 2.8],
        1e-12,
        "inorm running_var",
    );

    // Gradcheck InstanceNorm 1D (use_input_stats=true & false) and 2D [2, 2, 2, 3]
    gradcheck(
        |ins| {
            instance_norm(
                &ins[0],
                None,
                None,
                Some(&ins[1]),
                Some(&ins[2]),
                true,
                0.1,
                1e-5,
            )
        },
        &[&ix, &iw, &ib],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| {
            instance_norm(
                &ins[0],
                Some(&irm),
                Some(&irv),
                Some(&ins[1]),
                Some(&ins[2]),
                false,
                0.1,
                1e-5,
            )
        },
        &[&ix, &iw, &ib],
        GradcheckConfig::default(),
    )
    .unwrap();

    let ix4 = f64_tensor(&seq_f64(2 * 2 * 2 * 3, -0.7, 0.13), &[2, 2, 2, 3], true);
    gradcheck(
        |ins| {
            instance_norm(
                &ins[0],
                None,
                None,
                Some(&ins[1]),
                Some(&ins[2]),
                true,
                0.1,
                1e-5,
            )
        },
        &[&ix4, &iw, &ib],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_embedding_bag_modes_and_gradcheck() {
    // Weight [5, 3], padding_idx = -1 (resolves to row 4)
    let w = f64_tensor(
        &[
            1.0, 2.0, 3.0, // row 0
            4.0, 1.0, -2.0, // row 1
            -1.0, 5.0, 0.5, // row 2
            2.5, -3.0, 4.0, // row 3
            99.0, 99.0, 99.0, // row 4 (padding)
        ],
        &[5, 3],
        true,
    );
    // 1D indices with 3 bags: [0, 4, 1], [] (empty), [2, 4]
    let idx = i64_tensor(&[0, 4, 1, 2, 4], &[5], Device::Cpu);
    let off = i64_tensor(&[0, 3, 3], &[3], Device::Cpu);
    let psw = f64_tensor(&[0.5, 10.0, 2.0, -1.5, 5.0], &[5], true);

    // Sum + per_sample_weights + padding_idx
    let y_sum = embedding_bag(
        &w,
        &idx,
        Some(&off),
        EmbeddingBagMode::Sum,
        Some(&psw),
        Some(-1),
    )
    .unwrap();
    assert_eq!(y_sum.dims(), &[3, 3]);
    // Bag 0: 0.5*[1,2,3] + 2.0*[4,1,-2] = [8.5, 3.0, -2.5] (row 4 ignored!)
    // Bag 1 (empty): [0, 0, 0]
    // Bag 2: -1.5*[-1, 5, 0.5] = [1.5, -7.5, -0.75]
    assert_close_f64(
        &y_sum.to_f64_vec().unwrap(),
        &[8.5, 3.0, -2.5, 0.0, 0.0, 0.0, 1.5, -7.5, -0.75],
        1e-12,
        "embedding_bag sum+psw+pad",
    );

    // Mean + padding_idx
    let y_mean =
        embedding_bag(&w, &idx, Some(&off), EmbeddingBagMode::Mean, None, Some(-1)).unwrap();
    // Bag 0: ([1,2,3] + [4,1,-2]) / 2 = [2.5, 1.5, 0.5]
    // Bag 1: [0, 0, 0]
    // Bag 2: [-1, 5, 0.5] / 1
    assert_close_f64(
        &y_mean.to_f64_vec().unwrap(),
        &[2.5, 1.5, 0.5, 0.0, 0.0, 0.0, -1.0, 5.0, 0.5],
        1e-12,
        "embedding_bag mean+pad",
    );

    // Max + 2D fixed-bag indices + padding_idx
    let idx_2d = i32_tensor(&[0, 1, 4, 4, 2, 3], &[3, 2], Device::Cpu);
    let y_max = embedding_bag(&w, &idx_2d, None, EmbeddingBagMode::Max, None, Some(4)).unwrap();
    // Bag 0: max([1,2,3], [4,1,-2]) = [4, 2, 3]
    // Bag 1 (all pad): [0, 0, 0]
    // Bag 2: max([-1,5,0.5], [2.5,-3,4]) = [2.5, 5, 4]
    assert_close_f64(
        &y_max.to_f64_vec().unwrap(),
        &[4.0, 2.0, 3.0, 0.0, 0.0, 0.0, 2.5, 5.0, 4.0],
        1e-12,
        "embedding_bag max 2D+pad",
    );

    // Gradcheck Sum (wrt weight AND per_sample_weights), Mean, and Max
    gradcheck(
        |ins| {
            embedding_bag(
                &ins[0],
                &idx,
                Some(&off),
                EmbeddingBagMode::Sum,
                Some(&ins[1]),
                Some(-1),
            )
        },
        &[&w, &psw],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| {
            embedding_bag(
                &ins[0],
                &idx,
                Some(&off),
                EmbeddingBagMode::Mean,
                None,
                Some(-1),
            )
        },
        &[&w],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| embedding_bag(&ins[0], &idx_2d, None, EmbeddingBagMode::Max, None, Some(4)),
        &[&w],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_csr_spmm_cpu_and_igpu_zero_fallback() {
    // A = [[1, 0, 2, 0],
    //      [0, 0, 0, 0],
    //      [0, 3, 0, -1]]  (3x4)
    // B = [[1, 2], [3, 4], [5, 6], [7, 8]] (4x2)
    // C = [[11, 14], [0, 0], [2, 4]]
    let crow = i32_tensor(&[0, 2, 2, 4], &[4], Device::Cpu);
    let col = i64_tensor(&[0, 2, 1, 3], &[4], Device::Cpu);
    let vals = f32_tensor(&[1.0, 2.0, 3.0, -1.0], &[4], Device::Cpu, false);
    // Test strided transposed B as well!
    let b_t = f32_tensor(
        &[1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0],
        &[2, 4],
        Device::Cpu,
        false,
    );
    let b = b_t.t().unwrap(); // [4, 2], non-contiguous!
    let cpu_buf = Tensor::with_views(&[&crow, &col, &vals, &b], |v| {
        be::run_csr_spmm_dispatch(v[0], v[1], v[2], v[3], 3, 4, 2)
    })
    .unwrap();
    let cpu_out = cpu_buf.copy_to_host_f32().unwrap();
    assert_close_f32(
        &cpu_out,
        &[11.0, 14.0, 0.0, 0.0, 2.0, 4.0],
        1e-6,
        "csr_spmm cpu",
    );

    // Empty nnz=0 case
    let z_crow = i32_tensor(&[0, 0, 0], &[3], Device::Cpu);
    let z_col = i32_tensor(&[], &[0], Device::Cpu);
    let z_vals = f32_tensor(&[], &[0], Device::Cpu, false);
    let z_buf = Tensor::with_views(&[&z_crow, &z_col, &z_vals, &b], |v| {
        be::run_csr_spmm_dispatch(v[0], v[1], v[2], v[3], 2, 4, 2)
    })
    .unwrap();
    assert_close_f32(
        &z_buf.copy_to_host_f32().unwrap(),
        &[0.0; 4],
        1e-6,
        "csr_spmm nnz=0",
    );

    if !fire_backend::igpu_is_available() {
        return;
    }
    let g_crow = i32_tensor(&[0, 2, 2, 4], &[4], Device::Igpu);
    let g_col = i64_tensor(&[0, 2, 1, 3], &[4], Device::Igpu);
    let g_vals = f32_tensor(&[1.0, 2.0, 3.0, -1.0], &[4], Device::Igpu, false);
    let g_bt = f32_tensor(
        &[1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0],
        &[2, 4],
        Device::Igpu,
        false,
    );
    let g_b = g_bt.t().unwrap();

    let before = fire_backend::execution_stats();
    let g_buf = Tensor::with_views(&[&g_crow, &g_col, &g_vals, &g_b], |v| {
        be::run_csr_spmm_dispatch(v[0], v[1], v[2], v[3], 3, 4, 2)
    })
    .unwrap();
    let after = fire_backend::execution_stats();
    assert_eq!(
        after.cpu_fallback_ops - before.cpu_fallback_ops,
        0,
        "csr_spmm on iGPU must have zero CPU fallback"
    );
    assert!(after.igpu_ops > before.igpu_ops);
    assert_close_f32(
        &g_buf.copy_to_host_f32().unwrap(),
        &cpu_out,
        1e-5,
        "csr_spmm igpu",
    );
}

#[test]
fn test_live_igpu_spatial_ops_zero_fallback_parity() {
    if !fire_backend::igpu_is_available() {
        return;
    }

    // Helper: compare CPU vs iGPU forward + backward and assert delta cpu_fallback_ops == 0
    // 1) conv3d
    {
        let xv: Vec<f32> = (0..2 * 4 * 3 * 3 * 3)
            .map(|i| (i as f32) * 0.03 - 0.5)
            .collect();
        let wv: Vec<f32> = (0..4 * 2 * 2 * 2 * 2)
            .map(|i| 0.2 - (i as f32) * 0.015)
            .collect();
        let bv = vec![0.1f32, -0.2, 0.3, -0.05];
        let p = Conv3dParams {
            stride: [1, 2, 1],
            padding: [0, 1, 0],
            dilation: [1, 1, 2],
            groups: 2,
        };
        let cx = f32_tensor(&xv, &[2, 4, 3, 3, 3], Device::Cpu, true);
        let cw = f32_tensor(&wv, &[4, 2, 2, 2, 2], Device::Cpu, true);
        let cb = f32_tensor(&bv, &[4], Device::Cpu, true);
        let cy = conv3d(&cx, &cw, Some(&cb), p).unwrap();
        weighted_backward(&cy);

        let gx = f32_tensor(&xv, &[2, 4, 3, 3, 3], Device::Igpu, true);
        let gw = f32_tensor(&wv, &[4, 2, 2, 2, 2], Device::Igpu, true);
        let gb = f32_tensor(&bv, &[4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy = conv3d(&gx, &gw, Some(&gb), p).unwrap();
        weighted_backward(&gy);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "conv3d fallback"
        );
        assert!(after.igpu_ops > before.igpu_ops, "conv3d must run on iGPU");
        assert_close_f32(
            &gy.to_f32_vec().unwrap(),
            &cy.to_f32_vec().unwrap(),
            1e-4,
            "conv3d fwd",
        );
        assert_close_f32(
            &gx.grad().unwrap().to_f32_vec().unwrap(),
            &cx.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "conv3d gx",
        );
        assert_close_f32(
            &gw.grad().unwrap().to_f32_vec().unwrap(),
            &cw.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "conv3d gw",
        );
        assert_close_f32(
            &gb.grad().unwrap().to_f32_vec().unwrap(),
            &cb.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "conv3d gb",
        );
    }

    // 2) conv_transpose1d, conv_transpose2d, conv_transpose3d
    {
        let xv: Vec<f32> = (0..2 * 4 * 3).map(|i| (i as f32) * 0.07 - 0.3).collect();
        let wv: Vec<f32> = (0..4 * 2 * 2).map(|i| 0.25 - (i as f32) * 0.02).collect();
        let bv = vec![0.1f32, -0.1, 0.2, -0.2];
        let p1 = ConvTranspose1dParams {
            stride: 2,
            padding: 1,
            output_padding: 1,
            dilation: 2,
            groups: 2,
        };
        let cx = f32_tensor(&xv, &[2, 4, 3], Device::Cpu, true);
        let cw = f32_tensor(&wv, &[4, 2, 2], Device::Cpu, true);
        let cb = f32_tensor(&bv, &[4], Device::Cpu, true);
        let cy = conv_transpose1d(&cx, &cw, Some(&cb), p1).unwrap();
        weighted_backward(&cy);

        let gx = f32_tensor(&xv, &[2, 4, 3], Device::Igpu, true);
        let gw = f32_tensor(&wv, &[4, 2, 2], Device::Igpu, true);
        let gb = f32_tensor(&bv, &[4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy = conv_transpose1d(&gx, &gw, Some(&gb), p1).unwrap();
        weighted_backward(&gy);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "conv_t1d fallback"
        );
        assert_close_f32(
            &gy.to_f32_vec().unwrap(),
            &cy.to_f32_vec().unwrap(),
            1e-4,
            "conv_t1d fwd",
        );
        assert_close_f32(
            &gx.grad().unwrap().to_f32_vec().unwrap(),
            &cx.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "conv_t1d gx",
        );
        assert_close_f32(
            &gw.grad().unwrap().to_f32_vec().unwrap(),
            &cw.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "conv_t1d gw",
        );
    }

    {
        let xv: Vec<f32> = (0..2 * 4 * 2 * 3)
            .map(|i| (i as f32) * 0.04 - 0.5)
            .collect();
        let wv: Vec<f32> = (0..4 * 2 * 2 * 2)
            .map(|i| 0.2 - (i as f32) * 0.01)
            .collect();
        let bv = vec![0.1f32, -0.2, 0.3, 0.0];
        let p2 = ConvTranspose2dParams {
            stride: [2, 1],
            padding: [1, 0],
            output_padding: [1, 0],
            dilation: [1, 2],
            groups: 2,
        };
        let cx = f32_tensor(&xv, &[2, 4, 2, 3], Device::Cpu, true);
        let cw = f32_tensor(&wv, &[4, 2, 2, 2], Device::Cpu, true);
        let cb = f32_tensor(&bv, &[4], Device::Cpu, true);
        let cy = conv_transpose2d(&cx, &cw, Some(&cb), p2).unwrap();
        weighted_backward(&cy);

        let gx = f32_tensor(&xv, &[2, 4, 2, 3], Device::Igpu, true);
        let gw = f32_tensor(&wv, &[4, 2, 2, 2], Device::Igpu, true);
        let gb = f32_tensor(&bv, &[4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy = conv_transpose2d(&gx, &gw, Some(&gb), p2).unwrap();
        weighted_backward(&gy);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "conv_t2d fallback"
        );
        assert_close_f32(
            &gy.to_f32_vec().unwrap(),
            &cy.to_f32_vec().unwrap(),
            1e-4,
            "conv_t2d fwd",
        );
        assert_close_f32(
            &gx.grad().unwrap().to_f32_vec().unwrap(),
            &cx.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "conv_t2d gx",
        );
        assert_close_f32(
            &gw.grad().unwrap().to_f32_vec().unwrap(),
            &cw.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "conv_t2d gw",
        );
    }

    {
        let xv: Vec<f32> = (0..2 * 2 * 2 * 2)
            .map(|i| (i as f32) * 0.05 - 0.3)
            .collect();
        let wv: Vec<f32> = (0..2 * 2 * 2 * 2)
            .map(|i| 0.3 - (i as f32) * 0.03)
            .collect();
        let p3 = ConvTranspose3dParams {
            stride: [2, 1, 2],
            padding: [0, 1, 1],
            output_padding: [1, 0, 1],
            dilation: [1, 1, 1],
            groups: 2,
        };
        let cx = f32_tensor(&xv, &[1, 2, 2, 2, 2], Device::Cpu, true);
        let cw = f32_tensor(&wv, &[2, 1, 2, 2, 2], Device::Cpu, true);
        let cy = conv_transpose3d(&cx, &cw, None, p3).unwrap();
        weighted_backward(&cy);

        let gx = f32_tensor(&xv, &[1, 2, 2, 2, 2], Device::Igpu, true);
        let gw = f32_tensor(&wv, &[2, 1, 2, 2, 2], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy = conv_transpose3d(&gx, &gw, None, p3).unwrap();
        weighted_backward(&gy);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "conv_t3d fallback"
        );
        assert_close_f32(
            &gy.to_f32_vec().unwrap(),
            &cy.to_f32_vec().unwrap(),
            1e-4,
            "conv_t3d fwd",
        );
        assert_close_f32(
            &gx.grad().unwrap().to_f32_vec().unwrap(),
            &cx.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "conv_t3d gx",
        );
    }

    // 3) adaptive_avg_pool2d & adaptive_max_pool2d (fwd + bwd)
    {
        let xv: Vec<f32> = (0..2 * 2 * 5 * 5)
            .map(|i| (i as f32) * 0.13 - 2.0)
            .collect();
        let cx = f32_tensor(&xv, &[2, 2, 5, 5], Device::Cpu, true);
        let ca = adaptive_avg_pool2d(&cx, [3, 2]).unwrap();
        weighted_backward(&ca);
        let gx = f32_tensor(&xv, &[2, 2, 5, 5], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let ga = adaptive_avg_pool2d(&gx, [3, 2]).unwrap();
        weighted_backward(&ga);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "adaptive_avg fallback"
        );
        assert_close_f32(
            &ga.to_f32_vec().unwrap(),
            &ca.to_f32_vec().unwrap(),
            1e-5,
            "adaptive_avg fwd",
        );
        assert_close_f32(
            &gx.grad().unwrap().to_f32_vec().unwrap(),
            &cx.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
            "adaptive_avg bwd",
        );

        let cxm = f32_tensor(&xv, &[2, 2, 5, 5], Device::Cpu, true);
        let (cm, ci) = adaptive_max_pool2d(&cxm, [3, 2]).unwrap();
        weighted_backward(&cm);
        let gxm = f32_tensor(&xv, &[2, 2, 5, 5], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let (gm, gi) = adaptive_max_pool2d(&gxm, [3, 2]).unwrap();
        weighted_backward(&gm);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "adaptive_max fallback"
        );
        assert_close_f32(
            &gm.to_f32_vec().unwrap(),
            &cm.to_f32_vec().unwrap(),
            1e-5,
            "adaptive_max fwd",
        );
        assert_eq!(gi.to_i32_vec().unwrap(), ci.to_i32_vec().unwrap());
        assert_close_f32(
            &gxm.grad().unwrap().to_f32_vec().unwrap(),
            &cxm.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
            "adaptive_max bwd",
        );
        // 3D adaptive avg + max pool on live iGPU
        let xv3: Vec<f32> = (0..3 * 5 * 4).map(|i| (i as f32) * 0.11 - 1.5).collect();
        let cx3a = f32_tensor(&xv3, &[3, 5, 4], Device::Cpu, true);
        let ca3 = adaptive_avg_pool2d(&cx3a, [2, 3]).unwrap();
        weighted_backward(&ca3);
        let gx3a = f32_tensor(&xv3, &[3, 5, 4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let ga3 = adaptive_avg_pool2d(&gx3a, [2, 3]).unwrap();
        weighted_backward(&ga3);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "adaptive_avg 3D fallback"
        );
        assert!(after.igpu_ops > before.igpu_ops);
        assert_close_f32(
            &ga3.to_f32_vec().unwrap(),
            &ca3.to_f32_vec().unwrap(),
            1e-5,
            "adaptive_avg 3D fwd",
        );
        assert_close_f32(
            &gx3a.grad().unwrap().to_f32_vec().unwrap(),
            &cx3a.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
            "adaptive_avg 3D bwd",
        );
    }

    // 4) interpolate (Nearest, Linear, Bilinear, Bicubic, Trilinear fwd + bwd)
    {
        let x2v: Vec<f32> = (0..2 * 3 * 4).map(|i| (i as f32) * 0.11 - 0.5).collect();
        for (mode, ac) in [
            (InterpolateMode::Nearest, None),
            (InterpolateMode::Bilinear, Some(false)),
            (InterpolateMode::Bilinear, Some(true)),
            (InterpolateMode::Bicubic, Some(false)),
            (InterpolateMode::Bicubic, Some(true)),
        ] {
            let cx = f32_tensor(&x2v, &[1, 2, 3, 4], Device::Cpu, true);
            let cy = interpolate(&cx, Some(&[5, 6]), None, mode, ac).unwrap();
            weighted_backward(&cy);

            let gx = f32_tensor(&x2v, &[1, 2, 3, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy = interpolate(&gx, Some(&[5, 6]), None, mode, ac).unwrap();
            weighted_backward(&gy);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "interpolate({mode:?}, {ac:?}) fallback"
            );
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &cy.to_f32_vec().unwrap(),
                1e-4,
                "interpolate fwd",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &cx.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "interpolate bwd",
            );
        }

        // Linear & Trilinear on iGPU too
        let x1v: Vec<f32> = (0..2 * 2 * 4).map(|i| (i as f32) * 0.2 - 0.5).collect();
        let cx1 = f32_tensor(&x1v, &[2, 2, 4], Device::Cpu, true);
        let cy1 =
            interpolate(&cx1, Some(&[7]), None, InterpolateMode::Linear, Some(false)).unwrap();
        weighted_backward(&cy1);
        let gx1 = f32_tensor(&x1v, &[2, 2, 4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy1 =
            interpolate(&gx1, Some(&[7]), None, InterpolateMode::Linear, Some(false)).unwrap();
        weighted_backward(&gy1);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "interp linear fallback"
        );
        assert_close_f32(
            &gy1.to_f32_vec().unwrap(),
            &cy1.to_f32_vec().unwrap(),
            1e-4,
            "linear fwd",
        );
        assert_close_f32(
            &gx1.grad().unwrap().to_f32_vec().unwrap(),
            &cx1.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "linear bwd",
        );

        let x3v: Vec<f32> = (0..2 * 2 * 3 * 2).map(|i| (i as f32) * 0.1 - 0.4).collect();
        let cx3 = f32_tensor(&x3v, &[1, 2, 2, 3, 2], Device::Cpu, true);
        let cy3 = interpolate(
            &cx3,
            Some(&[3, 4, 3]),
            None,
            InterpolateMode::Trilinear,
            Some(true),
        )
        .unwrap();
        weighted_backward(&cy3);
        let gx3 = f32_tensor(&x3v, &[1, 2, 2, 3, 2], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy3 = interpolate(
            &gx3,
            Some(&[3, 4, 3]),
            None,
            InterpolateMode::Trilinear,
            Some(true),
        )
        .unwrap();
        weighted_backward(&gy3);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "interp trilinear fallback"
        );
        assert_close_f32(
            &gy3.to_f32_vec().unwrap(),
            &cy3.to_f32_vec().unwrap(),
            1e-4,
            "trilinear fwd",
        );
        assert_close_f32(
            &gx3.grad().unwrap().to_f32_vec().unwrap(),
            &cx3.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "trilinear bwd",
        );
    }

    // 5) unfold_im2col, fold_col2im, pixel_shuffle, batch_norm1d, instance_norm, embedding_bag
    {
        let xv: Vec<f32> = (0..2 * 4 * 4 * 4)
            .map(|i| (i as f32) * 0.05 - 1.0)
            .collect();
        let cx = f32_tensor(&xv, &[2, 4, 4, 4], Device::Cpu, true);
        let cu = unfold_im2col(&cx, [2, 2], [1, 1], [0, 0], [2, 2]).unwrap();
        let cf = fold_col2im(&cu, [4, 4], [2, 2], [1, 1], [0, 0], [2, 2]).unwrap();
        let cps = pixel_shuffle(&cf, 2).unwrap();
        let cpu_pu = pixel_unshuffle(&cps, 2).unwrap();
        let cin = instance_norm(&cpu_pu, None, None, None, None, true, 0.1, 1e-5).unwrap();
        weighted_backward(&cin);

        let gx = f32_tensor(&xv, &[2, 4, 4, 4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gu = unfold_im2col(&gx, [2, 2], [1, 1], [0, 0], [2, 2]).unwrap();
        let gf = fold_col2im(&gu, [4, 4], [2, 2], [1, 1], [0, 0], [2, 2]).unwrap();
        let gps = pixel_shuffle(&gf, 2).unwrap();
        let gpu_pu = pixel_unshuffle(&gps, 2).unwrap();
        let gin = instance_norm(&gpu_pu, None, None, None, None, true, 0.1, 1e-5).unwrap();
        weighted_backward(&gin);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "unfold/fold/pixel_shuffle/instance_norm fallback"
        );
        assert_close_f32(
            &gin.to_f32_vec().unwrap(),
            &cin.to_f32_vec().unwrap(),
            1e-4,
            "pipeline fwd",
        );
        assert_close_f32(
            &gx.grad().unwrap().to_f32_vec().unwrap(),
            &cx.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "pipeline bwd",
        );

        // batch_norm1d on iGPU (with in-place running stats update)
        let bnv: Vec<f32> = (0..2 * 3 * 4).map(|i| (i as f32) * 0.17 - 1.2).collect();
        let cbnx = f32_tensor(&bnv, &[2, 3, 4], Device::Cpu, true);
        let crm = f32_tensor(&[0.0; 3], &[3], Device::Cpu, false);
        let crv = f32_tensor(&[1.0; 3], &[3], Device::Cpu, false);
        let cbny =
            batch_norm1d(&cbnx, Some(&crm), Some(&crv), None, None, true, 0.1, 1e-5).unwrap();
        weighted_backward(&cbny);

        let gbnx = f32_tensor(&bnv, &[2, 3, 4], Device::Igpu, true);
        let grm = f32_tensor(&[0.0; 3], &[3], Device::Igpu, false);
        let grv = f32_tensor(&[1.0; 3], &[3], Device::Igpu, false);
        let before = fire_backend::execution_stats();
        let gbny =
            batch_norm1d(&gbnx, Some(&grm), Some(&grv), None, None, true, 0.1, 1e-5).unwrap();
        weighted_backward(&gbny);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "batch_norm1d fallback"
        );
        assert_close_f32(
            &gbny.to_f32_vec().unwrap(),
            &cbny.to_f32_vec().unwrap(),
            1e-4,
            "bn1d fwd",
        );
        assert_close_f32(
            &grm.to_f32_vec().unwrap(),
            &crm.to_f32_vec().unwrap(),
            1e-5,
            "bn1d rm",
        );
        assert_close_f32(
            &grv.to_f32_vec().unwrap(),
            &crv.to_f32_vec().unwrap(),
            1e-5,
            "bn1d rv",
        );
        assert_close_f32(
            &gbnx.grad().unwrap().to_f32_vec().unwrap(),
            &cbnx.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "bn1d gx",
        );

        // embedding_bag on iGPU (Sum + per_sample_weights + padding_idx, Mean, and Max)
        let wv: Vec<f32> = (0..5 * 4).map(|i| (i as f32) * 0.2 - 1.0).collect();
        let pswv = vec![0.5f32, 1.5, -0.7, 2.0, 0.3];
        let cw = f32_tensor(&wv, &[5, 4], Device::Cpu, true);
        let cidx = i32_tensor(&[0, 4, 1, 2, 3], &[5], Device::Cpu);
        let coff = i32_tensor(&[0, 3, 3], &[3], Device::Cpu);
        let cpsw = f32_tensor(&pswv, &[5], Device::Cpu, true);
        let cy = embedding_bag(
            &cw,
            &cidx,
            Some(&coff),
            EmbeddingBagMode::Sum,
            Some(&cpsw),
            Some(4),
        )
        .unwrap();
        weighted_backward(&cy);

        let gw = f32_tensor(&wv, &[5, 4], Device::Igpu, true);
        let gidx = i32_tensor(&[0, 4, 1, 2, 3], &[5], Device::Igpu);
        let goff = i32_tensor(&[0, 3, 3], &[3], Device::Igpu);
        let gpsw = f32_tensor(&pswv, &[5], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy = embedding_bag(
            &gw,
            &gidx,
            Some(&goff),
            EmbeddingBagMode::Sum,
            Some(&gpsw),
            Some(4),
        )
        .unwrap();
        weighted_backward(&gy);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "embedding_bag sum fallback"
        );
        assert_close_f32(
            &gy.to_f32_vec().unwrap(),
            &cy.to_f32_vec().unwrap(),
            1e-4,
            "emb_bag fwd",
        );
        assert_close_f32(
            &gw.grad().unwrap().to_f32_vec().unwrap(),
            &cw.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "emb_bag gw",
        );
        assert_close_f32(
            &gpsw.grad().unwrap().to_f32_vec().unwrap(),
            &cpsw.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "emb_bag gpsw",
        );

        // Mean mode + 2D fixed-bag indices on live iGPU
        let cidx2 = i32_tensor(&[0, 1, 4, 2, 3, 0], &[3, 2], Device::Cpu);
        let gidx2 = i32_tensor(&[0, 1, 4, 2, 3, 0], &[3, 2], Device::Igpu);
        let cw_mean = f32_tensor(&wv, &[5, 4], Device::Cpu, true);
        let cy_mean = embedding_bag(
            &cw_mean,
            &cidx2,
            None,
            EmbeddingBagMode::Mean,
            None,
            Some(4),
        )
        .unwrap();
        weighted_backward(&cy_mean);
        let gw_mean = f32_tensor(&wv, &[5, 4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy_mean = embedding_bag(
            &gw_mean,
            &gidx2,
            None,
            EmbeddingBagMode::Mean,
            None,
            Some(4),
        )
        .unwrap();
        weighted_backward(&gy_mean);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "embedding_bag mean 2D fallback"
        );
        assert!(after.igpu_ops > before.igpu_ops);
        assert_close_f32(
            &gy_mean.to_f32_vec().unwrap(),
            &cy_mean.to_f32_vec().unwrap(),
            1e-4,
            "emb_bag mean 2D fwd",
        );
        assert_close_f32(
            &gw_mean.grad().unwrap().to_f32_vec().unwrap(),
            &cw_mean.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "emb_bag mean 2D gw",
        );

        // Max mode on iGPU
        let cwm = f32_tensor(&wv, &[5, 4], Device::Cpu, true);
        let cym = embedding_bag(
            &cwm,
            &cidx,
            Some(&coff),
            EmbeddingBagMode::Max,
            None,
            Some(4),
        )
        .unwrap();
        weighted_backward(&cym);
        let gwm = f32_tensor(&wv, &[5, 4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gym = embedding_bag(
            &gwm,
            &gidx,
            Some(&goff),
            EmbeddingBagMode::Max,
            None,
            Some(4),
        )
        .unwrap();
        weighted_backward(&gym);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "embedding_bag max fallback"
        );
        assert_close_f32(
            &gym.to_f32_vec().unwrap(),
            &cym.to_f32_vec().unwrap(),
            1e-4,
            "emb_bag max fwd",
        );
        assert_close_f32(
            &gwm.grad().unwrap().to_f32_vec().unwrap(),
            &cwm.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "emb_bag max gw",
        );
    }
}
