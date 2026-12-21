use fire_types::{DType, Device, FireError};

use super::tests_quant::{
    assert_close_f32, assert_close_f64, f32_tensor, f64_tensor, i32_tensor, pack_int4_asymmetric,
    pack_int4_symmetric, pack_nf4, u8_tensor,
};
use super::*;
use crate::autograd::{grad, no_grad};
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::tensor::Tensor;

fn weighted_backward(y: &Tensor) {
    let proj_vals: Vec<f32> = (0..y.numel())
        .map(|i| ((i as f32 + 1.0) * 0.37 + 77.0 * 1.13).sin())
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
fn test_affine_grid_4d_and_5d_forward_and_gradcheck() {
    // 4D affine_grid: [N=2, 2, 3], size=[2, 3, 4, 5]
    let theta4_vals = [
        0.9, -0.15, 0.12, 0.18, 0.85, -0.08, // batch 0
        1.1, 0.05, -0.2, -0.1, 0.95, 0.14, // batch 1
    ];
    let theta4 = f64_tensor(&theta4_vals, &[2, 2, 3], true);
    for align_corners in [false, true] {
        let g4 = theta4.affine_grid(&[2, 3, 4, 5], align_corners).unwrap();
        assert_eq!(g4.dims(), &[2, 4, 5, 2]);
        gradcheck(
            |ins| ins[0].affine_grid(&[2, 3, 4, 5], align_corners),
            &[&theta4],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // Exact analytical forward check for identity 4D affine_grid (align_corners=true & false)
    let id4 = f64_tensor(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[1, 2, 3], false);
    let g4_ac = id4.affine_grid(&[1, 1, 2, 3], true).unwrap();
    // W=3 => x=[-1, 0, 1], H=2 => y=[-1, 1]
    assert_close_f64(
        &g4_ac.to_f64_vec().unwrap(),
        &[
            -1.0, -1.0, 0.0, -1.0, 1.0, -1.0, // y=-1
            -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, // y=+1
        ],
        1e-12,
        "affine_grid 4D identity align_corners=true",
    );

    let g4_noac = id4.affine_grid(&[1, 1, 2, 2], false).unwrap();
    // W=2, H=2, align_corners=false => [-0.5, 0.5]
    assert_close_f64(
        &g4_noac.to_f64_vec().unwrap(),
        &[-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5],
        1e-12,
        "affine_grid 4D identity align_corners=false",
    );

    // Unit spatial dimension H=1 => y=0.0
    let g4_unit = id4.affine_grid(&[1, 1, 1, 2], true).unwrap();
    assert_close_f64(
        &g4_unit.to_f64_vec().unwrap(),
        &[-1.0, 0.0, 1.0, 0.0],
        1e-12,
        "affine_grid 4D unit H=1",
    );

    // 5D affine_grid: [N=2, 3, 4], size=[2, 2, 3, 3, 4]
    let theta5_vals: Vec<f64> = (0..2 * 3 * 4)
        .map(|i| ((i as f64) * 0.37 - 0.5).sin() * 0.7)
        .collect();
    let theta5 = f64_tensor(&theta5_vals, &[2, 3, 4], true);
    for align_corners in [false, true] {
        let g5 = theta5.affine_grid(&[2, 2, 3, 3, 4], align_corners).unwrap();
        assert_eq!(g5.dims(), &[2, 3, 3, 4, 3]);
        gradcheck(
            |ins| ins[0].affine_grid(&[2, 2, 3, 3, 4], align_corners),
            &[&theta5],
            GradcheckConfig::default(),
        )
        .unwrap();
    }
}

#[test]
fn test_grid_sample_4d_5d_modes_padding_and_gradcheck() {
    // Carefully selected grid coordinates staying strictly away from integer pixel centers,
    // border clips, and reflection fold boundaries for spatial sizes 3 and 4 under both
    // align_corners=false and align_corners=true (including out-of-bounds points -1.37, 1.43).
    let coords = [-1.37, -0.87, -0.51, -0.13, 0.11, 0.47, 0.83, 1.43];

    // 4D input [2, 2, 4, 4] and grid [2, 2, 3, 2]
    let inp4_vals: Vec<f64> = (0..2 * 2 * 4 * 4)
        .map(|i| ((i as f64) * 0.31 - 1.2).sin() * 1.5)
        .collect();
    let grid4_vals: Vec<f64> = (0..2 * 2 * 3 * 2)
        .map(|i| coords[(i * 3 + 1) % coords.len()])
        .collect();
    let inp4 = f64_tensor(&inp4_vals, &[2, 2, 4, 4], true);
    let grid4 = f64_tensor(&grid4_vals, &[2, 2, 3, 2], true);

    let pads = [
        GridSamplePaddingMode::Zeros,
        GridSamplePaddingMode::Border,
        GridSamplePaddingMode::Reflection,
    ];

    // 4D Bilinear & Bicubic across all padding modes and align_corners={false, true}
    for mode in [GridSampleMode::Bilinear, GridSampleMode::Bicubic] {
        for pad in pads {
            for ac in [false, true] {
                let y = inp4.grid_sample(&grid4, mode, pad, ac).unwrap();
                assert_eq!(y.dims(), &[2, 2, 2, 3]);
                gradcheck(
                    |ins| ins[0].grid_sample(&ins[1], mode, pad, ac),
                    &[&inp4, &grid4],
                    GradcheckConfig::default(),
                )
                .unwrap();
            }
        }
    }

    // 4D Nearest: gradcheck wrt input, and verify grad_grid is exact zero
    for pad in pads {
        let y_nn = inp4
            .grid_sample(&grid4, GridSampleMode::Nearest, pad, false)
            .unwrap();
        let go = f64_tensor(
            &(0..y_nn.numel())
                .map(|i| (i as f64) * 0.13 - 0.5)
                .collect::<Vec<_>>(),
            y_nn.dims(),
            false,
        );
        let grads = grad(&[&y_nn], &[&inp4, &grid4], Some(&[go]), false, false).unwrap();
        let gg = grads[1].as_ref().unwrap().to_f64_vec().unwrap();
        assert_close_f64(
            &gg,
            &vec![0.0; gg.len()],
            1e-12,
            "4D nearest grad_grid == 0",
        );

        let grid4_frozen = f64_tensor(&grid4_vals, &[2, 2, 3, 2], false);
        gradcheck(
            |ins| ins[0].grid_sample(&grid4_frozen, GridSampleMode::Nearest, pad, false),
            &[&inp4],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // 5D Bilinear across all padding modes and align_corners={false, true}
    let inp5_vals: Vec<f64> = (0..2 * 2 * 3 * 3 * 4)
        .map(|i| ((i as f64) * 0.27 + 0.3).cos() * 1.3)
        .collect();
    let grid5_vals: Vec<f64> = (0..2 * 2 * 2 * 2 * 3)
        .map(|i| coords[(i * 5 + 2) % coords.len()])
        .collect();
    let inp5 = f64_tensor(&inp5_vals, &[2, 2, 3, 3, 4], true);
    let grid5 = f64_tensor(&grid5_vals, &[2, 2, 2, 2, 3], true);

    for pad in pads {
        for ac in [false, true] {
            let y5 = inp5
                .grid_sample(&grid5, GridSampleMode::Bilinear, pad, ac)
                .unwrap();
            assert_eq!(y5.dims(), &[2, 2, 2, 2, 2]);
            gradcheck(
                |ins| ins[0].grid_sample(&ins[1], GridSampleMode::Bilinear, pad, ac),
                &[&inp5, &grid5],
                GradcheckConfig::default(),
            )
            .unwrap();
        }
    }

    // Partial requires_grad: input-only and grid-only
    let inp4_frozen = f64_tensor(&inp4_vals, &[2, 2, 4, 4], false);
    let grid4_frozen = f64_tensor(&grid4_vals, &[2, 2, 3, 2], false);
    gradcheck(
        |ins| {
            ins[0].grid_sample(
                &grid4_frozen,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
            )
        },
        &[&inp4],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| {
            inp4_frozen.grid_sample(
                &ins[0],
                GridSampleMode::Bicubic,
                GridSamplePaddingMode::Reflection,
                true,
            )
        },
        &[&grid4],
        GradcheckConfig::default(),
    )
    .unwrap();

    // End-to-end STN chain: theta -> affine_grid -> grid_sample (4D)
    let theta4 = f64_tensor(
        &[
            0.73, -0.11, 0.07, 0.13, 0.69, -0.05, 0.81, 0.09, -0.06, -0.14, 0.77, 0.08,
        ],
        &[2, 2, 3],
        true,
    );
    gradcheck(
        |ins| {
            let g = ins[1].affine_grid(&[2, 2, 3, 3], false)?;
            ins[0].grid_sample(
                &g,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Border,
                false,
            )
        },
        &[&inp4, &theta4],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_retain_graph_and_inplace_version_check() {
    let inp = f64_tensor(
        &(0..18).map(|i| (i as f64) * 0.2 - 0.7).collect::<Vec<_>>(),
        &[1, 2, 3, 3],
        true,
    );
    let grid = f64_tensor(
        &[-0.51, 0.11, 0.47, -0.13, 0.83, -0.51, -0.13, 0.47],
        &[1, 2, 2, 2],
        true,
    );
    let out = inp
        .grid_sample(
            &grid,
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            false,
        )
        .unwrap();
    let go = f64_tensor(
        &[0.3, -0.4, 0.5, -0.2, 0.7, 0.1, -0.6, 0.8],
        out.dims(),
        false,
    );

    // First backward with retain_graph=true must keep saved tensors intact.
    let g1 = grad(
        &[&out],
        &[&inp, &grid],
        Some(std::slice::from_ref(&go)),
        true,
        false,
    )
    .unwrap();
    // Second backward with retain_graph=false must produce identical gradients and release state.
    let g2 = grad(
        &[&out],
        &[&inp, &grid],
        Some(std::slice::from_ref(&go)),
        false,
        false,
    )
    .unwrap();
    assert_close_f64(
        &g1[0].as_ref().unwrap().to_f64_vec().unwrap(),
        &g2[0].as_ref().unwrap().to_f64_vec().unwrap(),
        1e-12,
        "grid_sample retain_graph gi",
    );
    assert_close_f64(
        &g1[1].as_ref().unwrap().to_f64_vec().unwrap(),
        &g2[1].as_ref().unwrap().to_f64_vec().unwrap(),
        1e-12,
        "grid_sample retain_graph gg",
    );
    // Third backward after release must fail.
    assert!(grad(&[&out], &[&inp, &grid], Some(&[go]), false, false).is_err());

    // retain_graph=true on affine_grid
    let theta = f64_tensor(&[0.9, -0.1, 0.05, 0.1, 0.8, -0.05], &[1, 2, 3], true);
    let ag = theta.affine_grid(&[1, 1, 2, 2], false).unwrap();
    let ago = f64_tensor(
        &[0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8],
        ag.dims(),
        false,
    );
    let ag1 = grad(
        &[&ag],
        &[&theta],
        Some(std::slice::from_ref(&ago)),
        true,
        false,
    )
    .unwrap();
    let ag2 = grad(&[&ag], &[&theta], Some(&[ago]), false, false).unwrap();
    assert_close_f64(
        &ag1[0].as_ref().unwrap().to_f64_vec().unwrap(),
        &ag2[0].as_ref().unwrap().to_f64_vec().unwrap(),
        1e-12,
        "affine_grid retain_graph",
    );

    // retain_graph=true on int4_linear, nf4_linear, and fake_quantize_*
    let w_vals: Vec<f32> = (0..2 * 4).map(|i| (i as f32) * 0.25 - 0.8).collect();
    let (wp_i4, sc_i4) = pack_int4_symmetric(&w_vals, 2, 4, 4, Device::Cpu);
    let x_lin = f64_tensor(&[0.2, -0.4, 0.6, -0.1, 0.5, 0.3, -0.7, 0.2], &[2, 4], true);
    let b_lin = f64_tensor(&[0.1, -0.2], &[2], true);
    let y_i4 = x_lin
        .int4_linear(&wp_i4, &sc_i4, None, Some(&b_lin), 2, 4, 4)
        .unwrap();
    let go_lin = f64_tensor(&[0.5, -0.3, 0.2, 0.7], &[2, 2], false);
    let i4_g1 = grad(
        &[&y_i4],
        &[&x_lin, &b_lin],
        Some(std::slice::from_ref(&go_lin)),
        true,
        false,
    )
    .unwrap();
    let i4_g2 = grad(
        &[&y_i4],
        &[&x_lin, &b_lin],
        Some(std::slice::from_ref(&go_lin)),
        false,
        false,
    )
    .unwrap();
    assert_close_f64(
        &i4_g1[0].as_ref().unwrap().to_f64_vec().unwrap(),
        &i4_g2[0].as_ref().unwrap().to_f64_vec().unwrap(),
        1e-12,
        "int4_linear retain_graph gx",
    );
    assert_close_f64(
        &i4_g1[1].as_ref().unwrap().to_f64_vec().unwrap(),
        &i4_g2[1].as_ref().unwrap().to_f64_vec().unwrap(),
        1e-12,
        "int4_linear retain_graph gb",
    );

    let (wp_nf4, am_nf4, _) = pack_nf4(&w_vals, 2, 4, 4, false, 4, Device::Cpu);
    let y_nf4 = x_lin
        .nf4_linear(&wp_nf4, &am_nf4, None, Some(&b_lin), 2, 4, 4, 4)
        .unwrap();
    let nf4_g1 = grad(
        &[&y_nf4],
        &[&x_lin, &b_lin],
        Some(std::slice::from_ref(&go_lin)),
        true,
        false,
    )
    .unwrap();
    let nf4_g2 = grad(&[&y_nf4], &[&x_lin, &b_lin], Some(&[go_lin]), false, false).unwrap();
    assert_close_f64(
        &nf4_g1[0].as_ref().unwrap().to_f64_vec().unwrap(),
        &nf4_g2[0].as_ref().unwrap().to_f64_vec().unwrap(),
        1e-12,
        "nf4_linear retain_graph gx",
    );

    let y_fq = x_lin
        .fake_quantize_per_tensor_affine(0.25, 0, -4, 4)
        .unwrap();
    let go_fq = f64_tensor(
        &[0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8],
        &[2, 4],
        false,
    );
    let fq_g1 = grad(
        &[&y_fq],
        &[&x_lin],
        Some(std::slice::from_ref(&go_fq)),
        true,
        false,
    )
    .unwrap();
    let fq_g2 = grad(&[&y_fq], &[&x_lin], Some(&[go_fq]), false, false).unwrap();
    assert_close_f64(
        &fq_g1[0].as_ref().unwrap().to_f64_vec().unwrap(),
        &fq_g2[0].as_ref().unwrap().to_f64_vec().unwrap(),
        1e-12,
        "fake_quant retain_graph gx",
    );

    // In-place storage mutation of saved input triggers VersionMismatch on backward.
    let inp_mut = f64_tensor(&[0.1; 18], &[1, 2, 3, 3], true);
    let out_mut = inp_mut
        .grid_sample(
            &grid,
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            false,
        )
        .unwrap();
    no_grad(|| inp_mut.detach().fill_(0.0)).unwrap();
    let err = grad(
        &[&out_mut],
        &[&inp_mut, &grid],
        Some(&[f64_tensor(&[1.0; 8], &[1, 2, 2, 2], false)]),
        false,
        false,
    );
    assert!(matches!(err, Err(FireError::VersionMismatch(_))));
}

#[test]
fn test_live_igpu_quant_grid_ops_zero_fallback_parity() {
    if !fire_backend::igpu_is_available() {
        return;
    }

    // 1) INT4 dequant & linear (symmetric & asymmetric, with trainable x & bias)
    {
        let (out_f, in_f, group_size) = (4usize, 8usize, 4usize);
        let w_vals: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32) * 0.37 - 2.0).sin() * 1.6)
            .collect();
        let x_vals: Vec<f32> = (0..2 * 3 * in_f)
            .map(|i| ((i as f32) * 0.23 - 1.1).cos() * 0.8)
            .collect();
        let b_vals = [0.1f32, -0.25, 0.35, -0.05];

        let (cwp, csc, czp) = pack_int4_asymmetric(&w_vals, out_f, in_f, group_size, Device::Cpu);
        let cx = f32_tensor(&x_vals, &[2, 3, in_f], Device::Cpu, true);
        let cb = f32_tensor(&b_vals, &[out_f], Device::Cpu, true);
        let cw_hat = cwp
            .int4_dequant(&csc, Some(&czp), out_f, in_f, group_size, DType::F32)
            .unwrap();
        let cy = cx
            .int4_linear(&cwp, &csc, Some(&czp), Some(&cb), out_f, in_f, group_size)
            .unwrap();
        weighted_backward(&cy);

        let (gwp, gsc, gzp) = pack_int4_asymmetric(&w_vals, out_f, in_f, group_size, Device::Igpu);
        let gx = f32_tensor(&x_vals, &[2, 3, in_f], Device::Igpu, true);
        let gb = f32_tensor(&b_vals, &[out_f], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gw_hat = gwp
            .int4_dequant(&gsc, Some(&gzp), out_f, in_f, group_size, DType::F32)
            .unwrap();
        let gy = gx
            .int4_linear(&gwp, &gsc, Some(&gzp), Some(&gb), out_f, in_f, group_size)
            .unwrap();
        weighted_backward(&gy);
        let after = fire_backend::execution_stats();

        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "int4_dequant/int4_linear iGPU fallback"
        );
        assert!(after.igpu_ops > before.igpu_ops);
        assert_close_f32(
            &gw_hat.to_f32_vec().unwrap(),
            &cw_hat.to_f32_vec().unwrap(),
            1e-4,
            "int4_dequant igpu",
        );
        assert_close_f32(
            &gy.to_f32_vec().unwrap(),
            &cy.to_f32_vec().unwrap(),
            1e-4,
            "int4_linear fwd igpu",
        );
        assert_close_f32(
            &gx.grad().unwrap().to_f32_vec().unwrap(),
            &cx.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "int4_linear gx igpu",
        );
        assert_close_f32(
            &gb.grad().unwrap().to_f32_vec().unwrap(),
            &cb.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "int4_linear gb igpu",
        );
    }

    // 2) NF4 dequant & linear (double quant, trainable x & bias)
    {
        let (out_f, in_f, block_size, dq_bs) = (4usize, 8usize, 4usize, 4usize);
        let w_vals: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32) * 0.43 + 0.5).cos() * 1.4)
            .collect();
        let x_vals: Vec<f32> = (0..3 * in_f)
            .map(|i| ((i as f32) * 0.19 - 0.7).sin() * 0.9)
            .collect();
        let b_vals = [-0.2f32, 0.3, -0.1, 0.4];

        let (cwp, cam, cdq) = pack_nf4(&w_vals, out_f, in_f, block_size, true, dq_bs, Device::Cpu);
        let cx = f32_tensor(&x_vals, &[3, in_f], Device::Cpu, true);
        let cb = f32_tensor(&b_vals, &[out_f], Device::Cpu, true);
        let cw_hat = cwp
            .nf4_dequant(
                &cam,
                cdq.as_ref(),
                out_f,
                in_f,
                block_size,
                dq_bs,
                DType::F32,
            )
            .unwrap();
        let cy = cx
            .nf4_linear(
                &cwp,
                &cam,
                cdq.as_ref(),
                Some(&cb),
                out_f,
                in_f,
                block_size,
                dq_bs,
            )
            .unwrap();
        weighted_backward(&cy);

        let (gwp, gam, gdq) = pack_nf4(&w_vals, out_f, in_f, block_size, true, dq_bs, Device::Igpu);
        let gx = f32_tensor(&x_vals, &[3, in_f], Device::Igpu, true);
        let gb = f32_tensor(&b_vals, &[out_f], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gw_hat = gwp
            .nf4_dequant(
                &gam,
                gdq.as_ref(),
                out_f,
                in_f,
                block_size,
                dq_bs,
                DType::F32,
            )
            .unwrap();
        let gy = gx
            .nf4_linear(
                &gwp,
                &gam,
                gdq.as_ref(),
                Some(&gb),
                out_f,
                in_f,
                block_size,
                dq_bs,
            )
            .unwrap();
        weighted_backward(&gy);
        let after = fire_backend::execution_stats();

        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "nf4_dequant/nf4_linear iGPU fallback"
        );
        assert!(after.igpu_ops > before.igpu_ops);
        assert_close_f32(
            &gw_hat.to_f32_vec().unwrap(),
            &cw_hat.to_f32_vec().unwrap(),
            1e-4,
            "nf4_dequant igpu",
        );
        assert_close_f32(
            &gy.to_f32_vec().unwrap(),
            &cy.to_f32_vec().unwrap(),
            1e-4,
            "nf4_linear fwd igpu",
        );
        assert_close_f32(
            &gx.grad().unwrap().to_f32_vec().unwrap(),
            &cx.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "nf4_linear gx igpu",
        );
        assert_close_f32(
            &gb.grad().unwrap().to_f32_vec().unwrap(),
            &cb.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "nf4_linear gb igpu",
        );
    }

    // 3) FakeQuantize per-tensor & per-channel STE on iGPU
    {
        let x_vals: Vec<f32> = (0..2 * 3 * 4).map(|i| (i as f32) * 0.27 - 3.1).collect();
        let sc_vals = [0.25f32, 0.5, 0.125];
        let zp_vals = [0i32, 3, -2];

        let cx1 = f32_tensor(&x_vals, &[2, 3, 4], Device::Cpu, true);
        let cy1 = cx1.fake_quantize_per_tensor_affine(0.2, 1, -8, 8).unwrap();
        weighted_backward(&cy1);

        let gx1 = f32_tensor(&x_vals, &[2, 3, 4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gy1 = gx1.fake_quantize_per_tensor_affine(0.2, 1, -8, 8).unwrap();
        weighted_backward(&gy1);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "fake_quant_per_tensor iGPU fallback"
        );
        assert!(after.igpu_ops > before.igpu_ops);
        assert_close_f32(
            &gy1.to_f32_vec().unwrap(),
            &cy1.to_f32_vec().unwrap(),
            1e-5,
            "fq_per_tensor fwd igpu",
        );
        assert_close_f32(
            &gx1.grad().unwrap().to_f32_vec().unwrap(),
            &cx1.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
            "fq_per_tensor gx igpu",
        );

        let cx2 = f32_tensor(&x_vals, &[2, 3, 4], Device::Cpu, true);
        let csc = f32_tensor(&sc_vals, &[3], Device::Cpu, false);
        let czp = i32_tensor(&zp_vals, &[3], Device::Cpu);
        let cy2 = cx2
            .fake_quantize_per_channel_affine(&csc, &czp, -2, -10, 10)
            .unwrap();
        weighted_backward(&cy2);

        let gx2 = f32_tensor(&x_vals, &[2, 3, 4], Device::Igpu, true);
        let gsc = f32_tensor(&sc_vals, &[3], Device::Igpu, false);
        let gzp = i32_tensor(&zp_vals, &[3], Device::Igpu);
        let before = fire_backend::execution_stats();
        let gy2 = gx2
            .fake_quantize_per_channel_affine(&gsc, &gzp, -2, -10, 10)
            .unwrap();
        weighted_backward(&gy2);
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "fake_quant_per_channel iGPU fallback"
        );
        assert!(after.igpu_ops > before.igpu_ops);
        assert_close_f32(
            &gy2.to_f32_vec().unwrap(),
            &cy2.to_f32_vec().unwrap(),
            1e-5,
            "fq_per_channel fwd igpu",
        );
        assert_close_f32(
            &gx2.grad().unwrap().to_f32_vec().unwrap(),
            &cx2.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
            "fq_per_channel gx igpu",
        );
    }

    // 4) 4D & 5D affine_grid + grid_sample (Bilinear, Bicubic, Nearest across padding modes)
    {
        let t4_vals = [0.85f32, -0.12, 0.08, 0.14, 0.9, -0.06];
        let inp4_vals: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.31 - 1.1).sin()).collect();

        for (mode, pad, ac) in [
            (
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
            ),
            (
                GridSampleMode::Bicubic,
                GridSamplePaddingMode::Reflection,
                true,
            ),
            (
                GridSampleMode::Nearest,
                GridSamplePaddingMode::Border,
                false,
            ),
        ] {
            let ctheta = f32_tensor(&t4_vals, &[1, 2, 3], Device::Cpu, true);
            let cinp = f32_tensor(&inp4_vals, &[1, 2, 4, 4], Device::Cpu, true);
            let cg = ctheta.affine_grid(&[1, 2, 3, 4], ac).unwrap();
            let cy = cinp.grid_sample(&cg, mode, pad, ac).unwrap();
            weighted_backward(&cy);

            let gtheta = f32_tensor(&t4_vals, &[1, 2, 3], Device::Igpu, true);
            let ginp = f32_tensor(&inp4_vals, &[1, 2, 4, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gg = gtheta.affine_grid(&[1, 2, 3, 4], ac).unwrap();
            let gy = ginp.grid_sample(&gg, mode, pad, ac).unwrap();
            weighted_backward(&gy);
            let after = fire_backend::execution_stats();

            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "4D affine_grid/grid_sample iGPU fallback ({mode:?}, {pad:?})"
            );
            assert!(after.igpu_ops > before.igpu_ops);
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &cy.to_f32_vec().unwrap(),
                1e-4,
                "4D stn fwd igpu",
            );
            assert_close_f32(
                &ginp.grad().unwrap().to_f32_vec().unwrap(),
                &cinp.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "4D stn grad_input igpu",
            );
            assert_close_f32(
                &gtheta.grad().unwrap().to_f32_vec().unwrap(),
                &ctheta.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "4D stn grad_theta igpu",
            );
        }

        // 5D affine_grid + 5D Bilinear grid_sample on iGPU
        let t5_vals = [
            0.8f32, -0.1, 0.05, 0.07, 0.09, 0.85, -0.04, -0.05, -0.06, 0.08, 0.9, 0.03,
        ];
        let inp5_vals: Vec<f32> = (0..72).map(|i| ((i as f32) * 0.27 + 0.2).cos()).collect();
        let ct5 = f32_tensor(&t5_vals, &[1, 3, 4], Device::Cpu, true);
        let ci5 = f32_tensor(&inp5_vals, &[1, 2, 3, 3, 4], Device::Cpu, true);
        let cg5 = ct5.affine_grid(&[1, 2, 2, 3, 3], false).unwrap();
        let cy5 = ci5
            .grid_sample(
                &cg5,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Border,
                false,
            )
            .unwrap();
        weighted_backward(&cy5);

        let gt5 = f32_tensor(&t5_vals, &[1, 3, 4], Device::Igpu, true);
        let gi5 = f32_tensor(&inp5_vals, &[1, 2, 3, 3, 4], Device::Igpu, true);
        let before = fire_backend::execution_stats();
        let gg5 = gt5.affine_grid(&[1, 2, 2, 3, 3], false).unwrap();
        let gy5 = gi5
            .grid_sample(
                &gg5,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Border,
                false,
            )
            .unwrap();
        weighted_backward(&gy5);
        let after = fire_backend::execution_stats();

        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "5D affine_grid/grid_sample iGPU fallback"
        );
        assert!(after.igpu_ops > before.igpu_ops);
        assert_close_f32(
            &gy5.to_f32_vec().unwrap(),
            &cy5.to_f32_vec().unwrap(),
            1e-4,
            "5D stn fwd igpu",
        );
        assert_close_f32(
            &gi5.grad().unwrap().to_f32_vec().unwrap(),
            &ci5.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "5D stn grad_input igpu",
        );
        assert_close_f32(
            &gt5.grad().unwrap().to_f32_vec().unwrap(),
            &ct5.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
            "5D stn grad_theta igpu",
        );
    }
}

#[test]
fn test_minor1_and_minor5_affine_adjoint_grid_nan_and_f32_scale_dtype() {
    // Minor 5: scales/absmax/dq_scales must strictly be F32
    let wp = u8_tensor(&[0u8; 4], &[2, 2], Device::Cpu);
    let sc_f64 = f64_tensor(&[1.0, 1.0], &[2, 1], false);
    assert!(matches!(
        wp.int4_dequant(&sc_f64, None, 2, 4, 4, DType::F32),
        Err(FireError::DTypeMismatch(_))
    ));
    let am_f64 = f64_tensor(&[1.0, 1.0], &[2], false);
    assert!(matches!(
        wp.nf4_dequant(&am_f64, None, 2, 4, 4, 4, DType::F32),
        Err(FireError::DTypeMismatch(_))
    ));
    let am_u8 = u8_tensor(&[10u8; 2], &[2], Device::Cpu);
    let dq_f64 = f64_tensor(&[1.0], &[1], false);
    assert!(matches!(
        wp.nf4_dequant(&am_u8, Some(&dq_f64), 2, 4, 4, 4, DType::F32),
        Err(FireError::DTypeMismatch(_))
    ));

    // Minor 1: F32 affine_grid forward/backward exact adjoint + CPU vs iGPU parity
    let th_vals = [0.73f32, -0.21, 0.11, 0.19, 0.87, -0.09];
    let gg_vals: Vec<f32> = (0..7 * 9 * 2).map(|i| ((i as f32) * 0.37).sin()).collect();
    for ac in [false, true] {
        let th_c = f32_tensor(&th_vals, &[1, 2, 3], Device::Cpu, true);
        let g_c = th_c.affine_grid(&[1, 1, 7, 9], ac).unwrap();
        let go_c = f32_tensor(&gg_vals, &[1, 7, 9, 2], Device::Cpu, false);
        let gt_c = grad(
            &[&g_c],
            &[&th_c],
            Some(std::slice::from_ref(&go_c)),
            false,
            false,
        )
        .unwrap()[0]
            .clone()
            .unwrap();
        let lhs: f64 = g_c
            .to_f32_vec()
            .unwrap()
            .iter()
            .zip(&gg_vals)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let rhs: f64 = th_vals
            .iter()
            .zip(gt_c.to_f32_vec().unwrap())
            .map(|(&a, b)| f64::from(a) * f64::from(b))
            .sum();
        assert!((lhs - rhs).abs() < 1e-4, "adjoint mismatch: {lhs} vs {rhs}");

        if fire_backend::igpu_is_available() {
            let th_g = f32_tensor(&th_vals, &[1, 2, 3], Device::Igpu, true);
            let go_g = f32_tensor(&gg_vals, &[1, 7, 9, 2], Device::Igpu, false);
            let g_g = th_g.affine_grid(&[1, 1, 7, 9], ac).unwrap();
            let gt_g = grad(&[&g_g], &[&th_g], Some(&[go_g]), false, false).unwrap()[0]
                .clone()
                .unwrap();
            assert_close_f32(
                &gt_g.to_f32_vec().unwrap(),
                &gt_c.to_f32_vec().unwrap(),
                1e-5,
                "minor1 affine_grid bwd cpu vs igpu",
            );
        }
    }

    // Minor 5: grid_sample Border clip with NaN / +/-Inf yields 0.0 grad_grid (no NaN)
    let mut gs_devs = vec![Device::Cpu];
    if fire_backend::igpu_is_available() {
        gs_devs.push(Device::Igpu);
    }
    for dev in gs_devs {
        let inp = f32_tensor(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2], dev, false);
        let grd = f32_tensor(
            &[f32::NAN, 0.0, f32::INFINITY, f32::NEG_INFINITY],
            &[1, 1, 2, 2],
            dev,
            true,
        );
        let y = inp
            .grid_sample(
                &grd,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Border,
                false,
            )
            .unwrap();
        let go = f32_tensor(&[1.0, 1.0], &[1, 1, 1, 2], dev, false);
        let gg = grad(&[&y], &[&grd], Some(&[go]), false, false).unwrap()[0]
            .clone()
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_close_f32(&gg, &[0.0, 0.0, 0.0, 0.0], 1e-6, "minor5 border nan/inf gg");
    }
}
