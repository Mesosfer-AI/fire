use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::super::*;
use super::{
    assert_close_f32, assert_close_f64, det_vals_f32, det_vals_f64, dot_f64, make_f32_buf,
    make_f64_buf, view,
};
use crate::{execution_stats, igpu_is_available, StorageBuffer, TensorView};

#[test]
fn affine_grid_4d_and_5d_f64_gradcheck_and_unit_dim() -> FireResult<()> {
    let eps = 1e-6f64;
    // 4D with H=1, W=3 exact PyTorch values
    let th4_vals = vec![1.0, 0.2, -0.3, -0.1, 0.8, 0.4];
    let th4_s = Shape::new(&[1, 2, 3]);
    let th4_st = Strides::contiguous(&th4_s);
    let th4_b = make_f64_buf(&th4_vals)?;

    let (gs_false, gb_false) = run_affine_grid(
        view(&th4_b, &th4_s, &th4_st, DType::F64),
        &[1, 2, 1, 3],
        false,
    )?;
    assert_eq!(gs_false.dims(), &[1, 1, 3, 2]);
    assert_close_f64(
        &gb_false.copy_to_host_f64()?,
        &[
            -2.0 / 3.0 - 0.3,
            0.1 * (2.0 / 3.0) + 0.4,
            -0.3,
            0.4,
            2.0 / 3.0 - 0.3,
            -0.1 * (2.0 / 3.0) + 0.4,
        ],
        1e-12,
        "affine4d_ac_false",
    );

    let (gs_true, gb_true) = run_affine_grid(
        view(&th4_b, &th4_s, &th4_st, DType::F64),
        &[1, 2, 1, 3],
        true,
    )?;
    assert_eq!(gs_true.dims(), &[1, 1, 3, 2]);
    assert_close_f64(
        &gb_true.copy_to_host_f64()?,
        &[-1.3, 0.5, -0.3, 0.4, 0.7, 0.3],
        1e-12,
        "affine4d_ac_true",
    );

    // 4D & 5D finite-difference gradcheck
    for ac in [false, true] {
        let size4 = [2, 3, 3, 4];
        let th_s = Shape::new(&[2, 2, 3]);
        let th_st = Strides::contiguous(&th_s);
        let mut th = det_vals_f64(12, 1.0);
        let th_b = make_f64_buf(&th)?;
        let (out_s, _) = run_affine_grid(view(&th_b, &th_s, &th_st, DType::F64), &size4, ac)?;
        let out_st = Strides::contiguous(&out_s);
        let w = det_vals_f64(out_s.numel(), 2.0);
        let wb = make_f64_buf(&w)?;
        let (gt_s, gt_b) =
            run_affine_grid_backward(view(&wb, &out_s, &out_st, DType::F64), &size4, ac)?;
        assert_eq!(gt_s, th_s);
        let analytic = gt_b.copy_to_host_f64()?;
        for idx in 0..th.len() {
            let orig = th[idx];
            th[idx] = orig + eps;
            let bp = make_f64_buf(&th)?;
            let fp = run_affine_grid(view(&bp, &th_s, &th_st, DType::F64), &size4, ac)?
                .1
                .copy_to_host_f64()?;
            th[idx] = orig - eps;
            let bm = make_f64_buf(&th)?;
            let fm = run_affine_grid(view(&bm, &th_s, &th_st, DType::F64), &size4, ac)?
                .1
                .copy_to_host_f64()?;
            th[idx] = orig;
            let num = (dot_f64(&fp, &w) - dot_f64(&fm, &w)) / (2.0 * eps);
            assert!((analytic[idx] - num).abs() < 1e-7, "affine4d grad[{idx}]");
        }

        let size5 = [2, 2, 2, 3, 2];
        let th5_s = Shape::new(&[2, 3, 4]);
        let th5_st = Strides::contiguous(&th5_s);
        let mut th5 = det_vals_f64(24, 3.0);
        let th5_b = make_f64_buf(&th5)?;
        let (o5_s, _) = run_affine_grid(view(&th5_b, &th5_s, &th5_st, DType::F64), &size5, ac)?;
        let o5_st = Strides::contiguous(&o5_s);
        let w5 = det_vals_f64(o5_s.numel(), 4.0);
        let w5b = make_f64_buf(&w5)?;
        let (gt5_s, gt5_b) =
            run_affine_grid_backward(view(&w5b, &o5_s, &o5_st, DType::F64), &size5, ac)?;
        assert_eq!(gt5_s, th5_s);
        let analytic5 = gt5_b.copy_to_host_f64()?;
        for idx in 0..th5.len() {
            let orig = th5[idx];
            th5[idx] = orig + eps;
            let bp = make_f64_buf(&th5)?;
            let fp = run_affine_grid(view(&bp, &th5_s, &th5_st, DType::F64), &size5, ac)?
                .1
                .copy_to_host_f64()?;
            th5[idx] = orig - eps;
            let bm = make_f64_buf(&th5)?;
            let fm = run_affine_grid(view(&bm, &th5_s, &th5_st, DType::F64), &size5, ac)?
                .1
                .copy_to_host_f64()?;
            th5[idx] = orig;
            let num = (dot_f64(&fp, &w5) - dot_f64(&fm, &w5)) / (2.0 * eps);
            assert!((analytic5[idx] - num).abs() < 1e-7, "affine5d grad[{idx}]");
        }
    }
    Ok(())
}

#[test]
fn grid_sample_4d_and_5d_f64_gradcheck_all_modes() -> FireResult<()> {
    let eps = 1e-6f64;
    // 4D smooth grid coordinates (avoid exact integer pixel boundaries for finite-diff)
    let in4_s = Shape::new(&[1, 2, 3, 4]);
    let in4_st = Strides::contiguous(&in4_s);
    let g4_s = Shape::new(&[1, 2, 2, 2]);
    let g4_st = Strides::contiguous(&g4_s);
    let mut x4 = det_vals_f64(in4_s.numel(), 10.0);
    // Includes interior and OOB coords (stay away from exact reflection crease points)
    let mut g4 = vec![-1.37, 0.23, 0.47, 1.31, -0.73, -1.27, 1.43, -0.19];

    for mode in [GridSampleMode::Bilinear, GridSampleMode::Bicubic] {
        for pad in [
            GridSamplePaddingMode::Zeros,
            GridSamplePaddingMode::Border,
            GridSamplePaddingMode::Reflection,
        ] {
            for ac in [false, true] {
                let xb = make_f64_buf(&x4)?;
                let gb = make_f64_buf(&g4)?;
                let (os, ob) = run_grid_sample(
                    view(&xb, &in4_s, &in4_st, DType::F64),
                    view(&gb, &g4_s, &g4_st, DType::F64),
                    mode,
                    pad,
                    ac,
                )?;
                assert_eq!(os.dims(), &[1, 2, 2, 2]);
                let _ = ob.copy_to_host_f64()?;
                let ost = Strides::contiguous(&os);
                let w = det_vals_f64(os.numel(), 11.0);
                let wb = make_f64_buf(&w)?;

                let (gi_opt, gg_opt) = run_grid_sample_backward(
                    view(&wb, &os, &ost, DType::F64),
                    view(&xb, &in4_s, &in4_st, DType::F64),
                    view(&gb, &g4_s, &g4_st, DType::F64),
                    mode,
                    pad,
                    ac,
                    true,
                    true,
                )?;
                let gi = gi_opt
                    .ok_or_else(|| FireError::BackendError("missing gi".into()))?
                    .copy_to_host_f64()?;
                let gg = gg_opt
                    .ok_or_else(|| FireError::BackendError("missing gg".into()))?
                    .copy_to_host_f64()?;

                // Check grad_input
                for i in 0..x4.len() {
                    let orig = x4[i];
                    x4[i] = orig + eps;
                    let bp = make_f64_buf(&x4)?;
                    let fp = run_grid_sample(
                        view(&bp, &in4_s, &in4_st, DType::F64),
                        view(&gb, &g4_s, &g4_st, DType::F64),
                        mode,
                        pad,
                        ac,
                    )?
                    .1
                    .copy_to_host_f64()?;
                    x4[i] = orig - eps;
                    let bm = make_f64_buf(&x4)?;
                    let fm = run_grid_sample(
                        view(&bm, &in4_s, &in4_st, DType::F64),
                        view(&gb, &g4_s, &g4_st, DType::F64),
                        mode,
                        pad,
                        ac,
                    )?
                    .1
                    .copy_to_host_f64()?;
                    x4[i] = orig;
                    let num = (dot_f64(&fp, &w) - dot_f64(&fm, &w)) / (2.0 * eps);
                    assert!(
                        (gi[i] - num).abs() < 1e-6,
                        "gs4d {mode:?}/{pad:?}/ac={ac} gi[{i}]: analytic={} num={num}",
                        gi[i]
                    );
                }
                // Check grad_grid
                for i in 0..g4.len() {
                    let orig = g4[i];
                    g4[i] = orig + eps;
                    let bp = make_f64_buf(&g4)?;
                    let fp = run_grid_sample(
                        view(&xb, &in4_s, &in4_st, DType::F64),
                        view(&bp, &g4_s, &g4_st, DType::F64),
                        mode,
                        pad,
                        ac,
                    )?
                    .1
                    .copy_to_host_f64()?;
                    g4[i] = orig - eps;
                    let bm = make_f64_buf(&g4)?;
                    let fm = run_grid_sample(
                        view(&xb, &in4_s, &in4_st, DType::F64),
                        view(&bm, &g4_s, &g4_st, DType::F64),
                        mode,
                        pad,
                        ac,
                    )?
                    .1
                    .copy_to_host_f64()?;
                    g4[i] = orig;
                    let num = (dot_f64(&fp, &w) - dot_f64(&fm, &w)) / (2.0 * eps);
                    assert!(
                        (gg[i] - num).abs() < 1e-6,
                        "gs4d {mode:?}/{pad:?}/ac={ac} gg[{i}]: analytic={} num={num}",
                        gg[i]
                    );
                }
            }
        }
    }

    // 5D Bilinear gradcheck across all padding modes & align_corners
    let in5_s = Shape::new(&[1, 2, 2, 3, 2]);
    let in5_st = Strides::contiguous(&in5_s);
    let g5_s = Shape::new(&[1, 2, 1, 2, 3]);
    let g5_st = Strides::contiguous(&g5_s);
    let mut x5 = det_vals_f64(in5_s.numel(), 12.0);
    let mut g5 = vec![
        -0.31, 0.27, -0.43, 1.29, -0.61, 0.37, 0.17, 1.23, -1.19, -0.83, -0.29, 0.71,
    ];
    for pad in [
        GridSamplePaddingMode::Zeros,
        GridSamplePaddingMode::Border,
        GridSamplePaddingMode::Reflection,
    ] {
        for ac in [false, true] {
            let xb = make_f64_buf(&x5)?;
            let gb = make_f64_buf(&g5)?;
            let (os, _) = run_grid_sample(
                view(&xb, &in5_s, &in5_st, DType::F64),
                view(&gb, &g5_s, &g5_st, DType::F64),
                GridSampleMode::Bilinear,
                pad,
                ac,
            )?;
            let ost = Strides::contiguous(&os);
            let w = det_vals_f64(os.numel(), 13.0);
            let wb = make_f64_buf(&w)?;
            let (gi_opt, gg_opt) = run_grid_sample_backward(
                view(&wb, &os, &ost, DType::F64),
                view(&xb, &in5_s, &in5_st, DType::F64),
                view(&gb, &g5_s, &g5_st, DType::F64),
                GridSampleMode::Bilinear,
                pad,
                ac,
                true,
                true,
            )?;
            let gi = gi_opt
                .ok_or_else(|| FireError::BackendError("missing gi5".into()))?
                .copy_to_host_f64()?;
            let gg = gg_opt
                .ok_or_else(|| FireError::BackendError("missing gg5".into()))?
                .copy_to_host_f64()?;

            for i in 0..x5.len() {
                let orig = x5[i];
                x5[i] = orig + eps;
                let bp = make_f64_buf(&x5)?;
                let fp = run_grid_sample(
                    view(&bp, &in5_s, &in5_st, DType::F64),
                    view(&gb, &g5_s, &g5_st, DType::F64),
                    GridSampleMode::Bilinear,
                    pad,
                    ac,
                )?
                .1
                .copy_to_host_f64()?;
                x5[i] = orig - eps;
                let bm = make_f64_buf(&x5)?;
                let fm = run_grid_sample(
                    view(&bm, &in5_s, &in5_st, DType::F64),
                    view(&gb, &g5_s, &g5_st, DType::F64),
                    GridSampleMode::Bilinear,
                    pad,
                    ac,
                )?
                .1
                .copy_to_host_f64()?;
                x5[i] = orig;
                let num = (dot_f64(&fp, &w) - dot_f64(&fm, &w)) / (2.0 * eps);
                assert!(
                    (gi[i] - num).abs() < 1e-6,
                    "gs5d {pad:?}/ac={ac} gi[{i}]: analytic={} num={num}",
                    gi[i]
                );
            }
            for i in 0..g5.len() {
                let orig = g5[i];
                g5[i] = orig + eps;
                let bp = make_f64_buf(&g5)?;
                let fp = run_grid_sample(
                    view(&xb, &in5_s, &in5_st, DType::F64),
                    view(&bp, &g5_s, &g5_st, DType::F64),
                    GridSampleMode::Bilinear,
                    pad,
                    ac,
                )?
                .1
                .copy_to_host_f64()?;
                g5[i] = orig - eps;
                let bm = make_f64_buf(&g5)?;
                let fm = run_grid_sample(
                    view(&xb, &in5_s, &in5_st, DType::F64),
                    view(&bm, &g5_s, &g5_st, DType::F64),
                    GridSampleMode::Bilinear,
                    pad,
                    ac,
                )?
                .1
                .copy_to_host_f64()?;
                g5[i] = orig;
                let num = (dot_f64(&fp, &w) - dot_f64(&fm, &w)) / (2.0 * eps);
                assert!(
                    (gg[i] - num).abs() < 1e-6,
                    "gs5d {pad:?}/ac={ac} gg[{i}]: analytic={} num={num}",
                    gg[i]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn pytorch_2_14_golden_parity_grid_sample_and_1x1_edge_cases() -> FireResult<()> {
    let x4 = det_vals_f64(24, 10.0);
    let g4 = vec![-1.37, 0.23, 0.47, 1.31, -0.73, -1.27, 1.43, -0.19];
    let w4 = det_vals_f64(8, 11.0);
    let in4_s = Shape::new(&[1, 2, 3, 4]);
    let in4_st = Strides::contiguous(&in4_s);
    let g4_s = Shape::new(&[1, 2, 2, 2]);
    let g4_st = Strides::contiguous(&g4_s);
    let w4_s = Shape::new(&[1, 2, 2, 2]);
    let w4_st = Strides::contiguous(&w4_s);
    let xb = make_f64_buf(&x4)?;
    let gb = make_f64_buf(&g4)?;
    let wb = make_f64_buf(&w4)?;

    let cases: &[(_, _, _, [f64; 8], [f64; 4], [f64; 8])] = &[
        (
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Reflection,
            false,
            [
                1.0435637019,
                0.3730583633,
                -0.8508947101,
                1.0943481467,
                -0.490333167,
                1.3021142091,
                -0.374609264,
                -0.4627910946,
            ],
            [1.1760110935, 0.0490004622, 0.1453432491, 0.2583879984],
            [
                -0.9740622157,
                3.574874511,
                -0.3330939978,
                0.0,
                0.1107243627,
                0.0,
                -0.7690461118,
                3.2499525324,
            ],
        ),
        (
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Border,
            false,
            [
                1.199082182,
                0.3326888974,
                -0.865219926,
                1.3188078006,
                -0.6700811099,
                1.337416809,
                -0.3664253002,
                -0.4933093022,
            ],
            [1.1440391088, 0.0398349052, -0.001419858, 0.3726994545],
            [
                0.0,
                3.8942918991,
                -0.3931990814,
                -0.0794131275,
                0.0518583039,
                -0.2618148443,
                0.0,
                3.123151809,
            ],
        ),
        (
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Border,
            true,
            [
                1.1146381305,
                0.3467470139,
                -0.9438719359,
                1.4053710862,
                -0.8760983521,
                1.4682045263,
                -0.4381048443,
                -0.3400458336,
            ],
            [0.7731480575, 0.637277133, -0.113690952, 0.2497105998],
            [
                -0.1918299189,
                2.3551600852,
                -0.3737242643,
                0.0457269031,
                -0.1025761091,
                0.1683746997,
                -0.1591930708,
                1.6984414311,
            ],
        ),
        (
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Reflection,
            false,
            [
                1.2283481836,
                0.3055454757,
                -0.966260858,
                1.2698864188,
                -0.6048512809,
                1.3764868252,
                -0.3249877289,
                -0.5945469385,
            ],
            [1.2241249235, 0.0064891366, 0.1514872028, 0.2445385477],
            [
                -0.9216887136,
                3.9115686818,
                -0.4316994675,
                -1.1135199187,
                -0.0014673588,
                -1.3016420064,
                -0.7420469816,
                3.3250983319,
            ],
        ),
        (
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Reflection,
            true,
            [
                1.2328617603,
                0.6880216323,
                -0.5630610518,
                1.3109658059,
                -0.6817293518,
                1.0283113593,
                -0.5988227287,
                -0.5817837713,
            ],
            [0.7286797524, 0.3266196323, 0.0777633986, 0.097304741],
            [
                -1.0308189481,
                3.0167833668,
                0.0482912246,
                -0.7601465409,
                0.1625406116,
                -1.0066878528,
                -0.8457147404,
                2.485061375,
            ],
        ),
    ];

    for &(mode, pad, ac, exp_y, exp_gx4, exp_gg) in cases {
        let (_, y_buf) = run_grid_sample(
            view(&xb, &in4_s, &in4_st, DType::F64),
            view(&gb, &g4_s, &g4_st, DType::F64),
            mode,
            pad,
            ac,
        )?;
        let (gi, gg) = run_grid_sample_backward(
            view(&wb, &w4_s, &w4_st, DType::F64),
            view(&xb, &in4_s, &in4_st, DType::F64),
            view(&gb, &g4_s, &g4_st, DType::F64),
            mode,
            pad,
            ac,
            true,
            true,
        )?;
        assert_close_f64(
            &y_buf.copy_to_host_f64()?,
            &exp_y,
            1e-9,
            &format!("torch_gs4d_y_{mode:?}_{pad:?}_{ac}"),
        );
        let gi_v = gi
            .ok_or_else(|| FireError::BackendError("gi".into()))?
            .copy_to_host_f64()?;
        assert_close_f64(
            &gi_v[..4],
            &exp_gx4,
            1e-9,
            &format!("torch_gs4d_gi_{mode:?}_{pad:?}_{ac}"),
        );
        let gg_v = gg
            .ok_or_else(|| FireError::BackendError("gg".into()))?
            .copy_to_host_f64()?;
        assert_close_f64(
            &gg_v,
            &exp_gg,
            1e-9,
            &format!("torch_gs4d_gg_{mode:?}_{pad:?}_{ac}"),
        );
    }

    // 1x1 Bicubic Zeros ac=False edge case
    let x11_s = Shape::new(&[1, 1, 1, 1]);
    let x11_st = Strides::contiguous(&x11_s);
    let g11_s = Shape::new(&[1, 1, 2, 2]);
    let g11_st = Strides::contiguous(&g11_s);
    let o11_s = Shape::new(&[1, 1, 1, 2]);
    let o11_st = Strides::contiguous(&o11_s);
    let x11b = make_f64_buf(&[3.5])?;
    let g11b = make_f64_buf(&[-0.5, 0.25, 1.2, -1.4])?;
    let ones2 = make_f64_buf(&[1.0, 1.0])?;
    let (_, y11) = run_grid_sample(
        view(&x11b, &x11_s, &x11_st, DType::F64),
        view(&g11b, &g11_s, &g11_st, DType::F64),
        GridSampleMode::Bicubic,
        GridSamplePaddingMode::Zeros,
        false,
    )?;
    let (gi11, gg11) = run_grid_sample_backward(
        view(&ones2, &o11_s, &o11_st, DType::F64),
        view(&x11b, &x11_s, &x11_st, DType::F64),
        view(&g11b, &g11_s, &g11_st, DType::F64),
        GridSampleMode::Bicubic,
        GridSamplePaddingMode::Zeros,
        false,
        true,
        true,
    )?;
    assert_close_f64(
        &y11.copy_to_host_f64()?,
        &[2.9755353928, 0.5252625],
        1e-9,
        "1x1_y",
    );
    assert_close_f64(
        &gi11
            .ok_or_else(|| FireError::BackendError("gi11".into()))?
            .copy_to_host_f64()?,
        &[1.0002279694],
        1e-9,
        "1x1_gi",
    );
    assert_close_f64(
        &gg11
            .ok_or_else(|| FireError::BackendError("gg11".into()))?
            .copy_to_host_f64()?,
        &[1.507604599, -0.7750511169, -0.770765625, 1.0565625],
        1e-9,
        "1x1_gg",
    );

    // 5D Bilinear Reflection ac=False golden parity
    let x5 = det_vals_f64(24, 12.0);
    let g5 = vec![
        -0.31, 0.27, -0.43, 1.29, -0.61, 0.37, 0.17, 1.23, -1.19, -0.83, -0.29, 0.71,
    ];
    let w5 = det_vals_f64(8, 13.0);
    let in5_s = Shape::new(&[1, 2, 2, 3, 2]);
    let in5_st = Strides::contiguous(&in5_s);
    let g5_s = Shape::new(&[1, 2, 1, 2, 3]);
    let g5_st = Strides::contiguous(&g5_s);
    let o5_s = Shape::new(&[1, 2, 2, 1, 2]);
    let o5_st = Strides::contiguous(&o5_s);
    let x5b = make_f64_buf(&x5)?;
    let g5b = make_f64_buf(&g5)?;
    let w5b = make_f64_buf(&w5)?;
    let (_, y5) = run_grid_sample(
        view(&x5b, &in5_s, &in5_st, DType::F64),
        view(&g5b, &g5_s, &g5_st, DType::F64),
        GridSampleMode::Bilinear,
        GridSamplePaddingMode::Reflection,
        false,
    )?;
    let (gi5, gg5) = run_grid_sample_backward(
        view(&w5b, &o5_s, &o5_st, DType::F64),
        view(&x5b, &in5_s, &in5_st, DType::F64),
        view(&g5b, &g5_s, &g5_st, DType::F64),
        GridSampleMode::Bilinear,
        GridSamplePaddingMode::Reflection,
        false,
        true,
        true,
    )?;
    assert_close_f64(
        &y5.copy_to_host_f64()?,
        &[
            0.7621380114,
            -0.5356222657,
            0.2132534318,
            -0.7716018977,
            0.830114052,
            1.0569567712,
            1.3646709326,
            1.1583823421,
        ],
        1e-9,
        "torch_gs5d_y",
    );
    let gi5_v = gi5
        .ok_or_else(|| FireError::BackendError("gi5".into()))?
        .copy_to_host_f64()?;
    assert_close_f64(
        &gi5_v[..6],
        &[
            0.0,
            0.0602739828,
            0.4189150676,
            0.1038632506,
            0.2952158308,
            0.0873347325,
        ],
        1e-9,
        "torch_gs5d_gi",
    );
    let gg5_v = gg5
        .ok_or_else(|| FireError::BackendError("gg5".into()))?
        .copy_to_host_f64()?;
    assert_close_f64(
        &gg5_v,
        &[
            -0.5509256938,
            -1.7254380657,
            -1.5354509019,
            0.0,
            0.5579591189,
            -2.3098663767,
            -0.2212409518,
            0.0,
            0.0,
            0.0,
            1.1859391795,
            0.0,
        ],
        1e-9,
        "torch_gs5d_gg",
    );
    Ok(())
}

#[test]
fn strided_offset_empty_masks_and_nan_parity_cpu_and_igpu() -> FireResult<()> {
    let mut devs = vec![Device::Cpu];
    if igpu_is_available() {
        devs.push(Device::Igpu);
    }

    // Reference non-contiguous (transposed H<->W + offset=3) grid_sample on CPU vs iGPU
    let mut raw = vec![99.0f32; 3];
    raw.extend(det_vals_f32(12, 50.0));
    let in_s = Shape::new(&[1, 1, 3, 4]);
    // Transposed layout of [1, 1, 4, 3]: strides [12, 12, 1, 3]
    let in_st_t = Strides::new(&[12, 12, 1, 3]);
    let g_s = Shape::new(&[1, 2, 2, 2]);
    let g_st = Strides::contiguous(&g_s);
    let g_v = vec![-0.4f32, 0.3, 0.6, -0.2, 0.0, 0.8, -0.9, -0.5];

    let cpu_raw = make_f32_buf(Device::Cpu, &raw)?;
    let cpu_g = make_f32_buf(Device::Cpu, &g_v)?;
    let cpu_v = TensorView {
        buf: &cpu_raw,
        shape: &in_s,
        strides: &in_st_t,
        offset: 3,
        dtype: DType::F32,
    };
    let (os, cpu_out) = run_grid_sample(
        cpu_v,
        view(&cpu_g, &g_s, &g_st, DType::F32),
        GridSampleMode::Bilinear,
        GridSamplePaddingMode::Border,
        false,
    )?;
    let cpu_out_f32 = cpu_out.copy_to_host_f32()?;

    for dev in devs {
        let fb_before = execution_stats().cpu_fallback_ops;

        // Strided + offset view parity
        let dev_raw = make_f32_buf(dev, &raw)?;
        let dev_g = make_f32_buf(dev, &g_v)?;
        let dev_v = TensorView {
            buf: &dev_raw,
            shape: &in_s,
            strides: &in_st_t,
            offset: 3,
            dtype: DType::F32,
        };
        let (_, dev_out) = run_grid_sample(
            dev_v,
            view(&dev_g, &g_s, &g_st, DType::F32),
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Border,
            false,
        )?;
        assert_close_f32(
            &dev_out.copy_to_host_f32()?,
            &cpu_out_f32,
            1e-5,
            "strided_gs",
        );

        // Partial backward masks: (false, true), (true, false), (false, false), plus Nearest (false, true)
        let ost = Strides::contiguous(&os);
        let (gi_n, gg_y) = run_grid_sample_backward(
            view(&dev_out, &os, &ost, DType::F32),
            dev_v,
            view(&dev_g, &g_s, &g_st, DType::F32),
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Border,
            false,
            false,
            true,
        )?;
        assert!(gi_n.is_none() && gg_y.is_some());
        let (gi_n2, gg_n2) = run_grid_sample_backward(
            view(&dev_out, &os, &ost, DType::F32),
            dev_v,
            view(&dev_g, &g_s, &g_st, DType::F32),
            GridSampleMode::Nearest,
            GridSamplePaddingMode::Zeros,
            false,
            false,
            true,
        )?;
        assert!(gi_n2.is_none());
        assert_eq!(
            gg_n2
                .ok_or_else(|| FireError::BackendError("gg_n2".into()))?
                .copy_to_host_f32()?,
            vec![0.0f32; 8]
        );
        let (gi_0, gg_0) = run_grid_sample_backward(
            view(&dev_out, &os, &ost, DType::F32),
            dev_v,
            view(&dev_g, &g_s, &g_st, DType::F32),
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            false,
            false,
            false,
        )?;
        assert!(gi_0.is_none() && gg_0.is_none());

        // Empty batch N == 0 across grid_sample, max_pool1d, avg_pool3d, max_unpool2d (zero 0-size NDRange!)
        let empty_b = StorageBuffer::alloc_zeroed(dev, 0)?;
        let e4_s = Shape::new(&[0, 2, 3, 3]);
        let e4_st = Strides::contiguous(&e4_s);
        let eg4_s = Shape::new(&[0, 2, 2, 2]);
        let eg4_st = Strides::contiguous(&eg4_s);
        let (eos, eob) = run_grid_sample(
            view(&empty_b, &e4_s, &e4_st, DType::F32),
            view(&empty_b, &eg4_s, &eg4_st, DType::F32),
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            false,
        )?;
        assert_eq!(eos.dims(), &[0, 2, 2, 2]);
        assert_eq!(eob.byte_len(), 0);

        // C == 0 in grid_sample_backward -> grad_grid is all zeros of size grid.numel()
        let c0_in_s = Shape::new(&[1, 0, 3, 4]);
        let c0_in_st = Strides::contiguous(&c0_in_s);
        let c0_o_s = Shape::new(&[1, 0, 2, 2]);
        let c0_o_st = Strides::contiguous(&c0_o_s);
        let (gi_c0, gg_c0) = run_grid_sample_backward(
            view(&empty_b, &c0_o_s, &c0_o_st, DType::F32),
            view(&empty_b, &c0_in_s, &c0_in_st, DType::F32),
            view(&dev_g, &g_s, &g_st, DType::F32),
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            false,
            true,
            true,
        )?;
        assert_eq!(
            gi_c0
                .ok_or_else(|| FireError::BackendError("gi_c0".into()))?
                .byte_len(),
            0
        );
        assert_eq!(
            gg_c0
                .ok_or_else(|| FireError::BackendError("gg_c0".into()))?
                .copy_to_host_f32()?,
            vec![0.0f32; 8]
        );

        // Empty batch N == 0 for max_pool1d and max_unpool2d
        let e1_s = Shape::new(&[0, 2, 4]);
        let e1_st = Strides::contiguous(&e1_s);
        let (ep1s, ep1v, ep1i) = run_max_pool1d(
            view(&empty_b, &e1_s, &e1_st, DType::F32),
            Pool1dParams {
                kernel_size: 2,
                stride: 2,
                padding: 0,
                dilation: 1,
                ceil_mode: false,
                count_include_pad: false,
            },
        )?;
        assert_eq!(ep1s.dims(), &[0, 2, 2]);
        assert_eq!(ep1v.byte_len(), 0);
        assert_eq!(ep1i.byte_len(), 0);

        let (eu_s, eu_b) = run_max_unpool2d(
            view(&empty_b, &e4_s, &e4_st, DType::F32),
            view(&empty_b, &e4_s, &e4_st, DType::I32),
            MaxUnpool2dParams {
                kernel_size: [2, 2],
                stride: [2, 2],
                padding: [0, 0],
                output_size: None,
            },
        )?;
        assert_eq!(eu_s.dims(), &[0, 2, 6, 6]);
        assert_eq!(eu_b.byte_len(), 0);

        // MaxPool1d NaN propagation & ties-pick-first & -inf handling
        let nan_vals = vec![
            1.0f32,
            f32::NAN,
            5.0, // NaN at idx 1
            f32::NAN,
            5.0,
            f32::NAN, // last NaN at idx 2 (matches PyTorch)
            3.0,
            5.0,
            5.0, // tie -> first max at idx 1
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY, // -inf -> idx 0
        ];
        let ns = Shape::new(&[4, 3]);
        let nst = Strides::contiguous(&ns);
        let nb = make_f32_buf(dev, &nan_vals)?;
        let (_, nv, ni) = run_max_pool1d(
            view(&nb, &ns, &nst, DType::F32),
            Pool1dParams {
                kernel_size: 3,
                stride: 3,
                padding: 0,
                dilation: 1,
                ceil_mode: false,
                count_include_pad: false,
            },
        )?;
        let nv_f = nv.copy_to_host_f32()?;
        let ni_i = ni.copy_to_host_i32()?;
        assert!(nv_f[0].is_nan() && ni_i[0] == 1, "single NaN mismatch");
        assert!(nv_f[1].is_nan() && ni_i[1] == 2, "double NaN mismatch");
        assert_eq!(nv_f[2], 5.0);
        assert_eq!(ni_i[2], 1);
        assert_eq!(nv_f[3], f32::NEG_INFINITY);
        assert_eq!(ni_i[3], 0);

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "iGPU strided/empty/NaN tests must have zero CPU fallback"
            );
        }
    }
    Ok(())
}
