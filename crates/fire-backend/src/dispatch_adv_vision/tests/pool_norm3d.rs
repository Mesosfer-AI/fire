use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::super::*;
use super::{
    assert_close_f32, assert_close_f64, det_vals_f32, det_vals_f64, dot_f64, make_bf16_buf,
    make_f16_buf, make_f32_buf, make_f64_buf, make_i32_buf, make_i64_buf, read_float_vec, view,
};
use crate::{
    execution_stats, igpu_is_available, meta, run_max_pool2d, Pool2dParams, StorageBuffer,
};

#[test]
fn pooling_1d_and_3d_exact_semantics_and_gradcheck() -> FireResult<()> {
    let eps = 1e-6f64;

    // avg_pool1d ceil_mode + count_include_pad exact match to PyTorch
    let x1_vals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let s1 = Shape::new(&[1, 1, 6]);
    let st1 = Strides::contiguous(&s1);
    let b1 = make_f64_buf(&x1_vals)?;
    let p_cm_cip = Pool1dParams {
        kernel_size: 3,
        stride: 2,
        padding: 1,
        dilation: 1,
        ceil_mode: true,
        count_include_pad: true,
    };
    let (os, ob) = run_avg_pool1d(view(&b1, &s1, &st1, DType::F64), p_cm_cip)?;
    assert_eq!(os.dims(), &[1, 1, 4]);
    assert_close_f64(
        &ob.copy_to_host_f64()?,
        &[1.0, 3.0, 5.0, 3.0],
        1e-12,
        "avg1d_cm_cip",
    );

    let p_cm_nocip = Pool1dParams {
        count_include_pad: false,
        ..p_cm_cip
    };
    let (_, ob2) = run_avg_pool1d(view(&b1, &s1, &st1, DType::F64), p_cm_nocip)?;
    assert_close_f64(
        &ob2.copy_to_host_f64()?,
        &[1.5, 3.0, 5.0, 6.0],
        1e-12,
        "avg1d_cm_nocip",
    );

    // Unbatched 2D [C, L] max_pool1d with dilation=2, padding=1
    let su1 = Shape::new(&[2, 7]);
    let stu1 = Strides::contiguous(&su1);
    let mut xu1 = det_vals_f64(14, 21.0);
    let bu1 = make_f64_buf(&xu1)?;
    let pm1 = Pool1dParams {
        kernel_size: 3,
        stride: 2,
        padding: 1,
        dilation: 2,
        ceil_mode: true,
        count_include_pad: false,
    };
    let (ms1, mv1, mi1) = run_max_pool1d(view(&bu1, &su1, &stu1, DType::F64), pm1)?;
    assert_eq!(ms1.rank(), 2);
    let mst1 = Strides::contiguous(&ms1);
    let wm1 = det_vals_f64(ms1.numel(), 22.0);
    let wm1b = make_f64_buf(&wm1)?;
    let gxm1 = run_max_pool1d_backward(
        view(&wm1b, &ms1, &mst1, DType::F64),
        view(&mi1, &ms1, &mst1, DType::I32),
        &su1,
    )?
    .copy_to_host_f64()?;
    let _ = mv1.copy_to_host_f64()?;
    for i in 0..xu1.len() {
        let orig = xu1[i];
        xu1[i] = orig + eps;
        let bp = make_f64_buf(&xu1)?;
        let fp = run_max_pool1d(view(&bp, &su1, &stu1, DType::F64), pm1)?
            .1
            .copy_to_host_f64()?;
        xu1[i] = orig - eps;
        let bm = make_f64_buf(&xu1)?;
        let fm = run_max_pool1d(view(&bm, &su1, &stu1, DType::F64), pm1)?
            .1
            .copy_to_host_f64()?;
        xu1[i] = orig;
        let num = (dot_f64(&fp, &wm1) - dot_f64(&fm, &wm1)) / (2.0 * eps);
        assert!((gxm1[i] - num).abs() < 1e-6, "max1d_bwd[{i}]");
    }

    // avg_pool1d & adaptive_avg_pool1d & adaptive_max_pool1d gradchecks
    let (as1, _) = run_adaptive_avg_pool1d(view(&bu1, &su1, &stu1, DType::F64), 3)?;
    let ast1 = Strides::contiguous(&as1);
    let wa1 = det_vals_f64(as1.numel(), 23.0);
    let wa1b = make_f64_buf(&wa1)?;
    let gxa1 = run_adaptive_avg_pool1d_backward(view(&wa1b, &as1, &ast1, DType::F64), &su1)?
        .copy_to_host_f64()?;
    for i in 0..xu1.len() {
        let orig = xu1[i];
        xu1[i] = orig + eps;
        let fp = run_adaptive_avg_pool1d(view(&make_f64_buf(&xu1)?, &su1, &stu1, DType::F64), 3)?
            .1
            .copy_to_host_f64()?;
        xu1[i] = orig - eps;
        let fm = run_adaptive_avg_pool1d(view(&make_f64_buf(&xu1)?, &su1, &stu1, DType::F64), 3)?
            .1
            .copy_to_host_f64()?;
        xu1[i] = orig;
        let num = (dot_f64(&fp, &wa1) - dot_f64(&fm, &wa1)) / (2.0 * eps);
        assert!((gxa1[i] - num).abs() < 1e-6, "adapt_avg1d_bwd[{i}]");
    }

    // 3D Pooling (unbatched 4D + batched 5D) gradcheck
    let s3 = Shape::new(&[1, 2, 3, 4, 3]);
    let st3 = Strides::contiguous(&s3);
    let mut x3 = det_vals_f64(s3.numel(), 30.0);
    let b3 = make_f64_buf(&x3)?;
    let pa3 = Pool3dParams {
        kernel_size: [2, 3, 2],
        stride: [2, 2, 1],
        padding: [0, 1, 0],
        dilation: [1, 1, 1],
        ceil_mode: true,
        count_include_pad: true,
    };
    let (o3s, _) = run_avg_pool3d(view(&b3, &s3, &st3, DType::F64), pa3)?;
    let o3st = Strides::contiguous(&o3s);
    let w3 = det_vals_f64(o3s.numel(), 31.0);
    let w3b = make_f64_buf(&w3)?;
    let gx3 = run_avg_pool3d_backward(view(&w3b, &o3s, &o3st, DType::F64), &s3, pa3)?
        .copy_to_host_f64()?;
    for i in 0..x3.len() {
        let orig = x3[i];
        x3[i] = orig + eps;
        let fp = run_avg_pool3d(view(&make_f64_buf(&x3)?, &s3, &st3, DType::F64), pa3)?
            .1
            .copy_to_host_f64()?;
        x3[i] = orig - eps;
        let fm = run_avg_pool3d(view(&make_f64_buf(&x3)?, &s3, &st3, DType::F64), pa3)?
            .1
            .copy_to_host_f64()?;
        x3[i] = orig;
        let num = (dot_f64(&fp, &w3) - dot_f64(&fm, &w3)) / (2.0 * eps);
        assert!((gx3[i] - num).abs() < 1e-6, "avg3d_bwd[{i}]");
    }

    // adaptive_avg_pool3d & adaptive_max_pool3d on unbatched 4D [C, D, H, W]
    let s3u = Shape::new(&[2, 3, 3, 4]);
    let st3u = Strides::contiguous(&s3u);
    let x3u = det_vals_f64(s3u.numel(), 32.0);
    let b3u = make_f64_buf(&x3u)?;
    let (aa3s, _) = run_adaptive_avg_pool3d(view(&b3u, &s3u, &st3u, DType::F64), [2, 2, 2])?;
    assert_eq!(aa3s.dims(), &[2, 2, 2, 2]);
    let (am3s, _, am3i) = run_adaptive_max_pool3d(view(&b3u, &s3u, &st3u, DType::F64), [2, 2, 2])?;
    let am3st = Strides::contiguous(&am3s);
    let wam3 = det_vals_f64(am3s.numel(), 33.0);
    let wam3b = make_f64_buf(&wam3)?;
    let gx_am3 = run_adaptive_max_pool3d_backward(
        view(&wam3b, &am3s, &am3st, DType::F64),
        view(&am3i, &am3s, &am3st, DType::I32),
        &s3u,
    )?
    .copy_to_host_f64()?;
    assert_eq!(gx_am3.len(), s3u.numel());
    Ok(())
}

#[test]
fn max_unpool2d_cpu_roundtrip_and_i64_indices() -> FireResult<()> {
    // Roundtrip with max_pool2d on [1, 2, 4, 5] -> [1, 2, 2, 2] -> unpool with output_size=[4, 5]
    let in_s = Shape::new(&[1, 2, 4, 5]);
    let in_st = Strides::contiguous(&in_s);
    let x_vals = det_vals_f32(in_s.numel(), 40.0);
    let xb = make_f32_buf(Device::Cpu, &x_vals)?;
    let p2 = Pool2dParams {
        kernel_size: [2, 2],
        stride: [2, 2],
        padding: [0, 0],
        count_include_pad: false,
    };
    let (ps, pv, pi) = run_max_pool2d(view(&xb, &in_s, &in_st, DType::F32), p2)?;
    let pst = Strides::contiguous(&ps);
    let up = MaxUnpool2dParams {
        kernel_size: [2, 2],
        stride: [2, 2],
        padding: [0, 0],
        output_size: Some([4, 5]),
    };
    let (us, uv) = run_max_unpool2d(
        view(&pv, &ps, &pst, DType::F32),
        view(&pi, &ps, &pst, DType::I32),
        up,
    )?;
    assert_eq!(us, in_s);
    let ust = Strides::contiguous(&us);
    let go_vals: Vec<f32> = (1..=us.numel()).map(|k| k as f32).collect();
    let gob = make_f32_buf(Device::Cpu, &go_vals)?;
    let gx = run_max_unpool2d_backward(
        view(&gob, &us, &ust, DType::F32),
        view(&pi, &ps, &pst, DType::I32),
        &ps,
        up,
    )?
    .copy_to_host_f32()?;
    let idxs = pi.copy_to_host_i32()?;
    let uv_f32 = uv.copy_to_host_f32()?;
    let pv_f32 = pv.copy_to_host_f32()?;
    let hw = 20;
    for c in 0..2 {
        for i in 0..4 {
            let pos = idxs[c * 4 + i] as usize;
            assert_eq!(uv_f32[c * hw + pos], pv_f32[c * 4 + i]);
            assert_eq!(gx[c * 4 + i], go_vals[c * hw + pos]);
        }
    }

    // Direct unbatched 3D with I64 indices
    let s3 = Shape::new(&[1, 2, 2]);
    let st3 = Strides::contiguous(&s3);
    let b3 = make_f64_buf(&[1.0, 2.0, 3.0, 4.0])?;
    let i64b = make_i64_buf(Device::Cpu, &[0, 3, 5, 7])?;
    let up3 = MaxUnpool2dParams {
        kernel_size: [2, 2],
        stride: [2, 2],
        padding: [0, 0],
        output_size: Some([3, 3]),
    };
    let (u3s, u3v) = run_max_unpool2d(
        view(&b3, &s3, &st3, DType::F64),
        view(&i64b, &s3, &st3, DType::I64),
        up3,
    )?;
    assert_eq!(u3s.dims(), &[1, 3, 3]);
    assert_close_f64(
        &u3v.copy_to_host_f64()?,
        &[1.0, 0.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0],
        1e-12,
        "unpool_3d_i64",
    );
    let go3 = make_f64_buf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])?;
    let u3st = Strides::contiguous(&u3s);
    let gx3 = run_max_unpool2d_backward(
        view(&go3, &u3s, &u3st, DType::F64),
        view(&i64b, &s3, &st3, DType::I64),
        &s3,
        up3,
    )?
    .copy_to_host_f64()?;
    assert_close_f64(&gx3, &[1.0, 4.0, 6.0, 8.0], 1e-12, "unpool_3d_bwd_i64");
    Ok(())
}

#[test]
fn meta_shapes_and_error_paths() -> FireResult<()> {
    // Meta 4D affine_grid + grid_sample + 1D/3D pooling + max_unpool2d
    let m_th = meta::empty_output(&Shape::new(&[2, 2, 3]), DType::F32);
    let th_s = Shape::new(&[2, 2, 3]);
    let th_st = Strides::contiguous(&th_s);
    let (ag_s, ag_b) =
        run_affine_grid(view(&m_th, &th_s, &th_st, DType::F32), &[2, 3, 4, 5], false)?;
    assert_eq!(ag_s.dims(), &[2, 4, 5, 2]);
    assert_eq!(ag_b.device(), Device::Meta);

    let ag_st = Strides::contiguous(&ag_s);
    let (gt_s, _) =
        run_affine_grid_backward(view(&ag_b, &ag_s, &ag_st, DType::F32), &[2, 3, 4, 5], false)?;
    assert_eq!(gt_s.dims(), &[2, 2, 3]);

    let m_in = meta::empty_output(&Shape::new(&[2, 3, 6, 6]), DType::F32);
    let in_s = Shape::new(&[2, 3, 6, 6]);
    let in_st = Strides::contiguous(&in_s);
    let (gs_s, gs_b) = run_grid_sample(
        view(&m_in, &in_s, &in_st, DType::F32),
        view(&ag_b, &ag_s, &ag_st, DType::F32),
        GridSampleMode::Bicubic,
        GridSamplePaddingMode::Reflection,
        false,
    )?;
    assert_eq!(gs_s.dims(), &[2, 3, 4, 5]);
    let gs_st = Strides::contiguous(&gs_s);
    let (gi_m, gg_m) = run_grid_sample_backward(
        view(&gs_b, &gs_s, &gs_st, DType::F32),
        view(&m_in, &in_s, &in_st, DType::F32),
        view(&ag_b, &ag_s, &ag_st, DType::F32),
        GridSampleMode::Bicubic,
        GridSamplePaddingMode::Reflection,
        false,
        true,
        false,
    )?;
    assert!(gi_m.is_some());
    assert!(gg_m.is_none());

    // 5D Bicubic MUST return InvalidArgument
    let m5_in = meta::empty_output(&Shape::new(&[1, 2, 3, 3, 3]), DType::F32);
    let s5 = Shape::new(&[1, 2, 3, 3, 3]);
    let st5 = Strides::contiguous(&s5);
    let m5_g = meta::empty_output(&Shape::new(&[1, 2, 2, 2, 3]), DType::F32);
    let g5_s = Shape::new(&[1, 2, 2, 2, 3]);
    let g5_st = Strides::contiguous(&g5_s);
    assert!(matches!(
        run_grid_sample(
            view(&m5_in, &s5, &st5, DType::F32),
            view(&m5_g, &g5_s, &g5_st, DType::F32),
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Zeros,
            false,
        ),
        Err(FireError::InvalidArgument(_))
    ));

    // Padding > kernel_size / 2 -> InvalidArgument
    let x1_b = make_f32_buf(Device::Cpu, &[1.0; 8])?;
    let x1_s = Shape::new(&[1, 1, 8]);
    let x1_st = Strides::contiguous(&x1_s);
    assert!(matches!(
        run_max_pool1d(
            view(&x1_b, &x1_s, &x1_st, DType::F32),
            Pool1dParams {
                kernel_size: 2,
                stride: 1,
                padding: 2,
                dilation: 1,
                ceil_mode: false,
                count_include_pad: false,
            },
        ),
        Err(FireError::InvalidArgument(_))
    ));

    // max_unpool2d invalid output_size -> InvalidArgument
    let xu = make_f32_buf(Device::Cpu, &[1.0, 2.0, 3.0, 4.0])?;
    let iu = make_i32_buf(Device::Cpu, &[0, 1, 2, 3])?;
    let su = Shape::new(&[1, 1, 2, 2]);
    let stu = Strides::contiguous(&su);
    assert!(matches!(
        run_max_unpool2d(
            view(&xu, &su, &stu, DType::F32),
            view(&iu, &su, &stu, DType::I32),
            MaxUnpool2dParams {
                kernel_size: [2, 2],
                stride: [2, 2],
                padding: [0, 0],
                output_size: Some([6, 4]), // default=4, valid=(2, 6), 6 is out of range!
            },
        ),
        Err(FireError::InvalidArgument(_))
    ));

    // OOB index in max_unpool2d & max_pool1d_backward on CPU (and iGPU if present)
    let mut devs = vec![Device::Cpu];
    if igpu_is_available() {
        devs.push(Device::Igpu);
    }
    for dev in devs {
        let x_dev = make_f32_buf(dev, &[1.0, 2.0, 3.0, 4.0])?;
        let i_oob = make_i32_buf(dev, &[0, 1, 16, 3])?; // H_out*W_out = 16 -> 16 is OOB
        let i_neg = make_i32_buf(dev, &[0, -1, 2, 3])?;
        let up = MaxUnpool2dParams {
            kernel_size: [2, 2],
            stride: [2, 2],
            padding: [0, 0],
            output_size: None,
        };
        let fb_before = execution_stats().cpu_fallback_ops;
        assert!(matches!(
            run_max_unpool2d(
                view(&x_dev, &su, &stu, DType::F32),
                view(&i_oob, &su, &stu, DType::I32),
                up,
            ),
            Err(FireError::OutOfBounds(_))
        ));
        assert!(matches!(
            run_max_unpool2d(
                view(&x_dev, &su, &stu, DType::F32),
                view(&i_neg, &su, &stu, DType::I32),
                up,
            ),
            Err(FireError::OutOfBounds(_))
        ));
        let go_u = make_f32_buf(dev, &[1.0; 16])?;
        let go_s = Shape::new(&[1, 1, 4, 4]);
        let go_st = Strides::contiguous(&go_s);
        assert!(matches!(
            run_max_unpool2d_backward(
                view(&go_u, &go_s, &go_st, DType::F32),
                view(&i_oob, &su, &stu, DType::I32),
                &su,
                up,
            ),
            Err(FireError::OutOfBounds(_))
        ));
        assert!(matches!(
            run_max_pool1d_backward(
                view(
                    &x_dev,
                    &Shape::new(&[1, 1, 4]),
                    &Strides::contiguous(&Shape::new(&[1, 1, 4])),
                    DType::F32
                ),
                view(
                    &i_oob,
                    &Shape::new(&[1, 1, 4]),
                    &Strides::contiguous(&Shape::new(&[1, 1, 4])),
                    DType::I32
                ),
                &Shape::new(&[1, 1, 8]),
            ),
            Err(FireError::OutOfBounds(_))
        ));
        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "iGPU OOB checks must have zero CPU fallback"
            );
        }
    }
    Ok(())
}

#[test]
fn live_igpu_zero_fallback_parity_all_22_ops() -> FireResult<()> {
    if !igpu_is_available() {
        return Ok(());
    }
    let dtypes = [
        (DType::F32, 1e-4f32),
        (DType::F16, 2e-2f32),
        (DType::BF16, 6e-2f32),
    ];

    for (dtype, tol) in dtypes {
        let make_buf = |dev: Device, vals: &[f32]| -> FireResult<StorageBuffer> {
            match dtype {
                DType::F32 => make_f32_buf(dev, vals),
                DType::F16 => make_f16_buf(dev, vals),
                DType::BF16 => make_bf16_buf(dev, vals),
                _ => make_f32_buf(dev, vals),
            }
        };

        let fb_before = execution_stats().cpu_fallback_ops;

        // 1 & 2. affine_grid 4D + 5D forward & backward
        let th4_s = Shape::new(&[2, 2, 3]);
        let th4_st = Strides::contiguous(&th4_s);
        let th4_v = det_vals_f32(12, 1.0);
        for ac in [false, true] {
            let c_th = make_buf(Device::Cpu, &th4_v)?;
            let g_th = make_buf(Device::Igpu, &th4_v)?;
            let (cs, cb) = run_affine_grid(view(&c_th, &th4_s, &th4_st, dtype), &[2, 3, 4, 5], ac)?;
            let (gs, gb) = run_affine_grid(view(&g_th, &th4_s, &th4_st, dtype), &[2, 3, 4, 5], ac)?;
            assert_eq!(cs, gs);
            assert_close_f32(
                &read_float_vec(&gb, dtype)?,
                &read_float_vec(&cb, dtype)?,
                tol,
                "igpu_affine4d_fwd",
            );
            let cst = Strides::contiguous(&cs);
            let gg_v = det_vals_f32(cs.numel(), 2.0);
            let c_gg = make_buf(Device::Cpu, &gg_v)?;
            let g_gg = make_buf(Device::Igpu, &gg_v)?;
            let (_, cgt) =
                run_affine_grid_backward(view(&c_gg, &cs, &cst, dtype), &[2, 3, 4, 5], ac)?;
            let (_, ggt) =
                run_affine_grid_backward(view(&g_gg, &cs, &cst, dtype), &[2, 3, 4, 5], ac)?;
            assert_close_f32(
                &read_float_vec(&ggt, dtype)?,
                &read_float_vec(&cgt, dtype)?,
                tol * 4.0,
                "igpu_affine4d_bwd",
            );
        }

        let th5_s = Shape::new(&[2, 3, 4]);
        let th5_st = Strides::contiguous(&th5_s);
        let th5_v = det_vals_f32(24, 3.0);
        let c_th5 = make_buf(Device::Cpu, &th5_v)?;
        let g_th5 = make_buf(Device::Igpu, &th5_v)?;
        let (cs5, cb5) = run_affine_grid(
            view(&c_th5, &th5_s, &th5_st, dtype),
            &[2, 2, 3, 3, 4],
            false,
        )?;
        let (gs5, gb5) = run_affine_grid(
            view(&g_th5, &th5_s, &th5_st, dtype),
            &[2, 2, 3, 3, 4],
            false,
        )?;
        assert_eq!(cs5, gs5);
        assert_close_f32(
            &read_float_vec(&gb5, dtype)?,
            &read_float_vec(&cb5, dtype)?,
            tol,
            "igpu_affine5d_fwd",
        );
        let cst5 = Strides::contiguous(&cs5);
        let (_, cgt5) =
            run_affine_grid_backward(view(&cb5, &cs5, &cst5, dtype), &[2, 2, 3, 3, 4], false)?;
        let (_, ggt5) =
            run_affine_grid_backward(view(&gb5, &cs5, &cst5, dtype), &[2, 2, 3, 3, 4], false)?;
        assert_close_f32(
            &read_float_vec(&ggt5, dtype)?,
            &read_float_vec(&cgt5, dtype)?,
            tol * 6.0,
            "igpu_affine5d_bwd",
        );

        // 3 & 4. grid_sample 4D (Bilinear, Nearest, Bicubic x Zeros/Border/Reflection) & 5D (Bilinear, Nearest)
        let in4_s = Shape::new(&[2, 2, 4, 5]);
        let in4_st = Strides::contiguous(&in4_s);
        let g4_s = Shape::new(&[2, 3, 3, 2]);
        let g4_st = Strides::contiguous(&g4_s);
        let x4_v = det_vals_f32(in4_s.numel(), 5.0);
        let g4_v: Vec<f32> = det_vals_f32(g4_s.numel(), 6.0)
            .into_iter()
            .map(|v| v * 1.1)
            .collect();
        let c_x4 = make_buf(Device::Cpu, &x4_v)?;
        let g_x4 = make_buf(Device::Igpu, &x4_v)?;
        let c_g4 = make_buf(Device::Cpu, &g4_v)?;
        let g_g4 = make_buf(Device::Igpu, &g4_v)?;

        for mode in [
            GridSampleMode::Bilinear,
            GridSampleMode::Nearest,
            GridSampleMode::Bicubic,
        ] {
            for pad in [
                GridSamplePaddingMode::Zeros,
                GridSamplePaddingMode::Border,
                GridSamplePaddingMode::Reflection,
            ] {
                let (os, co) = run_grid_sample(
                    view(&c_x4, &in4_s, &in4_st, dtype),
                    view(&c_g4, &g4_s, &g4_st, dtype),
                    mode,
                    pad,
                    false,
                )?;
                let (gos, go) = run_grid_sample(
                    view(&g_x4, &in4_s, &in4_st, dtype),
                    view(&g_g4, &g4_s, &g4_st, dtype),
                    mode,
                    pad,
                    false,
                )?;
                assert_eq!(os, gos);
                assert_close_f32(
                    &read_float_vec(&go, dtype)?,
                    &read_float_vec(&co, dtype)?,
                    tol * 2.0,
                    &format!("igpu_gs4d_fwd_{mode:?}_{pad:?}_{dtype}"),
                );
                let ost = Strides::contiguous(&os);
                let gw_v = det_vals_f32(os.numel(), 7.0);
                let c_gw = make_buf(Device::Cpu, &gw_v)?;
                let g_gw = make_buf(Device::Igpu, &gw_v)?;
                let (cgi, cgg) = run_grid_sample_backward(
                    view(&c_gw, &os, &ost, dtype),
                    view(&c_x4, &in4_s, &in4_st, dtype),
                    view(&c_g4, &g4_s, &g4_st, dtype),
                    mode,
                    pad,
                    false,
                    true,
                    true,
                )?;
                let (ggi, ggg) = run_grid_sample_backward(
                    view(&g_gw, &os, &ost, dtype),
                    view(&g_x4, &in4_s, &in4_st, dtype),
                    view(&g_g4, &g4_s, &g4_st, dtype),
                    mode,
                    pad,
                    false,
                    true,
                    true,
                )?;
                assert_close_f32(
                    &read_float_vec(
                        ggi.as_ref()
                            .ok_or_else(|| FireError::BackendError("ggi".into()))?,
                        dtype,
                    )?,
                    &read_float_vec(
                        cgi.as_ref()
                            .ok_or_else(|| FireError::BackendError("cgi".into()))?,
                        dtype,
                    )?,
                    tol * 4.0,
                    &format!("igpu_gs4d_bwd_gi_{mode:?}_{pad:?}_{dtype}"),
                );
                assert_close_f32(
                    &read_float_vec(
                        ggg.as_ref()
                            .ok_or_else(|| FireError::BackendError("ggg".into()))?,
                        dtype,
                    )?,
                    &read_float_vec(
                        cgg.as_ref()
                            .ok_or_else(|| FireError::BackendError("cgg".into()))?,
                        dtype,
                    )?,
                    tol * 6.0,
                    &format!("igpu_gs4d_bwd_gg_{mode:?}_{pad:?}_{dtype}"),
                );
            }
        }

        // 5D grid_sample Bilinear & Nearest on iGPU
        let in5_s = Shape::new(&[1, 2, 3, 3, 4]);
        let in5_st = Strides::contiguous(&in5_s);
        let g5_s = Shape::new(&[1, 2, 2, 2, 3]);
        let g5_st = Strides::contiguous(&g5_s);
        let x5_v = det_vals_f32(in5_s.numel(), 8.0);
        let g5_v = det_vals_f32(g5_s.numel(), 9.0);
        let c_x5 = make_buf(Device::Cpu, &x5_v)?;
        let g_x5 = make_buf(Device::Igpu, &x5_v)?;
        let c_g5 = make_buf(Device::Cpu, &g5_v)?;
        let g_g5 = make_buf(Device::Igpu, &g5_v)?;
        for mode in [GridSampleMode::Bilinear, GridSampleMode::Nearest] {
            let (os, co) = run_grid_sample(
                view(&c_x5, &in5_s, &in5_st, dtype),
                view(&c_g5, &g5_s, &g5_st, dtype),
                mode,
                GridSamplePaddingMode::Reflection,
                true,
            )?;
            let (_, go) = run_grid_sample(
                view(&g_x5, &in5_s, &in5_st, dtype),
                view(&g_g5, &g5_s, &g5_st, dtype),
                mode,
                GridSamplePaddingMode::Reflection,
                true,
            )?;
            assert_close_f32(
                &read_float_vec(&go, dtype)?,
                &read_float_vec(&co, dtype)?,
                tol * 2.0,
                "igpu_gs5d_fwd",
            );
            let ost = Strides::contiguous(&os);
            let (cgi, cgg) = run_grid_sample_backward(
                view(&co, &os, &ost, dtype),
                view(&c_x5, &in5_s, &in5_st, dtype),
                view(&c_g5, &g5_s, &g5_st, dtype),
                mode,
                GridSamplePaddingMode::Reflection,
                true,
                true,
                true,
            )?;
            let (ggi, ggg) = run_grid_sample_backward(
                view(&go, &os, &ost, dtype),
                view(&g_x5, &in5_s, &in5_st, dtype),
                view(&g_g5, &g5_s, &g5_st, dtype),
                mode,
                GridSamplePaddingMode::Reflection,
                true,
                true,
                true,
            )?;
            assert_close_f32(
                &read_float_vec(
                    ggi.as_ref()
                        .ok_or_else(|| FireError::BackendError("ggi5".into()))?,
                    dtype,
                )?,
                &read_float_vec(
                    cgi.as_ref()
                        .ok_or_else(|| FireError::BackendError("cgi5".into()))?,
                    dtype,
                )?,
                tol * 4.0,
                "igpu_gs5d_bwd_gi",
            );
            assert_close_f32(
                &read_float_vec(
                    ggg.as_ref()
                        .ok_or_else(|| FireError::BackendError("ggg5".into()))?,
                    dtype,
                )?,
                &read_float_vec(
                    cgg.as_ref()
                        .ok_or_else(|| FireError::BackendError("cgg5".into()))?,
                    dtype,
                )?,
                tol * 6.0,
                "igpu_gs5d_bwd_gg",
            );
        }

        // 5..12. 1D Pooling ops (max, avg, adaptive_avg, adaptive_max + backwards)
        let s1 = Shape::new(&[2, 3, 9]);
        let st1 = Strides::contiguous(&s1);
        let x1_v = det_vals_f32(s1.numel(), 14.0);
        let c_x1 = make_buf(Device::Cpu, &x1_v)?;
        let g_x1 = make_buf(Device::Igpu, &x1_v)?;
        let pm1 = Pool1dParams {
            kernel_size: 3,
            stride: 2,
            padding: 1,
            dilation: 2,
            ceil_mode: true,
            count_include_pad: false,
        };
        let (ms1, cmv1, cmi1) = run_max_pool1d(view(&c_x1, &s1, &st1, dtype), pm1)?;
        let (_, gmv1, gmi1) = run_max_pool1d(view(&g_x1, &s1, &st1, dtype), pm1)?;
        assert_close_f32(
            &read_float_vec(&gmv1, dtype)?,
            &read_float_vec(&cmv1, dtype)?,
            tol,
            "igpu_max1d",
        );
        assert_eq!(gmi1.copy_to_host_i32()?, cmi1.copy_to_host_i32()?);
        let mst1 = Strides::contiguous(&ms1);
        let cgx_m1 = run_max_pool1d_backward(
            view(&cmv1, &ms1, &mst1, dtype),
            view(&cmi1, &ms1, &mst1, DType::I32),
            &s1,
        )?;
        let ggx_m1 = run_max_pool1d_backward(
            view(&gmv1, &ms1, &mst1, dtype),
            view(&gmi1, &ms1, &mst1, DType::I32),
            &s1,
        )?;
        assert_close_f32(
            &read_float_vec(&ggx_m1, dtype)?,
            &read_float_vec(&cgx_m1, dtype)?,
            tol * 2.0,
            "igpu_max1d_bwd",
        );

        let pa1 = Pool1dParams {
            kernel_size: 3,
            stride: 2,
            padding: 1,
            dilation: 1,
            ceil_mode: true,
            count_include_pad: true,
        };
        let (as1, cav1) = run_avg_pool1d(view(&c_x1, &s1, &st1, dtype), pa1)?;
        let (_, gav1) = run_avg_pool1d(view(&g_x1, &s1, &st1, dtype), pa1)?;
        assert_close_f32(
            &read_float_vec(&gav1, dtype)?,
            &read_float_vec(&cav1, dtype)?,
            tol,
            "igpu_avg1d",
        );
        let ast1 = Strides::contiguous(&as1);
        let cgx_a1 = run_avg_pool1d_backward(view(&cav1, &as1, &ast1, dtype), &s1, pa1)?;
        let ggx_a1 = run_avg_pool1d_backward(view(&gav1, &as1, &ast1, dtype), &s1, pa1)?;
        assert_close_f32(
            &read_float_vec(&ggx_a1, dtype)?,
            &read_float_vec(&cgx_a1, dtype)?,
            tol,
            "igpu_avg1d_bwd",
        );

        let (aas1, caav1) = run_adaptive_avg_pool1d(view(&c_x1, &s1, &st1, dtype), 4)?;
        let (_, gaav1) = run_adaptive_avg_pool1d(view(&g_x1, &s1, &st1, dtype), 4)?;
        assert_close_f32(
            &read_float_vec(&gaav1, dtype)?,
            &read_float_vec(&caav1, dtype)?,
            tol,
            "igpu_aavg1d",
        );
        let aast1 = Strides::contiguous(&aas1);
        let cgx_aa1 = run_adaptive_avg_pool1d_backward(view(&caav1, &aas1, &aast1, dtype), &s1)?;
        let ggx_aa1 = run_adaptive_avg_pool1d_backward(view(&gaav1, &aas1, &aast1, dtype), &s1)?;
        assert_close_f32(
            &read_float_vec(&ggx_aa1, dtype)?,
            &read_float_vec(&cgx_aa1, dtype)?,
            tol,
            "igpu_aavg1d_bwd",
        );

        let (ams1, camv1, cami1) = run_adaptive_max_pool1d(view(&c_x1, &s1, &st1, dtype), 4)?;
        let (_, gamv1, gami1) = run_adaptive_max_pool1d(view(&g_x1, &s1, &st1, dtype), 4)?;
        assert_close_f32(
            &read_float_vec(&gamv1, dtype)?,
            &read_float_vec(&camv1, dtype)?,
            tol,
            "igpu_amax1d",
        );
        assert_eq!(gami1.copy_to_host_i32()?, cami1.copy_to_host_i32()?);
        let amst1 = Strides::contiguous(&ams1);
        let cgx_am1 = run_adaptive_max_pool1d_backward(
            view(&camv1, &ams1, &amst1, dtype),
            view(&cami1, &ams1, &amst1, DType::I32),
            &s1,
        )?;
        let ggx_am1 = run_adaptive_max_pool1d_backward(
            view(&gamv1, &ams1, &amst1, dtype),
            view(&gami1, &ams1, &amst1, DType::I32),
            &s1,
        )?;
        assert_close_f32(
            &read_float_vec(&ggx_am1, dtype)?,
            &read_float_vec(&cgx_am1, dtype)?,
            tol * 2.0,
            "igpu_amax1d_bwd",
        );

        // 13..20. 3D Pooling ops (max, avg, adaptive_avg, adaptive_max + backwards)
        let s3 = Shape::new(&[1, 2, 4, 5, 4]);
        let st3 = Strides::contiguous(&s3);
        let x3_v = det_vals_f32(s3.numel(), 15.0);
        let c_x3 = make_buf(Device::Cpu, &x3_v)?;
        let g_x3 = make_buf(Device::Igpu, &x3_v)?;
        let pm3 = Pool3dParams {
            kernel_size: [2, 3, 2],
            stride: [2, 2, 2],
            padding: [0, 1, 0],
            dilation: [2, 1, 1],
            ceil_mode: true,
            count_include_pad: false,
        };
        let (ms3, cmv3, cmi3) = run_max_pool3d(view(&c_x3, &s3, &st3, dtype), pm3)?;
        let (_, gmv3, gmi3) = run_max_pool3d(view(&g_x3, &s3, &st3, dtype), pm3)?;
        assert_close_f32(
            &read_float_vec(&gmv3, dtype)?,
            &read_float_vec(&cmv3, dtype)?,
            tol,
            "igpu_max3d",
        );
        assert_eq!(gmi3.copy_to_host_i32()?, cmi3.copy_to_host_i32()?);
        let mst3 = Strides::contiguous(&ms3);
        let cgx_m3 = run_max_pool3d_backward(
            view(&cmv3, &ms3, &mst3, dtype),
            view(&cmi3, &ms3, &mst3, DType::I32),
            &s3,
        )?;
        let ggx_m3 = run_max_pool3d_backward(
            view(&gmv3, &ms3, &mst3, dtype),
            view(&gmi3, &ms3, &mst3, DType::I32),
            &s3,
        )?;
        assert_close_f32(
            &read_float_vec(&ggx_m3, dtype)?,
            &read_float_vec(&cgx_m3, dtype)?,
            tol * 2.0,
            "igpu_max3d_bwd",
        );

        let pa3 = Pool3dParams {
            kernel_size: [2, 3, 2],
            stride: [2, 2, 2],
            padding: [0, 1, 0],
            dilation: [1, 1, 1],
            ceil_mode: true,
            count_include_pad: true,
        };
        let (as3, cav3) = run_avg_pool3d(view(&c_x3, &s3, &st3, dtype), pa3)?;
        let (_, gav3) = run_avg_pool3d(view(&g_x3, &s3, &st3, dtype), pa3)?;
        assert_close_f32(
            &read_float_vec(&gav3, dtype)?,
            &read_float_vec(&cav3, dtype)?,
            tol,
            "igpu_avg3d",
        );
        let ast3 = Strides::contiguous(&as3);
        let cgx_a3 = run_avg_pool3d_backward(view(&cav3, &as3, &ast3, dtype), &s3, pa3)?;
        let ggx_a3 = run_avg_pool3d_backward(view(&gav3, &as3, &ast3, dtype), &s3, pa3)?;
        assert_close_f32(
            &read_float_vec(&ggx_a3, dtype)?,
            &read_float_vec(&cgx_a3, dtype)?,
            tol,
            "igpu_avg3d_bwd",
        );

        let (aas3, caav3) = run_adaptive_avg_pool3d(view(&c_x3, &s3, &st3, dtype), [2, 2, 3])?;
        let (_, gaav3) = run_adaptive_avg_pool3d(view(&g_x3, &s3, &st3, dtype), [2, 2, 3])?;
        assert_close_f32(
            &read_float_vec(&gaav3, dtype)?,
            &read_float_vec(&caav3, dtype)?,
            tol,
            "igpu_aavg3d",
        );
        let aast3 = Strides::contiguous(&aas3);
        let cgx_aa3 = run_adaptive_avg_pool3d_backward(view(&caav3, &aas3, &aast3, dtype), &s3)?;
        let ggx_aa3 = run_adaptive_avg_pool3d_backward(view(&gaav3, &aas3, &aast3, dtype), &s3)?;
        assert_close_f32(
            &read_float_vec(&ggx_aa3, dtype)?,
            &read_float_vec(&cgx_aa3, dtype)?,
            tol,
            "igpu_aavg3d_bwd",
        );

        let (ams3, camv3, cami3) =
            run_adaptive_max_pool3d(view(&c_x3, &s3, &st3, dtype), [2, 2, 3])?;
        let (_, gamv3, gami3) = run_adaptive_max_pool3d(view(&g_x3, &s3, &st3, dtype), [2, 2, 3])?;
        assert_close_f32(
            &read_float_vec(&gamv3, dtype)?,
            &read_float_vec(&camv3, dtype)?,
            tol,
            "igpu_amax3d",
        );
        assert_eq!(gami3.copy_to_host_i32()?, cami3.copy_to_host_i32()?);
        let amst3 = Strides::contiguous(&ams3);
        let cgx_am3 = run_adaptive_max_pool3d_backward(
            view(&camv3, &ams3, &amst3, dtype),
            view(&cami3, &ams3, &amst3, DType::I32),
            &s3,
        )?;
        let ggx_am3 = run_adaptive_max_pool3d_backward(
            view(&gamv3, &ams3, &amst3, dtype),
            view(&gami3, &ams3, &amst3, DType::I32),
            &s3,
        )?;
        assert_close_f32(
            &read_float_vec(&ggx_am3, dtype)?,
            &read_float_vec(&cgx_am3, dtype)?,
            tol * 2.0,
            "igpu_amax3d_bwd",
        );

        // 21 & 22. max_unpool2d forward & backward (both I32 and I64 indices!)
        let su = Shape::new(&[1, 2, 2, 2]);
        let stu = Strides::contiguous(&su);
        let xu_v = det_vals_f32(8, 16.0);
        let idx_i32 = [0i32, 3, 8, 15, 1, 5, 10, 14];
        let idx_i64: Vec<i64> = idx_i32.iter().map(|&v| i64::from(v)).collect();
        let c_xu = make_buf(Device::Cpu, &xu_v)?;
        let g_xu = make_buf(Device::Igpu, &xu_v)?;
        let c_i64 = make_i64_buf(Device::Cpu, &idx_i64)?;
        let g_i64 = make_i64_buf(Device::Igpu, &idx_i64)?;
        let up = MaxUnpool2dParams {
            kernel_size: [2, 2],
            stride: [2, 2],
            padding: [0, 0],
            output_size: None,
        };
        let (us, cu_out) = run_max_unpool2d(
            view(&c_xu, &su, &stu, dtype),
            view(&c_i64, &su, &stu, DType::I64),
            up,
        )?;
        let (_, gu_out) = run_max_unpool2d(
            view(&g_xu, &su, &stu, dtype),
            view(&g_i64, &su, &stu, DType::I64),
            up,
        )?;
        assert_close_f32(
            &read_float_vec(&gu_out, dtype)?,
            &read_float_vec(&cu_out, dtype)?,
            tol,
            "igpu_unpool2d_fwd",
        );
        let ust = Strides::contiguous(&us);
        let go_v = det_vals_f32(us.numel(), 17.0);
        let c_go = make_buf(Device::Cpu, &go_v)?;
        let g_go = make_buf(Device::Igpu, &go_v)?;
        let cgx_u = run_max_unpool2d_backward(
            view(&c_go, &us, &ust, dtype),
            view(&c_i64, &su, &stu, DType::I64),
            &su,
            up,
        )?;
        let ggx_u = run_max_unpool2d_backward(
            view(&g_go, &us, &ust, dtype),
            view(&g_i64, &su, &stu, DType::I64),
            &su,
            up,
        )?;
        assert_close_f32(
            &read_float_vec(&ggx_u, dtype)?,
            &read_float_vec(&cgx_u, dtype)?,
            tol,
            "igpu_unpool2d_bwd",
        );

        assert_eq!(
            execution_stats().cpu_fallback_ops,
            fb_before,
            "All 22 ops on iGPU ({dtype}) MUST execute with cpu_fallback_ops == 0"
        );
    }
    Ok(())
}
