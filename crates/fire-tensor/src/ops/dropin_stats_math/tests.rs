use std::f64::consts::{LN_2, PI};

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::*;
use crate::tensor::Tensor;
use crate::{gradcheck, GradcheckConfig};

fn test_devices() -> Vec<Device> {
    let mut devs = vec![Device::Cpu];
    if fire_backend::igpu_is_available() {
        devs.push(Device::Igpu);
    }
    devs
}

fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{ctx}[{i}]: expected NaN, got {a}");
        } else if e.is_infinite() {
            assert_eq!(a, e, "{ctx}[{i}]: expected {e}, got {a}");
        } else {
            assert!(
                (a - e).abs() <= tol,
                "{ctx}[{i}]: expected {e}, got {a} (diff={}, tol={tol})",
                (a - e).abs()
            );
        }
    }
}

#[test]
fn test_median_nanmedian_kthvalue_mode_and_gradcheck() -> FireResult<()> {
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

        let x = Tensor::from_f32(&[3.0, 1.0, 4.0, 2.0, 5.0, 2.0], &[2, 3], dev)?
            .with_requires_grad(true);
        let m_glob = x.median()?;
        assert_eq!(m_glob.dims(), &[] as &[usize]);
        assert_close_f64(&m_glob.to_f64_vec()?, &[2.0], 1e-6, "median global");

        let (mv, mi) = x.median_dim(1, false)?;
        assert_eq!(mi.dtype(), DType::I64);
        assert_close_f64(&mv.to_f64_vec()?, &[3.0, 2.0], 1e-6, "median_dim vals");
        mv.sum_dims(&[], false)?.backward()?;
        assert!(x.grad().is_some());

        // nanmedian all-NaN row -> (NaN, 0) with zero grad
        let xn = Tensor::from_f32(
            &[1.0, f32::NAN, 5.0, f32::NAN, f32::NAN, f32::NAN],
            &[2, 3],
            dev,
        )?
        .with_requires_grad(true);
        let (nmv, nmi) = xn.nanmedian_dim(1, false)?;
        assert_close_f64(&nmv.to_f64_vec()?, &[1.0, f64::NAN], 1e-6, "nanmedian vals");
        assert_eq!(nmi.to_i64_vec()?, vec![0, 0]);
        nmv.sum_dims(&[], false)?.backward()?;
        let g_nm = xn.grad().expect("nanmedian grad").to_f64_vec()?;
        assert_close_f64(
            &g_nm,
            &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            1e-6,
            "nanmedian grad",
        );

        // kthvalue validation & backward
        let xk = Tensor::from_f32(&[5.0, 1.0, 3.0, 9.0, 2.0, 7.0], &[2, 3], dev)?
            .with_requires_grad(true);
        assert!(matches!(
            xk.kthvalue(0, 1, false),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            xk.kthvalue(4, 1, false),
            Err(FireError::InvalidArgument(_))
        ));
        let (kv, ki) = xk.kthvalue(2, 1, true)?;
        assert_eq!(kv.dims(), &[2, 1]);
        assert_eq!(ki.dtype(), DType::I64);
        assert_close_f64(&kv.to_f64_vec()?, &[3.0, 7.0], 1e-6, "kthvalue vals");
        assert_eq!(ki.to_i64_vec()?, vec![2, 2]);
        kv.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            &xk.grad().expect("kthvalue grad").to_f64_vec()?,
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            1e-6,
            "kthvalue grad",
        );

        // mode (smallest value on tie, last occurrence index)
        let xm = Tensor::from_f32(&[2.0, 1.0, 2.0, 1.0, 3.0, 3.0], &[2, 3], dev)?
            .with_requires_grad(true);
        let (modv, modi) = xm.mode(1, false)?;
        assert_eq!(modi.dtype(), DType::I64);
        assert_close_f64(&modv.to_f64_vec()?, &[2.0, 3.0], 1e-6, "mode vals");
        assert_eq!(modi.to_i64_vec()?, vec![2, 2]);
        modv.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            &xm.grad().expect("mode grad").to_f64_vec()?,
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            1e-6,
            "mode grad",
        );

        if dev == Device::Igpu {
            assert_eq!(
                fire_backend::execution_stats().cpu_fallback_ops,
                fb0,
                "order stats fwd+bwd on iGPU must have zero CPU fallback"
            );
        }
    }

    // Strict F64 gradcheck away from ties
    let x64 = Tensor::from_f64(&[1.2, 4.7, 2.5, 0.8, 3.9, 5.1], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(|ins| ins[0].median(), &[&x64], GradcheckConfig::default())?;
    gradcheck(
        |ins| Ok(ins[0].median_dim(1, false)?.0),
        &[&x64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| Ok(ins[0].kthvalue(2, 1, false)?.0),
        &[&x64],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn test_quantile_nanquantile_all_modes_and_gradcheck() -> FireResult<()> {
    let modes = [
        QuantileInterp::Linear,
        QuantileInterp::Lower,
        QuantileInterp::Higher,
        QuantileInterp::Midpoint,
        QuantileInterp::Nearest,
    ];
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;
        let x = Tensor::from_f32(&[4.0, 1.0, 3.0, 2.0, 10.0, 20.0, 30.0, 40.0], &[2, 4], dev)?;
        assert!(matches!(
            x.quantile(&[-0.1], true, Some(1), false, QuantileInterp::Linear),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.quantile(&[1.1], true, Some(1), false, QuantileInterp::Linear),
            Err(FireError::InvalidArgument(_))
        ));

        for interp in modes {
            let xg = x.clone_tensor()?.with_requires_grad(true);
            let q_multi = xg.quantile(&[0.25, 0.5], false, Some(1), false, interp)?;
            assert_eq!(q_multi.dims(), &[2, 2]);
            q_multi.sum_dims(&[], false)?.backward()?;
            assert!(xg.grad().is_some());

            let xn =
                Tensor::from_f32(&[4.0, f32::NAN, 1.0, 3.0], &[4], dev)?.with_requires_grad(true);
            let nq = xn.nanquantile(&[0.25], true, None, false, interp)?;
            assert_eq!(nq.dims(), &[] as &[usize]);
            nq.backward()?;
            let g = xn.grad().expect("nanquantile grad").to_f64_vec()?;
            assert_eq!(g[1], 0.0, "NaN entry must receive zero grad");
        }

        if dev == Device::Igpu {
            assert_eq!(
                fire_backend::execution_stats().cpu_fallback_ops,
                fb0,
                "quantile/nanquantile fwd+bwd on iGPU must have zero CPU fallback"
            );
        }
    }

    // Strict F64 gradcheck for all 5 modes on both quantile & nanquantile
    let x64 = Tensor::from_f64(
        &[4.2, 1.1, 3.5, 2.3, 9.4, 6.2, 8.7, 5.1],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    for interp in modes {
        gradcheck(
            |ins| ins[0].quantile(&[0.25, 0.7], false, Some(1), false, interp),
            &[&x64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| ins[0].nanquantile(&[0.3], true, Some(1), true, interp),
            &[&x64],
            GradcheckConfig::default(),
        )?;
    }
    Ok(())
}

#[test]
fn test_nansum_nanmean_cov_corrcoef_std_var_mean_and_gradcheck() -> FireResult<()> {
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

        let xn = Tensor::from_f32(&[1.0, f32::NAN, 3.0, 2.0, 4.0, f32::NAN], &[2, 3], dev)?
            .with_requires_grad(true);
        let ns = xn.nansum(Some(&[1]), false)?;
        assert_close_f64(&ns.to_f64_vec()?, &[4.0, 6.0], 1e-5, "nansum");
        let nm = xn.nanmean(None, false)?;
        assert_close_f64(&nm.to_f64_vec()?, &[2.5], 1e-5, "nanmean global");
        nm.backward()?;
        assert_close_f64(
            &xn.grad().expect("nanmean grad").to_f64_vec()?,
            &[0.25, 0.0, 0.25, 0.25, 0.25, 0.0],
            1e-5,
            "nanmean grad",
        );

        // cov & corrcoef
        let xc = Tensor::from_f32(&[0.0, 2.0, 1.0, 1.0, 2.0, 0.0], &[3, 2], dev)?
            .with_requires_grad(true);
        let fw = Tensor::from_i32(&[1, 3], &[2], dev)?;
        let aw = Tensor::from_f32(&[0.5, 1.5], &[2], dev)?;
        let c_fa = xc.cov(1, Some(&fw), Some(&aw))?;
        assert_close_f64(
            &c_fa.to_f64_vec()?,
            &[0.5, 0.0, -0.5, 0.0, 0.0, 0.0, -0.5, 0.0, 0.5],
            1e-5,
            "cov weighted",
        );

        let x1 = Tensor::from_f32(&[1.0, 2.0, 4.0], &[3], dev)?.with_requires_grad(true);
        let r1 = x1.corrcoef()?;
        assert_eq!(r1.dims(), &[] as &[usize]);
        assert_close_f64(&r1.to_f64_vec()?, &[1.0], 1e-5, "corrcoef 1d");
        r1.backward()?;
        assert_close_f64(
            &x1.grad().expect("r1 grad").to_f64_vec()?,
            &[0.0, 0.0, 0.0],
            1e-5,
            "r1 grad",
        );

        // std_mean & var_mean including zero-variance slice
        let xs = Tensor::from_f32(&[1.0, 2.0, 4.0, 3.0, 3.0, 3.0], &[2, 3], dev)?
            .with_requires_grad(true);
        let (st, mn) = xs.std_mean(Some(&[1]), 1, false)?;
        assert_close_f64(&st.to_f64_vec()?, &[1.527_525_2, 0.0], 1e-4, "std_mean std");
        assert_close_f64(
            &mn.to_f64_vec()?,
            &[2.333_333_3, 3.0],
            1e-4,
            "std_mean mean",
        );
        st.sum_dims(&[], false)?
            .add(&mn.sum_dims(&[], false)?)?
            .backward()?;
        let g_xs = xs.grad().expect("std_mean grad").to_f64_vec()?;
        assert!(
            g_xs.iter().all(|v| v.is_finite()),
            "zero-var std_mean grad must be finite"
        );

        if dev == Device::Igpu {
            assert_eq!(
                fire_backend::execution_stats().cpu_fallback_ops,
                fb0,
                "nansum/nanmean/cov/corrcoef/std_mean on iGPU must have zero CPU fallback"
            );
        }
    }

    // Strict F64 gradcheck
    let x2 = Tensor::from_f64(&[1.0, 2.5, 4.2, 2.1, 3.3, 7.8], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let aw64 = Tensor::from_f64(&[0.5, 1.2, 2.0], &[3], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| ins[0].cov(1, None, Some(&ins[1])),
        &[&x2, &aw64],
        GradcheckConfig::default(),
    )?;
    gradcheck(|ins| ins[0].corrcoef(), &[&x2], GradcheckConfig::default())?;
    gradcheck(
        |ins| Ok(ins[0].std_mean(Some(&[1]), 1, false)?.0),
        &[&x2],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| Ok(ins[0].var_mean(Some(&[1]), 1, false)?.0),
        &[&x2],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn test_elementary_math_and_gradcheck() -> FireResult<()> {
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

        let xp = Tensor::from_f32(&[1.0, 2.0, 8.0, 100.0], &[4], dev)?;
        assert_close_f64(
            &xp.log2()?.to_f64_vec()?,
            &[0.0, 1.0, 3.0, 100.0_f64.log2()],
            1e-5,
            "log2",
        );
        assert_close_f64(
            &xp.log10()?.to_f64_vec()?,
            &[0.0, 2.0_f64.log10(), 8.0_f64.log10(), 2.0],
            1e-5,
            "log10",
        );

        // logaddexp & logaddexp2 inf edge cases
        let la = Tensor::from_f32(
            &[f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY, 2.0],
            &[4],
            dev,
        )?
        .with_requires_grad(true);
        let lb = Tensor::from_f32(&[f32::NEG_INFINITY, f32::INFINITY, 3.0, 2.0], &[4], dev)?
            .with_requires_grad(true);
        let out_e = la.logaddexp(&lb)?;
        assert_close_f64(
            &out_e.to_f64_vec()?,
            &[f64::NEG_INFINITY, f64::INFINITY, 3.0, 2.0 + LN_2],
            1e-5,
            "logaddexp infs",
        );
        let out_2 = la.logaddexp2(&lb)?;
        assert_close_f64(
            &out_2.to_f64_vec()?,
            &[f64::NEG_INFINITY, f64::INFINITY, 3.0, 3.0],
            1e-5,
            "logaddexp2 infs",
        );

        // deg2rad / rad2deg / frac
        let deg = Tensor::from_f32(&[0.0, 90.0, 180.0], &[3], dev)?;
        let rad = deg.deg2rad()?;
        assert_close_f64(&rad.to_f64_vec()?, &[0.0, PI / 2.0, PI], 1e-5, "deg2rad");
        assert_close_f64(
            &rad.rad2deg()?.to_f64_vec()?,
            &[0.0, 90.0, 180.0],
            1e-4,
            "rad2deg",
        );

        let xf = Tensor::from_f32(&[1.5, -2.25, 0.0], &[3], dev)?.with_requires_grad(true);
        let yf = xf.frac()?;
        assert_close_f64(&yf.to_f64_vec()?, &[0.5, -0.25, 0.0], 1e-6, "frac");
        yf.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            &xf.grad().expect("frac grad").to_f64_vec()?,
            &[1.0, 1.0, 1.0],
            1e-6,
            "frac grad",
        );

        // fmax / fmin NaN & tie backward
        let fa = Tensor::from_f32(&[f32::NAN, 2.0, 3.0, 4.0], &[4], dev)?.with_requires_grad(true);
        let fb = Tensor::from_f32(&[5.0, f32::NAN, 3.0, 1.0], &[4], dev)?.with_requires_grad(true);
        let fmx = fa.fmax(&fb)?;
        assert_close_f64(&fmx.to_f64_vec()?, &[5.0, 2.0, 3.0, 4.0], 1e-6, "fmax");
        fmx.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            &fa.grad().expect("fmax ga").to_f64_vec()?,
            &[0.0, 1.0, 0.5, 1.0],
            1e-6,
            "fmax ga",
        );
        assert_close_f64(
            &fb.grad().expect("fmax gb").to_f64_vec()?,
            &[1.0, 0.0, 0.5, 0.0],
            1e-6,
            "fmax gb",
        );

        if dev == Device::Igpu {
            assert_eq!(
                fire_backend::execution_stats().cpu_fallback_ops,
                fb0,
                "elementary math ops on iGPU must have zero CPU fallback"
            );
        }
    }

    // float_power F64 promotion + gradcheck
    let a32 = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let b32 = Tensor::from_f32(&[3.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let fp = a32.float_power(&b32)?;
    assert_eq!(fp.dtype(), DType::F64);
    assert_close_f64(&fp.to_f64_vec()?, &[8.0, 9.0], 1e-12, "float_power");
    fp.sum_dims(&[], false)?.backward()?;
    assert_eq!(a32.grad().expect("fp ga").dtype(), DType::F32);
    assert_close_f64(
        &a32.grad().expect("fp ga").to_f64_vec()?,
        &[12.0, 6.0],
        1e-5,
        "fp ga",
    );

    let a64 = Tensor::from_f64(&[1.5, 2.3, 3.7], &[3], Device::Cpu)?.with_requires_grad(true);
    let b64 = Tensor::from_f64(&[0.7, 2.9, 1.2], &[3], Device::Cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].log2(), &[&a64], GradcheckConfig::default())?;
    gradcheck(|ins| ins[0].log10(), &[&a64], GradcheckConfig::default())?;
    gradcheck(
        |ins| ins[0].logaddexp(&ins[1]),
        &[&a64, &b64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| ins[0].logaddexp2(&ins[1]),
        &[&a64, &b64],
        GradcheckConfig::default(),
    )?;
    gradcheck(|ins| ins[0].deg2rad(), &[&a64], GradcheckConfig::default())?;
    gradcheck(|ins| ins[0].rad2deg(), &[&a64], GradcheckConfig::default())?;
    gradcheck(|ins| ins[0].frac(), &[&a64], GradcheckConfig::default())?;
    gradcheck(
        |ins| ins[0].fmax(&ins[1]),
        &[&a64, &b64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| ins[0].fmin(&ins[1]),
        &[&a64, &b64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| ins[0].float_power(&ins[1]),
        &[&a64, &b64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| ins[0].float_power_scalar(2.5),
        &[&a64],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn test_view_split_helpers_and_as_strided_gradcheck() -> FireResult<()> {
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

        // hsplit / vsplit / dsplit
        let t0 = Tensor::from_f32(&[1.0], &[], dev)?;
        assert!(matches!(
            t0.hsplit_sections(1),
            Err(FireError::InvalidArgument(_))
        ));
        let t1 = Tensor::arange(0.0, 6.0, 1.0, DType::F32, dev)?;
        assert_eq!(t1.hsplit_sections(3)?.len(), 3);
        assert_eq!(
            t1.hsplit_indices(&[2, 5])?
                .iter()
                .map(|t| t.dims()[0])
                .collect::<Vec<_>>(),
            vec![2, 3, 1]
        );
        assert!(matches!(
            t1.vsplit_sections(2),
            Err(FireError::InvalidArgument(_))
        ));

        let t2 = Tensor::arange(0.0, 12.0, 1.0, DType::F32, dev)?.reshape(&[3, 4])?;
        assert_eq!(t2.hsplit_sections(2)?.len(), 2);
        assert!(matches!(
            t2.hsplit_sections(3),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(t2.vsplit_sections(3)?.len(), 3);
        assert!(matches!(
            t2.dsplit_sections(2),
            Err(FireError::InvalidArgument(_))
        ));

        let t3 = Tensor::arange(0.0, 24.0, 1.0, DType::F32, dev)?.reshape(&[2, 3, 4])?;
        assert_eq!(t3.dsplit_sections(2)?.len(), 2);

        // atleast_1d / 2d / 3d & ravel
        assert_eq!(t0.atleast_1d()?.dims(), &[1]);
        assert_eq!(t0.atleast_2d()?.dims(), &[1, 1]);
        assert_eq!(t1.atleast_2d()?.dims(), &[1, 6]);
        assert_eq!(t0.atleast_3d()?.dims(), &[1, 1, 1]);
        assert_eq!(t1.atleast_3d()?.dims(), &[1, 6, 1]);
        assert_eq!(t2.atleast_3d()?.dims(), &[3, 4, 1]);
        let rv = t2.ravel()?;
        assert_eq!(rv.dims(), &[12]);
        assert_eq!(rv.storage_id(), t2.storage_id());

        // as_strided bounds validation + overlapping backward
        let xs = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], dev)?.with_requires_grad(true);
        assert!(matches!(
            xs.as_strided(&[2, 2], &[1], None),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            xs.as_strided(&[3, 2], &[2, 1], Some(0)),
            Err(FireError::InvalidArgument(_))
        ));
        let ys = xs.as_strided(&[3, 2], &[1, 1], Some(0))?;
        assert_eq!(ys.storage_id(), xs.storage_id());
        let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], dev)?;
        ys.mul(&w)?.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            &xs.grad().expect("as_strided grad").to_f64_vec()?,
            &[1.0, 5.0, 9.0, 6.0],
            1e-5,
            "as_strided grad",
        );

        if dev == Device::Igpu {
            assert_eq!(
                fire_backend::execution_stats().cpu_fallback_ops,
                fb0,
                "view/split/as_strided on iGPU must have zero CPU fallback"
            );
        }
    }

    // Strict F64 gradcheck for overlapping as_strided
    let x64 =
        Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| ins[0].as_strided(&[3, 3], &[1, 1], Some(0)),
        &[&x64],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn test_wave11_remediation_empty_median_scalar_cov_complex_as_strided_and_float_power(
) -> FireResult<()> {
    // M2: global median() / nanmedian() on empty floating-point tensors -> 0-D NaN + ZeroGrad
    for shape in [&[0usize][..], &[2usize, 0][..]] {
        let empty = Tensor::zeros(shape, DType::F64, Device::Cpu)?.with_requires_grad(true);
        let m = empty.median()?;
        assert_eq!(m.dims(), &[] as &[usize]);
        assert_eq!(m.dtype(), DType::F64);
        assert!(m.to_f64_vec()?[0].is_nan());
        assert!(m.requires_grad());
        m.backward()?;
        let g_m = empty.grad().expect("empty median grad");
        assert_eq!(g_m.dims(), shape);

        let empty2 = Tensor::zeros(shape, DType::F32, Device::Cpu)?.with_requires_grad(true);
        let nm = empty2.nanmedian()?;
        assert_eq!(nm.dims(), &[] as &[usize]);
        assert_eq!(nm.dtype(), DType::F32);
        assert!(nm.to_f64_vec()?[0].is_nan());
        assert!(nm.requires_grad());
        nm.backward()?;
        assert_eq!(empty2.grad().expect("empty nanmedian grad").dims(), shape);
    }
    // median_dim / nanmedian_dim over 0-length axis still errors
    let empty1d = Tensor::zeros(&[0], DType::F64, Device::Cpu)?;
    assert!(matches!(
        empty1d.median_dim(0, false),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        empty1d.nanmedian_dim(0, false),
        Err(FireError::InvalidArgument(_))
    ));

    // M3: cov() and corrcoef() accept 0-D scalar inputs
    let s = Tensor::from_f64(&[5.0], &[], Device::Cpu)?.with_requires_grad(true);
    let c1 = s.cov(1, None, None)?;
    assert_eq!(c1.dims(), &[] as &[usize]);
    assert!(c1.to_f64_vec()?[0].is_nan());
    let c0 = s.cov(0, None, None)?;
    assert_eq!(c0.dims(), &[] as &[usize]);
    assert_close_f64(&c0.to_f64_vec()?, &[0.0], 1e-12, "cov(5.0, corr=0)");
    let fw = Tensor::from_i64(&[2], &[], Device::Cpu)?;
    let c_fw = s.cov(1, Some(&fw), None)?;
    assert_close_f64(&c_fw.to_f64_vec()?, &[0.0], 1e-12, "cov(5.0, fw=2)");
    let r0 = s.corrcoef()?;
    assert_eq!(r0.dims(), &[] as &[usize]);
    assert!(r0.to_f64_vec()?[0].is_nan());

    // Minor #4: empty cov() preserves zero-grad dependency
    for shape in [&[0usize, 3][..], &[2usize, 0][..], &[0usize][..]] {
        let ec = Tensor::zeros(shape, DType::F64, Device::Cpu)?.with_requires_grad(true);
        let out = ec.cov(1, None, None)?;
        assert!(out.requires_grad());
        out.sum_dims(&[], false)?.backward()?;
        let g = ec.grad().expect("empty cov grad");
        assert_eq!(g.dims(), shape);
        assert!(g.to_f64_vec()?.iter().all(|&v| v == 0.0));
    }

    // Minor #3: complex as_strided autograd (including overlapping view)
    let cz = Tensor::from_c128(
        &[(1.0, 2.0), (3.0, -1.0), (0.5, 4.0), (-2.0, 1.5)],
        &[4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let cy = cz.as_strided(&[3, 2], &[1, 1], Some(0))?;
    assert!(cy.requires_grad());
    let cw = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?;
    let loss = cy
        .real()?
        .mul(&cw)?
        .add(&cy.imag()?.mul(&cw)?)?
        .sum_dims(&[], false)?;
    loss.backward()?;
    let gcz = cz.grad().expect("complex as_strided grad").to_c128_vec()?;
    let expected_w = [1.0, 5.0, 9.0, 6.0];
    for (i, &(re, im)) in gcz.iter().enumerate() {
        assert!((re - expected_w[i]).abs() < 1e-12 && (im - expected_w[i]).abs() < 1e-12);
    }

    // Minor #5: complex float_power & float_power_scalar promote to Complex128 with autograd
    let a_c64 =
        Tensor::from_c64(&[(1.5, 0.7), (-1.2, 0.9)], &[2], Device::Cpu)?.with_requires_grad(true);
    let b_f32 = Tensor::from_f32(&[2.5, 2.5], &[2], Device::Cpu)?.with_requires_grad(true);
    let fp_t = a_c64.float_power(&b_f32)?;
    assert_eq!(fp_t.dtype(), DType::Complex128);
    let fp_s = a_c64.float_power_scalar(2.5)?;
    assert_eq!(fp_s.dtype(), DType::Complex128);
    let vals_t = fp_t.to_c128_vec()?;
    let vals_s = fp_s.to_c128_vec()?;
    for i in 0..2 {
        assert!((vals_t[i].0 - vals_s[i].0).abs() < 1e-12);
        assert!((vals_t[i].1 - vals_s[i].1).abs() < 1e-12);
    }
    // PyTorch 2.14.1 reference for complex64([1.5+0.7j, -1.2+0.9j]) ** f32(2.5) -> complex128
    assert!(
        (vals_s[0].0 - 1.625_467_549_317_439).abs() < 1e-11
            && (vals_s[0].1 - 3.128_121_531_092_823).abs() < 1e-11
    );
    assert!(
        (vals_s[1].0 - 2.753_691_276_885_845).abs() < 1e-11
            && (vals_s[1].1 + 0.104_570_335_659_144).abs() < 1e-11
    );

    let a_c128 =
        Tensor::from_c128(&[(1.5, 0.7), (-1.2, 0.9)], &[2], Device::Cpu)?.with_requires_grad(true);
    let b_c128 =
        Tensor::from_c128(&[(0.8, -0.4), (2.0, 0.3)], &[2], Device::Cpu)?.with_requires_grad(true);
    let y_c = a_c128.float_power(&b_c128)?;
    let two = Tensor::full_with_dtype(&[], 2.0, DType::F64, Device::Cpu)?;
    y_c.real()?
        .add(&y_c.imag()?.mul(&two)?)?
        .sum_dims(&[], false)?
        .backward()?;
    let ga = a_c128.grad().expect("fp complex ga").to_c128_vec()?;
    let gb = b_c128.grad().expect("fp complex gb").to_c128_vec()?;
    assert!(
        (ga[0].0 + 0.613_506_382_638_536).abs() < 1e-10
            && (ga[0].1 - 2.064_053_616_209_707).abs() < 1e-10
    );
    assert!(
        (gb[0].0 - 2.577_595_753_029_173).abs() < 1e-10
            && (gb[0].1 - 0.645_890_155_316_425).abs() < 1e-10
    );

    // Zero-base complex float_power edge cases: 0^0 = 1+0i, 0^2 = 0+0i with finite zero grads
    let z0 =
        Tensor::from_c128(&[(0.0, 0.0), (0.0, 0.0)], &[2], Device::Cpu)?.with_requires_grad(true);
    let w0 =
        Tensor::from_c128(&[(0.0, 0.0), (2.0, 0.0)], &[2], Device::Cpu)?.with_requires_grad(true);
    let y0 = z0.float_power(&w0)?;
    let y0v = y0.to_c128_vec()?;
    assert_eq!(y0v, vec![(1.0, 0.0), (0.0, 0.0)]);
    y0.real()?.sum_dims(&[], false)?.backward()?;
    assert_eq!(
        z0.grad().expect("z0 grad").to_c128_vec()?,
        vec![(0.0, 0.0); 2]
    );
    assert_eq!(
        w0.grad().expect("w0 grad").to_c128_vec()?,
        vec![(0.0, 0.0); 2]
    );
    Ok(())
}

#[test]
fn test_layout_has_overlap_huge_meta_and_interleaved_edge_cases() -> FireResult<()> {
    // 1. 1024x1024x1024 transposed Meta tensor: O(rank log rank) disjoint-interval check,
    //    no OOM, and erfinv_() succeeds instantaneously.
    let m = Tensor::zeros(&[1024, 1024, 1024], DType::F32, Device::Meta)?;
    let mt = m.transpose(0, 2)?;
    assert!(!mt.has_internal_overlap());
    let v0 = mt.storage_version();
    mt.erfinv_()?;
    assert_eq!(mt.storage_version(), v0 + 1);

    // 2. 1_000_000_000 overlapping Meta unfold(0, 3, 1): O(rank^2) pairwise gcd check,
    //    no OOM, and copy_() rejects without bumping version.
    let m1d = Tensor::zeros(&[1_000_000_000], DType::F32, Device::Meta)?;
    let u = m1d.unfold(0, 3, 1)?;
    assert!(u.has_internal_overlap());
    let u_v0 = u.storage_version();
    assert!(matches!(u.copy_(&u), Err(FireError::InvalidArgument(_))));
    assert_eq!(u.storage_version(), u_v0);

    // Non-overlapping gapped huge Meta unfold(0, 3, 4) passes disjoint-interval check.
    let u_disjoint = m1d.unfold(0, 3, 4)?;
    assert!(!u_disjoint.has_internal_overlap());

    // 3. Pairwise gcd exactness for 2-axis interleaved layouts (even with numel > 65_536).
    assert!(!layout_has_overlap(
        &Shape::new(&[3, 2]),
        &Strides::new(&[2, 3]),
        0
    ));
    assert!(!layout_has_overlap(
        &Shape::new(&[100_000, 2]),
        &Strides::new(&[2, 3]),
        0
    ));
    assert!(layout_has_overlap(
        &Shape::new(&[4, 3]),
        &Strides::new(&[2, 3]),
        0
    ));

    // 4. >= 3-axis interleaved layouts without pairwise overlap: exact via bounded fallback.
    assert!(layout_has_overlap(
        &Shape::new(&[3, 2, 2]),
        &Strides::new(&[2, 3, 5]),
        0
    ));
    assert!(!layout_has_overlap(
        &Shape::new(&[3, 2, 2]),
        &Strides::new(&[2, 3, 8]),
        0
    ));

    // 5. Rank > 8 transposed layout spills from inline stack buffer to heap cleanly.
    let hi_rank = Tensor::zeros(&[2; 10], DType::F32, Device::Meta)?.transpose(0, 9)?;
    assert!(!hi_rank.has_internal_overlap());
    Ok(())
}
