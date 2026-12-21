use fire_types::{DType, Device, FireError, FireResult};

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
fn test_cummax_cummin_ties_nan_and_gradcheck() -> FireResult<()> {
    // Tie-breaking (latest index wins) and NaN propagation on CPU + iGPU
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;
        let x = Tensor::from_f32(&[1.0, 3.0, 3.0, 2.0, f32::NAN, 5.0], &[2, 3], dev)?;
        let (vmax, imax) = cummax(&x, 1)?;
        assert_eq!(imax.dtype(), DType::I64);
        assert!(!imax.requires_grad());
        assert_close_f64(
            &vmax.to_f64_vec()?,
            &[1.0, 3.0, 3.0, 2.0, f64::NAN, f64::NAN],
            1e-6,
            "cummax ties+nan",
        );
        assert_eq!(imax.to_i64_vec()?, vec![0, 1, 2, 0, 1, 1]);

        let (vmin, imin) = cummin(&x, 1)?;
        assert_close_f64(
            &vmin.to_f64_vec()?,
            &[1.0, 1.0, 1.0, 2.0, f64::NAN, f64::NAN],
            1e-6,
            "cummin ties+nan",
        );
        assert_eq!(imin.to_i64_vec()?, vec![0, 0, 0, 0, 1, 1]);

        // Integer cummax/cummin and negative dim
        let xi = Tensor::from_i32(&[4, 2, 2, 5, 1, 1], &[2, 3], dev)?;
        let (v_int, i_int) = cummin(&xi, -1)?;
        assert_eq!(v_int.to_i32_vec()?, vec![4, 2, 2, 5, 1, 1]);
        assert_eq!(i_int.to_i64_vec()?, vec![0, 1, 2, 0, 1, 2]);

        // 0-D scalar cummax
        let sc = Tensor::from_f32(&[7.5], &[], dev)?;
        let (sv, si) = cummax(&sc, 0)?;
        assert_eq!(sv.dims(), &[] as &[usize]);
        assert_eq!(si.dims(), &[] as &[usize]);
        assert_eq!(si.to_i64_vec()?, vec![0]);

        // Backward on iGPU (F32)
        let xg = Tensor::from_f32(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], &[2, 3], dev)?
            .with_requires_grad(true);
        let (gv_max, _) = cummax(&xg, 1)?;
        let loss = gv_max.sum_dims(&[], false)?;
        loss.backward()?;
        let grad_x = xg.grad().expect("cummax grad must exist");
        // Row 0: [1, 4, 4] -> indices [0, 1, 1] -> grads [1, 2, 0]
        // Row 1: [5, 5, 6] -> indices [0, 0, 2] -> grads [2, 0, 1]
        assert_close_f64(
            &grad_x.to_f64_vec()?,
            &[1.0, 2.0, 0.0, 2.0, 0.0, 1.0],
            1e-5,
            "cummax bwd",
        );

        if dev == Device::Igpu {
            let stats = fire_backend::execution_stats();
            assert!(stats.igpu_ops > 0, "expected real OpenCL iGPU execution");
            assert_eq!(
                stats.cpu_fallback_ops, fb0,
                "cummax/cummin fwd+bwd on iGPU must have zero CPU fallback"
            );
        }
    }

    // Strict F64 gradcheck (away from tie kinks) and non-contiguous transposed view
    let x64 = Tensor::from_f64(
        &[1.2, 3.7, 2.1, 4.9, 0.5, -1.3, 2.8, 1.9],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |ins| Ok(cummax(&ins[0], 1)?.0),
        &[&x64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| Ok(cummin(&ins[0], -1)?.0),
        &[&x64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| Ok(cummax(&ins[0], 0)?.0),
        &[&x64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| Ok(cummax(&ins[0].transpose(0, 1)?, 0)?.0),
        &[&x64],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn test_logcumsumexp_stability_and_gradcheck() -> FireResult<()> {
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;
        // Large shifted values that would overflow naive exp()
        let x = Tensor::from_f32(&[80.0, 80.0, 81.0, -80.0, -79.0, -79.0], &[2, 3], dev)?
            .with_requires_grad(true);
        let y = logcumsumexp(&x, 1)?;
        let yv = y.to_f64_vec()?;
        let expected = [
            80.0,
            80.0 + 2.0_f64.ln(),
            80.0 + (2.0 + 1.0_f64.exp()).ln(),
            -80.0,
            -80.0 + (1.0 + 1.0_f64.exp()).ln(),
            -80.0 + (1.0 + 2.0 * 1.0_f64.exp()).ln(),
        ];
        assert_close_f64(&yv, &expected, 1e-4, "logcumsumexp shifted");

        let loss = y.sum_dims(&[], false)?;
        loss.backward()?;
        let gx = x.grad().expect("logcumsumexp grad");
        assert!(gx.to_f64_vec()?.iter().all(|v| v.is_finite()));

        if dev == Device::Igpu {
            assert_eq!(
                fire_backend::execution_stats().cpu_fallback_ops,
                fb0,
                "logcumsumexp fwd+bwd on iGPU must have zero CPU fallback"
            );
        }
    }

    let x64 = Tensor::from_f64(&[-2.5, 0.3, 1.7, -0.8, 3.1, 2.2], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(
        |ins| logcumsumexp(&ins[0], 1),
        &[&x64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| logcumsumexp(&ins[0], 0),
        &[&x64],
        GradcheckConfig::default(),
    )?;

    // 0-D scalar gradcheck
    let sc64 = Tensor::from_f64(&[2.75], &[], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| logcumsumexp(&ins[0], 0),
        &[&sc64],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn test_diff_trapezoid_cumulative_trapezoid_and_gradcheck() -> FireResult<()> {
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

        let x = Tensor::from_f32(&[1.0, 3.0, 6.0, 10.0], &[4], dev)?.with_requires_grad(true);
        let pre = Tensor::from_f32(&[0.0], &[1], dev)?;
        let app = Tensor::from_f32(&[15.0], &[1], dev)?;

        let d1 = diff(&x, 1, 0, None, None)?;
        assert_close_f64(&d1.to_f64_vec()?, &[2.0, 3.0, 4.0], 1e-6, "diff n=1");
        let d2 = diff(&x, 2, 0, Some(&pre), Some(&app))?;
        // [0, 1, 3, 6, 10, 15] -> d1=[1, 2, 3, 4, 5] -> d2=[1, 1, 1, 1]
        assert_close_f64(
            &d2.to_f64_vec()?,
            &[1.0, 1.0, 1.0, 1.0],
            1e-6,
            "diff n=2 pre+app",
        );
        let d0 = diff(&x, 0, -1, None, None)?;
        assert_close_f64(&d0.to_f64_vec()?, &[1.0, 3.0, 6.0, 10.0], 1e-6, "diff n=0");
        let d_empty = diff(&x, 4, 0, None, None)?;
        assert_eq!(d_empty.dims(), &[0]);

        // Bool & U8 diff (zero iGPU fallback)
        let b = Tensor::from_bool(&[true, true, false, true], &[4], dev)?;
        assert_eq!(
            diff(&b, 1, 0, None, None)?.to_bool_vec()?,
            vec![false, true, true]
        );
        let u = Tensor::from_bytes(&[10u8, 5u8, 8u8], &[3], DType::U8, dev)?;
        assert_eq!(diff(&u, 1, 0, None, None)?.to_bytes()?, vec![251u8, 3u8]);

        // trapezoid & cumulative_trapezoid with uniform dx and explicit 1D / 2D x
        let y = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?
            .with_requires_grad(true);
        let t_dx = trapezoid(&y, None, 2.0, 1)?;
        // Row 0: 0.5*(1+2)*2 + 0.5*(2+3)*2 = 3 + 5 = 8; Row 1: 9 + 11 = 20
        assert_close_f64(&t_dx.to_f64_vec()?, &[8.0, 20.0], 1e-5, "trapezoid dx");

        let xv = Tensor::from_f32(&[0.0, 1.0, 4.0], &[3], dev)?;
        let t_x = trapezoid(&y, Some(&xv), 1.0, -1)?;
        // Row 0: 1.5*1 + 2.5*3 = 9.0; Row 1: 4.5*1 + 5.5*3 = 21.0
        assert_close_f64(&t_x.to_f64_vec()?, &[9.0, 21.0], 1e-5, "trapezoid x 1D");

        let ct_x = cumulative_trapezoid(&y, Some(&xv), 1.0, 1)?;
        assert_eq!(ct_x.dims(), &[2, 2]);
        assert_close_f64(
            &ct_x.to_f64_vec()?,
            &[1.5, 9.0, 4.5, 21.0],
            1e-5,
            "cumulative_trapezoid x 1D",
        );

        // L <= 1 edge cases matching PyTorch (2D, 1D -> 0D scalar, empty axis)
        let y1 = Tensor::from_f32(&[3.0, 5.0], &[2, 1], dev)?;
        let t1 = trapezoid(&y1, None, 1.0, 1)?;
        assert_eq!(t1.dims(), &[2]);
        assert_close_f64(&t1.to_f64_vec()?, &[0.0, 0.0], 1e-6, "trapezoid L=1");
        let ct1 = cumulative_trapezoid(&y1, None, 1.0, 1)?;
        assert_eq!(ct1.dims(), &[2, 0]);

        let y_1d_one = Tensor::from_f32(&[4.2], &[1], dev)?;
        let t_sc = trapezoid(&y_1d_one, None, 1.0, 0)?;
        assert_eq!(t_sc.dims(), &[] as &[usize]);
        assert_close_f64(&t_sc.to_f64_vec()?, &[0.0], 1e-6, "trapezoid 1D L=1 scalar");
        assert_eq!(cumulative_trapezoid(&y_1d_one, None, 1.0, 0)?.dims(), &[0]);

        let y_empty_batch = Tensor::zeros(&[0, 4], DType::F32, dev)?;
        assert_eq!(trapezoid(&y_empty_batch, None, 1.0, 1)?.dims(), &[0]);
        assert_eq!(
            cumulative_trapezoid(&y_empty_batch, None, 1.0, 1)?.dims(),
            &[0, 3]
        );

        // Integer I32 diff (zero iGPU fallback)
        let xi = Tensor::from_i32(&[10, 4, 9, 1], &[4], dev)?;
        assert_eq!(diff(&xi, 1, 0, None, None)?.to_i32_vec()?, vec![-6, 5, -8]);

        // 0-D diff must error
        let sc = Tensor::from_f32(&[1.0], &[], dev)?;
        assert!(diff(&sc, 1, 0, None, None).is_err());

        // Backward pass on iGPU
        let loss = t_x.sum_dims(&[], false)?.add(&ct_x.sum_dims(&[], false)?)?;
        loss.backward()?;
        assert!(y.grad().is_some());

        if dev == Device::Igpu {
            assert_eq!(
                fire_backend::execution_stats().cpu_fallback_ops,
                fb0,
                "diff/trapezoid/cumulative_trapezoid on iGPU must have zero CPU fallback"
            );
        }
    }

    // Strict F64 gradcheck for diff, trapezoid, cumulative_trapezoid (including wrt x!)
    let y64 = Tensor::from_f64(
        &[1.2, -0.5, 2.4, 3.1, 0.7, 1.9, -1.1, 0.4],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let p64 = Tensor::from_f64(&[0.2, -0.3], &[2, 1], Device::Cpu)?.with_requires_grad(true);
    let a64 = Tensor::from_f64(&[1.5, 2.5], &[2, 1], Device::Cpu)?.with_requires_grad(true);
    let x1d = Tensor::from_f64(&[0.0, 0.5, 1.7, 3.2], &[4], Device::Cpu)?.with_requires_grad(true);
    let x2d = Tensor::from_f64(
        &[0.0, 0.6, 1.5, 2.9, 0.1, 0.9, 2.2, 4.0],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);

    gradcheck(
        |ins| diff(&ins[0], 2, 1, Some(&ins[1]), Some(&ins[2])),
        &[&y64, &p64, &a64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| trapezoid(&ins[0], None, 1.75, 1),
        &[&y64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| trapezoid(&ins[0], Some(&ins[1]), 1.0, 1),
        &[&y64, &x1d],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| cumulative_trapezoid(&ins[0], Some(&ins[1]), 1.0, -1),
        &[&y64, &x2d],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn test_float_manipulation_ops_and_gradcheck() -> FireResult<()> {
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

        // hypot forward + backward including (0, 0) -> NaN grad parity
        let a = Tensor::from_f32(&[3.0, 0.0, -5.0], &[3], dev)?.with_requires_grad(true);
        let b = Tensor::from_f32(&[4.0, 0.0, 12.0], &[3], dev)?.with_requires_grad(true);
        let h = hypot(&a, &b)?;
        assert_close_f64(&h.to_f64_vec()?, &[5.0, 0.0, 13.0], 1e-5, "hypot fwd");
        h.sum_dims(&[], false)?.backward()?;
        let ga = a.grad().expect("hypot da").to_f64_vec()?;
        let gb = b.grad().expect("hypot db").to_f64_vec()?;
        assert_close_f64(&ga, &[0.6, f64::NAN, -5.0 / 13.0], 1e-5, "hypot da");
        assert_close_f64(&gb, &[0.8, f64::NAN, 12.0 / 13.0], 1e-5, "hypot db");

        // copysign forward + exact backward signs & db == 0
        let ca = Tensor::from_f32(&[1.5, -2.5, -4.0, 2.0], &[4], dev)?.with_requires_grad(true);
        let cb = Tensor::from_f32(&[-1.0, 1.0, -0.5, 3.0], &[4], dev)?.with_requires_grad(true);
        let cs = copysign(&ca, &cb)?;
        assert_close_f64(
            &cs.to_f64_vec()?,
            &[-1.5, 2.5, -4.0, 2.0],
            1e-6,
            "copysign fwd",
        );
        let weights = Tensor::from_f32(&[2.0, 3.0, 5.0, 7.0], &[4], dev)?;
        cs.mul(&weights)?.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            &ca.grad().expect("copysign da").to_f64_vec()?,
            &[-2.0, -3.0, 5.0, 7.0],
            1e-6,
            "copysign da",
        );
        assert_close_f64(
            &cb.grad().expect("copysign db").to_f64_vec()?,
            &[0.0, 0.0, 0.0, 0.0],
            1e-6,
            "copysign db",
        );

        // nextafter & heaviside (non-differentiable)
        let na = nextafter(
            &Tensor::from_f32(&[1.0, 1.0, 0.0], &[3], dev)?,
            &Tensor::from_f32(&[2.0, 0.0, -1.0], &[3], dev)?,
        )?;
        let nav = na.to_f32_vec()?;
        assert_eq!(nav[0], f32::from_bits(1.0f32.to_bits() + 1));
        assert_eq!(nav[1], f32::from_bits(1.0f32.to_bits() - 1));
        assert_eq!(nav[2].to_bits(), 0x8000_0001u32);
        assert!(!na.requires_grad());

        let hv = heaviside(
            &Tensor::from_f32(&[-2.0, 0.0, 3.5], &[3], dev)?,
            &Tensor::from_f32(&[0.5], &[1], dev)?,
        )?;
        assert_close_f64(&hv.to_f64_vec()?, &[0.0, 0.5, 1.0], 1e-6, "heaviside");
        assert!(!hv.requires_grad());

        // frexp -> (mantissa, I32 exponent) & ldexp round-trip + backward
        let fx = Tensor::from_f32(&[0.0, 1.0, -6.0, 0.25], &[4], dev)?;
        let (mant, exp) = frexp(&fx)?;
        assert_eq!(mant.dtype(), DType::F32);
        assert_eq!(exp.dtype(), DType::I32);
        assert_close_f64(
            &mant.to_f64_vec()?,
            &[0.0, 0.5, -0.75, 0.5],
            1e-6,
            "frexp mant",
        );
        assert_eq!(exp.to_i32_vec()?, vec![0, 1, 3, -1]);

        let mant_g = mant.clone_tensor()?.with_requires_grad(true);
        let recon = ldexp(&mant_g, &exp)?;
        assert_close_f64(
            &recon.to_f64_vec()?,
            &[0.0, 1.0, -6.0, 0.25],
            1e-6,
            "ldexp recon",
        );
        recon.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            &mant_g.grad().expect("ldexp da").to_f64_vec()?,
            &[1.0, 2.0, 8.0, 0.5],
            1e-6,
            "ldexp da",
        );

        // Broadcasted hypot/copysign/ldexp backward on device (verifying zero iGPU fallback)
        let ba = Tensor::from_f32(&[3.0, -4.0], &[2, 1], dev)?.with_requires_grad(true);
        let bb = Tensor::from_f32(&[-4.0, 3.0, 0.0], &[1, 3], dev)?.with_requires_grad(true);
        let be = Tensor::from_i32(&[1, -1, 2], &[1, 3], dev)?;
        let bh = hypot(&ba, &bb)?;
        let bc = copysign(&ba, &bb)?;
        let bl = ldexp(&ba, &be)?;
        let combined = bh
            .sum_dims(&[], false)?
            .add(&bc.sum_dims(&[], false)?)?
            .add(&bl.sum_dims(&[], false)?)?;
        combined.backward()?;
        assert_eq!(ba.grad().expect("ba grad").dims(), &[2, 1]);
        assert_eq!(bb.grad().expect("bb grad").dims(), &[1, 3]);

        // F16 / BF16 zero-fallback check on iGPU for scan + float manipulation ops
        if dev == Device::Igpu {
            for dt in [DType::F16, DType::BF16] {
                let x_lp = Tensor::from_f32(&[1.0, 3.0, 2.0, 4.0], &[2, 2], dev)?
                    .to_dtype(dt)?
                    .with_requires_grad(true);
                let y_lp = Tensor::from_f32(&[-2.0, 0.5, 1.5, -1.0], &[2, 2], dev)?.to_dtype(dt)?;
                let (cmv, _) = cummax(&x_lp, 1)?;
                let lce = logcumsumexp(&x_lp, 1)?;
                let hyp = hypot(&x_lp, &y_lp)?;
                let (_, fe_lp) = frexp(&x_lp)?;
                let ld = ldexp(&x_lp, &fe_lp)?;
                let tot = cmv
                    .sum_dims(&[], false)?
                    .add(&lce.sum_dims(&[], false)?)?
                    .add(&hyp.sum_dims(&[], false)?)?
                    .add(&ld.sum_dims(&[], false)?)?;
                tot.backward()?;
                assert!(x_lp.grad().is_some());
            }
        }

        if dev == Device::Igpu {
            let stats = fire_backend::execution_stats();
            assert!(stats.igpu_ops > 0, "expected real OpenCL iGPU execution");
            assert_eq!(
                stats.cpu_fallback_ops, fb0,
                "float manipulation ops on iGPU must have zero CPU fallback"
            );
        }
    }

    // Broadcasted F64 gradcheck for hypot, copysign, ldexp
    let a64 = Tensor::from_f64(&[1.5, -2.2], &[2, 1], Device::Cpu)?.with_requires_grad(true);
    let b64 = Tensor::from_f64(&[-0.7, 3.1, -1.4], &[1, 3], Device::Cpu)?.with_requires_grad(true);
    let e32 = Tensor::from_i32(&[-2, 0, 3], &[1, 3], Device::Cpu)?;
    gradcheck(
        |ins| hypot(&ins[0], &ins[1]),
        &[&a64, &b64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| copysign(&ins[0], &ins[1]),
        &[&a64, &b64],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| ldexp(&ins[0], &ins[1]),
        &[&a64, &e32],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn test_gcd_lcm_and_bitwise_ops_all_devices() -> FireResult<()> {
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

        let a = Tensor::from_i32(&[12, -18, 0, 7], &[4], dev)?;
        let b = Tensor::from_i32(&[8, 24, 0, 0], &[4], dev)?;
        assert_eq!(gcd(&a, &b)?.to_i32_vec()?, vec![4, 6, 0, 7]);
        assert_eq!(lcm(&a, &b)?.to_i32_vec()?, vec![24, 72, 0, 0]);

        // Bitwise on I32 (signed arithmetic right shift)
        let x = Tensor::from_i32(&[-8, 5, 12, -1], &[4], dev)?;
        let m = Tensor::from_i32(&[3, 3, 10, 15], &[4], dev)?;
        assert_eq!(bitwise_and(&x, &m)?.to_i32_vec()?, vec![0, 1, 8, 15]);
        assert_eq!(bitwise_or(&x, &m)?.to_i32_vec()?, vec![-5, 7, 14, -1]);
        assert_eq!(bitwise_xor(&x, &m)?.to_i32_vec()?, vec![-5, 6, 6, -16]);
        assert_eq!(bitwise_not(&x)?.to_i32_vec()?, vec![7, -6, -13, 0]);

        let sh = Tensor::from_i32(&[1, 2, 0, 35], &[4], dev)?;
        assert_eq!(
            bitwise_left_shift(&x, &sh)?.to_i32_vec()?,
            vec![-16, 20, 12, 0]
        );
        assert_eq!(
            bitwise_right_shift(&x, &sh)?.to_i32_vec()?,
            vec![-4, 1, 12, -1]
        );

        // Unsigned U8 logical right shift vs signed I8 arithmetic right shift
        let u8_t = Tensor::from_bytes(&[0xF0u8, 0x81u8], &[2], DType::U8, dev)?;
        assert_eq!(
            bitwise_right_shift_scalar(&u8_t, 4)?.to_bytes()?,
            vec![0x0Fu8, 0x08u8]
        );
        // PyTorch category-based scalar promotion preserves integer tensor dtypes via wrapping
        // cast (e.g. `256 as u8 == 0`, `200 as i8 == -56`, `~1 as u8 == 0xFE`).
        assert_eq!(
            bitwise_left_shift_scalar(&u8_t, 8)?.to_bytes()?,
            vec![0u8, 0u8]
        );
        let sh256 = bitwise_left_shift_scalar(&u8_t, 256)?;
        assert_eq!(sh256.dtype(), DType::U8);
        assert_eq!(sh256.to_bytes()?, vec![0xF0u8, 0x81u8]);
        let or256 = bitwise_or_scalar(&u8_t, 256)?;
        assert_eq!(or256.dtype(), DType::U8);
        assert_eq!(or256.to_bytes()?, vec![0xF0u8, 0x81u8]);
        let i8_t = Tensor::from_i8(&[-16, 32], &[2], dev)?;
        assert_eq!(
            bitwise_right_shift_scalar(&i8_t, 2)?.to_i8_vec()?,
            vec![-4, 8]
        );
        assert_eq!(
            bitwise_right_shift_scalar(&i8_t, 12)?.to_i8_vec()?,
            vec![-1, 0]
        );
        let i8_wrap = bitwise_or_scalar(&i8_t, 200)?;
        assert_eq!(i8_wrap.dtype(), DType::I8);
        assert_eq!(
            i8_wrap.to_i8_vec()?,
            vec![-16i8 | (200i64 as i8), 32i8 | (200i64 as i8)]
        );

        // Bool bitwise (AND/OR/XOR/NOT valid; tensor-tensor shift/gcd rejected;
        // scalar ops outside {0, 1} or shifts promote to I64 per A10-B M8).
        let ba = Tensor::from_bool(&[true, true, false, false], &[4], dev)?;
        let bb = Tensor::from_bool(&[true, false, true, false], &[4], dev)?;
        assert_eq!(
            bitwise_and(&ba, &bb)?.to_bool_vec()?,
            vec![true, false, false, false]
        );
        assert_eq!(
            bitwise_or(&ba, &bb)?.to_bool_vec()?,
            vec![true, true, true, false]
        );
        assert_eq!(
            bitwise_xor(&ba, &bb)?.to_bool_vec()?,
            vec![false, true, true, false]
        );
        assert_eq!(
            bitwise_not(&ba)?.to_bool_vec()?,
            vec![false, false, true, true]
        );
        assert!(bitwise_left_shift(&ba, &bb).is_err());
        assert!(gcd(&ba, &bb).is_err());

        let ba_in_range = bitwise_and_scalar(&ba, 1)?;
        assert_eq!(ba_in_range.dtype(), DType::Bool);
        assert_eq!(ba_in_range.to_bool_vec()?, vec![true, true, false, false]);
        let ba_promo = bitwise_or_scalar(&ba, 2)?;
        assert_eq!(ba_promo.dtype(), DType::I64);
        assert_eq!(ba_promo.to_i64_vec()?, vec![3, 3, 2, 2]);
        let ba_shift = bitwise_left_shift_scalar(&ba, 2)?;
        assert_eq!(ba_shift.dtype(), DType::I64);
        assert_eq!(ba_shift.to_i64_vec()?, vec![4, 4, 0, 0]);
        let i32_wrap = bitwise_or_scalar(&x, 1i64 << 40)?;
        assert_eq!(i32_wrap.dtype(), DType::I32);
        assert_eq!(i32_wrap.to_i32_vec()?, vec![-8, 5, 12, -1]);
        let i32_mask = bitwise_and_scalar(&x, 0x8000_0000i64)?;
        assert_eq!(i32_mask.dtype(), DType::I32);
        assert_eq!(i32_mask.to_i32_vec()?, vec![i32::MIN, 0, 0, i32::MIN]);

        // Scalar overloads
        assert_eq!(
            bitwise_and_scalar(&x, 0xF)?.to_i32_vec()?,
            vec![8, 5, 12, 15]
        );
        assert_eq!(bitwise_or_scalar(&x, 1)?.to_i32_vec()?, vec![-7, 5, 13, -1]);
        assert_eq!(
            bitwise_xor_scalar(&x, -1)?.to_i32_vec()?,
            vec![7, -6, -13, 0]
        );
        assert_eq!(
            bitwise_left_shift_scalar(&x, 2)?.to_i32_vec()?,
            vec![-32, 20, 48, -4]
        );

        // Mixed integer promotion (I32 + I64 -> I64)
        let a64 = Tensor::from_i64(&[18, 25], &[2], dev)?;
        let b32 = Tensor::from_i32(&[12, 15], &[2], dev)?;
        let g_mix = gcd(&a64, &b32)?;
        assert_eq!(g_mix.dtype(), DType::I64);
        assert_eq!(g_mix.to_i64_vec()?, vec![6, 5]);

        if dev == Device::Igpu {
            assert_eq!(
                fire_backend::execution_stats().cpu_fallback_ops,
                fb0,
                "gcd/lcm/bitwise ops on iGPU must have zero CPU fallback"
            );
        }
    }
    Ok(())
}

#[test]
fn test_layout_helpers_and_gradcheck() -> FireResult<()> {
    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

        // hstack: 1D -> cat(0), 0D -> cat(0), 2D -> cat(1)
        let a1 = Tensor::from_f32(&[1.0, 2.0], &[2], dev)?;
        let b1 = Tensor::from_f32(&[3.0, 4.0, 5.0], &[3], dev)?;
        let hs1 = hstack(&[&a1, &b1])?;
        assert_eq!(hs1.dims(), &[5]);
        assert_close_f64(
            &hs1.to_f64_vec()?,
            &[1.0, 2.0, 3.0, 4.0, 5.0],
            1e-6,
            "hstack 1D",
        );

        let s0 = Tensor::from_f32(&[9.0], &[], dev)?;
        let hs0 = hstack(&[&s0, &a1])?;
        assert_eq!(hs0.dims(), &[3]);
        assert_close_f64(&hs0.to_f64_vec()?, &[9.0, 1.0, 2.0], 1e-6, "hstack 0D+1D");

        let m1 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dev)?;
        let m2 = Tensor::from_f32(&[5.0, 6.0], &[2, 1], dev)?;
        let hs2 = hstack(&[&m1, &m2])?;
        assert_eq!(hs2.dims(), &[2, 3]);
        assert_close_f64(
            &hs2.to_f64_vec()?,
            &[1.0, 2.0, 5.0, 3.0, 4.0, 6.0],
            1e-6,
            "hstack 2D",
        );

        // vstack: 1D -> [2, 2]
        let v1 = Tensor::from_f32(&[1.0, 2.0], &[2], dev)?;
        let v2 = Tensor::from_f32(&[3.0, 4.0], &[2], dev)?;
        let vs = vstack(&[&v1, &v2])?;
        assert_eq!(vs.dims(), &[2, 2]);
        assert_close_f64(&vs.to_f64_vec()?, &[1.0, 2.0, 3.0, 4.0], 1e-6, "vstack 1D");

        // dstack: 2D [2, 2] -> [2, 2, 2]
        let ds = dstack(&[&m1, &m1])?;
        assert_eq!(ds.dims(), &[2, 2, 2]);
        assert_close_f64(
            &ds.to_f64_vec()?,
            &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
            1e-6,
            "dstack 2D",
        );

        // column_stack: 1D [2] + 2D [2, 2] -> [2, 3]
        let cs = column_stack(&[&v1, &m1])?;
        assert_eq!(cs.dims(), &[2, 3]);
        assert_close_f64(
            &cs.to_f64_vec()?,
            &[1.0, 1.0, 2.0, 2.0, 3.0, 4.0],
            1e-6,
            "column_stack",
        );

        // tensor_split: uneven sections, sections > dim_size, negative & out-of-range indices
        let seq = Tensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[8], dev)?;
        let sec = tensor_split(&seq, TensorSplitSpec::Sections(3), 0)?;
        assert_eq!(sec.len(), 3);
        assert_eq!(sec[0].dims(), &[3]);
        assert_eq!(sec[1].dims(), &[3]);
        assert_eq!(sec[2].dims(), &[2]);
        assert_close_f64(
            &sec[2].to_f64_vec()?,
            &[6.0, 7.0],
            1e-6,
            "tensor_split uneven",
        );

        let many = tensor_split(&a1, TensorSplitSpec::Sections(4), 0)?;
        assert_eq!(
            many.iter().map(|t| t.dims()[0]).collect::<Vec<_>>(),
            vec![1, 1, 0, 0]
        );

        let idxs = tensor_split(&seq, TensorSplitSpec::Indices(&[-10, 2, 6, 4, 20]), 0)?;
        assert_eq!(idxs.len(), 6);
        assert_eq!(idxs[0].dims(), &[0]);
        assert_close_f64(&idxs[1].to_f64_vec()?, &[0.0, 1.0], 1e-6, "split idx 1");
        assert_close_f64(
            &idxs[2].to_f64_vec()?,
            &[2.0, 3.0, 4.0, 5.0],
            1e-6,
            "split idx 2",
        );
        assert_eq!(idxs[3].dims(), &[0]);
        assert_close_f64(
            &idxs[4].to_f64_vec()?,
            &[4.0, 5.0, 6.0, 7.0],
            1e-6,
            "split idx 4",
        );
        assert_eq!(idxs[5].dims(), &[0]);

        // rot90 on non-square [2, 3] for k = 0, 1, 2, 3, -1
        let r_in = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?;
        let r0 = rot90(&r_in, 0, [0, 1])?;
        assert_eq!(r0.dims(), &[2, 3]);
        assert_close_f64(
            &r0.to_f64_vec()?,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            1e-6,
            "rot90 k=0",
        );
        let r1 = rot90(&r_in, 1, [0, 1])?;
        assert_eq!(r1.dims(), &[3, 2]);
        assert_close_f64(
            &r1.to_f64_vec()?,
            &[3.0, 6.0, 2.0, 5.0, 1.0, 4.0],
            1e-6,
            "rot90 k=1",
        );
        let r2 = rot90(&r_in, 2, [0, 1])?;
        assert_eq!(r2.dims(), &[2, 3]);
        assert_close_f64(
            &r2.to_f64_vec()?,
            &[6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            1e-6,
            "rot90 k=2",
        );
        let r3 = rot90(&r_in, -1, [0, 1])?;
        assert_eq!(r3.dims(), &[3, 2]);
        assert_close_f64(
            &r3.to_f64_vec()?,
            &[4.0, 1.0, 5.0, 2.0, 6.0, 3.0],
            1e-6,
            "rot90 k=-1",
        );
        assert!(rot90(&r_in, 1, [0, 0]).is_err());

        // broadcast_tensors: zero-copy expand views sharing storage_id
        let bt_a = Tensor::from_f32(&[1.0, 2.0], &[2, 1], dev)?;
        let bt_b = Tensor::from_f32(&[10.0, 20.0, 30.0], &[1, 3], dev)?;
        let bts = broadcast_tensors(&[&bt_a, &bt_b])?;
        assert_eq!(bts.len(), 2);
        assert_eq!(bts[0].dims(), &[2, 3]);
        assert_eq!(bts[1].dims(), &[2, 3]);
        assert!(bts[0].is_view() && bts[1].is_view());
        assert_eq!(bts[0].storage_id(), bt_a.storage_id());
        assert_eq!(bts[1].storage_id(), bt_b.storage_id());
        assert_close_f64(
            &bts[0].add(&bts[1])?.to_f64_vec()?,
            &[11.0, 21.0, 31.0, 12.0, 22.0, 32.0],
            1e-6,
            "broadcast_tensors sum",
        );

        // Empty/error edge cases & 3D rot90
        assert!(hstack(&[]).is_err());
        assert!(vstack(&[]).is_err());
        assert!(dstack(&[]).is_err());
        assert!(column_stack(&[]).is_err());
        assert!(tensor_split(&seq, TensorSplitSpec::Sections(0), 0).is_err());
        assert_eq!(
            tensor_split(&seq, TensorSplitSpec::Indices(&[]), 0)?.len(),
            1
        );
        assert!(rot90(&a1, 1, [0, 1]).is_err());
        assert!(broadcast_tensors(&[])?.is_empty());

        let t3 = Tensor::from_f32(
            &(0..24).map(|i| i as f32).collect::<Vec<_>>(),
            &[2, 3, 4],
            dev,
        )?;
        let r3d = rot90(&t3, -3, [2, 0])?;
        assert_eq!(r3d.dims(), &[4, 3, 2]);
        let r3d_back = rot90(&r3d, 3, [2, 0])?;
        assert_eq!(r3d_back.dims(), &[2, 3, 4]);
        assert_close_f64(
            &r3d_back.to_f64_vec()?,
            &t3.to_f64_vec()?,
            1e-6,
            "rot90 3D roundtrip",
        );

        if dev == Device::Igpu {
            assert_eq!(
                fire_backend::execution_stats().cpu_fallback_ops,
                fb0,
                "layout helpers on iGPU must have zero CPU fallback"
            );
        }
    }

    // F64 gradcheck for layout helpers
    let x1 = Tensor::from_f64(&[1.0, -2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let x2 = Tensor::from_f64(&[4.0, 5.0, -6.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let mat = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let col = Tensor::from_f64(&[0.5, -1.5], &[2, 1], Device::Cpu)?.with_requires_grad(true);
    let row = Tensor::from_f64(&[2.0, -3.0, 4.0], &[1, 3], Device::Cpu)?.with_requires_grad(true);

    gradcheck(
        |ins| hstack(&[&ins[0], &ins[1]]),
        &[&x1, &x2],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| vstack(&[&ins[0], &ins[1]]),
        &[&x1, &x2],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| dstack(&[&ins[0], &ins[1]]),
        &[&x1, &x2],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| column_stack(&[&ins[0], &ins[1]]),
        &[&x1, &x2],
        GradcheckConfig::default(),
    )?;
    gradcheck(
        |ins| {
            let parts = tensor_split(&ins[0], TensorSplitSpec::Sections(2), 1)?;
            let w = Tensor::full_like(&parts[1], 2.5)?;
            parts[0]
                .sum_dims(&[], false)?
                .add(&parts[1].mul(&w)?.sum_dims(&[], false)?)
        },
        &[&mat],
        GradcheckConfig::default(),
    )?;
    for k in [0, 1, 2, 3, -1] {
        gradcheck(
            |ins| rot90(&ins[0], k, [0, 1]),
            &[&mat],
            GradcheckConfig::default(),
        )?;
    }
    gradcheck(
        |ins| {
            let b = broadcast_tensors(&[&ins[0], &ins[1]])?;
            b[0].mul(&b[1])
        },
        &[&col, &row],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn test_meta_device_shape_and_dtype_inference() -> FireResult<()> {
    let mf = Tensor::empty(&[2, 5], DType::F32, Device::Meta)?;
    let mi = Tensor::empty(&[2, 5], DType::I32, Device::Meta)?;
    let (cv, ci) = cummax(&mf, 1)?;
    assert_eq!(cv.dims(), &[2, 5]);
    assert_eq!(ci.dtype(), DType::I64);
    assert_eq!(logcumsumexp(&mf, -1)?.dims(), &[2, 5]);
    assert_eq!(diff(&mf, 2, 1, None, None)?.dims(), &[2, 3]);
    assert_eq!(trapezoid(&mf, None, 0.5, 1)?.dims(), &[2]);
    assert_eq!(cumulative_trapezoid(&mf, None, 0.5, 1)?.dims(), &[2, 4]);
    assert_eq!(hypot(&mf, &mf)?.dims(), &[2, 5]);
    assert_eq!(copysign(&mf, &mf)?.dims(), &[2, 5]);
    assert_eq!(nextafter(&mf, &mf)?.dims(), &[2, 5]);
    assert_eq!(heaviside(&mf, &mf)?.dims(), &[2, 5]);
    let (fm, fe) = frexp(&mf)?;
    assert_eq!(fm.dtype(), DType::F32);
    assert_eq!(fe.dtype(), DType::I32);
    assert_eq!(ldexp(&mf, &mi)?.dims(), &[2, 5]);
    assert_eq!(gcd(&mi, &mi)?.dims(), &[2, 5]);
    assert_eq!(lcm(&mi, &mi)?.dims(), &[2, 5]);
    assert_eq!(bitwise_not(&mi)?.dims(), &[2, 5]);
    assert_eq!(bitwise_and_scalar(&mi, 7)?.dims(), &[2, 5]);
    assert_eq!(rot90(&mf, 1, [0, 1])?.dims(), &[5, 2]);
    Ok(())
}

#[test]
fn test_a10b_remediation_regressions() -> FireResult<()> {
    use crate::autograd::grad_ext;

    for dev in test_devices() {
        let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

        // 1. A10-B C2: Exact native wrapping integer diff (I64 > 2^53, I32 > 2^24, I8 wrap)
        let big_i64 = 1i64 << 55;
        let t_i64 = Tensor::from_i64(&[big_i64, big_i64 + 1, big_i64 + 4], &[3], dev)?;
        assert_eq!(diff(&t_i64, 1, 0, None, None)?.to_i64_vec()?, vec![1, 3]);

        let big_i32 = 1i32 << 25;
        let t_i32 = Tensor::from_i32(&[big_i32, big_i32 + 1, big_i32 + 5], &[3], dev)?;
        assert_eq!(diff(&t_i32, 1, 0, None, None)?.to_i32_vec()?, vec![1, 4]);

        let t_i8 = Tensor::from_i8(&[-100, 100], &[2], dev)?;
        assert_eq!(diff(&t_i8, 1, 0, None, None)?.to_i8_vec()?, vec![-56]);

        // 2. A10-B C3: CopysignBackward at +0.0, -0.0, +inf, -inf, NaN
        let ca = Tensor::from_f32(
            &[0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 2.5],
            &[6],
            dev,
        )?
        .with_requires_grad(true);
        let cb = Tensor::from_f32(&[-1.0, 1.0, -1.0, 1.0, 1.0, -1.0], &[6], dev)?;
        let cs = copysign(&ca, &cb)?;
        cs.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            &ca.grad().expect("copysign edge da").to_f64_vec()?,
            &[0.0, 0.0, f64::NAN, f64::NAN, f64::NAN, -1.0],
            1e-6,
            "copysign edge da",
        );

        // 3. A10-B M7 & Minor #8: trapezoid Bool rejection, rank-padded x, len <= 1 autograd + NaN
        let tb = Tensor::from_bool(&[true, false, true], &[3], dev)?;
        assert!(matches!(
            trapezoid(&tb, None, 1.0, 0),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            cumulative_trapezoid(&tb, None, 1.0, 0),
            Err(FireError::DTypeMismatch(_))
        ));
        let ty_ok = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], dev)?;
        assert!(matches!(
            trapezoid(&ty_ok, Some(&tb), 1.0, 0),
            Err(FireError::DTypeMismatch(_))
        ));

        // 1 < x.rank() < y.rank(): 2-D x [2, 3] with 3-D y [2, 2, 3]
        let y3 = Tensor::from_f32(
            &(1..=12).map(|v| v as f32).collect::<Vec<_>>(),
            &[2, 2, 3],
            dev,
        )?
        .with_requires_grad(true);
        let x2 = Tensor::from_f32(&[0.0, 1.0, 3.0, 0.0, 2.0, 4.0], &[2, 3], dev)?;
        let t3 = trapezoid(&y3, Some(&x2), 1.0, -1)?;
        assert_eq!(t3.dims(), &[2, 2]);
        // batch 0 row 0: y=[1,2,3], x=[0,1,3] -> 1.5*1 + 2.5*2 = 6.5
        // batch 0 row 1: y=[4,5,6], x=[0,2,4] -> 4.5*2 + 5.5*2 = 20.0
        // batch 1 row 0: y=[7,8,9], x=[0,1,3] -> 7.5*1 + 8.5*2 = 24.5
        // batch 1 row 1: y=[10,11,12], x=[0,2,4] -> 10.5*2 + 11.5*2 = 44.0
        assert_close_f64(
            &t3.to_f64_vec()?,
            &[6.5, 20.0, 24.5, 44.0],
            1e-4,
            "trapezoid 3D/2D",
        );
        let ct3 = cumulative_trapezoid(&y3, Some(&x2), 1.0, -1)?;
        assert_eq!(ct3.dims(), &[2, 2, 2]);

        // len == 1 propagates NaN and preserves autograd graph with 0 grad
        let y_nan = Tensor::from_f32(&[f32::NAN], &[1], dev)?.with_requires_grad(true);
        let t_nan = trapezoid(&y_nan, None, 1.0, 0)?;
        assert!(t_nan.requires_grad());
        assert!(t_nan.to_f64_vec()?[0].is_nan());

        let y_one = Tensor::from_f32(&[3.5, 7.0], &[2, 1], dev)?.with_requires_grad(true);
        let t_one = trapezoid(&y_one, None, 1.0, 1)?;
        assert!(t_one.requires_grad());
        assert_close_f64(&t_one.to_f64_vec()?, &[0.0, 0.0], 1e-6, "trapezoid len=1");
        t_one.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            &y_one.grad().expect("trapezoid len=1 grad").to_f64_vec()?,
            &[0.0, 0.0],
            1e-6,
            "trapezoid len=1 grad",
        );

        let y_zero = Tensor::zeros(&[2, 0], DType::F32, dev)?.with_requires_grad(true);
        let t_zero = trapezoid(&y_zero, None, 1.0, 1)?;
        assert!(t_zero.requires_grad());
        assert_eq!(t_zero.dims(), &[2]);
        t_zero.sum_dims(&[], false)?.backward()?;
        assert_eq!(y_zero.grad().expect("trapezoid len=0 grad").dims(), &[2, 0]);

        let y_ct1 = Tensor::from_f32(&[2.0, 4.0], &[2, 1], dev)?.with_requires_grad(true);
        let ct_one = cumulative_trapezoid(&y_ct1, None, 1.0, 1)?;
        assert!(ct_one.requires_grad());
        assert_eq!(ct_one.dims(), &[2, 0]);
        ct_one.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            &y_ct1.grad().expect("ct len=1 grad").to_f64_vec()?,
            &[0.0, 0.0],
            1e-6,
            "cumulative_trapezoid len=1 grad",
        );

        // 4. A10-B M9: diff(x, n=0) validates prepend/append rank, non-diff dims, and device
        let dx = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?;
        let bad_rank = Tensor::from_f32(&[1.0, 2.0], &[2], dev)?;
        let bad_dim = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3, 1], dev)?;
        let good_edge = Tensor::from_f32(&[0.0, 0.0], &[2, 1], dev)?;
        assert!(diff(&dx, 0, 1, Some(&bad_rank), None).is_err());
        assert!(diff(&dx, 0, 1, None, Some(&bad_dim)).is_err());
        assert_eq!(
            diff(&dx, 0, 1, Some(&good_edge), Some(&good_edge))?.dims(),
            &[2, 3]
        );
        if dev == Device::Igpu {
            let cpu_edge = Tensor::from_f32(&[0.0, 0.0], &[2, 1], Device::Cpu)?;
            assert!(diff(&dx, 0, 1, Some(&cpu_edge), None).is_err());
        }

        // 5. A10-B Minor #3: create_graph = true on CumExtremumBackward & LogCumSumExpBackward
        let cm_x = Tensor::from_f32(&[1.0, 4.0, 2.0], &[3], dev)?.with_requires_grad(true);
        let (cm_v, _) = cummax(&cm_x, 0)?;
        let cm_g1 = grad_ext(
            &[cm_v.mul(&cm_v)?.sum_dims(&[], false)?],
            std::slice::from_ref(&cm_x),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("cummax g1");
        assert!(cm_g1.requires_grad());
        assert_close_f64(&cm_g1.to_f64_vec()?, &[2.0, 16.0, 0.0], 1e-4, "cummax g1");
        let cm_g2 = grad_ext(
            &[cm_g1.sum_dims(&[], false)?],
            std::slice::from_ref(&cm_x),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("cummax g2");
        assert_close_f64(&cm_g2.to_f64_vec()?, &[2.0, 4.0, 0.0], 1e-4, "cummax g2");

        let lce_x = Tensor::from_f32(&[0.5, 1.5], &[2], dev)?.with_requires_grad(true);
        let lce_w = Tensor::from_f32(&[1.0, -2.0], &[2], dev)?;
        let lce_g1 = grad_ext(
            &[logcumsumexp(&lce_x, 0)?.sum_dims(&[], false)?],
            std::slice::from_ref(&lce_x),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("logcumsumexp g1");
        assert!(lce_g1.requires_grad());
        let lce_g2 = grad_ext(
            &[lce_g1.mul(&lce_w)?.sum_dims(&[], false)?],
            std::slice::from_ref(&lce_x),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("logcumsumexp g2");
        // For x = [a, b], g1 = [1 + p, 1 - p], p = sigmoid(a - b).
        // H = w0*(1+p) + w1*(1-p) => dH/da = (w0 - w1)*p*(1-p), dH/db = -(w0 - w1)*p*(1-p).
        let p = 1.0 / (1.0 + (1.5_f64 - 0.5_f64).exp());
        let d2 = (1.0 - (-2.0)) * p * (1.0 - p);
        assert_close_f64(&lce_g2.to_f64_vec()?, &[d2, -d2], 1e-4, "logcumsumexp g2");

        if dev == Device::Igpu {
            assert_eq!(
                fire_backend::execution_stats().cpu_fallback_ops,
                fb0,
                "A10-B regressions on iGPU must have cpu_fallback_ops == 0"
            );
        }
    }

    // High-precision F64 create_graph check on LogCumSumExp with mixed-sign upstream grads
    let lx = Tensor::from_f64(&[80.0, 80.5, 81.2], &[3], Device::Cpu)?.with_requires_grad(true);
    let lw = Tensor::from_f64(&[1.2, -0.7, 0.5], &[3], Device::Cpu)?;
    let lv = Tensor::from_f64(&[0.3, -1.1, 0.8], &[3], Device::Cpu)?;
    let lg1 = grad_ext(
        &[logcumsumexp(&lx, 0)?.mul(&lw)?.sum_dims(&[], false)?],
        std::slice::from_ref(&lx),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("lce shifted g1");
    let lg2 = grad_ext(
        &[lg1.mul(&lv)?.sum_dims(&[], false)?],
        std::slice::from_ref(&lx),
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("lce shifted g2")
        .to_f64_vec()?;
    let eps = 1e-6_f64;
    let base = lx.to_f64_vec()?;
    let mut fd_g2 = vec![0.0_f64; 3];
    for i in 0..3 {
        let mut plus = base.clone();
        let mut minus = base.clone();
        plus[i] += eps;
        minus[i] -= eps;
        let eval = |vals: &[f64]| -> FireResult<f64> {
            let tx = Tensor::from_f64(vals, &[3], Device::Cpu)?.with_requires_grad(true);
            let g = grad_ext(
                &[logcumsumexp(&tx, 0)?.mul(&lw)?.sum_dims(&[], false)?],
                std::slice::from_ref(&tx),
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .expect("fd lce g1");
            Ok(g.mul(&lv)?.sum_dims(&[], false)?.to_f64_vec()?[0])
        };
        fd_g2[i] = (eval(&plus)? - eval(&minus)?) / (2.0 * eps);
    }
    assert_close_f64(&lg2, &fd_g2, 1e-5, "logcumsumexp shifted mixed-sign g2");
    Ok(())
}
