#![forbid(unsafe_code)]
//! Comprehensive Wave 10 Complementary Math & Discrete GPU (Groups 19-22) Rust integration tests:
//! - Group 19: `fire::special::*` (all 29+ special functions, `F64` gradcheck, non-finite & error
//!   contracts) and `fire::signal::windows::*` (`kaiser`, `gaussian`, `cosine`, `exponential`,
//!   `kaiser_window`).
//! - Group 20: `cdist`, `tensordot`, `einsum` + FLOP-reducing `einsum_path`, `searchsorted`,
//!   `bucketize`, `histc`, `histogram`, `isin`, `meshgrid`, `cartesian_prod`, `block_diag`,
//!   `vander`, `cummax`/`cummin` (ties & NaN), `logcumsumexp`, `diff`, `trapezoid`,
//!   `cumulative_trapezoid`, float manipulation (`hypot` including `(0, 0)` NaN grad, `copysign`,
//!   `nextafter`, `heaviside`, `frexp` I32 exp, `ldexp`), `gcd`/`lcm`, bitwise ops (signed vs
//!   unsigned right shift & `Bool` `bitwise_not`), and layout ops (`hstack`, `vstack`, `dstack`,
//!   `column_stack`, `tensor_split`, `rot90`, `broadcast_tensors`).
//! - Group 21: General non-symmetric `eig`/`eigvals`, full `Complex64`/`Complex128` `linalg`
//!   (`matmul`, `cholesky`, `lu`, `lu_factor`, `lu_solve`, `solve`, `solve_triangular`, `inv`,
//!   `inv_ex`, `pinv`, `qr`, `svd`, `svdvals`, `eigh`, `eigvalsh`, `det`, `slogdet`,
//!   `matrix_norm`, `cond`, `lstsq`) with Wirtinger gradcheck, plus `MaskedTensor` and all
//!   `fire::masked::*` reductions/normalizations with NaN/Inf isolation and `F64` gradcheck.
//! - Group 22: Discrete GPU (`CUDA` & `ROCm`) kernel catalogs (`>= 31` kernels each) and graceful
//!   `BackendUnavailable` runtime handling when hardware is absent.
//! - iGPU zero-fallback gate: executes Groups 19, 20, and 21 on live `Device::Igpu` asserting
//!   `igpu_ops_delta > 0` and `cpu_fallback_ops_delta == 0`.

use std::collections::HashSet;
use std::f64::consts::PI;

use fire::backend::{execution_stats, igpu_is_available, synchronize};
use fire::masked::{
    as_masked_tensor, masked_amax, masked_amin, masked_argmax, masked_argmin, masked_cumprod,
    masked_cumsum, masked_log_softmax, masked_logsumexp, masked_mean, masked_norm,
    masked_normalize, masked_prod, masked_softmax, masked_softmin, masked_std, masked_sum,
    masked_tensor, masked_var,
};
use fire::prelude::*;
use fire::signal::windows as sig_win;
use fire::special;
use fire::tensor::ops::comp_scan_bitwise::{
    bitwise_and, bitwise_and_scalar, bitwise_left_shift, bitwise_left_shift_scalar, bitwise_not,
    bitwise_or, bitwise_or_scalar, bitwise_right_shift, bitwise_right_shift_scalar, bitwise_xor,
    bitwise_xor_scalar, broadcast_tensors, column_stack, copysign, cummax, cummin,
    cumulative_trapezoid, diff, dstack, frexp, gcd, heaviside, hstack, hypot, lcm, ldexp,
    logcumsumexp, nextafter, rot90, tensor_split, trapezoid, vstack, TensorSplitSpec,
};
use fire::tensor::ops::comp_search_grid::{
    block_diag, bucketize, cartesian_prod, cdist, histc, histogram, isin, meshgrid, searchsorted,
    tensordot, vander, HistogramBins, MeshgridIndexing, TensordotDims,
};
use fire::tensor::ops::complex_fft::{complex, imag, real};
use fire::tensor::ops::linalg_complex::{eig, eigvals};
use fire::tensor::ops::linalg_full::{lu_solve, MatrixNormOrd, QrMode};
use fire::tensor::ops::special_windows::kaiser_window;

// ============================================================================
// Shared Helpers
// ============================================================================

fn gc_cfg() -> GradcheckConfig {
    GradcheckConfig {
        eps: 1e-6,
        atol: 1e-4,
        rtol: 1e-3,
    }
}

fn det_f32(shape: &[usize], seed: f64, scale: f64, dev: Device) -> Tensor {
    Tensor::deterministic_sin(shape, seed, scale, dev).expect("deterministic_sin")
}

fn det_f64(shape: &[usize], seed: f64, scale: f64) -> Tensor {
    let numel: usize = shape.iter().product();
    let vals: Vec<f64> = (0..numel)
        .map(|i| ((i + 1) as f64 * 0.37 + seed * 1.13).sin() * scale)
        .collect();
    Tensor::from_f64(&vals, shape, Device::Cpu).expect("from_f64")
}

fn assert_close_f32(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if a == e || (a.is_nan() && e.is_nan()) {
            continue;
        }
        let diff = (a - e).abs();
        assert!(
            diff <= tol + tol * e.abs(),
            "{label}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

fn assert_close_f64(label: &str, actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if a == e || (a.is_nan() && e.is_nan()) {
            continue;
        }
        let diff = (a - e).abs();
        assert!(
            diff <= tol + tol * e.abs(),
            "{label}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

fn weighted_backward(out: &Tensor) -> FireResult<()> {
    if out.rank() == 0 {
        out.backward()
    } else {
        let w = Tensor::deterministic_sin(out.dims(), 91.0, 1.0, out.device())?;
        let w = if w.dtype() == out.dtype() {
            w
        } else {
            w.to_dtype(out.dtype())?
        };
        out.mul(&w)?.sum_dims(&[], false)?.backward()
    }
}

fn make_c64(re: &[f32], im: &[f32], shape: &[usize]) -> FireResult<Tensor> {
    let rt = Tensor::from_f32(re, shape, Device::Cpu)?;
    let it = Tensor::from_f32(im, shape, Device::Cpu)?;
    complex(&rt, &it)
}

fn make_c128(re: &[f64], im: &[f64], shape: &[usize]) -> FireResult<Tensor> {
    let rt = Tensor::from_f64(re, shape, Device::Cpu)?;
    let it = Tensor::from_f64(im, shape, Device::Cpu)?;
    complex(&rt, &it)
}

fn real_to_complex(t: &Tensor) -> FireResult<Tensor> {
    if t.dtype().is_complex() {
        return Ok(t.clone());
    }
    let zeros = Tensor::zeros(t.dims(), t.dtype(), t.device())?;
    complex(t, &zeros)
}

fn complex_eye(n: usize, dtype: DType, device: Device) -> FireResult<Tensor> {
    let real_dt = dtype.real_dtype();
    let re = Tensor::ones(&[n], real_dt, device)?.diag(0)?;
    let im = Tensor::zeros(&[n, n], real_dt, device)?;
    complex(&re, &im)
}

fn complex_max_abs(t: &Tensor) -> FireResult<f64> {
    let vals = t.abs()?.to_f64_vec()?;
    let mut max_v = 0.0_f64;
    for v in vals {
        if v.is_nan() {
            return Ok(f64::NAN);
        }
        if v > max_v {
            max_v = v;
        }
    }
    Ok(max_v)
}

fn weighted_complex_loss_c128(t: &Tensor) -> FireResult<Tensor> {
    let n = t.numel();
    let wr: Vec<f64> = (0..n)
        .map(|k| ((k as f64 + 1.0) * 0.61 + 0.3).sin())
        .collect();
    let wi: Vec<f64> = (0..n)
        .map(|k| ((k as f64 + 1.0) * 0.87 - 0.2).cos())
        .collect();
    let w = make_c128(&wr, &wi, t.dims())?;
    let prod = real(&t.mul(&w)?)?;
    if prod.rank() == 0 {
        Ok(prod)
    } else {
        prod.sum_dims(&[], false)
    }
}

/// Central finite-difference Wirtinger gradcheck for a scalar real loss `f(z) -> F64 scalar`
/// where `z = complex(re, im)` with `F64` leaves `re` and `im`.
fn complex_wirtinger_gradcheck<F>(
    label: &str,
    re_vals: &[f64],
    im_vals: &[f64],
    shape: &[usize],
    eps: f64,
    tol: f64,
    f: F,
) -> FireResult<()>
where
    F: Fn(&Tensor) -> FireResult<Tensor>,
{
    let re = Tensor::from_f64(re_vals, shape, Device::Cpu)?.with_requires_grad(true);
    let im = Tensor::from_f64(im_vals, shape, Device::Cpu)?.with_requires_grad(true);
    let z = complex(&re, &im)?;
    let loss = f(&z)?;
    let grads = grad(&[&loss], &[&re, &im], None, false, false)?;
    let ga_re = grads[0].as_ref().expect("re grad").to_f64_vec()?;
    let ga_im = grads[1].as_ref().expect("im grad").to_f64_vec()?;

    let eval = |r: &[f64], i: &[f64]| -> FireResult<f64> {
        no_grad(|| {
            let tz = make_c128(r, i, shape)?;
            Ok(f(&tz)?.to_f64_vec()?[0])
        })
    };

    let mut work_r = re_vals.to_vec();
    let mut work_i = im_vals.to_vec();
    for idx in 0..re_vals.len() {
        work_r[idx] = re_vals[idx] + eps;
        let lp = eval(&work_r, &work_i)?;
        work_r[idx] = re_vals[idx] - eps;
        let lm = eval(&work_r, &work_i)?;
        work_r[idx] = re_vals[idx];
        let num_r = (lp - lm) / (2.0 * eps);
        let diff_r = (ga_re[idx] - num_r).abs();
        assert!(
            diff_r <= tol + 1e-3 * num_r.abs(),
            "{label} re[{idx}]: analytic={}, numeric={num_r}, diff={diff_r}",
            ga_re[idx]
        );

        work_i[idx] = im_vals[idx] + eps;
        let lp = eval(&work_r, &work_i)?;
        work_i[idx] = im_vals[idx] - eps;
        let lm = eval(&work_r, &work_i)?;
        work_i[idx] = im_vals[idx];
        let num_i = (lp - lm) / (2.0 * eps);
        let diff_i = (ga_im[idx] - num_i).abs();
        assert!(
            diff_i <= tol + 1e-3 * num_i.abs(),
            "{label} im[{idx}]: analytic={}, numeric={num_i}, diff={diff_i}",
            ga_im[idx]
        );
    }
    Ok(())
}

// ============================================================================
// 1. Group 19: fire::special & fire::signal::windows (F64 gradcheck + parity)
// ============================================================================

#[test]
fn comp_special_and_signal_windows_f64_gradcheck_and_parity() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = gc_cfg();

    // Positive smooth domain for entr / polygamma / multigammaln / bessel_y0 / bessel_y1.
    let x_pos = Tensor::from_f64(&[0.5, 1.3, 2.7, 4.2], &[4], cpu)?.with_requires_grad(true);
    let x_sym = Tensor::from_f64(&[-2.1, -0.4, 0.35, 2.4], &[4], cpu)?.with_requires_grad(true);
    let x_prob = Tensor::from_f64(&[0.12, 0.35, 0.68, 0.89], &[4], cpu)?.with_requires_grad(true);
    let x_mg = Tensor::from_f64(&[2.2, 3.5, 5.0], &[3], cpu)?.with_requires_grad(true);

    // Unary special ops F64 gradcheck
    gradcheck(|inp| special::entr(&inp[0]), &[&x_pos], cfg)?;
    gradcheck(|inp| special::logit(&inp[0], None), &[&x_prob], cfg)?;
    gradcheck(|inp| special::logit(&inp[0], Some(0.05)), &[&x_prob], cfg)?;
    gradcheck(|inp| special::expit(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::exp2(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::erfcx(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::ndtr(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::log_ndtr(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::sinc(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::i0(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::i0e(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::i1(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::i1e(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::bessel_j0(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::bessel_j1(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::bessel_y0(&inp[0]), &[&x_pos], cfg)?;
    gradcheck(|inp| special::bessel_y1(&inp[0]), &[&x_pos], cfg)?;
    gradcheck(|inp| special::polygamma(0, &inp[0]), &[&x_pos], cfg)?;
    gradcheck(|inp| special::polygamma(2, &inp[0]), &[&x_pos], cfg)?;
    gradcheck(|inp| special::multigammaln(&inp[0], 3), &[&x_mg], cfg)?;
    gradcheck(|inp| special::lgamma(&inp[0]), &[&x_pos], cfg)?;
    gradcheck(|inp| special::digamma(&inp[0]), &[&x_pos], cfg)?;
    gradcheck(|inp| special::erf(&inp[0]), &[&x_sym], cfg)?;
    gradcheck(|inp| special::erfc(&inp[0]), &[&x_sym], cfg)?;

    // Special values & tail stability checks
    let entr_edge =
        special::entr(&Tensor::from_f64(&[-1.0, 0.0, 0.5], &[3], cpu)?)?.to_f64_vec()?;
    assert!(entr_edge[0].is_infinite() && entr_edge[0] < 0.0);
    assert_eq!(entr_edge[1], 0.0);
    assert_close_f64("entr(0.5)", &[entr_edge[2]], &[0.5 * 2.0_f64.ln()], 1e-12);

    // sinc(0) == 1 with smooth zero derivative
    let x_zero = Tensor::from_f64(&[0.0], &[1], cpu)?.with_requires_grad(true);
    let y_sinc0 = special::sinc(&x_zero)?;
    assert_close_f64("sinc(0)", &y_sinc0.to_f64_vec()?, &[1.0], 1e-12);
    y_sinc0.sum_dims(&[], false)?.backward()?;
    assert_close_f64(
        "sinc'(0)",
        &x_zero.grad().expect("grad").to_f64_vec()?,
        &[0.0],
        1e-12,
    );

    // Extreme negative tail stability for log_ndtr(-12) and erfcx(8)
    let x_tail = Tensor::from_f64(&[-12.0, 8.0], &[2], cpu)?.with_requires_grad(true);
    let lnd = special::log_ndtr(&x_tail)?;
    let lnd_v = lnd.to_f64_vec()?;
    assert!(lnd_v.iter().all(|v| v.is_finite()));
    assert_close_f64("log_ndtr(-12)", &[lnd_v[0]], &[-75.4114579], 1e-4);
    let ex = special::erfcx(&Tensor::from_f64(&[8.0], &[1], cpu)?)?.to_f64_vec()?;
    assert_close_f64("erfcx(8)", &ex, &[0.069964], 1e-4);

    // Binary special ops: xlogy, xlog1py (including x == 0 edge), gammainc, gammaincc, zeta
    let bx = Tensor::from_f64(&[0.0, 0.5, 1.5], &[3], cpu)?.with_requires_grad(true);
    let by = Tensor::from_f64(&[1.5, 2.0, 0.5], &[3], cpu)?.with_requires_grad(true);
    let xly = special::xlogy(&bx, &by)?;
    assert_close_f64(
        "xlogy",
        &xly.to_f64_vec()?,
        &[0.0, 0.5 * 2.0_f64.ln(), 1.5 * 0.5_f64.ln()],
        1e-12,
    );
    let bx_nz = Tensor::from_f64(&[0.4, 1.2, 2.5], &[3], cpu)?.with_requires_grad(true);
    gradcheck(|inp| special::xlogy(&inp[0], &inp[1]), &[&bx_nz, &by], cfg)?;
    gradcheck(
        |inp| special::xlog1py(&inp[0], &inp[1]),
        &[&bx_nz, &by],
        cfg,
    )?;

    // gammainc + gammaincc == 1 and F64 gradcheck wrt x
    let ga = Tensor::from_f64(&[0.5, 2.0, 4.0], &[3], cpu)?;
    let gx = Tensor::from_f64(&[0.8, 1.5, 3.5], &[3], cpu)?.with_requires_grad(true);
    let gi = special::gammainc(&ga, &gx)?;
    let gic = special::gammaincc(&ga, &gx)?;
    assert_close_f64(
        "gammainc + gammaincc",
        &gi.add(&gic)?.to_f64_vec()?,
        &[1.0, 1.0, 1.0],
        1e-10,
    );
    gradcheck(|inp| special::gammainc(&ga, &inp[0]), &[&gx], cfg)?;
    gradcheck(|inp| special::gammaincc(&ga, &inp[0]), &[&gx], cfg)?;

    // gammainc / gammaincc at a == 0.0: (0, 0) -> NaN, (0, x > 0) -> 1.0 / 0.0, (a > 0, 0) -> 0.0 / 1.0
    let a0 = Tensor::from_f64(&[0.0, 0.0, 1.0], &[3], cpu)?;
    let x0_pos = Tensor::from_f64(&[0.0, 2.5, 0.0], &[3], cpu)?;
    let gi_a0 = special::gammainc(&a0, &x0_pos)?.to_f64_vec()?;
    let gic_a0 = special::gammaincc(&a0, &x0_pos)?.to_f64_vec()?;
    assert!(gi_a0[0].is_nan(), "gammainc(0, 0) must be NaN");
    assert!(gic_a0[0].is_nan(), "gammaincc(0, 0) must be NaN");
    assert_close_f64("gammainc(0, x>0) & (1, 0)", &gi_a0[1..], &[1.0, 0.0], 1e-12);
    assert_close_f64(
        "gammaincc(0, x>0) & (1, 0)",
        &gic_a0[1..],
        &[0.0, 1.0],
        1e-12,
    );

    // zeta(2, 1) == pi^2 / 6 and F64 gradcheck wrt q
    let zx = Tensor::from_f64(&[2.0, 4.0], &[2], cpu)?;
    let zq = Tensor::from_f64(&[1.0, 1.5], &[2], cpu)?.with_requires_grad(true);
    let zv = special::zeta(&zx, &Tensor::from_f64(&[1.0, 1.0], &[2], cpu)?)?.to_f64_vec()?;
    assert_close_f64(
        "zeta(2,1) & zeta(4,1)",
        &zv,
        &[PI * PI / 6.0, PI.powi(4) / 90.0],
        1e-6,
    );
    gradcheck(|inp| special::zeta(&zx, &inp[0]), &[&zq], cfg)?;

    // Orthogonal polynomials at negative degree n = -1 return 0.0 elementwise
    let neg_n = Tensor::from_i64(&[-1, -2], &[2], cpu)?;
    let px2 = Tensor::from_f64(&[-0.5, 0.7], &[2], cpu)?;
    for &pf in &[
        special::chebyshev_polynomial_t as fn(&Tensor, &Tensor) -> FireResult<Tensor>,
        special::chebyshev_polynomial_u,
        special::hermite_polynomial_h,
        special::hermite_polynomial_he,
        special::laguerre_polynomial_l,
        special::legendre_polynomial_p,
    ] {
        assert_close_f64(
            "ortho n<0",
            &pf(&px2, &neg_n)?.to_f64_vec()?,
            &[0.0, 0.0],
            1e-12,
        );
    }

    // 6 orthogonal polynomial families: analytical parity + F64 gradcheck
    let px = Tensor::from_f64(&[-0.6, 0.25, 0.8], &[3], cpu)?.with_requires_grad(true);
    let pn = Tensor::from_i64(&[2, 3, 4], &[3], cpu)?;
    gradcheck(
        |inp| special::chebyshev_polynomial_t(&inp[0], &pn),
        &[&px],
        cfg,
    )?;
    gradcheck(
        |inp| special::chebyshev_polynomial_u(&inp[0], &pn),
        &[&px],
        cfg,
    )?;
    gradcheck(
        |inp| special::hermite_polynomial_h(&inp[0], &pn),
        &[&px],
        cfg,
    )?;
    gradcheck(
        |inp| special::hermite_polynomial_he(&inp[0], &pn),
        &[&px],
        cfg,
    )?;
    gradcheck(
        |inp| special::laguerre_polynomial_l(&inp[0], &pn),
        &[&px],
        cfg,
    )?;
    gradcheck(
        |inp| special::legendre_polynomial_p(&inp[0], &pn),
        &[&px],
        cfg,
    )?;

    // Spot-check T_3(0.25) = 4x^3 - 3x = -0.6875 and P_2(-1) = 1.0
    let t_vals = special::chebyshev_polynomial_t(
        &Tensor::from_f64(&[0.25], &[1], cpu)?,
        &Tensor::from_i64(&[3], &[1], cpu)?,
    )?
    .to_f64_vec()?;
    assert_close_f64("T_3(0.25)", &t_vals, &[-0.6875], 1e-12);

    // Error contracts for special ops
    assert_eq!(
        special::multigammaln(&x_mg, 0)
            .expect_err("p=0 must fail")
            .error_code(),
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        special::logit(&x_prob, Some(-0.1))
            .expect_err("eps < 0 must fail")
            .error_code(),
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        special::logit(&x_prob, Some(0.6))
            .expect_err("eps > 0.5 must fail")
            .error_code(),
        "INVALID_ARGUMENT"
    );
    let ga_rg = ga.detach().with_requires_grad(true);
    assert_eq!(
        special::gammainc(&ga_rg, &gx)
            .expect_err("gammainc grad wrt a must fail")
            .error_code(),
        "INVALID_ARGUMENT"
    );
    let zx_rg = zx.detach().with_requires_grad(true);
    assert_eq!(
        special::zeta(&zx_rg, &zq)
            .expect_err("zeta grad must fail")
            .error_code(),
        "INVALID_ARGUMENT"
    );

    // Signal windows: kaiser, kaiser_window, gaussian, cosine, exponential
    let wk_sym = sig_win::kaiser(6, 6.0, true, DType::F64, cpu)?.to_f64_vec()?;
    let wk_per = kaiser_window(6, true, 6.0, DType::F64, cpu)?.to_f64_vec()?;
    assert_close_f64(
        "kaiser sym symmetry",
        &[wk_sym[0], wk_sym[1]],
        &[wk_sym[5], wk_sym[4]],
        1e-12,
    );
    assert_close_f64("kaiser periodic peak", &[wk_per[3]], &[1.0], 1e-12);

    let wg = sig_win::gaussian(5, 1.2, true, DType::F64, cpu)?.to_f64_vec()?;
    let expected_g: Vec<f64> = (0..5)
        .map(|n| (-0.5 * ((n as f64 - 2.0) / 1.2).powi(2)).exp())
        .collect();
    assert_close_f64("gaussian window", &wg, &expected_g, 1e-12);

    let wc = sig_win::cosine(5, false, DType::F64, cpu)?.to_f64_vec()?;
    let expected_c: Vec<f64> = (0..5)
        .map(|n| (PI * (n as f64 + 0.5) / 6.0).sin())
        .collect();
    assert_close_f64("cosine window", &wc, &expected_c, 1e-12);

    let we = sig_win::exponential(5, Some(1.5), 2.0, false, DType::F64, cpu)?.to_f64_vec()?;
    let expected_e: Vec<f64> = (0..5)
        .map(|n| (-(n as f64 - 1.5).abs() / 2.0).exp())
        .collect();
    assert_close_f64("exponential window", &we, &expected_e, 1e-12);

    // m = 0 and m = 1 edge cases
    assert_eq!(sig_win::kaiser(0, 5.0, true, DType::F32, cpu)?.dims(), &[0]);
    assert_close_f32(
        "gaussian(m=1)",
        &sig_win::gaussian(1, 1.0, true, DType::F32, cpu)?.to_f32_vec()?,
        &[1.0],
        1e-6,
    );

    // Window error contracts
    assert_eq!(
        sig_win::kaiser(5, -1.0, true, DType::F32, cpu)
            .expect_err("beta < 0")
            .error_code(),
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        sig_win::gaussian(5, 0.0, true, DType::F32, cpu)
            .expect_err("std <= 0")
            .error_code(),
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        sig_win::exponential(5, Some(1.0), 2.0, true, DType::F32, cpu)
            .expect_err("sym=true with center")
            .error_code(),
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        sig_win::exponential(5, None, -2.0, true, DType::F32, cpu)
            .expect_err("tau <= 0")
            .error_code(),
        "INVALID_ARGUMENT"
    );

    Ok(())
}

// ============================================================================
// 2. Group 20 (Part A): cdist, tensordot, einsum_path, search, histogram, grid
// ============================================================================

#[test]
fn comp_cdist_tensordot_einsum_opt_search_histogram_grid_parity() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = gc_cfg();

    // 1. cdist: p = 0, 1, 2, 3, inf + batch broadcast + F64 gradcheck + error contracts
    let x1 = det_f64(&[2, 3, 4], 1.0, 1.2).with_requires_grad(true);
    let x2 = det_f64(&[2, 2, 4], 2.0, 1.1).with_requires_grad(true);
    for p in [1.0, 2.0, 3.0] {
        gradcheck(|inp| cdist(&inp[0], &inp[1], p), &[&x1, &x2], cfg)?;
    }
    let d0 = cdist(
        &Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], cpu)?,
        &Tensor::from_f64(&[1.0, 5.0], &[1, 2], cpu)?,
        0.0,
    )?
    .to_f64_vec()?;
    assert_close_f64("cdist p=0", &d0, &[1.0, 2.0], 1e-12);
    let dinf = cdist(
        &Tensor::from_f64(&[1.0, 2.0, -3.0, 4.0], &[2, 2], cpu)?,
        &Tensor::from_f64(&[2.0, 5.0], &[1, 2], cpu)?,
        f64::INFINITY,
    )?
    .to_f64_vec()?;
    assert_close_f64("cdist p=inf", &dinf, &[3.0, 5.0], 1e-12);
    assert_eq!(
        cdist(&x1, &x2, -1.0).expect_err("neg p").error_code(),
        "INVALID_ARGUMENT"
    );

    // 2. tensordot: Count(0), Count(2), Axes([[1, 2], [0, 2]]) + F64 gradcheck
    let ta = det_f64(&[2, 3, 4], 5.0, 0.9).with_requires_grad(true);
    let tb = det_f64(&[3, 2, 4], 6.0, 0.8).with_requires_grad(true);
    gradcheck(
        |inp| {
            tensordot(
                &inp[0],
                &inp[1],
                TensordotDims::Axes(vec![1, 2], vec![0, 2]),
            )
        },
        &[&ta, &tb],
        cfg,
    )?;
    let outer_a = det_f64(&[2], 1.0, 1.0).with_requires_grad(true);
    let outer_b = det_f64(&[3], 2.0, 1.0).with_requires_grad(true);
    let outer = tensordot(&outer_a, &outer_b, TensordotDims::Count(0))?;
    assert_eq!(outer.dims(), &[2, 3]);
    gradcheck(
        |inp| tensordot(&inp[0], &inp[1], TensordotDims::Count(0)),
        &[&outer_a, &outer_b],
        cfg,
    )?;

    // 3. einsum_path FLOP reduction on 3-operand & 4-operand chains + einsum F64 gradcheck
    let e1 = det_f64(&[4, 20], 7.0, 0.6).with_requires_grad(true);
    let e2 = det_f64(&[20, 3], 8.0, 0.6).with_requires_grad(true);
    let e3 = det_f64(&[3, 15], 9.0, 0.6).with_requires_grad(true);
    let path3 = Tensor::einsum_path("ij,jk,kl->il", &[&e1, &e2, &e3])?;
    assert!(
        path3.optimized_flops < path3.naive_flops,
        "3-operand einsum_path must strictly reduce FLOPs: opt={} vs naive={}",
        path3.optimized_flops,
        path3.naive_flops
    );
    let out3 = Tensor::einsum("ij,jk,kl->il", &[&e1, &e2, &e3])?;
    let ref3 = e1.matmul(&e2)?.matmul(&e3)?;
    assert_close_f64(
        "einsum 3-chain",
        &out3.to_f64_vec()?,
        &ref3.to_f64_vec()?,
        1e-11,
    );

    // 4-operand chain FLOP reduction
    let c1 = det_f64(&[3, 16], 10.0, 0.5).with_requires_grad(true);
    let c2 = det_f64(&[16, 4], 11.0, 0.5).with_requires_grad(true);
    let c3 = det_f64(&[4, 12], 12.0, 0.5).with_requires_grad(true);
    let c4 = det_f64(&[12, 2], 13.0, 0.5).with_requires_grad(true);
    let path4 = Tensor::einsum_path("ij,jk,kl,lm->im", &[&c1, &c2, &c3, &c4])?;
    assert!(
        path4.optimized_flops < path4.naive_flops,
        "4-operand einsum_path must strictly reduce FLOPs: opt={} vs naive={}",
        path4.optimized_flops,
        path4.naive_flops
    );
    let out4 = Tensor::einsum("ij,jk,kl,lm->im", &[&c1, &c2, &c3, &c4])?;
    let ref4 = c1.matmul(&c2)?.matmul(&c3)?.matmul(&c4)?;
    assert_close_f64(
        "einsum 4-chain",
        &out4.to_f64_vec()?,
        &ref4.to_f64_vec()?,
        1e-11,
    );

    // Small 3-operand F64 gradcheck
    let g1 = det_f64(&[2, 3], 14.0, 0.7).with_requires_grad(true);
    let g2 = det_f64(&[3, 4], 15.0, 0.7).with_requires_grad(true);
    let g3 = det_f64(&[4, 2], 16.0, 0.7).with_requires_grad(true);
    gradcheck(
        |inp| Tensor::einsum("ij,jk,kl->il", &[&inp[0], &inp[1], &inp[2]]),
        &[&g1, &g2, &g3],
        cfg,
    )?;

    // 4. searchsorted & bucketize
    let seq_2d = Tensor::from_f32(&[1.0, 3.0, 3.0, 7.0, -2.0, 0.0, 4.0, 9.0], &[2, 4], cpu)?;
    let vals_2d = Tensor::from_f32(&[0.5, 3.0, 8.0, -3.0, 0.0, 5.0], &[2, 3], cpu)?;
    let ss_right = searchsorted(&seq_2d, &vals_2d, false, true)?;
    assert_eq!(ss_right.dtype(), DType::I64);
    assert_eq!(ss_right.to_i64_vec()?, vec![0, 3, 4, 0, 2, 3]);
    let ss_left = searchsorted(&seq_2d, &vals_2d, true, false)?;
    assert_eq!(ss_left.dtype(), DType::I32);
    assert_eq!(ss_left.to_i32_vec()?, vec![0, 1, 4, 0, 1, 3]);

    let bounds = Tensor::from_f32(&[1.0, 3.0, 5.0, 7.0], &[4], cpu)?;
    let bvals = Tensor::from_f32(&[0.0, 1.0, 3.0, 4.5, 7.0, 9.0], &[2, 3], cpu)?;
    let b_out = bucketize(&bvals, &bounds, true, false)?;
    assert_eq!(b_out.dtype(), DType::I32);
    assert_eq!(b_out.to_i32_vec()?, vec![0, 0, 1, 2, 3, 4]);
    assert_eq!(
        bucketize(&vals_2d, &seq_2d, false, false)
            .expect_err("2D bucketize boundaries must fail")
            .error_code(),
        "SHAPE_MISMATCH"
    );

    // 5. histc & histogram (count, density, explicit edges, weights)
    let hx = Tensor::from_f32(&[0.0, 1.0, 1.5, 2.0, 3.5, 4.0], &[6], cpu)?;
    let hc = histc(&hx, 4, 0.0, 4.0)?;
    assert_close_f32("histc", &hc.to_f32_vec()?, &[1.0, 2.0, 1.0, 2.0], 1e-6);
    assert_eq!(
        histc(&hx, 0, 0.0, 4.0)
            .expect_err("zero bins must fail")
            .error_code(),
        "INVALID_ARGUMENT"
    );

    let hx2 = Tensor::from_f32(&[0.2, 1.2, 1.8, 2.5, 4.0], &[5], cpu)?;
    let (h_dens, edges) = histogram(&hx2, HistogramBins::Count(4), Some((0.0, 4.0)), None, true)?;
    assert_close_f32(
        "histogram density",
        &h_dens.to_f32_vec()?,
        &[0.2, 0.4, 0.2, 0.2],
        1e-5,
    );
    assert_close_f32(
        "histogram edges",
        &edges.to_f32_vec()?,
        &[0.0, 1.0, 2.0, 3.0, 4.0],
        1e-6,
    );

    let custom_edges = Tensor::from_f32(&[0.0, 1.5, 3.0, 5.0], &[4], cpu)?;
    let weights = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], cpu)?;
    let (h_w, _) = histogram(
        &hx2,
        HistogramBins::Edges(&custom_edges),
        None,
        Some(&weights),
        false,
    )?;
    assert_close_f32(
        "histogram weighted",
        &h_w.to_f32_vec()?,
        &[3.0, 7.0, 5.0],
        1e-5,
    );

    // 6. isin
    let elems = Tensor::from_i32(&[1, 2, 3, 4, 5, 6], &[2, 3], cpu)?;
    let test_e = Tensor::from_i32(&[2, 4, 6], &[3], cpu)?;
    assert_eq!(
        isin(&elems, &test_e, false, false)?.to_bool_vec()?,
        vec![false, true, false, true, false, true]
    );
    assert_eq!(
        isin(&elems, &test_e, true, true)?.to_bool_vec()?,
        vec![true, false, true, false, true, false]
    );

    // 7. meshgrid, cartesian_prod, block_diag, vander (+ F64 gradcheck)
    let m1 = Tensor::from_f32(&[1.0, 2.0], &[2], cpu)?;
    let m2 = Tensor::from_f32(&[10.0, 20.0, 30.0], &[3], cpu)?;
    let mg_xy = meshgrid(&[&m1, &m2], MeshgridIndexing::Xy)?;
    assert_eq!(mg_xy[0].dims(), &[3, 2]);
    assert_close_f32(
        "meshgrid xy[0]",
        &mg_xy[0].to_f32_vec()?,
        &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
        1e-6,
    );
    assert_close_f32(
        "meshgrid xy[1]",
        &mg_xy[1].to_f32_vec()?,
        &[10.0, 10.0, 20.0, 20.0, 30.0, 30.0],
        1e-6,
    );
    let mg_ij = meshgrid(&[&m1, &m2], MeshgridIndexing::Ij)?;
    assert_eq!(mg_ij[0].dims(), &[2, 3]);
    let s0 = Tensor::from_f32(&[5.0], &[], cpu)?;
    let mg_0d = meshgrid(&[&s0, &m2], MeshgridIndexing::Ij)?;
    assert_eq!(mg_0d[0].dims(), &[1, 3]);
    assert_eq!(mg_0d[1].dims(), &[1, 3]);

    let cp = cartesian_prod(&[&m1, &m2])?;
    assert_eq!(cp.dims(), &[6, 2]);
    assert_close_f32(
        "cartesian_prod",
        &cp.to_f32_vec()?,
        &[
            1.0, 10.0, 1.0, 20.0, 1.0, 30.0, 2.0, 10.0, 2.0, 20.0, 2.0, 30.0,
        ],
        1e-6,
    );

    let bd_empty = block_diag(&[])?;
    assert_eq!(bd_empty.dims(), &[1, 0]);
    let bd1 = Tensor::from_f64(&[1.0, 2.0], &[1, 2], cpu)?.with_requires_grad(true);
    let bd2 = Tensor::from_f64(&[3.0, 4.0, 5.0, 6.0], &[2, 2], cpu)?.with_requires_grad(true);
    let bd = block_diag(&[&bd1, &bd2])?;
    assert_eq!(bd.dims(), &[3, 4]);
    assert_close_f64(
        "block_diag",
        &bd.to_f64_vec()?,
        &[1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 5.0, 6.0],
        1e-12,
    );
    gradcheck(|inp| block_diag(&[&inp[0], &inp[1]]), &[&bd1, &bd2], cfg)?;

    let vx = Tensor::from_f64(&[1.0, 2.0, -1.5], &[3], cpu)?.with_requires_grad(true);
    let v_inc = vander(&vx, Some(4), true)?;
    assert_eq!(v_inc.dims(), &[3, 4]);
    assert_close_f64(
        "vander increasing",
        &v_inc.to_f64_vec()?,
        &[
            1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 8.0, 1.0, -1.5, 2.25, -3.375,
        ],
        1e-12,
    );
    gradcheck(|inp| vander(&inp[0], Some(4), true), &[&vx], cfg)?;
    gradcheck(|inp| vander(&inp[0], Some(3), false), &[&vx], cfg)?;
    let v_i32 = vander(&Tensor::from_i32(&[2, 3], &[2], cpu)?, Some(3), true)?;
    assert_eq!(v_i32.dtype(), DType::I64);
    assert_eq!(v_i32.to_i64_vec()?, vec![1, 2, 4, 1, 3, 9]);
    let v_bool = vander(
        &Tensor::from_bool(&[false, true], &[2], cpu)?,
        Some(2),
        true,
    )?;
    assert_eq!(v_bool.dtype(), DType::I64);
    assert_eq!(v_bool.to_i64_vec()?, vec![1, 0, 1, 1]);

    Ok(())
}

// ============================================================================
// 3. Group 20 (Part B): Scan, Calculus, Float Manip, GCD/LCM, Bitwise & Layout
// ============================================================================

#[test]
fn comp_scan_calculus_float_manip_gcd_bitwise_layout_parity() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = gc_cfg();

    // 1. cummax & cummin: tie-breaking indices + NaN propagation + F64 gradcheck
    let ties = Tensor::from_f32(&[1.0, 3.0, 2.0, 3.0, 5.0], &[5], cpu)?.with_requires_grad(true);
    let (cm_vals, cm_idx) = cummax(&ties, 0)?;
    assert_close_f32(
        "cummax ties vals",
        &cm_vals.to_f32_vec()?,
        &[1.0, 3.0, 3.0, 3.0, 5.0],
        1e-6,
    );
    assert_eq!(cm_idx.to_i64_vec()?, vec![0, 1, 1, 3, 4]);
    cm_vals.sum_dims(&[], false)?.backward()?;
    assert_close_f32(
        "cummax ties grad",
        &ties.grad().expect("grad").to_f32_vec()?,
        &[1.0, 2.0, 0.0, 1.0, 1.0],
        1e-6,
    );

    let ties_min =
        Tensor::from_f32(&[5.0, 2.0, 3.0, 2.0, 1.0], &[5], cpu)?.with_requires_grad(true);
    let (cn_vals, cn_idx) = cummin(&ties_min, 0)?;
    assert_close_f32(
        "cummin ties vals",
        &cn_vals.to_f32_vec()?,
        &[5.0, 2.0, 2.0, 2.0, 1.0],
        1e-6,
    );
    assert_eq!(cn_idx.to_i64_vec()?, vec![0, 1, 1, 3, 4]);

    // NaN propagation in cummax & cummin
    let nan_in = Tensor::from_f32(&[1.0, f32::NAN, 5.0, -2.0], &[4], cpu)?;
    let (nan_max, nan_max_idx) = cummax(&nan_in, 0)?;
    let nmv = nan_max.to_f32_vec()?;
    assert_eq!(nmv[0], 1.0);
    assert!(nmv[1].is_nan() && nmv[2].is_nan() && nmv[3].is_nan());
    assert_eq!(nan_max_idx.to_i64_vec()?, vec![0, 1, 1, 1]);
    let (nan_min, nan_min_idx) = cummin(&nan_in, 0)?;
    let nnv = nan_min.to_f32_vec()?;
    assert_eq!(nnv[0], 1.0);
    assert!(nnv[1].is_nan() && nnv[2].is_nan() && nnv[3].is_nan());
    assert_eq!(nan_min_idx.to_i64_vec()?, vec![0, 1, 1, 1]);

    // Distinct F64 gradcheck for cummax / cummin
    let distinct =
        Tensor::from_f64(&[1.0, 4.2, 2.5, 5.8, 3.1], &[5], cpu)?.with_requires_grad(true);
    gradcheck(|inp| Ok(cummax(&inp[0], 0)?.0), &[&distinct], cfg)?;
    gradcheck(|inp| Ok(cummin(&inp[0], 0)?.0), &[&distinct], cfg)?;

    // 2. logcumsumexp stability & F64 gradcheck
    let lce_in = det_f64(&[2, 4], 11.0, 2.0).with_requires_grad(true);
    gradcheck(|inp| logcumsumexp(&inp[0], 1), &[&lce_in], cfg)?;
    let big = Tensor::from_f64(&[100.0, 100.0, 100.0], &[3], cpu)?;
    let big_lce = logcumsumexp(&big, 0)?.to_f64_vec()?;
    assert_close_f64(
        "logcumsumexp large shift",
        &big_lce,
        &[100.0, 100.0 + 2.0_f64.ln(), 100.0 + 3.0_f64.ln()],
        1e-10,
    );

    // 3. diff (n=2, prepend & append) + trapezoid & cumulative_trapezoid F64 gradcheck
    let dx_in = det_f64(&[2, 5], 12.0, 1.5).with_requires_grad(true);
    let prep = Tensor::from_f64(&[0.5, -0.5], &[2, 1], cpu)?;
    let app = Tensor::from_f64(&[0.25, 0.75], &[2, 1], cpu)?;
    gradcheck(
        |inp| diff(&inp[0], 2, 1, Some(&prep), Some(&app)),
        &[&dx_in],
        cfg,
    )?;
    // Exact I64 integer diff above 2^53 (no float-cast rounding)
    let big_i64 = Tensor::from_i64(&[(1_i64 << 54) + 1, (1_i64 << 54) + 3], &[2], cpu)?;
    assert_eq!(diff(&big_i64, 1, 0, None, None)?.to_i64_vec()?, vec![2]);

    let ty = det_f64(&[2, 4], 13.0, 1.2).with_requires_grad(true);
    let tx = Tensor::from_f64(&[0.0, 0.5, 1.5, 3.0], &[4], cpu)?.with_requires_grad(true);
    gradcheck(
        |inp| trapezoid(&inp[0], Some(&inp[1]), 1.0, 1),
        &[&ty, &tx],
        cfg,
    )?;
    gradcheck(
        |inp| cumulative_trapezoid(&inp[0], Some(&inp[1]), 1.0, 1),
        &[&ty, &tx],
        cfg,
    )?;
    gradcheck(
        |inp| cumulative_trapezoid(&inp[0], None, 0.5, 1),
        &[&ty],
        cfg,
    )?;

    // 4. Float manipulation: hypot (including (0, 0) NaN grad parity), copysign, nextafter,
    //    heaviside, frexp (I32 exp), ldexp
    let ha = Tensor::from_f64(&[3.0, -5.0, 0.6], &[3], cpu)?.with_requires_grad(true);
    let hb = Tensor::from_f64(&[4.0, 12.0, 0.8], &[3], cpu)?.with_requires_grad(true);
    assert_close_f64(
        "hypot",
        &hypot(&ha, &hb)?.to_f64_vec()?,
        &[5.0, 13.0, 1.0],
        1e-12,
    );
    gradcheck(|inp| hypot(&inp[0], &inp[1]), &[&ha, &hb], cfg)?;

    // PyTorch 2.14.1 hypot(0, 0) backward yields NaN for both inputs
    let z0 = Tensor::from_f64(&[0.0], &[1], cpu)?.with_requires_grad(true);
    let z1 = Tensor::from_f64(&[0.0], &[1], cpu)?.with_requires_grad(true);
    hypot(&z0, &z1)?.sum_dims(&[], false)?.backward()?;
    assert!(
        z0.grad().expect("ga").to_f64_vec()?[0].is_nan(),
        "hypot(0, 0) grad_a must be NaN matching PyTorch"
    );
    assert!(
        z1.grad().expect("gb").to_f64_vec()?[0].is_nan(),
        "hypot(0, 0) grad_b must be NaN matching PyTorch"
    );

    let ca = Tensor::from_f64(&[1.5, -2.5, 3.0], &[3], cpu)?.with_requires_grad(true);
    let cb = Tensor::from_f64(&[-1.0, 1.0, 2.0], &[3], cpu)?.with_requires_grad(true);
    assert_close_f64(
        "copysign",
        &copysign(&ca, &cb)?.to_f64_vec()?,
        &[-1.5, 2.5, 3.0],
        1e-12,
    );
    gradcheck(|inp| copysign(&inp[0], &inp[1]), &[&ca, &cb], cfg)?;
    // copysign backward at a = ±0.0 must be 0.0 (not NaN)
    let cs_z_a = Tensor::from_f64(&[0.0, -0.0], &[2], cpu)?.with_requires_grad(true);
    let cs_z_b = Tensor::from_f64(&[-1.0, 1.0], &[2], cpu)?;
    copysign(&cs_z_a, &cs_z_b)?
        .sum_dims(&[], false)?
        .backward()?;
    assert_close_f64(
        "copysign grad at ±0.0",
        &cs_z_a.grad().expect("ga").to_f64_vec()?,
        &[0.0, 0.0],
        1e-12,
    );

    let na = Tensor::from_f32(&[1.0, -1.0, 0.0], &[3], cpu)?;
    let nb = Tensor::from_f32(&[2.0, -2.0, 1.0], &[3], cpu)?;
    let n_out = nextafter(&na, &nb)?.to_f32_vec()?;
    assert_eq!(n_out[0], 1.0_f32.next_up());
    assert_eq!(n_out[1], (-1.0_f32).next_down());
    assert_eq!(n_out[2], f32::from_bits(1));

    let hv = heaviside(
        &Tensor::from_f32(&[-1.5, 0.0, 0.0, 2.5], &[4], cpu)?,
        &Tensor::from_f32(&[0.25, 0.5, 0.75, 0.9], &[4], cpu)?,
    )?
    .to_f32_vec()?;
    assert_close_f32("heaviside", &hv, &[0.0, 0.5, 0.75, 1.0], 1e-6);

    let fx = Tensor::from_f32(&[0.0, -0.75, 6.0, 12.5], &[4], cpu)?;
    let (mant, exp) = frexp(&fx)?;
    assert_eq!(exp.dtype(), DType::I32, "frexp exponent must be DType::I32");
    assert_close_f32(
        "frexp mantissa",
        &mant.to_f32_vec()?,
        &[0.0, -0.75, 0.75, 0.78125],
        1e-6,
    );
    assert_eq!(exp.to_i32_vec()?, vec![0, 0, 3, 4]);

    let la = Tensor::from_f64(&[0.5, -0.75, 1.25], &[3], cpu)?.with_requires_grad(true);
    let lb = Tensor::from_i32(&[3, 2, -1], &[3], cpu)?;
    assert_close_f64(
        "ldexp",
        &ldexp(&la, &lb)?.to_f64_vec()?,
        &[4.0, -3.0, 0.625],
        1e-12,
    );
    gradcheck(|inp| ldexp(&inp[0], &lb), &[&la], cfg)?;

    // 5. gcd, lcm & bitwise ops (signed arithmetic vs unsigned logical right shift, Bool bitwise_not)
    let ia = Tensor::from_i32(&[-12, 0, 18, 35], &[4], cpu)?;
    let ib = Tensor::from_i32(&[18, 0, -24, 14], &[4], cpu)?;
    assert_eq!(gcd(&ia, &ib)?.to_i32_vec()?, vec![6, 0, 6, 7]);
    assert_eq!(
        lcm(
            &Tensor::from_i32(&[-6, 0, 4, 15], &[4], cpu)?,
            &Tensor::from_i32(&[9, 5, -6, 20], &[4], cpu)?
        )?
        .to_i32_vec()?,
        vec![18, 0, 12, 60]
    );

    // Signed I8 arithmetic shift vs unsigned U8 logical shift
    let s_i8 = Tensor::from_i8(&[-8, -3, 16], &[3], cpu)?;
    let sh_i8 = Tensor::from_i8(&[1, 1, 2], &[3], cpu)?;
    assert_eq!(
        bitwise_right_shift(&s_i8, &sh_i8)?.to_i8_vec()?,
        vec![-4, -2, 4]
    );
    let u_u8 = Tensor::from_bytes(&[248u8, 253u8, 16u8], &[3], DType::U8, cpu)?;
    let sh_u8 = Tensor::from_bytes(&[1u8, 1u8, 2u8], &[3], DType::U8, cpu)?;
    assert_eq!(
        bitwise_right_shift(&u_u8, &sh_u8)?.to_bytes()?,
        vec![124u8, 126u8, 4u8]
    );
    assert_eq!(
        bitwise_left_shift(
            &Tensor::from_i32(&[1, 3], &[2], cpu)?,
            &Tensor::from_i32(&[2, 1], &[2], cpu)?
        )?
        .to_i32_vec()?,
        vec![4, 6]
    );
    assert_eq!(
        bitwise_and(
            &Tensor::from_i32(&[6, 5], &[2], cpu)?,
            &Tensor::from_i32(&[3, 1], &[2], cpu)?
        )?
        .to_i32_vec()?,
        vec![2, 1]
    );
    assert_eq!(
        bitwise_or(
            &Tensor::from_i32(&[6, 4], &[2], cpu)?,
            &Tensor::from_i32(&[1, 2], &[2], cpu)?
        )?
        .to_i32_vec()?,
        vec![7, 6]
    );
    assert_eq!(
        bitwise_xor(
            &Tensor::from_i32(&[6, 5], &[2], cpu)?,
            &Tensor::from_i32(&[3, 5], &[2], cpu)?
        )?
        .to_i32_vec()?,
        vec![5, 0]
    );
    assert_eq!(
        bitwise_not(&Tensor::from_i32(&[0, -1, 5], &[3], cpu)?)?.to_i32_vec()?,
        vec![-1, 0, -6]
    );
    // Scalar bitwise helpers
    let s_base = Tensor::from_i32(&[12, -8], &[2], cpu)?;
    assert_eq!(bitwise_and_scalar(&s_base, 10)?.to_i32_vec()?, vec![8, 8]);
    assert_eq!(bitwise_or_scalar(&s_base, 1)?.to_i32_vec()?, vec![13, -7]);
    assert_eq!(bitwise_xor_scalar(&s_base, 3)?.to_i32_vec()?, vec![15, -5]);
    assert_eq!(
        bitwise_left_shift_scalar(&s_base, 1)?.to_i32_vec()?,
        vec![24, -16]
    );
    assert_eq!(
        bitwise_right_shift_scalar(&s_base, 1)?.to_i32_vec()?,
        vec![6, -4]
    );

    // Bool bitwise_not + logical bitwise ops
    let b1 = Tensor::from_bool(&[true, false, true, false], &[4], cpu)?;
    let b2 = Tensor::from_bool(&[true, true, false, false], &[4], cpu)?;
    assert_eq!(
        bitwise_not(&b1)?.to_bool_vec()?,
        vec![false, true, false, true]
    );
    assert_eq!(
        bitwise_and(&b1, &b2)?.to_bool_vec()?,
        vec![true, false, false, false]
    );
    assert_eq!(
        bitwise_or(&b1, &b2)?.to_bool_vec()?,
        vec![true, true, true, false]
    );
    assert_eq!(
        bitwise_xor(&b1, &b2)?.to_bool_vec()?,
        vec![false, true, true, false]
    );

    // 6. Layout helpers: hstack, vstack, dstack, column_stack, tensor_split, rot90, broadcast_tensors
    let l1 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], cpu)?;
    let l2 = Tensor::from_f32(&[4.0, 5.0, 6.0], &[3], cpu)?;
    assert_eq!(hstack(&[&l1, &l2])?.dims(), &[6]);
    assert_eq!(vstack(&[&l1, &l2])?.dims(), &[2, 3]);
    let ds = dstack(&[&l1, &l2])?;
    assert_eq!(ds.dims(), &[1, 3, 2]);
    assert_close_f32(
        "dstack",
        &ds.to_f32_vec()?,
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        1e-6,
    );
    assert_eq!(column_stack(&[&l1, &l2])?.dims(), &[3, 2]);

    let ts_in = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[7], cpu)?;
    let splits = tensor_split(&ts_in, TensorSplitSpec::Sections(3), 0)?;
    assert_eq!(
        splits.iter().map(Tensor::dims).collect::<Vec<_>>(),
        vec![&[3][..], &[2][..], &[2][..]]
    );
    let splits_idx = tensor_split(&ts_in, TensorSplitSpec::Indices(&[2, -2]), 0)?;
    assert_eq!(
        splits_idx.iter().map(Tensor::dims).collect::<Vec<_>>(),
        vec![&[2][..], &[3][..], &[2][..]]
    );

    let r_in = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], cpu)?;
    let r_out = rot90(&r_in, -1, [0, 1])?;
    assert_eq!(r_out.dims(), &[3, 2]);
    assert_close_f32(
        "rot90 k=-1",
        &r_out.to_f32_vec()?,
        &[4.0, 1.0, 5.0, 2.0, 6.0, 3.0],
        1e-6,
    );
    assert_eq!(
        rot90(&r_in, 1, [0, 0])
            .expect_err("same dims must fail")
            .error_code(),
        "INVALID_ARGUMENT"
    );

    let bt = broadcast_tensors(&[
        &Tensor::from_f32(&[1.0, 2.0], &[2, 1], cpu)?,
        &Tensor::from_f32(&[10.0, 20.0, 30.0], &[1, 3], cpu)?,
    ])?;
    assert_eq!(bt[0].dims(), &[2, 3]);
    assert_eq!(bt[1].dims(), &[2, 3]);

    Ok(())
}

// ============================================================================
// 4. Group 21 (Part A): Complex linalg & Non-symmetric eig / eigvals + Gradcheck
// ============================================================================

#[test]
fn comp_complex_linalg_and_nonsymmetric_eig_parity_and_gradcheck() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = gc_cfg();

    // 1. Real non-symmetric eig & eigvals (F64 -> Complex128) + real-projected F64 gradcheck
    let a_real = Tensor::from_f64(
        &[0.0, -1.0, 0.5, 1.0, 0.0, -0.3, 0.2, 0.4, 2.0],
        &[3, 3],
        cpu,
    )?
    .with_requires_grad(true);
    let (w_real, v_real) = eig(&a_real)?;
    assert_eq!(w_real.dtype(), DType::Complex128);
    assert_eq!(v_real.dtype(), DType::Complex128);
    let residual_real = complex_max_abs(
        &real_to_complex(&a_real)?
            .matmul(&v_real)?
            .sub(&v_real.mul(&w_real.unsqueeze(-2)?)?)?,
    )?;
    assert!(residual_real < 1e-10, "real eig residual={residual_real}");
    let w_only = eigvals(&a_real)?;
    assert_close_f64(
        "real eigvals re",
        &real(&w_only)?.to_f64_vec()?,
        &real(&w_real)?.to_f64_vec()?,
        1e-10,
    );
    gradcheck(
        |inp| {
            let w = eigvals(&inp[0])?;
            real(&w)?.square()?.sum_dims(&[], false)
        },
        &[&a_real],
        cfg,
    )?;

    // 2. Complex eig & eigvals (Complex128) + Wirtinger gradcheck
    let eig_re = [1.0, 2.0, -1.0, 3.0];
    let eig_im = [0.5, -1.0, 0.25, -0.5];
    let a_eig = make_c128(&eig_re, &eig_im, &[2, 2])?;
    let (wc, vc) = eig(&a_eig)?;
    let res_c = complex_max_abs(&a_eig.matmul(&vc)?.sub(&vc.mul(&wc.unsqueeze(-2)?)?)?)?;
    assert!(res_c < 1e-10, "complex eig residual={res_c}");
    complex_wirtinger_gradcheck(
        "complex_eigvals",
        &eig_re,
        &eig_im,
        &[2, 2],
        1e-6,
        1e-4,
        |z| {
            let w = eigvals(z)?;
            real(&w)?
                .square()?
                .add(&imag(&w)?.square()?)?
                .sum_dims(&[], false)
        },
    )?;

    // 3. Complex matmul (Complex64 + Complex128 Wirtinger gradcheck)
    let m_a = make_c64(&[1.0, 2.0, 3.0, 4.0], &[0.5, -0.5, 1.0, -1.0], &[2, 2])?;
    let m_b = make_c64(&[2.0, -1.0, 0.5, 1.5], &[-0.5, 1.0, 0.25, 0.75], &[2, 2])?;
    let m_out = m_a.matmul(&m_b)?;
    assert_close_f32(
        "c64 matmul re",
        &real(&m_out)?.to_f32_vec()?,
        &[3.375, 1.875, 8.75, 2.75],
        1e-5,
    );
    assert_close_f32(
        "c64 matmul im",
        &imag(&m_out)?.to_f32_vec()?,
        &[0.75, 1.25, 1.0, 3.5],
        1e-5,
    );

    let b_fixed = make_c128(&[2.0, -1.0, 0.5, 1.5], &[-0.5, 1.0, 0.25, 0.75], &[2, 2])?;
    complex_wirtinger_gradcheck(
        "complex_matmul",
        &[1.0, 2.0, 3.0, 4.0],
        &[0.5, -0.5, 1.0, -1.0],
        &[2, 2],
        1e-6,
        1e-4,
        |z| weighted_complex_loss_c128(&z.matmul(&b_fixed)?),
    )?;

    // 4. Complex cholesky (Hermitian positive-definite: L @ L^H == A) + Wirtinger gradcheck
    let hpd_re = [4.0, 1.0, 1.0, 5.0];
    let hpd_im = [0.0, -1.0, 1.0, 0.0];
    let a_hpd = make_c128(&hpd_re, &hpd_im, &[2, 2])?;
    let chol_l = a_hpd.cholesky(false)?;
    let chol_u = a_hpd.cholesky(true)?;
    assert!(
        complex_max_abs(
            &chol_l
                .matmul(&chol_l.conj()?.transpose(-2, -1)?)?
                .sub(&a_hpd)?
        )? < 1e-10
    );
    assert!(
        complex_max_abs(
            &chol_u
                .conj()?
                .transpose(-2, -1)?
                .matmul(&chol_u)?
                .sub(&a_hpd)?
        )? < 1e-10
    );
    // Use symmetrized z_hpd = z @ z^H + 2*I inside gradcheck so perturbations stay strictly HPD.
    let eye2 = complex_eye(2, DType::Complex128, cpu)?;
    let two_eye = eye2.mul(&Tensor::full_with_dtype(&[1], 2.0, DType::F64, cpu)?)?;
    complex_wirtinger_gradcheck(
        "complex_cholesky",
        &eig_re,
        &eig_im,
        &[2, 2],
        1e-6,
        1e-4,
        |z| {
            let hpd = z.matmul(&z.conj()?.transpose(-2, -1)?)?.add(&two_eye)?;
            weighted_complex_loss_c128(&hpd.cholesky(false)?)
        },
    )?;

    // 5. Complex lu, lu_factor, lu_solve, solve, solve_triangular + Wirtinger gradcheck
    let s_re = [3.0, 1.0, -1.0, 2.0];
    let s_im = [1.0, -0.5, 0.5, 1.0];
    let a_sol = make_c128(&s_re, &s_im, &[2, 2])?;
    let b_rhs = make_c128(&[1.0, 2.0], &[-1.0, 0.5], &[2, 1])?;

    let (p_lu, l_lu, u_lu) = a_sol.lu()?;
    assert!(complex_max_abs(&p_lu.matmul(&l_lu)?.matmul(&u_lu)?.sub(&a_sol)?)? < 1e-10);
    let (lu_pack, pivots) = a_sol.lu_factor()?;
    let x_lus = lu_solve(&lu_pack, &pivots, &b_rhs, true, false)?;
    let x_sol = a_sol.solve(&b_rhs)?;
    assert!(complex_max_abs(&a_sol.matmul(&x_sol)?.sub(&b_rhs)?)? < 1e-10);
    assert!(complex_max_abs(&x_lus.sub(&x_sol)?)? < 1e-10);
    let x_tri = chol_l.solve_triangular(&b_rhs, false, true, false)?;
    assert!(complex_max_abs(&chol_l.matmul(&x_tri)?.sub(&b_rhs)?)? < 1e-10);

    complex_wirtinger_gradcheck("complex_solve", &s_re, &s_im, &[2, 2], 1e-6, 1e-4, |z| {
        weighted_complex_loss_c128(&z.solve(&b_rhs)?)
    })?;

    // 6. Complex inv, inv_ex, det, slogdet + Wirtinger gradcheck
    let a_inv = a_sol.inv()?;
    assert!(complex_max_abs(&a_sol.matmul(&a_inv)?.sub(&eye2)?)? < 1e-10);
    let (a_inv_ex, info) = a_sol.inv_ex()?;
    assert_eq!(info.to_i32_vec()?, vec![0]);
    assert!(complex_max_abs(&a_inv_ex.sub(&a_inv)?)? < 1e-10);

    let d = a_sol.det()?;
    let (sign, logabs) = a_sol.slogdet()?;
    let d_rec = sign.mul(&logabs.exp()?)?;
    assert!(complex_max_abs(&d_rec.sub(&d)?)? < 1e-10);
    assert_close_f64("slogdet |sign|", &sign.abs()?.to_f64_vec()?, &[1.0], 1e-10);

    complex_wirtinger_gradcheck("complex_inv", &s_re, &s_im, &[2, 2], 1e-6, 1e-4, |z| {
        weighted_complex_loss_c128(&z.inv()?)
    })?;
    complex_wirtinger_gradcheck("complex_det", &s_re, &s_im, &[2, 2], 1e-6, 1e-4, |z| {
        weighted_complex_loss_c128(&z.det()?)
    })?;

    // 7. Complex qr, svd, svdvals, pinv, matrix_norm, cond, lstsq + Wirtinger gradcheck
    let rect_re = [1.0, 2.0, -1.0, 0.5, 2.0, -1.5];
    let rect_im = [0.5, -0.5, 1.0, 0.25, -0.75, 1.25];
    let a_rect = make_c128(&rect_re, &rect_im, &[3, 2])?;
    let (q, r) = a_rect.qr(QrMode::Reduced)?;
    assert!(complex_max_abs(&q.matmul(&r)?.sub(&a_rect)?)? < 1e-10);
    assert!(complex_max_abs(&q.conj()?.transpose(-2, -1)?.matmul(&q)?.sub(&eye2)?)? < 1e-10);
    let r_diag = r.diagonal(0, -2, -1)?;
    let r_diag_re = real(&r_diag)?.to_f64_vec()?;
    let r_diag_im = imag(&r_diag)?.to_f64_vec()?;
    assert!(r_diag_re.iter().all(|&v| v >= 0.0));
    assert_close_f64(
        "complex qr Im(diag(R)) == 0",
        &r_diag_im,
        &[0.0, 0.0],
        1e-12,
    );
    // Wirtinger gradcheck for complex QR on tall [3, 2] and wide [2, 3] matrices
    complex_wirtinger_gradcheck(
        "complex_qr_tall",
        &rect_re,
        &rect_im,
        &[3, 2],
        1e-6,
        1e-4,
        |z| {
            let (qz, rz) = z.qr(QrMode::Reduced)?;
            weighted_complex_loss_c128(&qz)?.add(&weighted_complex_loss_c128(&rz)?)
        },
    )?;
    complex_wirtinger_gradcheck(
        "complex_qr_wide",
        &rect_re,
        &rect_im,
        &[2, 3],
        1e-6,
        1e-4,
        |z| {
            let (qz, rz) = z.qr(QrMode::Reduced)?;
            weighted_complex_loss_c128(&qz)?.add(&weighted_complex_loss_c128(&rz)?)
        },
    )?;

    let (u, s, vh) = a_rect.svd(false)?;
    let s_only = a_rect.svdvals()?;
    assert_close_f64(
        "complex svdvals",
        &s_only.to_f64_vec()?,
        &s.to_f64_vec()?,
        1e-10,
    );
    let rec_svd = u.mul(&real_to_complex(&s)?.unsqueeze(-2)?)?.matmul(&vh)?;
    assert!(complex_max_abs(&rec_svd.sub(&a_rect)?)? < 1e-10);

    let pinv_rect = a_rect.pinv(None, None, None)?;
    assert!(complex_max_abs(&pinv_rect.matmul(&a_rect)?.sub(&eye2)?)? < 1e-10);

    let fnorm = a_rect
        .matrix_norm(MatrixNormOrd::Fro, (-2, -1), false)?
        .to_f64_vec()?[0];
    let expected_fro = rect_re
        .iter()
        .zip(rect_im.iter())
        .map(|(&r, &i)| r * r + i * i)
        .sum::<f64>()
        .sqrt();
    assert_close_f64("complex fro norm", &[fnorm], &[expected_fro], 1e-10);
    let s_vec = s.to_f64_vec()?;
    let cond_val = a_rect.cond(None)?.to_f64_vec()?[0];
    assert_close_f64("complex cond", &[cond_val], &[s_vec[0] / s_vec[1]], 1e-9);

    let b_ls = make_c128(&[1.0, -2.0, 0.5], &[0.5, 1.0, -0.25], &[3, 1])?;
    let ls = a_rect.lstsq(&b_ls, None)?;
    let normal_res = a_rect
        .conj()?
        .transpose(-2, -1)?
        .matmul(&a_rect.matmul(&ls.solution)?.sub(&b_ls)?)?;
    assert!(complex_max_abs(&normal_res)? < 1e-10);

    complex_wirtinger_gradcheck(
        "complex_svd",
        &rect_re,
        &rect_im,
        &[3, 2],
        1e-6,
        1e-4,
        |z| {
            let (_, sv, _) = z.svd(false)?;
            let w = Tensor::from_f64(&[1.3, -0.7], &[2], cpu)?;
            sv.mul(&w)?.sum_dims(&[], false)
        },
    )?;
    complex_wirtinger_gradcheck(
        "complex_pinv",
        &rect_re,
        &rect_im,
        &[3, 2],
        1e-6,
        1e-4,
        |z| weighted_complex_loss_c128(&z.pinv(None, None, None)?),
    )?;

    // 8. Complex eigh & eigvalsh (Hermitian) + Wirtinger gradcheck
    let (w_h, v_h) = a_hpd.eigh('L')?;
    let w_h_only = a_hpd.eigvalsh('L')?;
    assert_close_f64(
        "complex eigvalsh",
        &w_h_only.to_f64_vec()?,
        &w_h.to_f64_vec()?,
        1e-10,
    );
    assert!(
        complex_max_abs(
            &a_hpd
                .matmul(&v_h)?
                .sub(&v_h.mul(&real_to_complex(&w_h)?.unsqueeze(-2)?)?)?
        )? < 1e-10
    );
    complex_wirtinger_gradcheck("complex_eigh", &eig_re, &eig_im, &[2, 2], 1e-6, 1e-4, |z| {
        let herm = z.add(&z.conj()?.transpose(-2, -1)?)?;
        let (wh, _) = herm.eigh('L')?;
        let w = Tensor::from_f64(&[0.9, -1.4], &[2], cpu)?;
        wh.mul(&w)?.sum_dims(&[], false)
    })?;

    Ok(())
}

// ============================================================================
// 5. Group 21 (Part B): MaskedTensor & fire::masked::* (NaN isolation + gradcheck)
// ============================================================================

#[test]
fn comp_masked_tensor_and_reductions_nan_isolation_and_gradcheck() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = gc_cfg();

    let mask_vals = [true, false, true, false, false, true, true, true];
    let mask = Tensor::from_bool(&mask_vals, &[2, 4], cpu)?;

    // Clean vs poisoned (NaN / +Inf / -Inf in masked-out slots) data
    let clean_vals = [1.2, 99.0, 3.4, -77.0, 55.0, 2.0, 4.5, 6.0];
    let poisoned_vals = [
        1.2,
        f64::NAN,
        3.4,
        f64::INFINITY,
        f64::NEG_INFINITY,
        2.0,
        4.5,
        6.0,
    ];

    let check_nan_isolation =
        |name: &str, op: &dyn Fn(&Tensor, &Tensor) -> FireResult<Tensor>| -> FireResult<()> {
            let xc = Tensor::from_f64(&clean_vals, &[2, 4], cpu)?.with_requires_grad(true);
            let xp = Tensor::from_f64(&poisoned_vals, &[2, 4], cpu)?.with_requires_grad(true);
            let yc = op(&xc, &mask)?;
            let yp = op(&xp, &mask)?;
            assert_close_f64(
                &format!("{name} fwd"),
                &yp.to_f64_vec()?,
                &yc.to_f64_vec()?,
                1e-12,
            );
            weighted_backward(&yc)?;
            weighted_backward(&yp)?;
            let gc = xc.grad().expect("clean grad").to_f64_vec()?;
            let gp = xp.grad().expect("poisoned grad").to_f64_vec()?;
            for (i, &m) in mask_vals.iter().enumerate() {
                assert!(
                    gp[i].is_finite(),
                    "{name} grad[{i}] became non-finite: {}",
                    gp[i]
                );
                if !m {
                    assert_eq!(gp[i], 0.0, "{name} masked-out grad[{i}] must be 0.0");
                }
            }
            assert_close_f64(&format!("{name} bwd"), &gp, &gc, 1e-12);
            Ok(())
        };

    check_nan_isolation("masked_sum", &|x, m| masked_sum(x, &[1], false, Some(m)))?;
    check_nan_isolation("masked_prod", &|x, m| masked_prod(x, &[1], false, Some(m)))?;
    check_nan_isolation("masked_mean", &|x, m| masked_mean(x, &[1], false, Some(m)))?;
    check_nan_isolation("masked_var", &|x, m| masked_var(x, &[1], 1, false, Some(m)))?;
    check_nan_isolation("masked_std", &|x, m| masked_std(x, &[1], 1, false, Some(m)))?;
    check_nan_isolation("masked_amax", &|x, m| masked_amax(x, &[1], false, Some(m)))?;
    check_nan_isolation("masked_amin", &|x, m| masked_amin(x, &[1], false, Some(m)))?;
    check_nan_isolation("masked_norm", &|x, m| {
        masked_norm(x, 2.0, &[1], false, Some(m))
    })?;
    check_nan_isolation("masked_logsumexp", &|x, m| {
        masked_logsumexp(x, &[1], false, Some(m))
    })?;
    check_nan_isolation("masked_softmax", &|x, m| masked_softmax(x, 1, Some(m)))?;
    check_nan_isolation("masked_log_softmax", &|x, m| {
        masked_log_softmax(x, 1, Some(m))
    })?;
    check_nan_isolation("masked_softmin", &|x, m| masked_softmin(x, 1, Some(m)))?;
    check_nan_isolation("masked_normalize", &|x, m| {
        masked_normalize(x, 2.0, 1, 1e-12, Some(m))
    })?;
    check_nan_isolation("masked_cumsum", &|x, m| masked_cumsum(x, 1, Some(m)))?;
    check_nan_isolation("masked_cumprod", &|x, m| masked_cumprod(x, 1, Some(m)))?;

    // masked_argmax / masked_argmin ignore masked-out larger/smaller entries
    let arg_x = Tensor::from_f64(
        &[1.0, 999.0, 3.0, -999.0, 50.0, 2.0, 8.0, 4.0],
        &[2, 4],
        cpu,
    )?;
    assert_eq!(
        masked_argmax(&arg_x, Some(1), false, Some(&mask))?.to_i32_vec()?,
        vec![2, 2]
    );
    assert_eq!(
        masked_argmin(&arg_x, Some(1), false, Some(&mask))?.to_i32_vec()?,
        vec![0, 1]
    );

    // F64 gradcheck on clean inputs for all differentiable masked ops
    let xg = Tensor::from_f64(&clean_vals, &[2, 4], cpu)?.with_requires_grad(true);
    gradcheck(
        |inp| masked_sum(&inp[0], &[1], false, Some(&mask)),
        &[&xg],
        cfg,
    )?;
    gradcheck(
        |inp| masked_prod(&inp[0], &[1], false, Some(&mask)),
        &[&xg],
        cfg,
    )?;
    gradcheck(
        |inp| masked_mean(&inp[0], &[1], false, Some(&mask)),
        &[&xg],
        cfg,
    )?;
    gradcheck(
        |inp| masked_var(&inp[0], &[1], 1, false, Some(&mask)),
        &[&xg],
        cfg,
    )?;
    gradcheck(
        |inp| masked_std(&inp[0], &[1], 1, false, Some(&mask)),
        &[&xg],
        cfg,
    )?;
    gradcheck(
        |inp| masked_norm(&inp[0], 2.0, &[1], false, Some(&mask)),
        &[&xg],
        cfg,
    )?;
    gradcheck(
        |inp| masked_logsumexp(&inp[0], &[1], false, Some(&mask)),
        &[&xg],
        cfg,
    )?;
    gradcheck(|inp| masked_softmax(&inp[0], 1, Some(&mask)), &[&xg], cfg)?;
    gradcheck(
        |inp| {
            let lsm = masked_log_softmax(&inp[0], 1, Some(&mask))?;
            let zero = Tensor::zeros_like(&lsm)?;
            Tensor::where_cond(&mask, &lsm, &zero)
        },
        &[&xg],
        cfg,
    )?;
    gradcheck(|inp| masked_softmin(&inp[0], 1, Some(&mask)), &[&xg], cfg)?;
    gradcheck(
        |inp| masked_normalize(&inp[0], 2.0, 1, 1e-12, Some(&mask)),
        &[&xg],
        cfg,
    )?;
    gradcheck(|inp| masked_cumsum(&inp[0], 1, Some(&mask)), &[&xg], cfg)?;
    gradcheck(|inp| masked_cumprod(&inp[0], 1, Some(&mask)), &[&xg], cfg)?;

    // All-false slice boundary behavior
    let af_x = Tensor::from_f32(&[1.0, 4.0, 2.0, 5.0, 6.0, 7.0], &[2, 3], cpu)?;
    let af_m = Tensor::from_bool(&[true, false, true, false, false, false], &[2, 3], cpu)?;
    let amax_af = masked_amax(&af_x, &[1], false, Some(&af_m))?.to_f32_vec()?;
    assert_close_f32("amax valid row", &[amax_af[0]], &[2.0], 1e-6);
    assert!(amax_af[1].is_infinite() && amax_af[1] < 0.0);
    let amin_af = masked_amin(&af_x, &[1], false, Some(&af_m))?.to_f32_vec()?;
    assert!(amin_af[1].is_infinite() && amin_af[1] > 0.0);
    let mean_af = masked_mean(&af_x, &[1], false, Some(&af_m))?.to_f32_vec()?;
    assert!(mean_af[1].is_nan());
    let sum_af = masked_sum(&af_x, &[1], false, Some(&af_m))?.to_f32_vec()?;
    assert_close_f32("sum all-false row", &sum_af, &[3.0, 0.0], 1e-6);

    // MaskedTensor container arithmetic, unary ops, reductions & NaN/zero-div safety
    let mt_x = Tensor::from_f64(&[2.0, f64::NAN, 4.0, 9.0, 0.0, 16.0], &[2, 3], cpu)?
        .with_requires_grad(true);
    let mt_y =
        Tensor::from_f64(&[1.0, 0.0, 2.0, 3.0, 0.0, 4.0], &[2, 3], cpu)?.with_requires_grad(true);
    let mt_m1 = Tensor::from_bool(&[true, false, true, true, false, true], &[2, 3], cpu)?;
    let mt_m2 = Tensor::from_bool(&[true, false, true, true, false, false], &[2, 3], cpu)?;
    let mt1 = masked_tensor(mt_x.clone(), mt_m1.clone())?;
    let mt2 = as_masked_tensor(mt_y.clone(), mt_m2)?;

    let mt_div_sum = mt1.div(&mt2)?.sum(&[1], false)?;
    assert_close_f64(
        "MaskedTensor div+sum",
        &mt_div_sum.data().to_f64_vec()?,
        &[4.0, 3.0],
        1e-12,
    );
    assert_eq!(mt_div_sum.mask().to_bool_vec()?, vec![true, true]);
    mt_div_sum
        .to_tensor(0.0)?
        .sum_dims(&[], false)?
        .backward()?;
    let g_mtx = mt_x.grad().expect("mt_x grad").to_f64_vec()?;
    assert!(g_mtx.iter().all(|v| v.is_finite()));
    assert_eq!(g_mtx[1], 0.0);
    assert_eq!(g_mtx[4], 0.0);
    assert_eq!(g_mtx[5], 0.0);

    // Unary & reduction methods on MaskedTensor
    let mt_pos = masked_tensor(
        Tensor::from_f64(&[1.0, -5.0, 4.0, 9.0, 0.0, 16.0], &[2, 3], cpu)?,
        mt_m1,
    )?;
    let _ = mt_pos.neg()?.abs()?.exp()?;
    let _ = mt_pos.log()?.sqrt()?;
    assert_eq!(
        mt_pos.prod(&[1], false)?.mask().to_bool_vec()?,
        vec![true, true]
    );
    assert_eq!(
        mt_pos.mean(&[1], false)?.mask().to_bool_vec()?,
        vec![true, true]
    );
    assert_eq!(
        mt_pos.var(&[1], 1, false)?.mask().to_bool_vec()?,
        vec![true, true]
    );
    assert_eq!(
        mt_pos.std(&[1], 1, false)?.mask().to_bool_vec()?,
        vec![true, true]
    );
    assert_eq!(
        mt_pos.amax(&[1], false)?.mask().to_bool_vec()?,
        vec![true, true]
    );
    assert_eq!(
        mt_pos.amin(&[1], false)?.mask().to_bool_vec()?,
        vec![true, true]
    );
    assert_eq!(
        mt_pos.norm(2.0, &[1], false)?.mask().to_bool_vec()?,
        vec![true, true]
    );
    assert_eq!(
        mt_pos.logsumexp(&[1], false)?.mask().to_bool_vec()?,
        vec![true, true]
    );

    // Shape & dtype error contracts
    let bad_mask = Tensor::from_bool(
        &[true, false, true, false, true, false, true, false],
        &[2, 4],
        cpu,
    )?;
    assert_eq!(
        masked_sum(&af_x, &[1], false, Some(&bad_mask))
            .expect_err("incompatible mask shape")
            .error_code(),
        "SHAPE_MISMATCH"
    );
    let non_bool_mask = Tensor::ones(&[2, 3], DType::F32, cpu)?;
    assert_eq!(
        masked_sum(&af_x, &[1], false, Some(&non_bool_mask))
            .expect_err("non-bool mask")
            .error_code(),
        "DTYPE_MISMATCH"
    );

    Ok(())
}

// ============================================================================
// 6. Group 22: Discrete GPU (CUDA & ROCm) Catalogs & Graceful Runtime Probing
// ============================================================================

#[test]
fn comp_cuda_and_rocm_discrete_gpu_catalog_and_graceful_runtime() -> FireResult<()> {
    let cuda_names = cuda_kernel_names();
    let cuda_cat = cuda_kernel_catalog();
    assert!(
        cuda_names.len() >= 31,
        "Expected >= 31 CUDA kernels, got {}",
        cuda_names.len()
    );
    assert_eq!(cuda_names.len(), cuda_cat.len());
    let cuda_unique: HashSet<&str> = cuda_names.iter().copied().collect();
    assert_eq!(
        cuda_unique.len(),
        cuda_names.len(),
        "Duplicate CUDA kernel name found"
    );
    for (name, src) in &cuda_cat {
        assert!(!name.is_empty(), "Empty CUDA kernel name");
        assert!(
            src.contains("__global__"),
            "CUDA kernel '{name}' source missing __global__"
        );
    }

    let rocm_names = rocm_kernel_names();
    let rocm_cat = rocm_kernel_catalog();
    assert!(
        rocm_names.len() >= 31,
        "Expected >= 31 ROCm kernels, got {}",
        rocm_names.len()
    );
    assert_eq!(rocm_names.len(), rocm_cat.len());
    let rocm_unique: HashSet<&str> = rocm_names.iter().copied().collect();
    assert_eq!(
        rocm_unique.len(),
        rocm_names.len(),
        "Duplicate ROCm kernel name found"
    );
    for (name, src) in rocm_cat {
        assert!(!name.is_empty(), "Empty ROCm kernel name");
        assert!(
            src.contains("__global__"),
            "ROCm kernel '{name}' source missing __global__"
        );
    }

    // Dynamic discovery APIs must never panic regardless of host hardware.
    let has_cuda = cuda_is_available();
    let cuda_cnt = cuda_device_count();
    assert_eq!(has_cuda, cuda_cnt > 0);

    let has_rocm = rocm_is_available();
    let rocm_cnt = rocm_device_count();
    let _rocm_ver = rocm_driver_version();
    assert_eq!(has_rocm, rocm_cnt > 0);

    if !has_cuda {
        let err_z = Tensor::zeros(&[4], DType::F32, Device::Cuda(0))
            .expect_err("Device::Cuda(0) must return BackendUnavailable when absent");
        assert!(matches!(err_z, FireError::BackendUnavailable(_)));
        assert_eq!(err_z.error_code(), "BACKEND_UNAVAILABLE");

        let err_f = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cuda(0))
            .expect_err("from_f32 on unavailable CUDA must fail cleanly");
        assert!(matches!(err_f, FireError::BackendUnavailable(_)));

        let err_s = synchronize(Device::Cuda(0))
            .expect_err("synchronize on unavailable CUDA must fail cleanly");
        assert!(matches!(err_s, FireError::BackendUnavailable(_)));
    }

    if !has_rocm {
        let err_z = Tensor::zeros(&[4], DType::F32, Device::Rocm(0))
            .expect_err("Device::Rocm(0) must return BackendUnavailable when absent");
        assert!(matches!(err_z, FireError::BackendUnavailable(_)));
        assert_eq!(err_z.error_code(), "BACKEND_UNAVAILABLE");

        let err_f = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Rocm(0))
            .expect_err("from_f32 on unavailable ROCm must fail cleanly");
        assert!(matches!(err_f, FireError::BackendUnavailable(_)));

        let err_s = synchronize(Device::Rocm(0))
            .expect_err("synchronize on unavailable ROCm must fail cleanly");
        assert!(matches!(err_s, FireError::BackendUnavailable(_)));
    }

    Ok(())
}

// ============================================================================
// 7. Live OpenCL iGPU Zero-Fallback Gate (Groups 19, 20, and 21)
// ============================================================================

#[test]
fn comp_igpu_zero_fallback_gate() -> FireResult<()> {
    if !igpu_is_available() && std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
        return Ok(());
    }
    assert!(
        igpu_is_available(),
        "Expected local OpenCL iGPU to be available (set FIRE_ALLOW_NO_IGPU=1 on CPU-only runners)"
    );

    let cpu = Device::Cpu;
    let igpu = Device::Igpu;

    let before = execution_stats();

    // ---- Group 19: All special functions + signal.windows on iGPU ----
    {
        let xp_c = Tensor::from_f32(&[0.5, 1.3, 2.5, 4.0], &[4], cpu)?.with_requires_grad(true);
        let xs_c = Tensor::from_f32(&[-1.8, -0.4, 0.6, 2.2], &[4], cpu)?.with_requires_grad(true);
        let xpr_c =
            Tensor::from_f32(&[0.15, 0.35, 0.65, 0.85], &[4], cpu)?.with_requires_grad(true);
        let xmg_c = Tensor::from_f32(&[2.2, 3.5, 5.0], &[3], cpu)?.with_requires_grad(true);

        type UnarySpecialFn = (&'static str, fn(&Tensor) -> FireResult<Tensor>, bool);
        let unary_cases: &[UnarySpecialFn] = &[
            ("entr", special::entr, true),
            ("expit", special::expit, false),
            ("exp2", special::exp2, false),
            ("erfcx", special::erfcx, false),
            ("ndtr", special::ndtr, false),
            ("log_ndtr", special::log_ndtr, false),
            ("sinc", special::sinc, false),
            ("i0", special::i0, false),
            ("i0e", special::i0e, false),
            ("i1", special::i1, false),
            ("i1e", special::i1e, false),
            ("bessel_j0", special::bessel_j0, false),
            ("bessel_j1", special::bessel_j1, false),
            ("bessel_y0", special::bessel_y0, true),
            ("bessel_y1", special::bessel_y1, true),
            ("lgamma", special::lgamma, true),
            ("digamma", special::digamma, true),
            ("erf", special::erf, false),
            ("erfc", special::erfc, false),
        ];

        for &(name, f, pos_only) in unary_cases {
            let base = if pos_only { &xp_c } else { &xs_c };
            let xc = base.detach().with_requires_grad(true);
            let xg = base.detach().to_device(igpu)?.with_requires_grad(true);
            let yc = f(&xc)?;
            let yg = f(&xg)?;
            weighted_backward(&yc)?;
            weighted_backward(&yg)?;
            assert_close_f32(
                &format!("igpu {name} fwd"),
                &yg.to_f32_vec()?,
                &yc.to_f32_vec()?,
                1e-3,
            );
            assert_close_f32(
                &format!("igpu {name} bwd"),
                &xg.grad().expect("g_igpu").to_f32_vec()?,
                &xc.grad().expect("g_cpu").to_f32_vec()?,
                2e-3,
            );
        }

        // logit, polygamma, multigammaln
        {
            let xg = xpr_c.detach().to_device(igpu)?.with_requires_grad(true);
            let yc = special::logit(&xpr_c, Some(0.01))?;
            let yg = special::logit(&xg, Some(0.01))?;
            weighted_backward(&yc)?;
            weighted_backward(&yg)?;
            assert_close_f32("igpu logit", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-3);
        }
        {
            let xc = xp_c.detach().with_requires_grad(true);
            let xg = xp_c.detach().to_device(igpu)?.with_requires_grad(true);
            let yc = special::polygamma(2, &xc)?;
            let yg = special::polygamma(2, &xg)?;
            weighted_backward(&yc)?;
            weighted_backward(&yg)?;
            assert_close_f32("igpu polygamma", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-3);
        }
        {
            let xg = xmg_c.detach().to_device(igpu)?.with_requires_grad(true);
            let yc = special::multigammaln(&xmg_c, 3)?;
            let yg = special::multigammaln(&xg, 3)?;
            weighted_backward(&yc)?;
            weighted_backward(&yg)?;
            assert_close_f32(
                "igpu multigammaln",
                &yg.to_f32_vec()?,
                &yc.to_f32_vec()?,
                1e-3,
            );
        }

        // xlogy, xlog1py, gammainc, gammaincc, zeta
        let bx_g = Tensor::from_f32(&[0.0, 0.5, 1.5, 2.5], &[4], igpu)?.with_requires_grad(true);
        let by_g = Tensor::from_f32(&[1.5, 2.0, 0.5, 4.0], &[4], igpu)?.with_requires_grad(true);
        let y_xl = special::xlogy(&bx_g, &by_g)?;
        weighted_backward(&y_xl)?;
        let bx2_g = Tensor::from_f32(&[0.0, 0.5, 1.5, 2.5], &[4], igpu)?.with_requires_grad(true);
        let by2_g = Tensor::from_f32(&[0.0, 2.0, 0.5, 3.0], &[4], igpu)?.with_requires_grad(true);
        let y_xl1 = special::xlog1py(&bx2_g, &by2_g)?;
        weighted_backward(&y_xl1)?;

        let ga_g = Tensor::from_f32(&[0.5, 2.0, 4.0], &[3], igpu)?;
        let gx1_g = Tensor::from_f32(&[0.8, 1.5, 3.5], &[3], igpu)?.with_requires_grad(true);
        let y_gi = special::gammainc(&ga_g, &gx1_g)?;
        weighted_backward(&y_gi)?;
        let gx2_g = Tensor::from_f32(&[0.8, 1.5, 3.5], &[3], igpu)?.with_requires_grad(true);
        let y_gic = special::gammaincc(&ga_g, &gx2_g)?;
        weighted_backward(&y_gic)?;

        let zx_g = Tensor::from_f32(&[2.0, 3.0, 4.0], &[3], igpu)?;
        let zq_g = Tensor::from_f32(&[1.0, 1.5, 2.5], &[3], igpu)?;
        let _ = special::zeta(&zx_g, &zq_g)?;

        // Orthogonal polynomials (all 6 families, fwd + bwd)
        let pn_g = Tensor::from_i32(&[1, 2, 3], &[3], igpu)?;
        let poly_fns: &[fn(&Tensor, &Tensor) -> FireResult<Tensor>] = &[
            special::chebyshev_polynomial_t,
            special::chebyshev_polynomial_u,
            special::hermite_polynomial_h,
            special::hermite_polynomial_he,
            special::laguerre_polynomial_l,
            special::legendre_polynomial_p,
        ];
        for &pf in poly_fns {
            let px_g = Tensor::from_f32(&[-0.5, 0.3, 0.8], &[3], igpu)?.with_requires_grad(true);
            let py_g = pf(&px_g, &pn_g)?;
            weighted_backward(&py_g)?;
        }

        // signal.windows on iGPU
        let wk_c = sig_win::kaiser(8, 6.0, true, DType::F32, cpu)?;
        let wk_g = sig_win::kaiser(8, 6.0, true, DType::F32, igpu)?;
        assert_close_f32(
            "igpu kaiser",
            &wk_g.to_f32_vec()?,
            &wk_c.to_f32_vec()?,
            1e-4,
        );
        let _ = kaiser_window(8, true, 6.0, DType::F32, igpu)?;
        let wg_c = sig_win::gaussian(8, 1.5, true, DType::F32, cpu)?;
        let wg_g = sig_win::gaussian(8, 1.5, true, DType::F32, igpu)?;
        assert_close_f32(
            "igpu gaussian",
            &wg_g.to_f32_vec()?,
            &wg_c.to_f32_vec()?,
            1e-4,
        );
        let wc_c = sig_win::cosine(8, false, DType::F32, cpu)?;
        let wc_g = sig_win::cosine(8, false, DType::F32, igpu)?;
        assert_close_f32(
            "igpu cosine",
            &wc_g.to_f32_vec()?,
            &wc_c.to_f32_vec()?,
            1e-4,
        );
        let we_c = sig_win::exponential(8, Some(2.0), 1.5, false, DType::F32, cpu)?;
        let we_g = sig_win::exponential(8, Some(2.0), 1.5, false, DType::F32, igpu)?;
        assert_close_f32(
            "igpu exponential",
            &we_g.to_f32_vec()?,
            &we_c.to_f32_vec()?,
            1e-4,
        );
    }

    // ---- Group 20: Distance, Contractions, Search, Histogram, Grid, Scan, Calculus,
    //                Float Manip, GCD/LCM, Bitwise & Layout on iGPU ----
    {
        let c1_g = det_f32(&[2, 3, 4], 1.0, 1.0, igpu).with_requires_grad(true);
        let c2_g = det_f32(&[2, 2, 4], 2.0, 1.0, igpu).with_requires_grad(true);
        let cd_g = cdist(&c1_g, &c2_g, 2.0)?;
        weighted_backward(&cd_g)?;

        let ta_g = det_f32(&[2, 3, 4], 5.0, 0.9, igpu).with_requires_grad(true);
        let tb_g = det_f32(&[3, 2, 4], 6.0, 0.8, igpu).with_requires_grad(true);
        let td_g = tensordot(&ta_g, &tb_g, TensordotDims::Axes(vec![1, 2], vec![0, 2]))?;
        weighted_backward(&td_g)?;

        let e1_g = det_f32(&[3, 5], 7.0, 0.7, igpu).with_requires_grad(true);
        let e2_g = det_f32(&[5, 4], 8.0, 0.7, igpu).with_requires_grad(true);
        let e3_g = det_f32(&[4, 2], 9.0, 0.7, igpu).with_requires_grad(true);
        let eo_g = Tensor::einsum("ij,jk,kl->il", &[&e1_g, &e2_g, &e3_g])?;
        weighted_backward(&eo_g)?;

        let bounds_g = Tensor::from_f32(&[1.0, 3.0, 5.0, 7.0], &[4], igpu)?;
        let vals_g = Tensor::from_f32(&[0.5, 3.0, 6.0, 8.0], &[2, 2], igpu)?;
        let _ = searchsorted(&bounds_g, &vals_g, true, true)?;
        let _ = bucketize(&vals_g, &bounds_g, false, false)?;

        let hx_g = Tensor::from_f32(&[0.0, 1.0, 1.5, 2.0, 3.5, 4.0], &[6], igpu)?;
        let _ = histc(&hx_g, 4, 0.0, 4.0)?;
        let _ = histogram(&hx_g, HistogramBins::Count(4), Some((0.0, 4.0)), None, true)?;

        let ie_g = Tensor::from_i32(&[1, 2, 3, 4], &[2, 2], igpu)?;
        let it_g = Tensor::from_i32(&[2, 4], &[2], igpu)?;
        let _ = isin(&ie_g, &it_g, false, true)?;

        let g1_g = Tensor::from_f32(&[1.0, 2.0], &[2], igpu)?;
        let g2_g = Tensor::from_f32(&[10.0, 20.0, 30.0], &[3], igpu)?;
        let _ = meshgrid(&[&g1_g, &g2_g], MeshgridIndexing::Xy)?;
        let _ = cartesian_prod(&[&g1_g, &g2_g])?;

        let bd1_g = Tensor::from_f32(&[1.0, 2.0], &[1, 2], igpu)?.with_requires_grad(true);
        let bd2_g =
            Tensor::from_f32(&[3.0, 4.0, 5.0, 6.0], &[2, 2], igpu)?.with_requires_grad(true);
        let bd_g = block_diag(&[&bd1_g, &bd2_g])?;
        weighted_backward(&bd_g)?;

        let vx_g = Tensor::from_f32(&[1.0, 2.0, -1.5], &[3], igpu)?.with_requires_grad(true);
        let vo_g = vander(&vx_g, Some(4), true)?;
        weighted_backward(&vo_g)?;

        let sx_g = det_f32(&[2, 5], 11.0, 1.5, igpu).with_requires_grad(true);
        let (cmax_g, _) = cummax(&sx_g, 1)?;
        weighted_backward(&cmax_g)?;
        let sx2_g = det_f32(&[2, 5], 12.0, 1.5, igpu).with_requires_grad(true);
        let (cmin_g, _) = cummin(&sx2_g, 1)?;
        weighted_backward(&cmin_g)?;
        let sx3_g = det_f32(&[2, 4], 13.0, 1.5, igpu).with_requires_grad(true);
        let lce_g = logcumsumexp(&sx3_g, 1)?;
        weighted_backward(&lce_g)?;

        let df_g = det_f32(&[2, 5], 14.0, 1.5, igpu).with_requires_grad(true);
        let d_out = diff(&df_g, 2, 1, None, None)?;
        weighted_backward(&d_out)?;
        let ty_g = det_f32(&[2, 4], 15.0, 1.2, igpu).with_requires_grad(true);
        let tx_g = Tensor::from_f32(&[0.0, 0.5, 1.5, 3.0], &[4], igpu)?.with_requires_grad(true);
        let trap_g = trapezoid(&ty_g, Some(&tx_g), 1.0, 1)?;
        weighted_backward(&trap_g)?;
        let ty2_g = det_f32(&[2, 4], 16.0, 1.2, igpu).with_requires_grad(true);
        let ctrap_g = cumulative_trapezoid(&ty2_g, None, 0.5, 1)?;
        weighted_backward(&ctrap_g)?;

        let ha_g = Tensor::from_f32(&[3.0, -5.0, 0.6, 1.5], &[4], igpu)?.with_requires_grad(true);
        let hb_g = Tensor::from_f32(&[4.0, 12.0, 0.8, -2.0], &[4], igpu)?.with_requires_grad(true);
        let hyp_g = hypot(&ha_g, &hb_g)?;
        weighted_backward(&hyp_g)?;
        let ca_g = Tensor::from_f32(&[1.5, -2.5, 3.0, -4.0], &[4], igpu)?.with_requires_grad(true);
        let cb_g = Tensor::from_f32(&[-1.0, 1.0, 2.0, -0.5], &[4], igpu)?.with_requires_grad(true);
        let cs_g = copysign(&ca_g, &cb_g)?;
        weighted_backward(&cs_g)?;
        let _ = nextafter(&ca_g.detach(), &cb_g.detach())?;
        let _ = heaviside(&ca_g.detach(), &cb_g.detach())?;
        let (fm_g, fe_g) = frexp(&Tensor::from_f32(&[0.0, -0.75, 6.0, 12.5], &[4], igpu)?)?;
        let _ = ldexp(&fm_g.detach().with_requires_grad(true), &fe_g)?;
        let la_g = Tensor::from_f32(&[0.5, -0.75, 1.25, 0.0], &[4], igpu)?.with_requires_grad(true);
        let lb_g = Tensor::from_i32(&[3, 2, -1, 4], &[4], igpu)?;
        let ld_g = ldexp(&la_g, &lb_g)?;
        weighted_backward(&ld_g)?;

        let ia_g = Tensor::from_i32(&[-12, 0, 18, 35], &[4], igpu)?;
        let ib_g = Tensor::from_i32(&[18, 0, -24, 14], &[4], igpu)?;
        let sh_g = Tensor::from_i32(&[1, 2, 1, 1], &[4], igpu)?;
        let _ = gcd(&ia_g, &ib_g)?;
        let _ = lcm(&ia_g, &ib_g)?;
        let _ = bitwise_and(&ia_g, &ib_g)?;
        let _ = bitwise_or(&ia_g, &ib_g)?;
        let _ = bitwise_xor(&ia_g, &ib_g)?;
        let _ = bitwise_not(&ia_g)?;
        let _ = bitwise_left_shift(&ia_g, &sh_g)?;
        let _ = bitwise_right_shift(&ia_g, &sh_g)?;
        let bb_g = Tensor::from_bool(&[true, false, true, false], &[4], igpu)?;
        let _ = bitwise_not(&bb_g)?;

        let s1_g = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], igpu)?;
        let s2_g = Tensor::from_f32(&[4.0, 5.0, 6.0], &[3], igpu)?;
        let _ = hstack(&[&s1_g, &s2_g])?;
        let _ = vstack(&[&s1_g, &s2_g])?;
        let _ = dstack(&[&s1_g, &s2_g])?;
        let _ = column_stack(&[&s1_g, &s2_g])?;
        let _ = tensor_split(
            &Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[7], igpu)?,
            TensorSplitSpec::Sections(3),
            0,
        )?;
        let _ = rot90(
            &Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], igpu)?,
            -1,
            [0, 1],
        )?;
        let _ = broadcast_tensors(&[
            &Tensor::from_f32(&[1.0, 2.0], &[2, 1], igpu)?,
            &Tensor::from_f32(&[10.0, 20.0, 30.0], &[1, 3], igpu)?,
        ])?;
    }

    // ---- Group 21: All fire::masked::* ops + MaskedTensor on iGPU ----
    {
        let x_c = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4], cpu)?;
        let m_c = Tensor::from_bool(
            &[true, false, true, false, false, true, true, true],
            &[2, 4],
            cpu,
        )?;
        let m_g = m_c.to_device(igpu)?;

        let run_masked_pair =
            |name: &str, f: &dyn Fn(&Tensor, &Tensor) -> FireResult<Tensor>| -> FireResult<()> {
                let xc = x_c.detach().with_requires_grad(true);
                let xg = x_c.detach().to_device(igpu)?.with_requires_grad(true);
                let yc = f(&xc, &m_c)?;
                let yg = f(&xg, &m_g)?;
                weighted_backward(&yc)?;
                weighted_backward(&yg)?;
                assert_close_f32(
                    &format!("igpu {name} fwd"),
                    &yg.to_f32_vec()?,
                    &yc.to_f32_vec()?,
                    1e-3,
                );
                assert_close_f32(
                    &format!("igpu {name} bwd"),
                    &xg.grad().expect("g_igpu").to_f32_vec()?,
                    &xc.grad().expect("g_cpu").to_f32_vec()?,
                    2e-3,
                );
                Ok(())
            };

        run_masked_pair("masked_sum", &|x, m| masked_sum(x, &[1], false, Some(m)))?;
        run_masked_pair("masked_prod", &|x, m| masked_prod(x, &[1], false, Some(m)))?;
        run_masked_pair("masked_mean", &|x, m| masked_mean(x, &[1], false, Some(m)))?;
        run_masked_pair("masked_var", &|x, m| masked_var(x, &[1], 1, false, Some(m)))?;
        run_masked_pair("masked_std", &|x, m| masked_std(x, &[1], 1, false, Some(m)))?;
        run_masked_pair("masked_amax", &|x, m| masked_amax(x, &[1], false, Some(m)))?;
        run_masked_pair("masked_amin", &|x, m| masked_amin(x, &[1], false, Some(m)))?;
        run_masked_pair("masked_norm", &|x, m| {
            masked_norm(x, 2.0, &[1], false, Some(m))
        })?;
        run_masked_pair("masked_logsumexp", &|x, m| {
            masked_logsumexp(x, &[1], false, Some(m))
        })?;
        run_masked_pair("masked_softmax", &|x, m| masked_softmax(x, 1, Some(m)))?;
        run_masked_pair("masked_log_softmax", &|x, m| {
            masked_log_softmax(x, 1, Some(m))
        })?;
        run_masked_pair("masked_softmin", &|x, m| masked_softmin(x, 1, Some(m)))?;
        run_masked_pair("masked_normalize", &|x, m| {
            masked_normalize(x, 2.0, 1, 1e-12, Some(m))
        })?;
        run_masked_pair("masked_cumsum", &|x, m| masked_cumsum(x, 1, Some(m)))?;
        run_masked_pair("masked_cumprod", &|x, m| masked_cumprod(x, 1, Some(m)))?;

        let xg_nb = x_c.to_device(igpu)?;
        let _ = masked_argmax(&xg_nb, Some(1), false, Some(&m_g))?;
        let _ = masked_argmin(&xg_nb, Some(1), false, Some(&m_g))?;

        let mt1_g = masked_tensor(xg_nb.clone(), m_g.clone())?;
        let mt2_g = masked_tensor(xg_nb, m_g)?;
        let mt_res_g = mt1_g.add(&mt2_g)?.sum(&[1], false)?;
        assert_eq!(mt_res_g.mask().to_bool_vec()?, vec![true, true]);
    }

    synchronize(igpu)?;
    let after = execution_stats();
    let igpu_ops_delta = after.igpu_ops.saturating_sub(before.igpu_ops);
    let cpu_fallback_ops_delta = after
        .cpu_fallback_ops
        .saturating_sub(before.cpu_fallback_ops);

    assert!(
        igpu_ops_delta > 0,
        "Expected igpu_ops_delta > 0, got {igpu_ops_delta}"
    );
    assert_eq!(
        cpu_fallback_ops_delta, 0,
        "Wave 10 iGPU zero-fallback gate failed: cpu_fallback_ops_delta = {cpu_fallback_ops_delta}"
    );

    Ok(())
}
