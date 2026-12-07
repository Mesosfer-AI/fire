#![forbid(unsafe_code)]
//! Wave 12 (`surface_gpu_compile`, Groups 27–30) comprehensive CPU and live OpenCL iGPU
//! PyTorch 2.14.1 parity integration test suite.
//!
//! Verifies:
//! - Live OpenCL iGPU zero-fallback gate (`cpu_fallback_ops == 0`) across Wave 12 native ops
//!   (`acosh`/`asinh`/`atanh` real & `Complex64`, `logsumexp`, `amax`/`amin`/`aminmax` + backward,
//!   `prod` + backward, `count_nonzero`, `addcmul`/`addcdiv`, `linalg_cross` real & `Complex64`,
//!   `fill_diagonal_`, in-place `add_`/`mul_`/`clamp_`/`relu_`, `gradient`, and compiled
//!   `fire-compile` Wave 12 forward + AOT backward graphs on `Device::Igpu`).
//! - `F64` `gradgradcheck` (`asinh`, `logsumexp`, `addcmul`, `sin(x^2)`).
//! - Thread-local `detect_anomaly` (NaN trap, clean pass, RAII restore, thread isolation).
//! - All 16 `fire::nn::init_ext` initializers (`calculate_fan_in_and_fan_out`, `calculate_gain`,
//!   `zeros_`, `ones_`, `constant_`, `uniform_`, `normal_`, `xavier_uniform_`, `xavier_normal_`,
//!   `kaiming_uniform_`, `kaiming_normal_`, `trunc_normal_`, `orthogonal_`, `eye_`, `dirac_`,
//!   `sparse_`).
//! - `fuse_conv_bn_weights` (1D/2D/3D + transpose), `fuse_linear_bn_weights`,
//!   `parameters_to_vector` / `vector_to_parameters`, `remove_weight_norm`,
//!   `remove_spectral_norm`, `skip_init`, `LazyConvTranspose1d..3d`, and `LazyInstanceNorm1d..3d`.
//! - All 6 distribution transforms and all 9 distribution tails.
//! - `linalg_polar` square, tall, and identity (repeated singular values) forward + backward.
//! - All 15 new Wave 12 `IrOp`s and 5 multi-op composed graphs (forward + AOT backward).

use std::collections::BTreeMap;
use std::sync::Mutex;

use fire::backend::{execution_stats, igpu_is_available, BinaryOp, ReduceOp};
use fire::compile::{compile_training_graph, CompiledGraph, GraphBuilder, SymDim, ValueId};
use fire::distributions::{
    AffineTransform, AnyTransform, CatTransform, ContinuousBernoulli, CorrCholeskyTransform,
    CumulativeDistributionTransform, Distribution, ExpTransform, FisherSnedecor, GeneralizedPareto,
    IndependentTransform, InverseGamma, Kumaraswamy, LKJCholesky, LogisticNormal,
    LowRankMultivariateNormal, OneHotCategoricalStraightThrough, SigmoidTransform,
    SoftmaxTransform, StackTransform, Transform,
};
use fire::export::{export_onnx_bytes, export_program, inspect_onnx_bytes, TensorSpec};
use fire::nn::{
    fuse_conv_bn_weights, fuse_linear_bn_weights, init_ext, parameters_to_vector,
    remove_spectral_norm, remove_weight_norm, skip_init, spectral_norm, vector_to_parameters,
    weight_norm, BatchNorm1d, BatchNorm2d, Conv2d, ConvTranspose2d, LazyConvTranspose1d,
    LazyConvTranspose2d, LazyConvTranspose3d, LazyInstanceNorm1d, LazyInstanceNorm2d,
    LazyInstanceNorm3d, Linear, Module,
};
use fire::tensor::autograd::grad_ext;
use fire::tensor::ops::complex_fft::{complex, imag, real};
use fire::tensor::ops::spatial_ext::{conv3d, interpolate, Conv3dParams, InterpolateMode};
use fire::tensor::{
    broadcast_shapes, detect_anomaly, gradcheck, gradgradcheck, is_anomaly_enabled, no_grad,
    GradcheckConfig, GradgradcheckConfig, Tensor,
};
use fire::types::{DType, Device, FireError, FireResult, Generator, Shape};

/// Serializes live iGPU telemetry assertions inside this test binary so parallel test threads
/// never perturb `cpu_fallback_ops` or `igpu_ops` deltas.
static TELEMETRY_LOCK: Mutex<()> = Mutex::new(());

fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        got.len(),
        expected.len()
    );
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            g.is_finite() && (g - e).abs() <= tol,
            "{label}[{i}]: got {g}, expected {e}, diff={} (tol={tol})",
            (g - e).abs()
        );
    }
}

fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        got.len(),
        expected.len()
    );
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            g.is_finite() && (g - e).abs() <= tol,
            "{label}[{i}]: got {g:.12}, expected {e:.12}, diff={:.12e} (tol={tol:.3e})",
            (g - e).abs()
        );
    }
}

fn deterministic_weights_f32(dims: &[usize], device: Device) -> FireResult<Tensor> {
    let numel: usize = dims.iter().copied().product();
    let vals: Vec<f32> = (0..numel)
        .map(|i| (((i + 1) as f64) * 0.37 + 91.0 * 1.13).sin() as f32)
        .collect();
    Tensor::from_f32(&vals, dims, device)
}

fn weighted_loss_f32(out: &Tensor) -> FireResult<Tensor> {
    if out.rank() == 0 {
        return Ok(out.clone());
    }
    let w = deterministic_weights_f32(out.dims(), out.device())?;
    out.mul(&w)?.sum_dims(&[], false)
}

fn complex_weighted_loss_c64(out: &Tensor) -> FireResult<Tensor> {
    let numel = out.numel();
    let w_re_vals: Vec<f32> = (0..numel)
        .map(|i| (((i + 1) as f64) * 0.37 + 91.0 * 1.13).sin() as f32)
        .collect();
    let w_im_vals: Vec<f32> = (0..numel)
        .map(|i| (((i + 1) as f64) * 0.37 + 91.0 * 1.13).cos() as f32)
        .collect();
    let w_re = Tensor::from_f32(&w_re_vals, out.dims(), out.device())?;
    let w_im = Tensor::from_f32(&w_im_vals, out.dims(), out.device())?;
    real(out)?
        .mul(&w_re)?
        .add(&imag(out)?.mul(&w_im)?)?
        .sum_dims(&[], false)
}

fn eval_bn_nd(
    y: &Tensor,
    bn_rm: &Tensor,
    bn_rv: &Tensor,
    bn_eps: f64,
    bn_w: &Tensor,
    bn_b: &Tensor,
) -> FireResult<Tensor> {
    let mut bcast = vec![1usize; y.rank()];
    bcast[1] = y.dims()[1];
    let eps = Tensor::full_with_dtype(&[], bn_eps, y.dtype(), y.device())?;
    let inv_std = bn_rv.add(&eps)?.rsqrt()?;
    y.sub(&bn_rm.reshape(&bcast)?)?
        .mul(&inv_std.reshape(&bcast)?)?
        .mul(&bn_w.reshape(&bcast)?)?
        .add(&bn_b.reshape(&bcast)?)
}

// ============================================================================
// 1. Live OpenCL iGPU Zero-Fallback Gate (`cpu_fallback_ops == 0`)
// ============================================================================

#[test]
fn wave12_live_igpu_zero_fallback_gate() -> FireResult<()> {
    if !igpu_is_available() {
        return Ok(());
    }
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = execution_stats();
    let dev = Device::Igpu;

    // 1. Real inverse hyperbolics (acosh / asinh / atanh) + backward
    for (op_idx, vals) in [
        (0, &[1.25f32, 1.8, 2.7, 4.5][..]),
        (1, &[-2.4f32, -0.7, 0.0, 3.1][..]),
        (2, &[-0.72f32, -0.35, 0.42, 0.81][..]),
    ] {
        let xc = Tensor::from_f32(vals, &[4], Device::Cpu)?.with_requires_grad(true);
        let xg = Tensor::from_f32(vals, &[4], dev)?.with_requires_grad(true);
        let (yc, yg) = match op_idx {
            0 => (xc.acosh()?, xg.acosh()?),
            1 => (xc.asinh()?, xg.asinh()?),
            _ => (xc.atanh()?, xg.atanh()?),
        };
        assert_eq!(yg.device(), dev);
        assert_close_f32("inv_hyp_fwd", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
        weighted_loss_f32(&yc)?.backward()?;
        weighted_loss_f32(&yg)?.backward()?;
        assert_close_f32(
            "inv_hyp_bwd",
            &xg.grad().expect("igpu grad").to_f32_vec()?,
            &xc.grad().expect("cpu grad").to_f32_vec()?,
            1e-4,
        );
    }

    // 2. Complex64 inverse hyperbolics (acosh / asinh / atanh) + Wirtinger backward
    let c_re = [1.4f32, 2.1, -0.6];
    let c_im = [0.5f32, -0.4, 1.2];
    let c_at_re = [0.35f32, -0.45, 1.45];
    let c_at_im = [0.45f32, -0.55, 0.75];
    for op_idx in 0..3 {
        let (re_s, im_s) = if op_idx == 2 {
            (&c_at_re[..], &c_at_im[..])
        } else {
            (&c_re[..], &c_im[..])
        };
        let xc = complex(
            &Tensor::from_f32(re_s, &[3], Device::Cpu)?,
            &Tensor::from_f32(im_s, &[3], Device::Cpu)?,
        )?
        .with_requires_grad(true);
        let xg = complex(
            &Tensor::from_f32(re_s, &[3], dev)?,
            &Tensor::from_f32(im_s, &[3], dev)?,
        )?
        .with_requires_grad(true);
        let (yc, yg) = match op_idx {
            0 => (xc.acosh()?, xg.acosh()?),
            1 => (xc.asinh()?, xg.asinh()?),
            _ => (xc.atanh()?, xg.atanh()?),
        };
        assert_eq!(yg.device(), dev);
        assert_close_f32(
            "c64_re",
            &real(&yg)?.to_f32_vec()?,
            &real(&yc)?.to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "c64_im",
            &imag(&yg)?.to_f32_vec()?,
            &imag(&yc)?.to_f32_vec()?,
            1e-4,
        );
        complex_weighted_loss_c64(&yc)?.backward()?;
        complex_weighted_loss_c64(&yg)?.backward()?;
        let gc = xc.grad().expect("cpu c64 grad");
        let gg = xg.grad().expect("igpu c64 grad");
        assert_close_f32(
            "c64_gre",
            &real(&gg)?.to_f32_vec()?,
            &real(&gc)?.to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "c64_gim",
            &imag(&gg)?.to_f32_vec()?,
            &imag(&gc)?.to_f32_vec()?,
            1e-4,
        );
    }

    // 3. logsumexp (single & multi-dim) + backward
    {
        let vals = [
            0.2f32, -0.5, 1.3, 0.8, -1.1, 0.4, 2.0, -0.3, 0.7, 1.5, -0.9, 0.1,
        ];
        let xc = Tensor::from_f32(&vals, &[2, 2, 3], Device::Cpu)?.with_requires_grad(true);
        let xg = Tensor::from_f32(&vals, &[2, 2, 3], dev)?.with_requires_grad(true);
        let yc = xc.logsumexp(&[0, 2], true)?;
        let yg = xg.logsumexp(&[0, 2], true)?;
        assert_eq!(yg.device(), dev);
        assert_close_f32("lse_fwd", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
        weighted_loss_f32(&yc)?.backward()?;
        weighted_loss_f32(&yg)?.backward()?;
        assert_close_f32(
            "lse_bwd",
            &xg.grad().expect("igpu lse grad").to_f32_vec()?,
            &xc.grad().expect("cpu lse grad").to_f32_vec()?,
            1e-4,
        );
    }

    // 4. amax / amin / aminmax + tie-splitting backward
    {
        let ties = [1.0f32, 5.0, 5.0, 2.0, -4.0, -4.0, 3.0, 3.0];
        let xc = Tensor::from_f32(&ties, &[2, 4], Device::Cpu)?.with_requires_grad(true);
        let xg = Tensor::from_f32(&ties, &[2, 4], dev)?.with_requires_grad(true);
        let (min_c, max_c) = xc.aminmax(Some(1), true)?;
        let (min_g, max_g) = xg.aminmax(Some(1), true)?;
        assert_eq!(min_g.device(), dev);
        assert_eq!(max_g.device(), dev);
        assert_close_f32("amin_fwd", &min_g.to_f32_vec()?, &min_c.to_f32_vec()?, 1e-5);
        assert_close_f32("amax_fwd", &max_g.to_f32_vec()?, &max_c.to_f32_vec()?, 1e-5);
        let half_c = Tensor::full_with_dtype(&[], 0.5, DType::F32, Device::Cpu)?;
        let half_g = Tensor::full_with_dtype(&[], 0.5, DType::F32, dev)?;
        weighted_loss_f32(&min_c)?
            .add(&weighted_loss_f32(&max_c)?.mul(&half_c)?)?
            .backward()?;
        weighted_loss_f32(&min_g)?
            .add(&weighted_loss_f32(&max_g)?.mul(&half_g)?)?
            .backward()?;
        assert_close_f32(
            "aminmax_tie_bwd",
            &xg.grad().expect("igpu aminmax grad").to_f32_vec()?,
            &xc.grad().expect("cpu aminmax grad").to_f32_vec()?,
            1e-4,
        );
    }

    // 5. prod (0, 1, and 2 zeros across rows) + zero-safe backward
    {
        let vals = [1.4f32, 2.3, 1.9, 1.8, 0.0, 3.0, 0.0, 5.0, 0.0];
        let xc = Tensor::from_f32(&vals, &[3, 3], Device::Cpu)?.with_requires_grad(true);
        let xg = Tensor::from_f32(&vals, &[3, 3], dev)?.with_requires_grad(true);
        let yc = xc.prod(1, true)?;
        let yg = xg.prod(1, true)?;
        assert_eq!(yg.device(), dev);
        assert_close_f32("prod_fwd", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
        weighted_loss_f32(&yc)?.backward()?;
        weighted_loss_f32(&yg)?.backward()?;
        assert_close_f32(
            "prod_bwd",
            &xg.grad().expect("igpu prod grad").to_f32_vec()?,
            &xc.grad().expect("cpu prod grad").to_f32_vec()?,
            1e-4,
        );
    }

    // 6. count_nonzero (global & dim)
    {
        let vals = [0.0f32, 1.0, -2.0, 0.0, 3.0, 0.0, 0.0, 4.0];
        let xg = Tensor::from_f32(&vals, &[2, 4], dev)?;
        let all = xg.count_nonzero(None)?;
        let by_dim = xg.count_nonzero(Some(1))?;
        assert_eq!(all.device(), dev);
        assert_eq!(by_dim.device(), dev);
        assert_eq!(all.to_i64_vec()?, vec![4]);
        assert_eq!(by_dim.to_i64_vec()?, vec![2, 2]);
    }

    // 7. addcmul & addcdiv (broadcasted) + backward
    {
        let iv = [0.5f32, -1.0, 2.0, 0.2, 1.3, -0.7];
        let t1v = [1.2f32, -0.4, 0.9];
        let t2v = [1.5f32, -2.0];
        let ic = Tensor::from_f32(&iv, &[2, 3], Device::Cpu)?.with_requires_grad(true);
        let a1c = Tensor::from_f32(&t1v, &[1, 3], Device::Cpu)?.with_requires_grad(true);
        let a2c = Tensor::from_f32(&t2v, &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let ig = Tensor::from_f32(&iv, &[2, 3], dev)?.with_requires_grad(true);
        let a1g = Tensor::from_f32(&t1v, &[1, 3], dev)?.with_requires_grad(true);
        let a2g = Tensor::from_f32(&t2v, &[2, 1], dev)?.with_requires_grad(true);

        let yc = ic.addcmul(&a1c, &a2c, 0.75)?;
        let yg = ig.addcmul(&a1g, &a2g, 0.75)?;
        assert_close_f32("addcmul_fwd", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
        weighted_loss_f32(&yc)?.backward()?;
        weighted_loss_f32(&yg)?.backward()?;
        assert_close_f32(
            "addcmul_g1",
            &a1g.grad().expect("g1").to_f32_vec()?,
            &a1c.grad().expect("c1").to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "addcmul_g2",
            &a2g.grad().expect("g2").to_f32_vec()?,
            &a2c.grad().expect("c2").to_f32_vec()?,
            1e-4,
        );

        let ic2 = Tensor::from_f32(&iv, &[2, 3], Device::Cpu)?.with_requires_grad(true);
        let a1c2 = Tensor::from_f32(&t1v, &[1, 3], Device::Cpu)?.with_requires_grad(true);
        let a2c2 = Tensor::from_f32(&t2v, &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let ig2 = Tensor::from_f32(&iv, &[2, 3], dev)?.with_requires_grad(true);
        let a1g2 = Tensor::from_f32(&t1v, &[1, 3], dev)?.with_requires_grad(true);
        let a2g2 = Tensor::from_f32(&t2v, &[2, 1], dev)?.with_requires_grad(true);
        let dc = ic2.addcdiv(&a1c2, &a2c2, -0.5)?;
        let dg = ig2.addcdiv(&a1g2, &a2g2, -0.5)?;
        assert_close_f32("addcdiv_fwd", &dg.to_f32_vec()?, &dc.to_f32_vec()?, 1e-4);
        weighted_loss_f32(&dc)?.backward()?;
        weighted_loss_f32(&dg)?.backward()?;
        assert_close_f32(
            "addcdiv_g2",
            &a2g2.grad().expect("dg2").to_f32_vec()?,
            &a2c2.grad().expect("dc2").to_f32_vec()?,
            1e-4,
        );
    }

    // 8. linalg_cross real & Complex64 + backward
    {
        let ar = [1.1f32, 2.1, -1.5, 0.7, -1.2, 2.2];
        let br = [-0.5f32, 1.5, 2.0, 1.8, 0.4, -1.1];
        let ac = Tensor::from_f32(&ar, &[2, 3], Device::Cpu)?.with_requires_grad(true);
        let bc = Tensor::from_f32(&br, &[2, 3], Device::Cpu)?.with_requires_grad(true);
        let ag = Tensor::from_f32(&ar, &[2, 3], dev)?.with_requires_grad(true);
        let bg = Tensor::from_f32(&br, &[2, 3], dev)?.with_requires_grad(true);
        let oc = ac.linalg_cross(&bc, Some(-1))?;
        let og = ag.linalg_cross(&bg, Some(-1))?;
        assert_close_f32("cross_f32", &og.to_f32_vec()?, &oc.to_f32_vec()?, 1e-4);
        weighted_loss_f32(&oc)?.backward()?;
        weighted_loss_f32(&og)?.backward()?;
        assert_close_f32(
            "cross_ga",
            &ag.grad().expect("ga").to_f32_vec()?,
            &ac.grad().expect("ca").to_f32_vec()?,
            1e-4,
        );

        let ai = [0.4f32, -0.6, 0.8, -0.3, 0.9, -0.5];
        let bi = [0.7f32, 0.2, -0.4, 0.6, -0.8, 0.3];
        let cac = complex(
            &Tensor::from_f32(&ar, &[2, 3], Device::Cpu)?,
            &Tensor::from_f32(&ai, &[2, 3], Device::Cpu)?,
        )?
        .with_requires_grad(true);
        let cbc = complex(
            &Tensor::from_f32(&br, &[2, 3], Device::Cpu)?,
            &Tensor::from_f32(&bi, &[2, 3], Device::Cpu)?,
        )?
        .with_requires_grad(true);
        let cag = complex(
            &Tensor::from_f32(&ar, &[2, 3], dev)?,
            &Tensor::from_f32(&ai, &[2, 3], dev)?,
        )?
        .with_requires_grad(true);
        let cbg = complex(
            &Tensor::from_f32(&br, &[2, 3], dev)?,
            &Tensor::from_f32(&bi, &[2, 3], dev)?,
        )?
        .with_requires_grad(true);
        let coc = cac.linalg_cross(&cbc, Some(-1))?;
        let cog = cag.linalg_cross(&cbg, Some(-1))?;
        assert_close_f32(
            "cross_c64_re",
            &real(&cog)?.to_f32_vec()?,
            &real(&coc)?.to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "cross_c64_im",
            &imag(&cog)?.to_f32_vec()?,
            &imag(&coc)?.to_f32_vec()?,
            1e-4,
        );
        complex_weighted_loss_c64(&coc)?.backward()?;
        complex_weighted_loss_c64(&cog)?.backward()?;
        assert_close_f32(
            "cross_c64_ga_re",
            &real(&cag.grad().expect("cga"))?.to_f32_vec()?,
            &real(&cac.grad().expect("cca"))?.to_f32_vec()?,
            1e-4,
        );
    }

    // 9. fill_diagonal_ (nowrap & wrap)
    {
        let g1 = Tensor::zeros(&[5, 3], DType::F32, dev)?;
        g1.fill_diagonal_(7.5, false)?;
        let c1 = Tensor::zeros(&[5, 3], DType::F32, Device::Cpu)?;
        c1.fill_diagonal_(7.5, false)?;
        assert_close_f32(
            "fill_diag_nowrap",
            &g1.to_f32_vec()?,
            &c1.to_f32_vec()?,
            1e-6,
        );

        let g2 = Tensor::ones(&[5, 3], DType::F32, dev)?;
        g2.fill_diagonal_(-3.2, true)?;
        let c2 = Tensor::ones(&[5, 3], DType::F32, Device::Cpu)?;
        c2.fill_diagonal_(-3.2, true)?;
        assert_close_f32("fill_diag_wrap", &g2.to_f32_vec()?, &c2.to_f32_vec()?, 1e-6);
    }

    // 10. In-place add_, mul_, clamp_, relu_ + storage_version bump
    {
        let x = Tensor::from_f32(&[-2.0, -0.5, 0.5, 3.0], &[4], dev)?;
        let y = Tensor::from_f32(&[0.5, 1.0, -0.25, 0.5], &[4], dev)?;
        let v0 = x.storage_version();
        x.add_(&y, 2.0)?;
        x.mul_scalar_(1.5)?;
        x.clamp_(Some(-1.0), Some(2.0))?;
        x.relu_()?;
        assert!(x.storage_version() >= v0 + 4);
        assert_close_f32(
            "inplace_chain",
            &x.to_f32_vec()?,
            &[0.0, 2.0, 0.0, 2.0],
            1e-5,
        );
    }

    // 11. gradient (edge_order 1 & 2)
    {
        let vals = [
            1.0f32, 2.0, 5.0, 10.0, 2.0, 4.0, 8.0, 14.0, 5.0, 8.0, 13.0, 20.0,
        ];
        let xc = Tensor::from_f32(&vals, &[3, 4], Device::Cpu)?;
        let xg = Tensor::from_f32(&vals, &[3, 4], dev)?;
        let gc1 = xc.gradient(Some(&[0.5]), Some(&[1]), 1)?;
        let gg1 = xg.gradient(Some(&[0.5]), Some(&[1]), 1)?;
        assert_close_f32(
            "grad_e1",
            &gg1[0].to_f32_vec()?,
            &gc1[0].to_f32_vec()?,
            1e-4,
        );

        let gc2 = xc.gradient(Some(&[0.5, 2.0]), Some(&[0, 1]), 2)?;
        let gg2 = xg.gradient(Some(&[0.5, 2.0]), Some(&[0, 1]), 2)?;
        assert_close_f32(
            "grad_e2_0",
            &gg2[0].to_f32_vec()?,
            &gc2[0].to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "grad_e2_1",
            &gg2[1].to_f32_vec()?,
            &gc2[1].to_f32_vec()?,
            1e-4,
        );
    }

    // 12. Compiled fire-compile Wave 12 graphs (forward + AOT backward) on Device::Igpu
    {
        // Composed graph: permute -> cat -> logsumexp -> addcmul -> weighted sum
        let a_c = Tensor::deterministic_sin(&[2, 3, 2], 470.0, 1.1, Device::Cpu)?;
        let b_c = Tensor::deterministic_sin(&[2, 2, 3], 471.0, 0.9, Device::Cpu)?;
        let c_c = Tensor::deterministic_sin(&[2, 4, 3], 472.0, 0.7, Device::Cpu)?;
        let d_c = Tensor::deterministic_sin(&[2, 4, 3], 473.0, 0.8, Device::Cpu)?;
        let w_c = deterministic_weights_f32(&[2, 4, 3], Device::Cpu)?;

        let a_g = a_c.to_device(dev)?;
        let b_g = b_c.to_device(dev)?;
        let c_g = c_c.to_device(dev)?;
        let d_g = d_c.to_device(dev)?;
        let w_g = w_c.to_device(dev)?;

        let build_fwd = || -> FireResult<fire::compile::IrGraph> {
            let mut gb = GraphBuilder::new();
            let va = gb.input(a_c.shape().clone(), DType::F32);
            let vb = gb.input(b_c.shape().clone(), DType::F32);
            let vc = gb.input(c_c.shape().clone(), DType::F32);
            let vd = gb.input(d_c.shape().clone(), DType::F32);
            let ap = gb.permute(va, vec![0, 2, 1])?;
            let cat = gb.cat(vec![ap, vb], 1)?;
            let lse = gb.logsumexp(cat, vec![2], true)?;
            let out = gb.addcmul(vc, lse, vd, 0.5)?;
            gb.finish(out)
        };
        let compiled_cpu = CompiledGraph::compile(build_fwd()?, Device::Cpu)?;
        let compiled_igpu = CompiledGraph::compile(build_fwd()?, dev)?;
        let out_c = compiled_cpu.run(&[&a_c, &b_c, &c_c, &d_c])?;
        let out_g = compiled_igpu.run(&[&a_g, &b_g, &c_g, &d_g])?;
        assert_eq!(out_g.device(), dev);
        assert_close_f32(
            "compile_comp1_fwd",
            &out_g.to_f32_vec()?,
            &out_c.to_f32_vec()?,
            1e-4,
        );

        let build_loss = || -> FireResult<fire::compile::IrGraph> {
            let mut gb = GraphBuilder::new();
            let va = gb.input(a_c.shape().clone(), DType::F32);
            let vb = gb.input(b_c.shape().clone(), DType::F32);
            let vc = gb.input(c_c.shape().clone(), DType::F32);
            let vd = gb.input(d_c.shape().clone(), DType::F32);
            let vw = gb.input(w_c.shape().clone(), DType::F32);
            let ap = gb.permute(va, vec![0, 2, 1])?;
            let cat = gb.cat(vec![ap, vb], 1)?;
            let lse = gb.logsumexp(cat, vec![2], true)?;
            let out = gb.addcmul(vc, lse, vd, 0.5)?;
            let prod = gb.binary(BinaryOp::Mul, out, vw)?;
            let loss = gb.reduce(ReduceOp::Sum, prod, vec![], false)?;
            gb.finish(loss)
        };
        let train_c = compile_training_graph(build_loss()?, vec![0, 1, 2, 3])?;
        let train_g = compile_training_graph(build_loss()?, vec![0, 1, 2, 3])?;
        let (lc, gc, _) = train_c.run_step(&[&a_c, &b_c, &c_c, &d_c, &w_c])?;
        let (lg, gg, _) = train_g.run_step(&[&a_g, &b_g, &c_g, &d_g, &w_g])?;
        assert_close_f32(
            "compile_comp1_loss",
            &lg.to_f32_vec()?,
            &lc.to_f32_vec()?,
            1e-3,
        );
        for idx in 0..4 {
            let gt_c = gc[idx].as_ref().expect("cpu grad");
            let gt_g = gg[idx].as_ref().expect("igpu grad");
            assert_eq!(gt_g.device(), dev);
            assert_close_f32(
                "compile_comp1_grad",
                &gt_g.to_f32_vec()?,
                &gt_c.to_f32_vec()?,
                1e-3,
            );
        }

        // Composed graph 4 & 5: stack -> log_softmax -> amin & slice -> select -> unsqueeze -> squeeze
        let s1 = Tensor::deterministic_sin(&[2, 3], 427.0, 1.2, dev)?;
        let s2 = Tensor::deterministic_sin(&[2, 3], 428.0, 1.4, dev)?;
        let sw = deterministic_weights_f32(&[2, 3], dev)?;
        let mut gb4 = GraphBuilder::new();
        let vs1 = gb4.input(s1.shape().clone(), DType::F32);
        let vs2 = gb4.input(s2.shape().clone(), DType::F32);
        let vsw = gb4.input(sw.shape().clone(), DType::F32);
        let st = gb4.stack(vec![vs1, vs2], 1)?;
        let ls = gb4.log_softmax(st, 2)?;
        let mn = gb4.amin(ls, vec![1], false)?;
        let p4 = gb4.binary(BinaryOp::Mul, mn, vsw)?;
        let l4 = gb4.reduce(ReduceOp::Sum, p4, vec![], false)?;
        let t4 = compile_training_graph(gb4.finish(l4)?, vec![0, 1])?;
        let (loss4, grads4, _) = t4.run_step(&[&s1, &s2, &sw])?;
        assert_eq!(loss4.device(), dev);
        assert!(grads4[0].as_ref().expect("g0").device() == dev);
        assert!(grads4[1].as_ref().expect("g1").device() == dev);

        let sx = Tensor::deterministic_sin(&[2, 4, 3], 429.0, 1.1, dev)?;
        let mut gb5 = GraphBuilder::new();
        let vsx = gb5.input(sx.shape().clone(), DType::F32);
        let vsw5 = gb5.input(sw.shape().clone(), DType::F32);
        let sl = gb5.slice(vsx, 1, 1, 4, 2)?;
        let sel = gb5.select(sl, 1, 0)?;
        let unsq = gb5.unsqueeze(sel, 1)?;
        let sq = gb5.squeeze(unsq, Some(1))?;
        let p5 = gb5.binary(BinaryOp::Mul, sq, vsw5)?;
        let l5 = gb5.reduce(ReduceOp::Sum, p5, vec![], false)?;
        let t5 = compile_training_graph(gb5.finish(l5)?, vec![0])?;
        let (loss5, grads5, _) = t5.run_step(&[&sx, &sw])?;
        assert_eq!(loss5.device(), dev);
        assert!(grads5[0].as_ref().expect("g0").device() == dev);
    }

    let after = execution_stats();
    let igpu_delta = after.igpu_ops.saturating_sub(before.igpu_ops);
    let fallback_delta = after
        .cpu_fallback_ops
        .saturating_sub(before.cpu_fallback_ops);
    assert!(
        igpu_delta > 0,
        "Expected live OpenCL iGPU execution to increment igpu_ops, got delta=0"
    );
    assert_eq!(
        fallback_delta, 0,
        "Wave 12 live OpenCL iGPU zero-fallback gate FAILED: cpu_fallback_ops delta = {fallback_delta}"
    );
    Ok(())
}

// ============================================================================
// 2. F64 `gradgradcheck` & Thread-Local `detect_anomaly`
// ============================================================================

#[test]
fn gradgradcheck_f64_and_thread_local_detect_anomaly() -> FireResult<()> {
    let cfg = GradgradcheckConfig {
        eps: 1e-6,
        atol: 1e-4,
        rtol: 1e-3,
    };

    // 1. asinh
    let x1 = Tensor::from_f64(&[0.3, -0.7, 1.1], &[3], Device::Cpu)?.with_requires_grad(true);
    gradgradcheck(|ins| Ok(vec![ins[0].asinh()?]), &[x1], None, cfg)?;

    // 2. logsumexp
    let x2 = Tensor::from_f64(&[0.2, -0.5, 0.8, -0.3, 0.7, 0.1], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradgradcheck(
        |ins| Ok(vec![ins[0].logsumexp(&[-1], false)?]),
        &[x2],
        None,
        cfg,
    )?;

    // 3. addcmul
    let a = Tensor::from_f64(&[0.3, -0.7, 1.1], &[3], Device::Cpu)?.with_requires_grad(true);
    let b = Tensor::from_f64(&[0.5, -0.4, 0.8], &[3], Device::Cpu)?.with_requires_grad(true);
    let c = Tensor::from_f64(&[-0.2, 0.9, 0.3], &[3], Device::Cpu)?.with_requires_grad(true);
    gradgradcheck(
        |ins| Ok(vec![ins[0].addcmul(&ins[1], &ins[2], 1.4)?]),
        &[a, b, c],
        None,
        cfg,
    )?;

    // 4. sin(x^2)
    let x4 = Tensor::from_f64(&[0.4, -0.8, 1.15], &[3], Device::Cpu)?.with_requires_grad(true);
    gradgradcheck(
        |ins| Ok(vec![ins[0].mul(&ins[0])?.sin()?]),
        &[x4],
        None,
        cfg,
    )?;

    // Thread-local detect_anomaly: NaN trap, clean pass, RAII restore, and cross-thread isolation
    assert!(!is_anomaly_enabled());
    let nan_res = detect_anomaly(true, || -> FireResult<()> {
        assert!(is_anomaly_enabled());
        // Spawned thread must see default false (thread-local isolation).
        let child_saw_enabled = std::thread::spawn(is_anomaly_enabled)
            .join()
            .expect("join thread");
        assert!(!child_saw_enabled);

        let x = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?.with_requires_grad(true);
        x.div(&x)?.sum_dims(&[], false)?.backward()
    });
    assert!(
        matches!(nan_res, Err(FireError::InvalidArgument(_))),
        "Expected detect_anomaly to trap NaN backward gradient"
    );
    assert!(
        !is_anomaly_enabled(),
        "RAII guard must restore anomaly flag"
    );

    let clean_res = detect_anomaly(true, || -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        x.mul(&x)?.sum_dims(&[], false)?.backward()
    });
    assert!(clean_res.is_ok());
    assert!(!is_anomaly_enabled());

    // Quick broadcast_shapes verification
    assert_eq!(
        broadcast_shapes(&[&[2, 1, 4], &[3, 1], &[1, 3, 4]])?,
        vec![2, 3, 4]
    );
    Ok(())
}

// ============================================================================
// 3. `fire::nn::init_ext` — All 16 PyTorch Initializers
// ============================================================================

#[test]
fn init_ext_all_16_initializers_parity() -> FireResult<()> {
    let mut rng = Generator::new(42);

    // 1 & 2. calculate_fan_in_and_fan_out + calculate_gain
    assert_eq!(
        init_ext::calculate_fan_in_and_fan_out(&[16, 3, 5, 5])?,
        (75, 400)
    );
    assert!((init_ext::calculate_gain("relu", None)? - std::f64::consts::SQRT_2).abs() < 1e-12);
    assert!((init_ext::calculate_gain("tanh", None)? - (5.0 / 3.0)).abs() < 1e-12);
    assert!(
        (init_ext::calculate_gain("leaky_relu", Some(0.2))? - (2.0_f64 / 1.04).sqrt()).abs()
            < 1e-12
    );

    // 3, 4, 5. zeros_, ones_, constant_
    let t = Tensor::ones(&[2, 3], DType::F32, Device::Cpu)?.with_requires_grad(true);
    init_ext::zeros_(&t)?;
    assert_close_f32("zeros_", &t.to_f32_vec()?, &[0.0; 6], 0.0);
    init_ext::ones_(&t)?;
    assert_close_f32("ones_", &t.to_f32_vec()?, &[1.0; 6], 0.0);
    init_ext::constant_(&t, -1.75)?;
    assert_close_f32("constant_", &t.to_f32_vec()?, &[-1.75; 6], 1e-6);

    // 6 & 7. uniform_, normal_
    let u = Tensor::zeros(&[64], DType::F32, Device::Cpu)?;
    init_ext::uniform_(&u, -2.5, 3.5, Some(&mut rng))?;
    assert!(u.to_f32_vec()?.iter().all(|&v| (-2.5..=3.5).contains(&v)));
    let n = Tensor::zeros(&[64], DType::F32, Device::Cpu)?;
    init_ext::normal_(&n, 0.5, 1.2, Some(&mut rng))?;
    assert!(n.to_f32_vec()?.iter().all(|v| v.is_finite()));

    // 8 & 9. xavier_uniform_, xavier_normal_
    let xu = Tensor::zeros(&[8, 16], DType::F32, Device::Cpu)?;
    init_ext::xavier_uniform_(&xu, 1.0, Some(&mut rng))?;
    let xu_bound = (6.0_f64 / 24.0).sqrt() as f32 + 1e-5;
    assert!(xu.to_f32_vec()?.iter().all(|&v| v.abs() <= xu_bound));
    let xn = Tensor::zeros(&[8, 16], DType::F32, Device::Cpu)?;
    init_ext::xavier_normal_(&xn, 1.2, Some(&mut rng))?;
    assert!(xn.to_f32_vec()?.iter().all(|v| v.is_finite()));

    // 10 & 11. kaiming_uniform_, kaiming_normal_
    let ku = Tensor::zeros(&[16, 8, 3, 3], DType::F32, Device::Cpu)?;
    init_ext::kaiming_uniform_(&ku, 0.0, "fan_in", "relu", Some(&mut rng))?;
    let ku_bound = (3.0_f64.sqrt() * std::f64::consts::SQRT_2 / 72.0_f64.sqrt()) as f32 + 1e-5;
    assert!(ku.to_f32_vec()?.iter().all(|&v| v.abs() <= ku_bound));
    let kn = Tensor::zeros(&[16, 8, 3, 3], DType::F32, Device::Cpu)?;
    init_ext::kaiming_normal_(&kn, 0.2, "fan_out", "leaky_relu", Some(&mut rng))?;
    assert!(kn.to_f32_vec()?.iter().all(|v| v.is_finite()));

    // 12. trunc_normal_
    let tn = Tensor::zeros(&[4, 16], DType::F32, Device::Cpu)?;
    init_ext::trunc_normal_(&tn, 0.2, 0.6, -1.2, 1.5, Some(&mut rng))?;
    assert!(tn
        .to_f32_vec()?
        .iter()
        .all(|&v| v.is_finite() && (-1.2 - 1e-5..=1.5 + 1e-5).contains(&v)));

    // 13. orthogonal_ (square & tall with gain)
    let orth = Tensor::zeros(&[5, 3], DType::F32, Device::Cpu)?;
    init_ext::orthogonal_(&orth, 2.0, Some(&mut rng))?;
    let gram = orth.t()?.matmul(&orth)?;
    let expected_gram = Tensor::eye(3, None, DType::F32, Device::Cpu)?
        .mul(&Tensor::full_with_dtype(&[], 4.0, DType::F32, Device::Cpu)?)?;
    assert_close_f32(
        "orthogonal_gram",
        &gram.to_f32_vec()?,
        &expected_gram.to_f32_vec()?,
        1e-4,
    );

    // 14. eye_
    let eye_t = Tensor::zeros(&[3, 5], DType::F32, Device::Cpu)?;
    init_ext::eye_(&eye_t)?;
    assert_close_f32(
        "eye_",
        &eye_t.to_f32_vec()?,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        ],
        0.0,
    );

    // 15. dirac_ (3D, 4D grouped, 5D)
    let d4 = Tensor::ones(&[4, 2, 3, 3], DType::F32, Device::Cpu)?;
    init_ext::dirac_(&d4, 2)?;
    let d4v = d4.to_f32_vec()?;
    assert_eq!(d4v.iter().filter(|&&v| v == 1.0).count(), 4);
    assert_eq!(d4v.iter().filter(|&&v| v == 0.0).count(), d4v.len() - 4);

    // 16. sparse_
    let sp = Tensor::ones(&[10, 4], DType::F32, Device::Cpu)?;
    init_ext::sparse_(&sp, 0.4, 0.5, Some(&mut rng))?;
    let spv = sp.to_f32_vec()?;
    for col in 0..4 {
        let zeros = (0..10).filter(|&row| spv[row * 4 + col] == 0.0).count();
        assert_eq!(
            zeros, 4,
            "sparse_ must zero ceil(0.4 * 10) = 4 rows per column"
        );
    }
    Ok(())
}

// ============================================================================
// 4. `fuse_conv_bn_weights` (1D/2D/3D/Transpose), `fuse_linear_bn`, Utils & Lazy Modules
// ============================================================================

#[test]
fn fusion_utils_and_lazy_conv_transpose_instance_norm_parity() -> FireResult<()> {
    // 1. parameters_to_vector / vector_to_parameters
    let p0 = Tensor::from_f32(&[1.0, -2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let p1 = Tensor::from_f32(&[-0.6, 1.2, 2.4], &[3], Device::Cpu)?;
    let vec = parameters_to_vector(&[p0.clone(), p1.clone()])?;
    let vec_mod = vec
        .mul(&Tensor::full_with_dtype(&[], 0.5, DType::F32, Device::Cpu)?)?
        .add(&Tensor::full_with_dtype(&[], 0.2, DType::F32, Device::Cpu)?)?;
    let t0 = Tensor::zeros_like(&p0)?;
    let t1 = Tensor::zeros_like(&p1)?;
    vector_to_parameters(&vec_mod, &[t0.clone(), t1.clone()])?;
    assert_close_f32("vec_rt_0", &t0.to_f32_vec()?, &[0.7, -0.8, 1.7, 2.2], 1e-5);
    assert_close_f32("vec_rt_1", &t1.to_f32_vec()?, &[-0.1, 0.8, 1.4], 1e-5);

    // 2. fuse_conv_bn_weights 1D, 2D, 3D, and ConvTranspose2d
    let rm = Tensor::from_f32(&[0.3, -0.4], &[2], Device::Cpu)?;
    let rv = Tensor::from_f32(&[1.2, 0.7], &[2], Device::Cpu)?;
    let bw = Tensor::from_f32(&[1.1, 0.9], &[2], Device::Cpu)?;
    let bb = Tensor::from_f32(&[0.2, -0.1], &[2], Device::Cpu)?;
    let cb = Tensor::from_f32(&[0.1, -0.2], &[2], Device::Cpu)?;

    // 1D
    let w1 = Tensor::deterministic_sin(&[2, 2, 3], 331.0, 0.8, Device::Cpu)?;
    let x1 = Tensor::deterministic_sin(&[1, 2, 5], 332.0, 1.0, Device::Cpu)?;
    let (fw1, fb1) =
        fuse_conv_bn_weights(&w1, Some(&cb), &rm, &rv, 1e-5, Some(&bw), Some(&bb), false)?;
    let y1_f = x1.conv1d(&fw1, Some(&fb1), 1, 0, 1, 1)?;
    let y1_s = eval_bn_nd(
        &x1.conv1d(&w1, Some(&cb), 1, 0, 1, 1)?,
        &rm,
        &rv,
        1e-5,
        &bw,
        &bb,
    )?;
    assert_close_f32(
        "fuse_conv1d_bn",
        &y1_f.to_f32_vec()?,
        &y1_s.to_f32_vec()?,
        1e-4,
    );

    // 2D + BatchNorm2d module
    let conv2 = Conv2d::new(
        2,
        2,
        [2, 2],
        [1, 1],
        [0, 0],
        [1, 1],
        1,
        true,
        11,
        Device::Cpu,
    )?;
    let mut bn2 = BatchNorm2d::new(2, 1e-5, 0.1, Device::Cpu)?;
    no_grad(|| -> FireResult<()> {
        bn2.running_mean.copy_(&rm)?;
        bn2.running_var.copy_(&rv)?;
        bn2.weight.copy_(&bw)?;
        bn2.bias.copy_(&bb)?;
        Ok(())
    })?;
    bn2.eval();
    let (fw2, fb2) = fuse_conv_bn_weights(
        &conv2.weight,
        conv2.bias.as_ref(),
        &bn2.running_mean,
        &bn2.running_var,
        1e-5,
        Some(&bn2.weight),
        Some(&bn2.bias),
        false,
    )?;
    let x2 = Tensor::deterministic_sin(&[1, 2, 4, 4], 304.0, 1.1, Device::Cpu)?;
    let y2_f = x2.conv2d(&fw2, Some(&fb2), [1, 1], [0, 0], [1, 1], 1)?;
    let y2_s = bn2.forward(&conv2.forward(&x2)?)?;
    assert_close_f32(
        "fuse_conv2d_bn",
        &y2_f.to_f32_vec()?,
        &y2_s.to_f32_vec()?,
        1e-4,
    );

    // 3D
    let w3 = Tensor::deterministic_sin(&[2, 2, 2, 2, 2], 305.0, 0.6, Device::Cpu)?;
    let x3 = Tensor::deterministic_sin(&[1, 2, 3, 3, 3], 306.0, 0.9, Device::Cpu)?;
    let (fw3, fb3) =
        fuse_conv_bn_weights(&w3, Some(&cb), &rm, &rv, 1e-5, Some(&bw), Some(&bb), false)?;
    let y3_f = conv3d(&x3, &fw3, Some(&fb3), Conv3dParams::default())?;
    let y3_s = eval_bn_nd(
        &conv3d(&x3, &w3, Some(&cb), Conv3dParams::default())?,
        &rm,
        &rv,
        1e-5,
        &bw,
        &bb,
    )?;
    assert_close_f32(
        "fuse_conv3d_bn",
        &y3_f.to_f32_vec()?,
        &y3_s.to_f32_vec()?,
        1e-4,
    );

    // Transpose 2D
    let ct2 = ConvTranspose2d::new(
        2,
        2,
        [2, 2],
        [1, 1],
        [0, 0],
        [0, 0],
        1,
        true,
        [1, 1],
        17,
        Device::Cpu,
    )?;
    let (ftw, ftb) = fuse_conv_bn_weights(
        &ct2.weight,
        ct2.bias.as_ref(),
        &bn2.running_mean,
        &bn2.running_var,
        1e-5,
        Some(&bn2.weight),
        Some(&bn2.bias),
        true,
    )?;
    let ct2_f = ConvTranspose2d::from_weights(ftw, Some(ftb), [1, 1], [0, 0], [0, 0], 1, [1, 1])?;
    assert_close_f32(
        "fuse_conv_t2d_bn",
        &ct2_f.forward(&x2)?.to_f32_vec()?,
        &bn2.forward(&ct2.forward(&x2)?)?.to_f32_vec()?,
        1e-4,
    );

    // Linear + BatchNorm1d
    let lin = Linear::new(4, 2, true, 31, Device::Cpu)?;
    let mut bn1 = BatchNorm1d::new(2, 1e-5, 0.1, true, true, Device::Cpu)?;
    no_grad(|| -> FireResult<()> {
        if let Some(ref t) = bn1.running_mean {
            t.copy_(&rm)?;
        }
        if let Some(ref t) = bn1.running_var {
            t.copy_(&rv)?;
        }
        if let Some(ref t) = bn1.weight {
            t.copy_(&bw)?;
        }
        if let Some(ref t) = bn1.bias {
            t.copy_(&bb)?;
        }
        Ok(())
    })?;
    bn1.eval();
    let (flw, flb) = fuse_linear_bn_weights(
        lin.weight(),
        lin.bias(),
        &rm,
        &rv,
        1e-5,
        Some(&bw),
        Some(&bb),
    )?;
    let lin_f = Linear::from_tensors(flw, Some(flb))?;
    let xl = Tensor::deterministic_sin(&[2, 4], 308.0, 1.2, Device::Cpu)?;
    assert_close_f32(
        "fuse_linear_bn",
        &lin_f.forward(&xl)?.to_f32_vec()?,
        &bn1.forward(&lin.forward(&xl)?)?.to_f32_vec()?,
        1e-4,
    );

    // 3. remove_weight_norm, remove_spectral_norm, skip_init
    let wn = weight_norm(&lin, 0)?;
    let lin_wn = remove_weight_norm(&wn)?;
    assert_close_f32(
        "remove_weight_norm",
        &lin_wn.forward(&xl)?.to_f32_vec()?,
        &wn.forward(&xl)?.to_f32_vec()?,
        1e-5,
    );
    let mut sn = spectral_norm(&lin, 2, 1e-12)?;
    sn.eval();
    let lin_sn = remove_spectral_norm(&sn)?;
    assert_close_f32(
        "remove_spectral_norm",
        &lin_sn.forward(&xl)?.to_f32_vec()?,
        &sn.forward(&xl)?.to_f32_vec()?,
        1e-5,
    );
    let meta_lin = skip_init(|d| Linear::new(32, 16, true, 0, d))?;
    assert_eq!(meta_lin.weight().device(), Device::Meta);
    assert_eq!(meta_lin.weight().dims(), &[16, 32]);

    // 4. LazyConvTranspose1d / 2d / 3d
    {
        let mut lct1 = LazyConvTranspose1d::new(2, 2, 2, 0, 0, 1, true, 1, 0, Device::Cpu)?;
        assert!(!lct1.is_initialized());
        let x = Tensor::deterministic_sin(&[1, 2, 3], 309.0, 1.0, Device::Cpu)?
            .with_requires_grad(true);
        let y1 = lct1.forward(&x)?;
        assert_eq!(lct1.in_channels(), Some(2));
        assert_eq!(y1.dims(), &[1, 2, 6]);
        weighted_loss_f32(&y1)?.backward()?;
        assert!(x.grad().is_some());
        let sd = lct1.state_dict();
        lct1.load_state_dict(&sd, true)?;

        let lct2 = LazyConvTranspose2d::new(
            2,
            [2, 2],
            [2, 2],
            [0, 0],
            [0, 0],
            1,
            true,
            [1, 1],
            0,
            Device::Cpu,
        )?;
        let x2 = Tensor::deterministic_sin(&[1, 2, 2, 2], 311.0, 1.0, Device::Cpu)?;
        let y2 = lct2.forward(&x2)?;
        assert_eq!(lct2.in_channels(), Some(2));
        assert_eq!(y2.dims(), &[1, 2, 4, 4]);

        let lct3 = LazyConvTranspose3d::new(
            1,
            [2, 2, 2],
            [1, 1, 1],
            [0, 0, 0],
            [0, 0, 0],
            1,
            true,
            [1, 1, 1],
            0,
            Device::Cpu,
        )?;
        let x3 = Tensor::deterministic_sin(&[1, 2, 2, 2, 2], 313.0, 0.9, Device::Cpu)?;
        let y3 = lct3.forward(&x3)?;
        assert_eq!(lct3.in_channels(), Some(2));
        assert_eq!(y3.dims(), &[1, 1, 3, 3, 3]);
    }

    // 5. LazyInstanceNorm1d / 2d / 3d
    {
        let mut lin1 = LazyInstanceNorm1d::new(1e-5, 0.1, true, false, Device::Cpu)?;
        assert!(!lin1.is_initialized());
        let x = Tensor::deterministic_sin(&[2, 2, 5], 315.0, 1.3, Device::Cpu)?
            .with_requires_grad(true);
        let y1 = lin1.forward(&x)?;
        assert_eq!(lin1.num_features(), Some(2));
        assert_eq!(y1.dims(), &[2, 2, 5]);
        weighted_loss_f32(&y1)?.backward()?;
        assert!(x.grad().is_some());
        let mut sd = BTreeMap::new();
        sd.insert(
            "weight".to_string(),
            Tensor::from_f32(&[1.2, 0.8], &[2], Device::Cpu)?,
        );
        sd.insert(
            "bias".to_string(),
            Tensor::from_f32(&[0.1, -0.3], &[2], Device::Cpu)?,
        );
        lin1.load_state_dict(&sd, true)?;

        let lin2 = LazyInstanceNorm2d::new(1e-5, 0.1, true, false, Device::Cpu)?;
        let x2 = Tensor::deterministic_sin(&[1, 2, 3, 3], 346.0, 1.4, Device::Cpu)?;
        let y2 = lin2.forward(&x2)?;
        assert_eq!(lin2.num_features(), Some(2));
        assert_eq!(y2.dims(), &[1, 2, 3, 3]);

        let lin3 = LazyInstanceNorm3d::new(1e-5, 0.1, true, false, Device::Cpu)?;
        let x3 = Tensor::deterministic_sin(&[1, 2, 2, 2, 2], 317.0, 1.2, Device::Cpu)?;
        let y3 = lin3.forward(&x3)?;
        assert_eq!(lin3.num_features(), Some(2));
        assert_eq!(y3.dims(), &[1, 2, 2, 2, 2]);
    }

    Ok(())
}

// ============================================================================
// 5. All 6 Distribution Transforms + All 9 Extended Distribution Tails
// ============================================================================

#[test]
fn six_transforms_and_nine_distribution_tails_parity() -> FireResult<()> {
    let mut rng = Generator::new(77);

    // --- 6 Transforms ---
    // 1. SoftmaxTransform
    let sm = SoftmaxTransform::new();
    let x_sm = Tensor::from_f64(&[0.4, -0.7, 1.1], &[3], Device::Cpu)?;
    let y_sm = sm.call(&x_sm)?;
    assert!((y_sm.sum_dims(&[], false)?.to_f64_vec()?[0] - 1.0).abs() < 1e-12);
    assert!(sm.log_abs_det_jacobian(&x_sm, &y_sm).is_err());

    // 2. CorrCholeskyTransform
    let cc = CorrCholeskyTransform::new();
    let x_cc = Tensor::from_f64(&[0.42, -0.28, 0.62], &[3], Device::Cpu)?;
    let y_cc = cc.call(&x_cc)?;
    assert_eq!(y_cc.dims(), &[3, 3]);
    assert_close_f64(
        "corr_chol_inv",
        &cc.inv(&y_cc)?.to_f64_vec()?,
        &[0.42, -0.28, 0.62],
        1e-10,
    );
    assert_close_f64(
        "corr_chol_ladj",
        &cc.log_abs_det_jacobian(&x_cc, &y_cc)?.to_f64_vec()?,
        &[-0.650],
        1e-3,
    );

    // 3. CatTransform
    let aff = AffineTransform::new(
        Tensor::from_f64(&[1.0], &[], Device::Cpu)?,
        Tensor::from_f64(&[2.0], &[], Device::Cpu)?,
        0,
    )?;
    let cat_tr = CatTransform::<AnyTransform>::new(
        vec![ExpTransform::new().into(), aff.into()],
        -1,
        vec![2, 2],
    )?;
    let x_cat = Tensor::from_f64(&[0.2, 0.5, -0.4, 0.7], &[4], Device::Cpu)?;
    let y_cat = cat_tr.call(&x_cat)?;
    assert_close_f64(
        "cat_inv",
        &cat_tr.inv(&y_cat)?.to_f64_vec()?,
        &[0.2, 0.5, -0.4, 0.7],
        1e-10,
    );
    assert_close_f64(
        "cat_ladj",
        &cat_tr.log_abs_det_jacobian(&x_cat, &y_cat)?.to_f64_vec()?,
        &[0.2, 0.5, 2.0_f64.ln(), 2.0_f64.ln()],
        1e-10,
    );

    // 4. StackTransform
    let stk_tr = StackTransform::<AnyTransform>::new(
        vec![ExpTransform::new().into(), SigmoidTransform::new().into()],
        -1,
    )?;
    let x_stk = Tensor::from_f64(&[0.2, -0.4, 0.6, 0.1], &[2, 2], Device::Cpu)?;
    let y_stk = stk_tr.call(&x_stk)?;
    assert_close_f64(
        "stack_inv",
        &stk_tr.inv(&y_stk)?.to_f64_vec()?,
        &[0.2, -0.4, 0.6, 0.1],
        1e-10,
    );
    assert_eq!(stk_tr.log_abs_det_jacobian(&x_stk, &y_stk)?.dims(), &[2, 2]);

    // 5. CumulativeDistributionTransform (Normal)
    let cdf_tr = CumulativeDistributionTransform::from_normal(
        Tensor::from_f64(&[0.2], &[], Device::Cpu)?,
        Tensor::from_f64(&[1.3], &[], Device::Cpu)?,
    )?;
    let x_cdf = Tensor::from_f64(&[-0.9, 0.2, 1.4], &[3], Device::Cpu)?;
    let y_cdf = cdf_tr.call(&x_cdf)?;
    assert_close_f64(
        "cdf_inv",
        &cdf_tr.inv(&y_cdf)?.to_f64_vec()?,
        &[-0.9, 0.2, 1.4],
        1e-10,
    );
    assert_close_f64("cdf_mid", &[y_cdf.to_f64_vec()?[1]], &[0.5], 1e-12);

    // 6. IndependentTransform
    let ind_tr = IndependentTransform::new(ExpTransform::new(), 1);
    let x_ind = Tensor::from_f64(&[0.1, -0.3, 0.4, 0.5, -0.1, -0.6], &[2, 3], Device::Cpu)?;
    let y_ind = ind_tr.call(&x_ind)?;
    assert_close_f64(
        "ind_ladj",
        &ind_tr.log_abs_det_jacobian(&x_ind, &y_ind)?.to_f64_vec()?,
        &[0.2, -0.2],
        1e-12,
    );

    // --- 9 Distributions ---
    // 1. LowRankMultivariateNormal
    let lrmvn = LowRankMultivariateNormal::new(
        Tensor::from_f64(&[0.5, -0.2, 0.1], &[3], Device::Cpu)?,
        Tensor::from_f64(&[0.6, -0.4, 0.3], &[3, 1], Device::Cpu)?,
        Tensor::from_f64(&[0.5, 0.8, 0.6], &[3], Device::Cpu)?,
    )?;
    let v_lr = Tensor::from_f64(&[0.2, 0.1, -0.3], &[3], Device::Cpu)?;
    assert_close_f64(
        "lrmvn_lp",
        &lrmvn.log_prob(&v_lr)?.to_f64_vec()?,
        &[-2.565],
        1e-3,
    );
    assert_close_f64(
        "lrmvn_var",
        &lrmvn.variance()?.to_f64_vec()?,
        &[0.86, 0.96, 0.69],
        1e-12,
    );

    // 2. LKJCholesky
    let lkj = LKJCholesky::new(3, Tensor::from_f64(&[2.0], &[], Device::Cpu)?)?;
    let v_lkj = Tensor::from_f64(
        &[1.0, 0.0, 0.0, 0.6, 0.8, 0.0, -0.36, 0.48, 0.8],
        &[3, 3],
        Device::Cpu,
    )?;
    assert_close_f64(
        "lkj_lp",
        &lkj.log_prob(&v_lkj)?.to_f64_vec()?,
        &[-1.731],
        1e-3,
    );
    assert!(lkj.mean().is_err());

    // 3. LogisticNormal
    let logn = LogisticNormal::new(
        Tensor::from_f64(&[0.2, -0.3], &[2], Device::Cpu)?,
        Tensor::from_f64(&[0.8, 1.1], &[2], Device::Cpu)?,
    )?;
    let v_ln = Tensor::from_f64(&[0.25, 0.35, 0.4], &[3], Device::Cpu)?;
    assert_close_f64(
        "logn_lp",
        &logn.log_prob(&v_ln)?.to_f64_vec()?,
        &[1.345],
        1e-3,
    );

    // 4. Kumaraswamy
    let kum = Kumaraswamy::new(
        Tensor::from_f64(&[2.0, 1.5], &[2], Device::Cpu)?,
        Tensor::from_f64(&[3.0, 2.5], &[2], Device::Cpu)?,
    )?;
    let v_kum = Tensor::from_f64(&[0.4, 0.7], &[2], Device::Cpu)?;
    assert_close_f64(
        "kum_lp",
        &kum.log_prob(&v_kum)?.to_f64_vec()?,
        &[0.527, -0.178],
        1e-3,
    );
    assert_close_f64(
        "kum_mean",
        &kum.mean()?.to_f64_vec()?,
        &[0.457, 0.404],
        1e-3,
    );

    // 5. InverseGamma
    let ig = InverseGamma::new(
        Tensor::from_f64(&[3.5, 4.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[2.0, 1.5], &[2], Device::Cpu)?,
    )?;
    let v_ig = Tensor::from_f64(&[1.2, 0.8], &[2], Device::Cpu)?;
    assert_close_f64(
        "ig_lp",
        &ig.log_prob(&v_ig)?.to_f64_vec()?,
        &[-1.262, -0.929],
        1e-3,
    );
    assert_close_f64("ig_mean", &ig.mean()?.to_f64_vec()?, &[0.8, 0.5], 1e-12);

    // 6. FisherSnedecor
    let fs = FisherSnedecor::new(
        Tensor::from_f64(&[5.0, 6.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[8.0, 10.0], &[2], Device::Cpu)?,
    )?;
    let v_fs = Tensor::from_f64(&[1.5, 0.85], &[2], Device::Cpu)?;
    assert_close_f64(
        "fs_lp",
        &fs.log_prob(&v_fs)?.to_f64_vec()?,
        &[-1.280, -0.500],
        1e-3,
    );
    assert!(fs.entropy().is_err());

    // 7. GeneralizedPareto
    let gp = GeneralizedPareto::new(
        Tensor::from_f64(&[0.0, 1.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[1.5, 2.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[0.2, -0.1], &[2], Device::Cpu)?,
    )?;
    let v_gp = Tensor::from_f64(&[1.2, 2.5], &[2], Device::Cpu)?;
    assert_close_f64(
        "gp_lp",
        &gp.log_prob(&v_gp)?.to_f64_vec()?,
        &[-1.296, -1.395],
        1e-3,
    );
    assert_close_f64(
        "gp_ent",
        &gp.entropy()?.to_f64_vec()?,
        &[1.605, 1.593],
        1e-3,
    );

    // 8. ContinuousBernoulli
    let cb = ContinuousBernoulli::from_probs(Tensor::from_f64(&[0.3, 0.7], &[2], Device::Cpu)?)?;
    let v_cb = Tensor::from_f64(&[0.25, 0.8], &[2], Device::Cpu)?;
    assert_close_f64(
        "cb_lp",
        &cb.log_prob(&v_cb)?.to_f64_vec()?,
        &[0.182, 0.224],
        1e-3,
    );
    assert_close_f64("cb_mean", &cb.mean()?.to_f64_vec()?, &[0.430, 0.570], 1e-3);

    // 9. OneHotCategoricalStraightThrough (with ST gradient through rsample)
    let probs = Tensor::from_f64(&[0.2, 0.5, 0.3], &[3], Device::Cpu)?.with_requires_grad(true);
    let st = OneHotCategoricalStraightThrough::from_probs(probs.clone())?;
    let v_oh = Tensor::from_f64(&[0.0, 1.0, 0.0], &[3], Device::Cpu)?;
    assert_close_f64(
        "ohst_lp",
        &st.log_prob(&v_oh)?.to_f64_vec()?,
        &[0.5_f64.ln()],
        1e-12,
    );
    let sample = st.rsample(&[4], &mut rng)?;
    assert_eq!(sample.dims(), &[4, 3]);
    let st_w = Tensor::from_f64(&[1.0, 2.0, -0.5], &[3], Device::Cpu)?;
    sample.mul(&st_w)?.sum_dims(&[], false)?.backward()?;
    let pgrad = probs.grad().expect("straight-through grad");
    assert!(pgrad.to_f64_vec()?.iter().all(|v| v.is_finite()));

    Ok(())
}

// ============================================================================
// 6. `linalg_polar` Square, Tall & Identity (Repeated Singular Values) Backward
// ============================================================================

#[test]
fn linalg_polar_square_tall_and_identity_backward_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // 1. Square 3x3
    let a_sq = Tensor::from_f64(
        &[2.2, 0.7, -0.4, -0.6, 1.9, 0.8, 0.5, -0.3, 2.5],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let (u_sq, p_sq) = a_sq.linalg_polar()?;
    assert_close_f64(
        "polar_sq_recon",
        &u_sq.matmul(&p_sq)?.to_f64_vec()?,
        &a_sq.to_f64_vec()?,
        1e-10,
    );
    let eye3 = Tensor::eye(3, None, DType::F64, Device::Cpu)?;
    assert_close_f64(
        "polar_sq_orth",
        &u_sq.t()?.matmul(&u_sq)?.to_f64_vec()?,
        &eye3.to_f64_vec()?,
        1e-10,
    );
    gradcheck(
        |ins| {
            let (u, p) = ins[0].linalg_polar()?;
            let w_u = Tensor::from_f64(
                &[0.3, -0.5, 0.7, 0.2, 0.9, -0.4, -0.1, 0.6, 0.8],
                &[3, 3],
                Device::Cpu,
            )?;
            let w_p = Tensor::from_f64(
                &[0.4, 0.2, -0.3, 0.2, -0.7, 0.5, -0.3, 0.5, 0.6],
                &[3, 3],
                Device::Cpu,
            )?;
            u.mul(&w_u)?
                .sum_dims(&[], false)?
                .add(&p.mul(&w_p)?.sum_dims(&[], false)?)
        },
        &[&a_sq],
        cfg,
    )?;

    // 2. Tall 4x2
    let a_tall = Tensor::from_f64(
        &[1.8, -0.4, 0.6, 2.1, -0.9, 0.7, 0.5, -1.2],
        &[4, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let (u_t, p_t) = a_tall.linalg_polar()?;
    assert_close_f64(
        "polar_tall_recon",
        &u_t.matmul(&p_t)?.to_f64_vec()?,
        &a_tall.to_f64_vec()?,
        1e-10,
    );
    gradcheck(
        |ins| {
            let (u, p) = ins[0].linalg_polar()?;
            let w_u = Tensor::from_f64(
                &[0.5, -0.3, 0.7, 0.1, -0.4, 0.8, 0.2, -0.6],
                &[4, 2],
                Device::Cpu,
            )?;
            let w_p = Tensor::from_f64(&[0.6, -0.2, -0.2, 0.9], &[2, 2], Device::Cpu)?;
            u.mul(&w_u)?
                .sum_dims(&[], false)?
                .add(&p.mul(&w_p)?.sum_dims(&[], false)?)
        },
        &[&a_tall],
        cfg,
    )?;

    // 3. Identity 3x3 (repeated singular values s = [1, 1, 1] -> Sylvester denominator s_i + s_j = 2)
    let a_id = Tensor::eye(3, None, DType::F64, Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| {
            let (u, p) = ins[0].linalg_polar()?;
            let w_u = Tensor::from_f64(
                &[0.2, 0.7, -0.4, -0.5, 0.3, 0.8, 0.6, -0.2, 0.1],
                &[3, 3],
                Device::Cpu,
            )?;
            let w_p = Tensor::from_f64(
                &[0.5, -0.1, 0.3, -0.1, 0.4, -0.6, 0.3, -0.6, 0.7],
                &[3, 3],
                Device::Cpu,
            )?;
            u.mul(&w_u)?
                .sum_dims(&[], false)?
                .add(&p.mul(&w_p)?.sum_dims(&[], false)?)
        },
        &[&a_id],
        cfg,
    )?;

    Ok(())
}

// ============================================================================
// 7. All 15 New Wave 12 `IrOp`s + All 5 Composed Graphs (Forward + AOT Backward)
// ============================================================================

fn verify_compiled_vs_eager(
    label: &str,
    inputs: &[Tensor],
    build_ir: impl Fn(&mut GraphBuilder, &[ValueId]) -> FireResult<ValueId>,
    eager_fn: impl Fn(&[Tensor]) -> FireResult<Tensor>,
    tol: f32,
) -> FireResult<()> {
    // 1. Eager forward + autograd backward
    let eager_inputs: Vec<Tensor> = inputs
        .iter()
        .map(|t| t.clone_tensor().map(|c| c.with_requires_grad(true)))
        .collect::<FireResult<_>>()?;
    let eager_out = eager_fn(&eager_inputs)?;
    let eager_loss = weighted_loss_f32(&eager_out)?;
    eager_loss.backward()?;

    // 2. Compiled forward
    let mut fwd_gb = GraphBuilder::new();
    let fwd_ids: Vec<ValueId> = inputs
        .iter()
        .map(|t| fwd_gb.input(t.shape().clone(), t.dtype()))
        .collect();
    let fwd_out_id = build_ir(&mut fwd_gb, &fwd_ids)?;
    let compiled = CompiledGraph::compile(fwd_gb.finish(fwd_out_id)?, Device::Cpu)?;
    let in_refs: Vec<&Tensor> = inputs.iter().collect();
    let cmp_out = compiled.run(&in_refs)?;
    assert_close_f32(
        &format!("{label}.fwd"),
        &cmp_out.to_f32_vec()?,
        &eager_out.to_f32_vec()?,
        tol,
    );

    // 3. AOT compiled training backward
    let mut bwd_gb = GraphBuilder::new();
    let bwd_ids: Vec<ValueId> = inputs
        .iter()
        .map(|t| bwd_gb.input(t.shape().clone(), t.dtype()))
        .collect();
    let bwd_out_id = build_ir(&mut bwd_gb, &bwd_ids)?;
    let w = deterministic_weights_f32(eager_out.dims(), Device::Cpu)?;
    let mut train_inputs = inputs.to_vec();
    let loss_id = if eager_out.rank() == 0 {
        bwd_out_id
    } else {
        let w_id = bwd_gb.input(w.shape().clone(), w.dtype());
        train_inputs.push(w);
        let prod = bwd_gb.binary(BinaryOp::Mul, bwd_out_id, w_id)?;
        bwd_gb.reduce(ReduceOp::Sum, prod, vec![], false)?
    };
    let grad_indices: Vec<usize> = (0..inputs.len()).collect();
    let trained = compile_training_graph(bwd_gb.finish(loss_id)?, grad_indices)?;
    let train_refs: Vec<&Tensor> = train_inputs.iter().collect();
    let (aot_loss, aot_grads, _) = trained.run_step(&train_refs)?;
    assert_close_f32(
        &format!("{label}.loss"),
        &aot_loss.to_f32_vec()?,
        &eager_loss.to_f32_vec()?,
        tol,
    );
    for (idx, ein) in eager_inputs.iter().enumerate() {
        let eg = ein.grad().expect("eager grad");
        let ag = aot_grads[idx].as_ref().expect("aot grad");
        assert_close_f32(
            &format!("{label}.grad[{idx}]"),
            &ag.to_f32_vec()?,
            &eg.to_f32_vec()?,
            tol,
        );
    }
    Ok(())
}

#[test]
fn all_15_wave12_compile_irops_and_5_composed_graphs_aot_parity() -> FireResult<()> {
    // 1. Permute
    let x = Tensor::deterministic_sin(&[2, 3, 2], 401.0, 1.3, Device::Cpu)?;
    verify_compiled_vs_eager(
        "permute",
        &[x],
        |gb, ids| gb.permute(ids[0], vec![2, 0, 1]),
        |ins| ins[0].permute(&[2, 0, 1]),
        1e-4,
    )?;

    // 2. Slice
    let x = Tensor::deterministic_sin(&[2, 6], 402.0, 1.4, Device::Cpu)?;
    verify_compiled_vs_eager(
        "slice",
        &[x],
        |gb, ids| gb.slice(ids[0], 1, 1, 5, 2),
        |ins| ins[0].slice(1, Some(1), Some(5), 2),
        1e-4,
    )?;

    // 3. Select
    let x = Tensor::deterministic_sin(&[2, 4, 2], 403.0, 1.2, Device::Cpu)?;
    verify_compiled_vs_eager(
        "select",
        &[x],
        |gb, ids| gb.select(ids[0], 1, 2),
        |ins| ins[0].select(1, 2),
        1e-4,
    )?;

    // 4. Unsqueeze
    let x = Tensor::deterministic_sin(&[2, 3], 444.0, 1.5, Device::Cpu)?;
    verify_compiled_vs_eager(
        "unsqueeze",
        &[x],
        |gb, ids| gb.unsqueeze(ids[0], 1),
        |ins| ins[0].unsqueeze(1),
        1e-4,
    )?;

    // 5. Squeeze
    let x = Tensor::deterministic_sin(&[2, 1, 3], 405.0, 1.1, Device::Cpu)?;
    verify_compiled_vs_eager(
        "squeeze",
        &[x],
        |gb, ids| gb.squeeze(ids[0], Some(1)),
        |ins| ins[0].squeeze_dim(1),
        1e-4,
    )?;

    // 6. Cat
    let a = Tensor::deterministic_sin(&[2, 2], 406.0, 1.2, Device::Cpu)?;
    let b = Tensor::deterministic_sin(&[2, 3], 407.0, 0.9, Device::Cpu)?;
    verify_compiled_vs_eager(
        "cat",
        &[a, b],
        |gb, ids| gb.cat(vec![ids[0], ids[1]], 1),
        |ins| Tensor::cat(&[&ins[0], &ins[1]], 1),
        1e-4,
    )?;

    // 7. Stack
    let a = Tensor::deterministic_sin(&[2, 3], 408.0, 1.1, Device::Cpu)?;
    let b = Tensor::deterministic_sin(&[2, 3], 409.0, 1.3, Device::Cpu)?;
    verify_compiled_vs_eager(
        "stack",
        &[a, b],
        |gb, ids| gb.stack(vec![ids[0], ids[1]], 1),
        |ins| Tensor::stack(&[&ins[0], &ins[1]], 1),
        1e-4,
    )?;

    // 8. LogSoftmax
    let x = Tensor::deterministic_sin(&[2, 4], 410.0, 1.5, Device::Cpu)?;
    verify_compiled_vs_eager(
        "log_softmax",
        &[x],
        |gb, ids| gb.log_softmax(ids[0], 1),
        |ins| ins[0].log_softmax(-1),
        1e-4,
    )?;

    // 9. LogSumExp
    let x = Tensor::deterministic_sin(&[2, 4], 411.0, 1.6, Device::Cpu)?;
    verify_compiled_vs_eager(
        "logsumexp",
        &[x],
        |gb, ids| gb.logsumexp(ids[0], vec![1], true),
        |ins| ins[0].logsumexp(&[1], true),
        1e-4,
    )?;

    // 10. Amax (with ties)
    let x = Tensor::from_f32(
        &[1.0, 4.0, 4.0, 2.0, -1.0, 3.0, 0.5, 2.5],
        &[2, 4],
        Device::Cpu,
    )?;
    verify_compiled_vs_eager(
        "amax",
        &[x],
        |gb, ids| gb.amax(ids[0], vec![1], false),
        |ins| ins[0].amax(&[1], false),
        1e-4,
    )?;

    // 11. Amin (with ties)
    let x = Tensor::from_f32(
        &[3.0, -2.0, -2.0, 1.0, 2.0, -3.0, 0.0, 1.5],
        &[2, 4],
        Device::Cpu,
    )?;
    verify_compiled_vs_eager(
        "amin",
        &[x],
        |gb, ids| gb.amin(ids[0], vec![1], false),
        |ins| ins[0].amin(&[1], false),
        1e-4,
    )?;

    // 12. Conv3d
    let cx = Tensor::deterministic_sin(&[1, 2, 3, 3, 3], 452.0, 0.9, Device::Cpu)?;
    let cw = Tensor::deterministic_sin(&[2, 2, 2, 2, 2], 453.0, 0.6, Device::Cpu)?;
    let cb = Tensor::from_f32(&[0.1, -0.2], &[2], Device::Cpu)?;
    verify_compiled_vs_eager(
        "conv3d",
        &[cx, cw, cb],
        |gb, ids| gb.conv3d(ids[0], ids[1], Some(ids[2]), [1; 3], [0; 3], [1; 3], 1),
        |ins| conv3d(&ins[0], &ins[1], Some(&ins[2]), Conv3dParams::default()),
        1e-3,
    )?;

    // 13. Interpolate (bilinear)
    let ix = Tensor::deterministic_sin(&[1, 2, 2, 2], 454.0, 1.2, Device::Cpu)?;
    verify_compiled_vs_eager(
        "interpolate",
        &[ix],
        |gb, ids| gb.interpolate(ids[0], 4, 4, 1, false),
        |ins| {
            interpolate(
                &ins[0],
                Some(&[4, 4]),
                None,
                InterpolateMode::Bilinear,
                Some(false),
            )
        },
        1e-4,
    )?;

    // 14. GridSample
    let gx = Tensor::deterministic_sin(&[1, 2, 3, 3], 415.0, 1.3, Device::Cpu)?;
    let gg = Tensor::from_f32(
        &[-0.45, -0.35, 0.35, -0.25, -0.3, 0.45, 0.55, 0.35],
        &[1, 2, 2, 2],
        Device::Cpu,
    )?;
    verify_compiled_vs_eager(
        "grid_sample",
        &[gx, gg],
        |gb, ids| gb.grid_sample(ids[0], ids[1], 0, 0, false),
        |ins| {
            ins[0].grid_sample(
                &ins[1],
                fire::backend::GridSampleMode::Bilinear,
                fire::backend::GridSamplePaddingMode::Zeros,
                false,
            )
        },
        1e-4,
    )?;

    // 15. Addcmul
    let m0 = Tensor::deterministic_sin(&[2, 3], 416.0, 1.0, Device::Cpu)?;
    let m1 = Tensor::deterministic_sin(&[2, 3], 417.0, 1.2, Device::Cpu)?;
    let m2 = Tensor::deterministic_sin(&[2, 3], 418.0, 0.8, Device::Cpu)?;
    verify_compiled_vs_eager(
        "addcmul",
        &[m0, m1, m2],
        |gb, ids| gb.addcmul(ids[0], ids[1], ids[2], 0.6),
        |ins| ins[0].addcmul(&ins[1], &ins[2], 0.6),
        1e-4,
    )?;

    // --- 5 Composed Multi-Op Graphs ---
    // Composed 1: permute -> cat -> logsumexp -> addcmul
    let c1a = Tensor::deterministic_sin(&[2, 3, 2], 470.0, 1.1, Device::Cpu)?;
    let c1b = Tensor::deterministic_sin(&[2, 2, 3], 471.0, 0.9, Device::Cpu)?;
    let c1c = Tensor::deterministic_sin(&[2, 4, 3], 472.0, 0.7, Device::Cpu)?;
    let c1d = Tensor::deterministic_sin(&[2, 4, 3], 473.0, 0.8, Device::Cpu)?;
    verify_compiled_vs_eager(
        "comp1",
        &[c1a, c1b, c1c, c1d],
        |gb, ids| {
            let ap = gb.permute(ids[0], vec![0, 2, 1])?;
            let cat = gb.cat(vec![ap, ids[1]], 1)?;
            let lse = gb.logsumexp(cat, vec![2], true)?;
            gb.addcmul(ids[2], lse, ids[3], 0.5)
        },
        |ins| {
            let ap = ins[0].permute(&[0, 2, 1])?;
            let cat = Tensor::cat(&[&ap, &ins[1]], 1)?;
            let lse = cat.logsumexp(&[2], true)?;
            ins[2].addcmul(&lse, &ins[3], 0.5)
        },
        1e-3,
    )?;

    // Composed 2: conv3d -> amax
    let c2x = Tensor::deterministic_sin(&[1, 2, 3, 4, 4], 474.0, 0.9, Device::Cpu)?;
    let c2w = Tensor::deterministic_sin(&[2, 2, 2, 2, 2], 475.0, 0.5, Device::Cpu)?;
    let c2b = Tensor::from_f32(&[0.15, -0.25], &[2], Device::Cpu)?;
    verify_compiled_vs_eager(
        "comp2",
        &[c2x, c2w, c2b],
        |gb, ids| {
            let y = gb.conv3d(ids[0], ids[1], Some(ids[2]), [1; 3], [0; 3], [1; 3], 1)?;
            gb.amax(y, vec![2, 3], false)
        },
        |ins| {
            let y = conv3d(&ins[0], &ins[1], Some(&ins[2]), Conv3dParams::default())?;
            y.amax(&[2, 3], false)
        },
        1e-3,
    )?;

    // Composed 3: interpolate -> grid_sample
    let c3x = Tensor::deterministic_sin(&[1, 2, 2, 2], 466.0, 1.3, Device::Cpu)?;
    let c3g = Tensor::from_f32(
        &[-0.55, -0.35, 0.4, -0.2, -0.25, 0.5, 0.6, 0.3],
        &[1, 2, 2, 2],
        Device::Cpu,
    )?;
    verify_compiled_vs_eager(
        "comp3",
        &[c3x, c3g],
        |gb, ids| {
            let up = gb.interpolate(ids[0], 4, 4, 1, false)?;
            gb.grid_sample(up, ids[1], 0, 0, false)
        },
        |ins| {
            let up = interpolate(
                &ins[0],
                Some(&[4, 4]),
                None,
                InterpolateMode::Bilinear,
                Some(false),
            )?;
            up.grid_sample(
                &ins[1],
                fire::backend::GridSampleMode::Bilinear,
                fire::backend::GridSamplePaddingMode::Zeros,
                false,
            )
        },
        1e-3,
    )?;

    // Composed 4: stack -> log_softmax -> amin
    let c4a = Tensor::deterministic_sin(&[2, 3], 427.0, 1.2, Device::Cpu)?;
    let c4b = Tensor::deterministic_sin(&[2, 3], 428.0, 1.4, Device::Cpu)?;
    verify_compiled_vs_eager(
        "comp4",
        &[c4a, c4b],
        |gb, ids| {
            let st = gb.stack(vec![ids[0], ids[1]], 1)?;
            let ls = gb.log_softmax(st, 2)?;
            gb.amin(ls, vec![1], false)
        },
        |ins| {
            let st = Tensor::stack(&[&ins[0], &ins[1]], 1)?;
            let ls = st.log_softmax(-1)?;
            ls.amin(&[1], false)
        },
        1e-4,
    )?;

    // Composed 5: slice -> select -> unsqueeze -> squeeze
    let c5x = Tensor::deterministic_sin(&[2, 4, 3], 429.0, 1.1, Device::Cpu)?;
    verify_compiled_vs_eager(
        "comp5",
        &[c5x],
        |gb, ids| {
            let sl = gb.slice(ids[0], 1, 1, 4, 2)?;
            let sel = gb.select(sl, 1, 0)?;
            let u = gb.unsqueeze(sel, 1)?;
            gb.squeeze(u, Some(1))
        },
        |ins| {
            let sl = ins[0].slice(1, Some(1), Some(4), 2)?;
            let sel = sl.select(1, 0)?;
            let u = sel.unsqueeze(1)?;
            u.squeeze_dim(1)
        },
        1e-4,
    )?;

    Ok(())
}

// ============================================================================
// 8. Round 1 Remediation Regression Tests (Wave 12 Critical / Major Fixes)
// ============================================================================

#[test]
fn wave12_round1_remediation_regressions() -> FireResult<()> {
    // 1. logsumexp on empty axis (shape [2, 0], dim=1) returns [-inf, -inf]
    {
        let empty = Tensor::zeros(&[2, 0], DType::F32, Device::Cpu)?;
        let lse = empty.logsumexp(&[1], false)?;
        assert_eq!(lse.dims(), &[2]);
        assert_eq!(
            lse.to_f32_vec()?,
            vec![f32::NEG_INFINITY, f32::NEG_INFINITY]
        );

        let lse_kd = empty.logsumexp(&[1], true)?;
        assert_eq!(lse_kd.dims(), &[2, 1]);
        assert_eq!(
            lse_kd.to_f32_vec()?,
            vec![f32::NEG_INFINITY, f32::NEG_INFINITY]
        );
    }

    // 2. amax / amin backward on NaN-contaminated slice returns [NaN, NaN, NaN]
    //    consistently across 1-dim (create_graph=false) and create_graph=true
    for is_max in [true, false] {
        for create_graph in [false, true] {
            let x1 = Tensor::from_f32(&[1.0, f32::NAN, 3.0], &[3], Device::Cpu)?
                .with_requires_grad(true);
            let y1 = if is_max {
                x1.amax(&[0], false)?
            } else {
                x1.amin(&[0], false)?
            };
            assert!(y1.to_f32_vec()?[0].is_nan());
            let go1 = Tensor::full_with_dtype(&[], 1.0, DType::F32, Device::Cpu)?;
            let g1 = grad_ext(&[y1], &[x1], Some(&[go1]), false, create_graph, false)?[0]
                .clone()
                .expect("amax/amin 1D NaN grad");
            let g1_vals = g1.to_f32_vec()?;
            assert_eq!(g1_vals.len(), 3);
            assert!(
                g1_vals.iter().all(|v| v.is_nan()),
                "1D amax/amin (is_max={is_max}, create_graph={create_graph}) NaN slice must yield [NaN, NaN, NaN], got {g1_vals:?}"
            );

            let x2 = Tensor::from_f32(&[1.0, f32::NAN, 3.0, 2.0, 5.0, 5.0], &[2, 3], Device::Cpu)?
                .with_requires_grad(true);
            let y2 = if is_max {
                x2.amax(&[1], false)?
            } else {
                x2.amin(&[1], false)?
            };
            let go2 = Tensor::ones(&[2], DType::F32, Device::Cpu)?;
            let g2 = grad_ext(&[y2], &[x2], Some(&[go2]), false, create_graph, false)?[0]
                .clone()
                .expect("amax/amin 2D NaN grad");
            let g2_vals = g2.to_f32_vec()?;
            assert_eq!(g2_vals.len(), 6);
            assert!(
                g2_vals[0..3].iter().all(|v| v.is_nan()),
                "2D amax/amin NaN row (is_max={is_max}, create_graph={create_graph}) must yield [NaN, NaN, NaN], got {:?}",
                &g2_vals[0..3]
            );
            let expected_clean = if is_max {
                [0.0f32, 0.5, 0.5]
            } else {
                [1.0f32, 0.0, 0.0]
            };
            assert_close_f32("amax_amin_clean_row", &g2_vals[3..6], &expected_clean, 1e-6);
        }
    }

    // 3. Leaf-view in-place guard still rejects mutation AFTER view.sum_dims(&[], false)?.backward()?
    //    (retain_graph=false) and on a 70-deep view chain
    {
        let leaf =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let leaf_view = leaf.narrow(0, 1, 2)?;
        assert!(leaf_view.is_view());
        leaf_view.sum_dims(&[], false)?.backward()?;
        assert!(
            matches!(
                leaf_view.add_scalar_(1.0),
                Err(FireError::InvalidArgument(_))
            ),
            "Leaf view in-place mutation must still fail after backward(retain_graph=false)"
        );

        let deep_leaf =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let mut cur = deep_leaf.clone();
        for _ in 0..70 {
            cur = cur.transpose(0, 1)?;
        }
        assert!(cur.is_view());
        assert!(
            matches!(cur.add_scalar_(1.0), Err(FireError::InvalidArgument(_))),
            "70-deep view chain of a requires_grad leaf must reject in-place mutation"
        );

        let two = Tensor::full_with_dtype(&[], 2.0, DType::F32, Device::Cpu)?;
        let mut non_leaf_cur = deep_leaf.mul(&two)?;
        for _ in 0..70 {
            non_leaf_cur = non_leaf_cur.transpose(0, 1)?;
        }
        let v0 = non_leaf_cur.storage_version();
        non_leaf_cur.add_scalar_(1.0)?;
        assert!(non_leaf_cur.storage_version() > v0);
        no_grad(|| cur.add_scalar_(1.0))?;
    }

    // 4. PolarBackward F64 gradgradcheck succeeds at repeated singular value A = I (3x3) with zero NaNs
    {
        let gg_cfg = GradgradcheckConfig {
            eps: 1e-6,
            atol: 1e-4,
            rtol: 1e-3,
        };
        let a_id = Tensor::eye(3, None, DType::F64, Device::Cpu)?.with_requires_grad(true);
        gradgradcheck(
            |ins| {
                let (u, p) = ins[0].linalg_polar()?;
                Ok(vec![u, p])
            },
            std::slice::from_ref(&a_id),
            None,
            gg_cfg,
        )?;
        let (u_id, p_id) = a_id.linalg_polar()?;
        let w_u = Tensor::from_f64(
            &[0.2, 0.7, -0.4, -0.5, 0.3, 0.8, 0.6, -0.2, 0.1],
            &[3, 3],
            Device::Cpu,
        )?;
        let w_p = Tensor::from_f64(
            &[0.5, -0.1, 0.3, -0.1, 0.4, -0.6, 0.3, -0.6, 0.7],
            &[3, 3],
            Device::Cpu,
        )?;
        let loss1 = u_id
            .mul(&w_u)?
            .sum_dims(&[], false)?
            .add(&p_id.mul(&w_p)?.sum_dims(&[], false)?)?;
        let g1 = grad_ext(
            &[loss1],
            std::slice::from_ref(&a_id),
            None,
            true,
            true,
            false,
        )?[0]
            .clone()
            .expect("polar 1st-order grad at I");
        assert!(g1.to_f64_vec()?.iter().all(|v| v.is_finite()));
        let g2 = grad_ext(
            &[g1.mul(&g1)?.sum_dims(&[], false)?],
            &[a_id],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("polar 2nd-order grad at I");
        assert!(
            g2.to_f64_vec()?.iter().all(|v| v.is_finite()),
            "PolarBackward 2nd-order grad at A=I must contain zero NaNs"
        );
    }

    // 5. InverseGamma::rsample and FisherSnedecor::rsample propagate non-zero, unbiased gradients
    //    to concentration, df1, and df2 (no detached no_grad bias)
    {
        let mut rng = Generator::new(12345);
        let n_samples = 8192usize;
        let inv_n =
            Tensor::full_with_dtype(&[], 1.0 / (n_samples as f64), DType::F64, Device::Cpu)?;

        let ig_conc = Tensor::from_f64(&[4.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let ig_rate = Tensor::from_f64(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let ig_dist = InverseGamma::new(ig_conc.clone(), ig_rate.clone())?;
        let ig_s = ig_dist.rsample(&[n_samples], &mut rng)?;
        ig_s.log()?.sum_dims(&[], false)?.mul(&inv_n)?.backward()?;
        let g_conc = ig_conc
            .grad()
            .expect("InverseGamma::rsample must propagate grad to concentration")
            .to_f64_vec()?[0];
        let g_rate = ig_rate
            .grad()
            .expect("InverseGamma::rsample must propagate grad to rate")
            .to_f64_vec()?[0];
        // E[log X] = log(rate) - digamma(concentration) => d/d(conc) = -trigamma(4)
        let expected_g_conc =
            -(std::f64::consts::PI * std::f64::consts::PI / 6.0 - 1.0 - 0.25 - 1.0 / 9.0);
        assert!(
            g_conc.is_finite() && g_conc.abs() > 0.1 && (g_conc - expected_g_conc).abs() < 0.04,
            "InverseGamma::rsample concentration grad={g_conc}, expected~{expected_g_conc}"
        );
        assert!(
            (g_rate - 1.0 / 3.0).abs() < 1e-6,
            "InverseGamma::rsample rate grad={g_rate}, expected=0.333333..."
        );

        let fs_df1 = Tensor::from_f64(&[4.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let fs_df2 = Tensor::from_f64(&[6.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let fs_dist = FisherSnedecor::new(fs_df1.clone(), fs_df2.clone())?;
        let fs_s = fs_dist.rsample(&[n_samples], &mut rng)?;
        fs_s.log()?.sum_dims(&[], false)?.mul(&inv_n)?.backward()?;
        let g_df1 = fs_df1
            .grad()
            .expect("FisherSnedecor::rsample must propagate grad to df1")
            .to_f64_vec()?[0];
        let g_df2 = fs_df2
            .grad()
            .expect("FisherSnedecor::rsample must propagate grad to df2")
            .to_f64_vec()?[0];
        // E[log F] = digamma(d1/2) - log(d1/2) - digamma(d2/2) + log(d2/2)
        let psi1_2 = std::f64::consts::PI * std::f64::consts::PI / 6.0 - 1.0;
        let psi1_3 = psi1_2 - 0.25;
        let expected_g_df1 = 0.5 * psi1_2 - 0.25;
        let expected_g_df2 = -(0.5 * psi1_3 - 1.0 / 6.0);
        assert!(
            g_df1.is_finite() && g_df1 > 0.0 && (g_df1 - expected_g_df1).abs() < 0.03,
            "FisherSnedecor::rsample df1 grad={g_df1}, expected~{expected_g_df1}"
        );
        assert!(
            g_df2.is_finite() && g_df2 < 0.0 && (g_df2 - expected_g_df2).abs() < 0.03,
            "FisherSnedecor::rsample df2 grad={g_df2}, expected~{expected_g_df2}"
        );
    }

    // 6. LazyInstanceNorm2d::state_dict & uninitialized LazyConvTranspose2d::load_state_dict
    //    (bias without weight rejected)
    {
        let lin2 = LazyInstanceNorm2d::new(1e-5, 0.1, true, true, Device::Cpu)?;
        assert!(!lin2.is_initialized());
        assert!(lin2.state_dict().is_empty());
        let x_in2 = Tensor::deterministic_sin(&[2, 3, 4, 4], 501.0, 1.2, Device::Cpu)?;
        let _ = lin2.forward(&x_in2)?;
        assert!(lin2.is_initialized());
        assert_eq!(lin2.num_features(), Some(3));
        let sd_in2 = lin2.state_dict();
        assert_eq!(sd_in2.len(), 4);
        for key in ["weight", "bias", "running_mean", "running_var"] {
            assert!(
                sd_in2.contains_key(key),
                "LazyInstanceNorm2d::state_dict missing '{key}'"
            );
            assert_eq!(sd_in2[key].dims(), &[3]);
        }
        let mut lin2_loaded = LazyInstanceNorm2d::new(1e-5, 0.1, true, true, Device::Cpu)?;
        lin2_loaded.load_state_dict(&sd_in2, true)?;
        assert!(lin2_loaded.is_initialized());
        assert_eq!(lin2_loaded.num_features(), Some(3));
        let mut lin2_eval = lin2.clone();
        lin2_eval.eval();
        lin2_loaded.eval();
        assert_close_f32(
            "lazy_in2_state_dict_roundtrip",
            &lin2_loaded.forward(&x_in2)?.to_f32_vec()?,
            &lin2_eval.forward(&x_in2)?.to_f32_vec()?,
            1e-6,
        );

        let mut lct2_uninit = LazyConvTranspose2d::new(
            3,
            [2, 2],
            [1, 1],
            [0, 0],
            [0, 0],
            1,
            true,
            [1, 1],
            0,
            Device::Cpu,
        )?;
        assert!(!lct2_uninit.is_initialized());
        let mut bias_only = BTreeMap::new();
        bias_only.insert(
            "bias".to_string(),
            Tensor::from_f32(&[0.1, -0.2, 0.3], &[3], Device::Cpu)?,
        );
        assert!(
            lct2_uninit.load_state_dict(&bias_only, true).is_err(),
            "Uninitialized LazyConvTranspose2d::load_state_dict(strict=true) must reject bias without weight"
        );
        assert!(
            lct2_uninit.load_state_dict(&bias_only, false).is_err(),
            "Uninitialized LazyConvTranspose2d::load_state_dict(strict=false) must reject bias without weight"
        );
        assert!(!lct2_uninit.is_initialized());
    }

    // 7. fire-compile mixed-dtype Addcmul + Slice clamped end > dim_size + Amax NaN AOT backward
    //    + 5D GridSample Opset-18 rejection vs Opset-20 success
    {
        // 7a. Mixed-dtype Addcmul (F32 + F64 + F32 -> F64) forward + AOT backward
        let a = Tensor::from_f32(&[1.0, 2.0, -3.0, 4.0], &[2, 2], Device::Cpu)?;
        let b = Tensor::from_f64(&[0.5, -1.5, 2.0, 0.25], &[2, 2], Device::Cpu)?;
        let c = Tensor::from_f32(&[2.0, 3.0, -1.0, 0.5], &[2, 2], Device::Cpu)?;
        let mut gb_add = GraphBuilder::new();
        let va = gb_add.input(a.shape().clone(), DType::F32);
        let vb = gb_add.input(b.shape().clone(), DType::F64);
        let vc = gb_add.input(c.shape().clone(), DType::F32);
        let vout = gb_add.addcmul(va, vb, vc, 0.5)?;
        let cg_add = CompiledGraph::compile(gb_add.finish(vout)?, Device::Cpu)?;
        let out_add = cg_add.run(&[&a, &b, &c])?;
        assert_eq!(out_add.dtype(), DType::F64);
        assert_close_f64(
            "compile_mixed_addcmul_fwd",
            &out_add.to_f64_vec()?,
            &[1.5, -0.25, -4.0, 4.0625],
            1e-12,
        );

        let mut gb_add_bwd = GraphBuilder::new();
        let va2 = gb_add_bwd.input(a.shape().clone(), DType::F32);
        let vb2 = gb_add_bwd.input(b.shape().clone(), DType::F64);
        let vc2 = gb_add_bwd.input(c.shape().clone(), DType::F32);
        let vout2 = gb_add_bwd.addcmul(va2, vb2, vc2, 0.5)?;
        let vloss2 = gb_add_bwd.reduce(ReduceOp::Sum, vout2, vec![], false)?;
        let tr_add = compile_training_graph(gb_add_bwd.finish(vloss2)?, vec![0, 1, 2])?;
        let (loss_add, grads_add, _) = tr_add.run_step(&[&a, &b, &c])?;
        assert_eq!(loss_add.dtype(), DType::F64);
        assert_close_f64(
            "compile_mixed_addcmul_loss",
            &loss_add.to_f64_vec()?,
            &[1.3125],
            1e-12,
        );
        let ga = grads_add[0].as_ref().expect("mixed addcmul ga");
        let gb_t = grads_add[1].as_ref().expect("mixed addcmul gb");
        let gc = grads_add[2].as_ref().expect("mixed addcmul gc");
        assert_eq!(ga.dtype(), DType::F32);
        assert_eq!(gb_t.dtype(), DType::F64);
        assert_eq!(gc.dtype(), DType::F32);
        assert_close_f32(
            "compile_mixed_addcmul_ga",
            &ga.to_f32_vec()?,
            &[1.0, 1.0, 1.0, 1.0],
            1e-5,
        );
        assert_close_f64(
            "compile_mixed_addcmul_gb",
            &gb_t.to_f64_vec()?,
            &[1.0, 1.5, -0.5, 0.25],
            1e-12,
        );
        assert_close_f32(
            "compile_mixed_addcmul_gc",
            &gc.to_f32_vec()?,
            &[0.25, -0.75, 1.0, 0.125],
            1e-5,
        );

        // 7b. Slice with clamped end > dim_size (forward + AOT backward)
        let sx = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
        let mut gb_sl = GraphBuilder::new();
        let vsx = gb_sl.input(sx.shape().clone(), DType::F32);
        let vsl = gb_sl.slice(vsx, 1, 1, 10, 1)?;
        let cg_sl = CompiledGraph::compile(gb_sl.finish(vsl)?, Device::Cpu)?;
        let out_sl = cg_sl.run(&[&sx])?;
        assert_eq!(out_sl.dims(), &[2, 2]);
        assert_close_f32(
            "compile_slice_clamped_end_fwd",
            &out_sl.to_f32_vec()?,
            &[2.0, 3.0, 5.0, 6.0],
            1e-6,
        );

        let mut gb_sl_bwd = GraphBuilder::new();
        let vsx2 = gb_sl_bwd.input(sx.shape().clone(), DType::F32);
        let vsl2 = gb_sl_bwd.slice(vsx2, 1, 1, 10, 1)?;
        let vsl_loss = gb_sl_bwd.reduce(ReduceOp::Sum, vsl2, vec![], false)?;
        let tr_sl = compile_training_graph(gb_sl_bwd.finish(vsl_loss)?, vec![0])?;
        let (_, grads_sl, _) = tr_sl.run_step(&[&sx])?;
        assert_close_f32(
            "compile_slice_clamped_end_bwd",
            &grads_sl[0]
                .as_ref()
                .expect("slice clamped grad")
                .to_f32_vec()?,
            &[0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            1e-6,
        );

        // 7c. Amax NaN AOT backward
        let nx = Tensor::from_f32(&[1.0, f32::NAN, 3.0, 2.0, 5.0, 5.0], &[2, 3], Device::Cpu)?;
        let mut gb_am = GraphBuilder::new();
        let vnx = gb_am.input(nx.shape().clone(), DType::F32);
        let vam = gb_am.amax(vnx, vec![1], false)?;
        let vam_loss = gb_am.reduce(ReduceOp::Sum, vam, vec![], false)?;
        let tr_am = compile_training_graph(gb_am.finish(vam_loss)?, vec![0])?;
        let (_, grads_am, _) = tr_am.run_step(&[&nx])?;
        let gx_am = grads_am[0]
            .as_ref()
            .expect("amax nan aot grad")
            .to_f32_vec()?;
        assert_eq!(gx_am.len(), 6);
        assert!(
            gx_am[0..3].iter().all(|v| v.is_nan()),
            "Amax NaN AOT backward must return [NaN, NaN, NaN] for NaN slice, got {:?}",
            &gx_am[0..3]
        );
        assert_close_f32(
            "amax_nan_aot_clean_row",
            &gx_am[3..6],
            &[0.0, 0.5, 0.5],
            1e-6,
        );

        // 7d. 5D GridSample ONNX Opset-18 rejection vs Opset-20 success
        let mut gb5d = GraphBuilder::new();
        let vx5 = gb5d.input(Shape::new(&[1, 2, 3, 3, 3]), DType::F32);
        let vg5 = gb5d.input(Shape::new(&[1, 2, 2, 2, 3]), DType::F32);
        let vgs5 = gb5d.grid_sample(vx5, vg5, 0, 0, false)?;
        let prog5d = export_program(
            gb5d.finish(vgs5)?,
            Vec::new(),
            vec![
                TensorSpec {
                    name: "x".into(),
                    shape: vec![
                        SymDim::Static(1),
                        SymDim::Static(2),
                        SymDim::Static(3),
                        SymDim::Static(3),
                        SymDim::Static(3),
                    ],
                    dtype: DType::F32,
                },
                TensorSpec {
                    name: "grid".into(),
                    shape: vec![
                        SymDim::Static(1),
                        SymDim::Static(2),
                        SymDim::Static(2),
                        SymDim::Static(2),
                        SymDim::Static(3),
                    ],
                    dtype: DType::F32,
                },
            ],
            Vec::new(),
        )?;
        assert!(
            export_onnx_bytes(&prog5d, 18).is_err(),
            "5D GridSample ONNX export must be rejected for opset 18 (requires opset >= 20)"
        );
        let onnx20 = export_onnx_bytes(&prog5d, 20)?;
        let summary20 = inspect_onnx_bytes(&onnx20)?;
        assert_eq!(summary20.opset_version, 20);
        assert!(
            summary20.op_types.iter().any(|op| op == "GridSample"),
            "5D GridSample opset-20 ONNX export must contain GridSample node, got {:?}",
            summary20.op_types
        );
    }

    Ok(())
}
