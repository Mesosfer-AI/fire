#![forbid(unsafe_code)]
//! Comprehensive Wave 11 (`dropin_completeness`) Rust integration test suite covering:
//! - Group 23: Safetensors checkpoint bundles (`save_checkpoint`/`load_checkpoint`), unified
//!   default RNG, runtime configuration, factories, and predicates.
//! - Group 24: Order statistics, NaN-safe reductions, covariance/correlation, `std_mean`/`var_mean`,
//!   elementary math, splits/views (`as_strided`), scatter/index/segment reductions, view-scatters,
//!   BLAS contractions + complex `vdot`, and F64 `gradcheck`.
//! - Group 25: End-to-end mock `Device::Cuda(99)` and `Device::Rocm(99)` execution across native
//!   and host-fallback ops plus unavailable-ordinal error verification (serialized via
//!   `TELEMETRY_LOCK`).
//! - Group 26: `linalg` completeness, `special`/`fft`/`windows`/`masked` tails, `nn` (`Lazy*`,
//!   `ParameterList`/`ParameterDict`, `LPPool*`, `FractionalMaxPool*`, `MaxUnpool*`, 3D pads,
//!   margin losses), `optim` (`Adamax`, `ASGD`, `Rprop`, `SparseAdam`) & schedulers,
//!   `distributions` (all 12 transforms + `biject_to` + `TransformedDistribution` + all 22
//!   extended distributions), and `sparse` (`SparseCscTensor`, `spdiags`, differentiable `spsolve`
//!   + `gradcheck`, `sparse_sum`/`sparse_softmax`/`sparse_log_softmax`).
//! - Live OpenCL iGPU zero-fallback gate (`dropin_igpu_zero_fallback_gate`, serialized via
//!   `TELEMETRY_LOCK`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use fire::backend::cuda::ops_dispatch::{
    install_test_cuda_context, new_mock_cuda_context, remove_test_cuda_context,
};
use fire::backend::rocm::ops_dispatch::{
    install_test_rocm_context, new_mock_rocm_context, remove_test_rocm_context,
};
use fire::backend::{
    execution_stats, igpu_is_available, QuantileInterp, ReductionMode, ScatterReduceMode,
    SegmentReduceMode,
};
use fire::distributions::{
    biject_to, AbsTransform, AffineTransform, AnyTransform, Binomial, Cauchy, Chi2,
    ComposeTransform, Constraint, Distribution, ExpTransform, Geometric, HalfCauchy, HalfNormal,
    IdentityTransform, Independent, LKJCholesky, LogNormal, LogisticNormal, LowerCholeskyTransform,
    MixtureSameFamily, Multinomial, NegativeBinomial, Normal, OneHotCategorical, Pareto, Poisson,
    PowerTransform, RelaxedBernoulli, RelaxedOneHotCategorical, ReshapeTransform, SigmoidTransform,
    SoftplusTransform, StickBreakingTransform, StudentT, TanhTransform, Transform,
    TransformedDistribution, VonMises, Weibull, Wishart,
};
use fire::masked::MaskedTensor;
use fire::nn::{
    load_checkpoint, pad3d_mode, save_checkpoint, save_safetensors, CheckpointValue, CircularPad3d,
    ConstantPad3d, FractionalMaxPool2d, FractionalMaxPool3d, Int4Linear, LPPool1d, LPPool2d,
    LPPool3d, LayerNorm, LazyBatchNorm1d, LazyBatchNorm2d, LazyBatchNorm3d, LazyConv1d, LazyConv2d,
    LazyConv3d, LazyLinear, Linear, MaxUnpool1d, MaxUnpool3d, MultiLabelMarginLoss,
    MultiLabelSoftMarginLoss, MultiMarginLoss, ParameterDict, ParameterList, RMSNorm,
    ReflectionPad3d, ReplicationPad3d, SoftMarginLoss, TripletMarginWithDistanceLoss, ZeroPad3d,
};
use fire::optim::{
    ASGDConfig, Adamax, AdamaxConfig, AnyScheduler, ChainedScheduler, ConstantLR,
    CosineAnnealingWarmRestarts, CyclicLR, ExponentialLR, LinearLR, MultiplicativeLR, Rprop,
    RpropConfig, SequentialLR, SparseAdam, SparseAdamConfig, ASGD,
};
use fire::signal::windows as sig_win;
use fire::sparse::{
    sparse_log_softmax, sparse_softmax, sparse_sum, spdiags, spsolve, spsolve_csc, SparseCooTensor,
    SparseCscTensor, SparseCsrTensor,
};
use fire::special;
use fire::tensor::ops::comp_scan_bitwise::{bitwise_and, bitwise_or, bitwise_xor, copysign, hypot};
use fire::tensor::ops::comp_search_grid::cdist;
use fire::tensor::ops::complex_fft::{complex, imag, real, FftNorm};
use fire::tensor::ops::dropin_factories_pred::{
    allclose, diag_embed, diagflat, eye, get_rng_state, isclose, isfinite, isneginf, isposinf,
    logical_xor, logspace, rand_like, randint_like, randn_like, randperm, set_rng_state, sgn,
    signbit, tensor_equal, tril_indices, triu_indices, unravel_index,
};
use fire::tensor::ops::linalg_dropin::{
    cholesky_solve, geqrf, linalg_cholesky_ex, linalg_householder_product, linalg_ldl_factor_ex,
    linalg_ldl_solve, linalg_lu_factor_ex, linalg_matrix_exp, linalg_matrix_power,
    linalg_matrix_rank, linalg_multi_dot, linalg_norm, linalg_solve_ex, linalg_tensorinv,
    linalg_tensorsolve, linalg_vecdot, lobpcg, ormqr, pca_lowrank, svd_lowrank,
};
use fire::tensor::ops::special_fft_masked_dropin::{
    hfft2, hfftn, ihfft2, ihfftn, masked_logaddexp, masked_median,
};
use fire::tensor::{gradcheck, GradcheckConfig, Tensor};
use fire::types::{
    get_default_device, get_default_dtype, get_float32_matmul_precision, get_num_threads,
    initial_seed, manual_seed, seed_random, set_default_device, set_default_dtype,
    set_float32_matmul_precision, set_num_threads, DType, Device, FireError, FireResult,
    Float32MatmulPrecision, Generator, Shape,
};

/// Serializes all tests that inspect global backend telemetry (`execution_stats`) or install
/// mock discrete GPU contexts so Group 25 NEVER races `dropin_igpu_zero_fallback_gate`.
static TELEMETRY_LOCK: Mutex<()> = Mutex::new(());

/// Serializes tests mutating global runtime defaults (`default_dtype`, `default_device`,
/// `num_threads`, `float32_matmul_precision`, default RNG).
static RUNTIME_STATE_LOCK: Mutex<()> = Mutex::new(());

static TEST_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(tag: &str) -> Self {
        let seq = TEST_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "fire_dropin_test_{}_{}_{}.safetensors",
            tag,
            std::process::id(),
            seq
        ));
        Self(path)
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct MockCudaGuard(usize);

impl Drop for MockCudaGuard {
    fn drop(&mut self) {
        let _ = remove_test_cuda_context(self.0);
    }
}

struct MockRocmGuard(usize);

impl Drop for MockRocmGuard {
    fn drop(&mut self) {
        let _ = remove_test_rocm_context(self.0);
    }
}

struct RuntimeStateRestoreGuard {
    dtype: DType,
    device: Device,
    threads: usize,
    precision: Float32MatmulPrecision,
    rng_state: Tensor,
}

impl RuntimeStateRestoreGuard {
    fn capture() -> FireResult<Self> {
        Ok(Self {
            dtype: get_default_dtype(),
            device: get_default_device(),
            threads: get_num_threads(),
            precision: get_float32_matmul_precision(),
            rng_state: get_rng_state()?,
        })
    }
}

impl Drop for RuntimeStateRestoreGuard {
    fn drop(&mut self) {
        let _ = set_default_dtype(self.dtype);
        set_default_device(self.device);
        let _ = set_num_threads(self.threads);
        set_float32_matmul_precision(self.precision);
        let _ = set_rng_state(&self.rng_state);
    }
}

fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        got.len(),
        expected.len()
    );
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
        } else if e.is_infinite() {
            assert!(
                g.is_infinite() && g.is_sign_positive() == e.is_sign_positive(),
                "{label}[{i}]: expected {e}, got {g}"
            );
        } else {
            let diff = (g - e).abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: got {g}, expected {e}, diff {diff} > tol {tol}"
            );
        }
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
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
        } else if e.is_infinite() {
            assert!(
                g.is_infinite() && g.is_sign_positive() == e.is_sign_positive(),
                "{label}[{i}]: expected {e}, got {g}"
            );
        } else {
            let diff = (g - e).abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: got {g}, expected {e}, diff {diff} > tol {tol}"
            );
        }
    }
}

fn det_f32(shape: &[usize], seed: f64, scale: f64, dev: Device) -> FireResult<Tensor> {
    let numel: usize = shape.iter().copied().product();
    let mut vals = Vec::with_capacity(numel);
    for i in 0..numel {
        vals.push((((i + 1) as f64 * 0.37 + seed * 1.13).sin() * scale) as f32);
    }
    Tensor::from_f32(&vals, shape, dev)
}

fn det_f64(shape: &[usize], seed: f64, scale: f64, dev: Device) -> FireResult<Tensor> {
    let numel: usize = shape.iter().copied().product();
    let mut vals = Vec::with_capacity(numel);
    for i in 0..numel {
        vals.push(((i + 1) as f64 * 0.37 + seed * 1.13).sin() * scale);
    }
    Tensor::from_f64(&vals, shape, dev)
}

fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    if out.rank() == 0 {
        return Ok(out.clone());
    }
    let numel = out.numel();
    let w = if out.dtype() == DType::F64 {
        let mut vals = Vec::with_capacity(numel);
        for i in 0..numel {
            vals.push(((i + 1) as f64 * 0.37 + 91.0 * 1.13).sin());
        }
        Tensor::from_f64(&vals, out.dims(), out.device())?
    } else {
        let mut vals = Vec::with_capacity(numel);
        for i in 0..numel {
            vals.push(((i + 1) as f64 * 0.37 + 91.0 * 1.13).sin() as f32);
        }
        let wf = Tensor::from_f32(&vals, out.dims(), out.device())?;
        if wf.dtype() == out.dtype() {
            wf
        } else {
            wf.to_dtype(out.dtype())?
        }
    };
    out.mul(&w)?.sum_dims(&[], false)
}

fn weighted_backward(out: &Tensor) -> FireResult<()> {
    weighted_loss(out)?.backward()
}

// ============================================================================
// Group 23: Checkpoints, Unified Default RNG, Runtime Config, Factories & Predicates
// ============================================================================

#[test]
fn group23_checkpoint_roundtrip_nested_special_complex_plain_and_map_location() -> FireResult<()> {
    let cpu = Device::Cpu;
    let bundle_file = TempFileGuard::new("bundle");
    let plain_file = TempFileGuard::new("plain");

    let w_f32 = Tensor::from_f32(&[1.25, -2.5, 3.75, 0.5], &[2, 2], cpu)?;
    let special_f64 = Tensor::from_f64(
        &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 42.25],
        &[5],
        cpu,
    )?;
    let c_re = Tensor::from_f32(&[1.0, -2.0, 3.5], &[3], cpu)?;
    let c_im = Tensor::from_f32(&[0.5, 4.0, -1.25], &[3], cpu)?;
    let z_c64 = complex(&c_re, &c_im)?;

    let mut nested = BTreeMap::new();
    nested.insert("null_v".to_string(), CheckpointValue::Null);
    nested.insert("flag".to_string(), CheckpointValue::Bool(true));
    nested.insert("step".to_string(), CheckpointValue::Int(2048));
    nested.insert("nan_scalar".to_string(), CheckpointValue::Float(f64::NAN));
    nested.insert(
        "inf_scalar".to_string(),
        CheckpointValue::Float(f64::INFINITY),
    );
    nested.insert(
        "ninf_scalar".to_string(),
        CheckpointValue::Float(f64::NEG_INFINITY),
    );
    nested.insert(
        "tag".to_string(),
        CheckpointValue::String("wave11-ckpt".to_string()),
    );
    nested.insert("weight".to_string(), CheckpointValue::Tensor(w_f32.clone()));
    nested.insert(
        "items".to_string(),
        CheckpointValue::List(vec![
            CheckpointValue::Tensor(special_f64.clone()),
            CheckpointValue::Tensor(z_c64.clone()),
            CheckpointValue::Int(-7),
        ]),
    );

    save_checkpoint(&bundle_file.0, &CheckpointValue::Map(nested))?;

    // Reload onto CPU and verify all leaves
    let loaded = load_checkpoint(&bundle_file.0, Some(cpu))?;
    let CheckpointValue::Map(root) = loaded else {
        panic!("expected Map root");
    };
    assert!(matches!(root.get("null_v"), Some(CheckpointValue::Null)));
    assert!(matches!(
        root.get("flag"),
        Some(CheckpointValue::Bool(true))
    ));
    assert!(matches!(root.get("step"), Some(CheckpointValue::Int(2048))));
    match root.get("nan_scalar") {
        Some(CheckpointValue::Float(v)) => assert!(v.is_nan()),
        other => panic!("expected NaN float, got {other:?}"),
    }
    match root.get("inf_scalar") {
        Some(CheckpointValue::Float(v)) => assert!(v.is_infinite() && v.is_sign_positive()),
        other => panic!("expected +Inf float, got {other:?}"),
    }
    match root.get("ninf_scalar") {
        Some(CheckpointValue::Float(v)) => assert!(v.is_infinite() && v.is_sign_negative()),
        other => panic!("expected -Inf float, got {other:?}"),
    }
    match root.get("tag") {
        Some(CheckpointValue::String(s)) => assert_eq!(s, "wave11-ckpt"),
        other => panic!("expected String, got {other:?}"),
    }
    match root.get("weight") {
        Some(CheckpointValue::Tensor(t)) => {
            assert_eq!(t.dims(), &[2, 2]);
            assert_eq!(t.device(), cpu);
            assert_close_f32("ckpt weight", &t.to_f32_vec()?, &w_f32.to_f32_vec()?, 0.0);
        }
        other => panic!("expected Tensor weight, got {other:?}"),
    }
    match root.get("items") {
        Some(CheckpointValue::List(list)) => {
            assert_eq!(list.len(), 3);
            let CheckpointValue::Tensor(sp_t) = &list[0] else {
                panic!("expected special f64 tensor");
            };
            assert_close_f64(
                "ckpt special f64",
                &sp_t.to_f64_vec()?,
                &special_f64.to_f64_vec()?,
                0.0,
            );
            let CheckpointValue::Tensor(ct) = &list[1] else {
                panic!("expected complex64 tensor");
            };
            assert_eq!(ct.dtype(), DType::Complex64);
            assert_close_f32(
                "ckpt c64 real",
                &real(ct)?.to_f32_vec()?,
                &c_re.to_f32_vec()?,
                0.0,
            );
            assert_close_f32(
                "ckpt c64 imag",
                &imag(ct)?.to_f32_vec()?,
                &c_im.to_f32_vec()?,
                0.0,
            );
            assert!(matches!(list[2], CheckpointValue::Int(-7)));
        }
        other => panic!("expected List items, got {other:?}"),
    }

    // map_location = Some(Device::Meta) loads zero-byte meta tensors with exact shapes/dtypes
    let meta_loaded = load_checkpoint(&bundle_file.0, Some(Device::Meta))?;
    let CheckpointValue::Map(meta_root) = meta_loaded else {
        panic!("expected Map root on Meta");
    };
    let Some(CheckpointValue::Tensor(mw)) = meta_root.get("weight") else {
        panic!("expected weight on Meta");
    };
    assert_eq!(mw.device(), Device::Meta);
    assert_eq!(mw.dims(), &[2, 2]);
    assert_eq!(mw.dtype(), DType::F32);

    // Plain safetensors file (without bundle metadata) loads as flat Map of tensors
    save_safetensors(&plain_file.0, &[("w", &w_f32)])?;
    let plain_loaded = load_checkpoint(&plain_file.0, Some(cpu))?;
    let CheckpointValue::Map(plain_map) = plain_loaded else {
        panic!("expected flat Map for plain safetensors");
    };
    let Some(CheckpointValue::Tensor(pw)) = plain_map.get("w") else {
        panic!("expected 'w' tensor from plain safetensors");
    };
    assert_close_f32(
        "plain safetensors",
        &pw.to_f32_vec()?,
        &w_f32.to_f32_vec()?,
        0.0,
    );

    Ok(())
}

#[test]
fn group23_unified_default_rng_and_runtime_config() -> FireResult<()> {
    let _lock = RUNTIME_STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RuntimeStateRestoreGuard::capture()?;

    // Unified default RNG: manual_seed / initial_seed / get_rng_state / set_rng_state / seed_random
    assert_eq!(manual_seed(4242), 4242);
    assert_eq!(initial_seed(), 4242);
    let saved = get_rng_state()?;
    assert_eq!(saved.dtype(), DType::U8);
    assert_eq!(saved.dims(), &[16]);

    let tmpl = Tensor::zeros(&[2, 4], DType::F32, Device::Cpu)?;
    let r1 = rand_like(&tmpl, None, None, None)?;
    let n1 = randn_like(&tmpl, None, None, None)?;
    let i1 = randint_like(&tmpl, -5, 10, Some(DType::I64), None, None)?;
    let p1 = randperm(8, None, DType::I64, Device::Cpu)?;

    set_rng_state(&saved)?;
    let r2 = rand_like(&tmpl, None, None, None)?;
    let n2 = randn_like(&tmpl, None, None, None)?;
    let i2 = randint_like(&tmpl, -5, 10, Some(DType::I64), None, None)?;
    let p2 = randperm(8, None, DType::I64, Device::Cpu)?;

    assert!(tensor_equal(&r1, &r2)?);
    assert!(tensor_equal(&n1, &n2)?);
    assert!(tensor_equal(&i1, &i2)?);
    assert!(tensor_equal(&p1, &p2)?);

    let new_s = seed_random();
    assert_eq!(initial_seed(), new_s);

    // Runtime defaults: default_dtype, default_device, num_threads, float32_matmul_precision
    set_default_dtype(DType::F64)?;
    assert_eq!(get_default_dtype(), DType::F64);
    assert!(matches!(
        set_default_dtype(DType::I32),
        Err(FireError::DTypeMismatch(_))
    ));

    set_default_device(Device::Meta);
    assert_eq!(get_default_device(), Device::Meta);
    set_default_device(Device::Cpu);
    assert_eq!(get_default_device(), Device::Cpu);

    set_num_threads(4)?;
    assert_eq!(get_num_threads(), 4);
    assert!(matches!(
        set_num_threads(0),
        Err(FireError::InvalidArgument(_))
    ));

    set_float32_matmul_precision(Float32MatmulPrecision::High);
    assert_eq!(get_float32_matmul_precision(), Float32MatmulPrecision::High);
    assert_eq!(
        Float32MatmulPrecision::parse("medium")?,
        Float32MatmulPrecision::Medium
    );
    set_float32_matmul_precision(Float32MatmulPrecision::Medium);
    assert_eq!(
        get_float32_matmul_precision(),
        Float32MatmulPrecision::Medium
    );

    Ok(())
}

#[test]
fn group23_factories_and_predicates_parity() -> FireResult<()> {
    let cpu = Device::Cpu;
    let mut rng = Generator::new(77);

    // eye
    let e = eye(3, Some(4), DType::F32, cpu)?;
    assert_eq!(e.dims(), &[3, 4]);
    assert_close_f32(
        "eye(3,4)",
        &e.to_f32_vec()?,
        &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        0.0,
    );

    // randperm & *_like
    let perm = randperm(6, Some(&mut rng), DType::I64, cpu)?;
    let mut perm_sorted = perm.to_i64_vec()?;
    perm_sorted.sort_unstable();
    assert_eq!(perm_sorted, vec![0, 1, 2, 3, 4, 5]);

    let tmpl = Tensor::zeros(&[3, 4], DType::F32, cpu)?;
    let rl = rand_like(&tmpl, None, None, Some(&mut rng))?;
    assert!(rl.to_f32_vec()?.iter().all(|&v| (0.0..1.0).contains(&v)));
    let rnl = randn_like(&tmpl, Some(DType::F64), None, Some(&mut rng))?;
    assert_eq!(rnl.dtype(), DType::F64);
    assert_eq!(rnl.dims(), &[3, 4]);
    let ril = randint_like(&tmpl, 2, 7, Some(DType::I32), None, Some(&mut rng))?;
    assert!(ril.to_i32_vec()?.iter().all(|&v| (2..7).contains(&v)));

    // logspace
    let ls = logspace(0.0, 3.0, 4, 2.0, DType::F32, cpu)?;
    assert_close_f32(
        "logspace base2",
        &ls.to_f32_vec()?,
        &[1.0, 2.0, 4.0, 8.0],
        1e-5,
    );

    // tril_indices & triu_indices
    let trl = tril_indices(3, 3, 0, DType::I64, cpu)?;
    assert_eq!(trl.dims(), &[2, 6]);
    assert_eq!(trl.to_i64_vec()?, vec![0, 1, 1, 2, 2, 2, 0, 0, 1, 0, 1, 2]);
    let tru = triu_indices(3, 3, 1, DType::I64, cpu)?;
    assert_eq!(tru.dims(), &[2, 3]);
    assert_eq!(tru.to_i64_vec()?, vec![0, 0, 1, 1, 2, 2]);

    // diag_embed & diagflat + backward
    let x_d = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], cpu)?.with_requires_grad(true);
    let de = diag_embed(&x_d, 1, -2, -1)?;
    assert_eq!(de.dims(), &[2, 3, 3]);
    weighted_backward(&de)?;
    assert!(x_d.grad().is_some());

    let x_df = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], cpu)?.with_requires_grad(true);
    let df = diagflat(&x_df, -1)?;
    assert_eq!(df.dims(), &[4, 4]);
    weighted_backward(&df)?;
    assert!(x_df.grad().is_some());

    // unravel_index
    let flat_idx = Tensor::from_i64(&[0, 5, 11, 23], &[4], cpu)?;
    let coords = unravel_index(&flat_idx, &[2, 3, 4])?;
    assert_eq!(coords.len(), 3);
    assert_eq!(coords[0].to_i64_vec()?, vec![0, 0, 0, 1]);
    assert_eq!(coords[1].to_i64_vec()?, vec![0, 1, 2, 2]);
    assert_eq!(coords[2].to_i64_vec()?, vec![0, 1, 3, 3]);
    assert!(unravel_index(&flat_idx, &[2, 0]).is_err());

    // Predicates: isfinite, isposinf, isneginf, signbit, sgn (real + complex), logical_xor, isclose, allclose, tensor_equal
    let sp = Tensor::from_f32(
        &[0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
        &[5],
        cpu,
    )?;
    assert_eq!(
        isfinite(&sp)?.to_bool_vec()?,
        vec![true, true, false, false, false]
    );
    assert_eq!(
        isposinf(&sp)?.to_bool_vec()?,
        vec![false, false, true, false, false]
    );
    assert_eq!(
        isneginf(&sp)?.to_bool_vec()?,
        vec![false, false, false, true, false]
    );
    assert_eq!(
        signbit(&sp)?.to_bool_vec()?[0..4],
        [false, true, false, true]
    );

    let z = complex(
        &Tensor::from_f32(&[3.0, 0.0, -4.0], &[3], cpu)?,
        &Tensor::from_f32(&[4.0, 0.0, 3.0], &[3], cpu)?,
    )?;
    let zs = sgn(&z)?;
    assert_close_f32(
        "complex sgn real",
        &real(&zs)?.to_f32_vec()?,
        &[0.6, 0.0, -0.8],
        1e-5,
    );
    assert_close_f32(
        "complex sgn imag",
        &imag(&zs)?.to_f32_vec()?,
        &[0.8, 0.0, 0.6],
        1e-5,
    );

    let ba = Tensor::from_bool(&[true, true, false, false], &[4], cpu)?;
    let bb = Tensor::from_bool(&[true, false, true, false], &[4], cpu)?;
    assert_eq!(
        logical_xor(&ba, &bb)?.to_bool_vec()?,
        vec![false, true, true, false]
    );

    let ca = Tensor::from_f32(&[1.0, f32::NAN, 3.0, f32::INFINITY], &[4], cpu)?;
    let cb = Tensor::from_f32(&[1.000001, f32::NAN, 4.0, f32::INFINITY], &[4], cpu)?;
    assert_eq!(
        isclose(&ca, &cb, 1e-4, 1e-6, true)?.to_bool_vec()?,
        vec![true, true, false, true]
    );
    assert!(!allclose(&ca, &cb, 1e-4, 1e-6, true)?);
    assert!(allclose(&ca, &ca, 1e-5, 1e-8, true)?);
    assert!(!allclose(&ca, &ca, 1e-5, 1e-8, false)?);
    assert!(!tensor_equal(&ca, &ca)?);
    assert!(tensor_equal(&e, &e)?);

    Ok(())
}

// ============================================================================
// Group 24: Order Stats, Elementary Math, Splits/Views, Scatter/Segment & BLAS
// ============================================================================

#[test]
fn group24_order_stats_nan_cov_std_mean_and_gradcheck() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = GradcheckConfig {
        eps: 1e-5,
        atol: 1e-4,
        rtol: 1e-3,
    };

    // median & median_dim (ties pick lower index / lower median)
    let xm = Tensor::from_f64(&[2.0, 1.0, 3.0, 4.0, 9.0, 5.0, 8.0, 6.0], &[2, 4], cpu)?;
    let m_all = xm.median()?;
    assert_close_f64("median scalar", &m_all.to_f64_vec()?, &[4.0], 1e-12);
    let (mv, mi) = xm.median_dim(1, false)?;
    assert_close_f64("median_dim vals", &mv.to_f64_vec()?, &[2.0, 6.0], 1e-12);
    assert_eq!(mi.to_i64_vec()?, vec![0, 3]);

    // gradcheck on median_dim (strictly distinct entries for smooth local derivative)
    let x_gc = Tensor::from_f64(&[2.1, 0.7, 3.4, 5.2, 8.9, 4.3, 7.6, 6.1], &[2, 4], cpu)?
        .with_requires_grad(true);
    gradcheck(|ins| Ok(ins[0].median_dim(1, false)?.0), &[&x_gc], cfg)?;

    // quantile across ALL 5 QuantileInterp modes + gradcheck
    let xq = Tensor::from_f64(&[10.0, 20.0, 40.0, 80.0], &[4], cpu)?;
    let modes = [
        (QuantileInterp::Linear, 19.0),
        (QuantileInterp::Lower, 10.0),
        (QuantileInterp::Higher, 20.0),
        (QuantileInterp::Midpoint, 15.0),
        (QuantileInterp::Nearest, 20.0),
    ];
    for (mode, expected) in modes {
        let out = xq.quantile(&[0.3], true, None, false, mode)?;
        assert_close_f64(
            &format!("quantile {mode:?}"),
            &out.to_f64_vec()?,
            &[expected],
            1e-9,
        );
        let xq_g = Tensor::from_f64(&[10.2, 20.7, 40.1, 80.5], &[4], cpu)?.with_requires_grad(true);
        gradcheck(
            |ins| ins[0].quantile(&[0.3, 0.7], false, Some(0), false, mode),
            &[&xq_g],
            cfg,
        )?;
    }

    // nanmedian, nanquantile, nansum, nanmean
    let xnan = Tensor::from_f64(
        &[f64::NAN, 1.0, 3.0, 7.0, 2.0, f64::NAN, f64::NAN, 6.0],
        &[2, 4],
        cpu,
    )?;
    let (nmv, _) = xnan.nanmedian_dim(1, false)?;
    assert_close_f64("nanmedian_dim", &nmv.to_f64_vec()?, &[3.0, 2.0], 1e-12);
    let nq = xnan.nanquantile(&[0.5], true, Some(1), false, QuantileInterp::Linear)?;
    assert_close_f64("nanquantile", &nq.to_f64_vec()?, &[3.0, 4.0], 1e-12);
    let ns = xnan.nansum(Some(&[1]), false)?;
    assert_close_f64("nansum", &ns.to_f64_vec()?, &[11.0, 8.0], 1e-12);
    let nm = xnan.nanmean(Some(&[1]), false)?;
    assert_close_f64("nanmean", &nm.to_f64_vec()?, &[11.0 / 3.0, 4.0], 1e-12);

    // mode with ties (picks smallest tied value) & kthvalue + gradcheck
    let xmode = Tensor::from_f64(&[2.0, 1.0, 2.0, 1.0, 5.0, 3.0, 5.0, 5.0], &[2, 4], cpu)?;
    let (mval, _midx) = xmode.mode(1, false)?;
    assert_close_f64("mode ties", &mval.to_f64_vec()?, &[1.0, 5.0], 1e-12);

    let (kv, ki) = xm.kthvalue(2, 1, false)?;
    assert_close_f64("kthvalue", &kv.to_f64_vec()?, &[2.0, 6.0], 1e-12);
    assert_eq!(ki.to_i64_vec()?, vec![0, 3]);
    gradcheck(|ins| Ok(ins[0].kthvalue(2, 1, false)?.0), &[&x_gc], cfg)?;

    // cov, corrcoef, std_mean, var_mean + gradcheck
    let xcov = det_f64(&[3, 5], 2.0, 2.0, cpu)?.with_requires_grad(true);
    let c_mat = xcov.cov(1, None, None)?;
    assert_eq!(c_mat.dims(), &[3, 3]);
    gradcheck(|ins| ins[0].cov(1, None, None), &[&xcov], cfg)?;
    gradcheck(|ins| ins[0].corrcoef(), &[&xcov], cfg)?;
    gradcheck(
        |ins| {
            let (s, m) = ins[0].std_mean(Some(&[1]), 1, false)?;
            s.add(&m)
        },
        &[&xcov],
        cfg,
    )?;
    gradcheck(
        |ins| {
            let (v, m) = ins[0].var_mean(Some(&[1]), 0, false)?;
            v.add(&m)
        },
        &[&xcov],
        cfg,
    )?;

    Ok(())
}

#[test]
fn group24_elementary_math_splits_views_and_gradcheck() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = GradcheckConfig {
        eps: 1e-5,
        atol: 1e-4,
        rtol: 1e-3,
    };

    let xp = Tensor::from_f64(&[0.5, 1.5, 4.0, 8.0], &[4], cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].log2(), &[&xp], cfg)?;
    gradcheck(|ins| ins[0].log10(), &[&xp], cfg)?;
    gradcheck(|ins| ins[0].deg2rad(), &[&xp], cfg)?;
    gradcheck(|ins| ins[0].rad2deg(), &[&xp], cfg)?;
    let xf = Tensor::from_f64(&[-2.75, -0.25, 0.4, 3.25], &[4], cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].frac(), &[&xf], cfg)?;

    let a = Tensor::from_f64(&[1.2, 2.5, 0.8, 3.3], &[4], cpu)?.with_requires_grad(true);
    let b = Tensor::from_f64(&[0.7, 3.1, 1.9, 2.1], &[4], cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].logaddexp(&ins[1]), &[&a, &b], cfg)?;
    gradcheck(|ins| ins[0].logaddexp2(&ins[1]), &[&a, &b], cfg)?;
    gradcheck(|ins| ins[0].fmax(&ins[1]), &[&a, &b], cfg)?;
    gradcheck(|ins| ins[0].fmin(&ins[1]), &[&a, &b], cfg)?;
    gradcheck(|ins| ins[0].float_power(&ins[1]), &[&a, &b], cfg)?;

    // fmax/fmin ignore NaN
    let fn_a = Tensor::from_f32(&[f32::NAN, 2.0, -1.0, f32::NAN], &[4], cpu)?;
    let fn_b = Tensor::from_f32(&[1.0, f32::NAN, 3.0, f32::NAN], &[4], cpu)?;
    assert_close_f32(
        "fmax nan",
        &fn_a.fmax(&fn_b)?.to_f32_vec()?,
        &[1.0, 2.0, 3.0, f32::NAN],
        1e-6,
    );
    assert_close_f32(
        "fmin nan",
        &fn_a.fmin(&fn_b)?.to_f32_vec()?,
        &[1.0, 2.0, -1.0, f32::NAN],
        1e-6,
    );

    // float_power promotes F32 to F64
    let fp_out = Tensor::from_f32(&[2.0, 3.0], &[2], cpu)?.float_power(&Tensor::from_f32(
        &[3.0, 2.0],
        &[2],
        cpu,
    )?)?;
    assert_eq!(fp_out.dtype(), DType::F64);
    assert_close_f64("float_power", &fp_out.to_f64_vec()?, &[8.0, 9.0], 1e-12);

    // hsplit, vsplit, dsplit, atleast_1d/2d/3d, ravel, overlapping as_strided + gradcheck
    let m2 = det_f32(&[4, 6], 1.0, 1.0, cpu)?;
    assert_eq!(m2.hsplit_sections(3)?.len(), 3);
    assert_eq!(m2.hsplit_indices(&[2, 5])?.len(), 3);
    assert_eq!(m2.vsplit_sections(2)?.len(), 2);
    assert_eq!(m2.vsplit_indices(&[1, 3])?.len(), 3);
    let m3 = det_f32(&[2, 2, 4], 2.0, 1.0, cpu)?;
    assert_eq!(m3.dsplit_sections(2)?.len(), 2);
    assert_eq!(m3.dsplit_indices(&[1, 3])?.len(), 3);

    let sc = Tensor::full(&[], 3.0f32, cpu)?;
    assert_eq!(sc.atleast_1d()?.dims(), &[1]);
    assert_eq!(sc.atleast_2d()?.dims(), &[1, 1]);
    assert_eq!(sc.atleast_3d()?.dims(), &[1, 1, 1]);
    assert_eq!(m2.transpose(0, 1)?.ravel()?.dims(), &[24]);

    let x_str =
        Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6], cpu)?.with_requires_grad(true);
    let view = x_str.as_strided(&[3, 2], &[1, 1], Some(1))?;
    assert_close_f64(
        "as_strided view",
        &view.to_f64_vec()?,
        &[2.0, 3.0, 3.0, 4.0, 4.0, 5.0],
        1e-12,
    );
    gradcheck(
        |ins| ins[0].as_strided(&[3, 2], &[1, 1], Some(1)),
        &[&x_str],
        cfg,
    )?;

    Ok(())
}

#[test]
fn group24_scatter_index_segment_view_scatters_and_gradcheck() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = GradcheckConfig {
        eps: 1e-5,
        atol: 1e-4,
        rtol: 1e-3,
    };

    // scatter_reduce: ALL 5 modes x include_self={true, false} + gradcheck
    let idx = Tensor::from_i64(&[0, 1, 0, 1], &[4], cpu)?;
    for mode in [
        ScatterReduceMode::Sum,
        ScatterReduceMode::Prod,
        ScatterReduceMode::Mean,
        ScatterReduceMode::Amax,
        ScatterReduceMode::Amin,
    ] {
        for include_self in [true, false] {
            let inp = Tensor::from_f64(&[1.5, 2.3, 3.7], &[3], cpu)?.with_requires_grad(true);
            let src = Tensor::from_f64(&[0.9, 4.1, 2.8, 1.2], &[4], cpu)?.with_requires_grad(true);
            gradcheck(
                |ins| ins[0].scatter_reduce(0, &idx, &ins[1], mode, include_self),
                &[&inp, &src],
                cfg,
            )?;
        }
    }

    // scatter_reduce amax tie backward: 2 tied winners split gradient 0.5 / 0.5
    {
        let inp = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], cpu)?.with_requires_grad(true);
        let src = Tensor::from_f64(&[6.0, 6.0, 2.0, 1.0], &[4], cpu)?.with_requires_grad(true);
        let idx_t = Tensor::from_i64(&[0, 0, 1, 2], &[4], cpu)?;
        let out = inp.scatter_reduce(0, &idx_t, &src, ScatterReduceMode::Amax, false)?;
        assert_close_f64(
            "scatter amax tie fwd",
            &out.to_f64_vec()?,
            &[6.0, 2.0, 1.0],
            1e-12,
        );
        out.sum_dims(&[], false)?.backward()?;
        let gs = src.grad().expect("src grad").to_f64_vec()?;
        assert_close_f64("scatter amax tie bwd", &gs, &[0.5, 0.5, 1.0, 1.0], 1e-12);
    }

    // index_reduce + gradcheck
    let ir_in = det_f64(&[3, 2], 5.0, 1.5, cpu)?.with_requires_grad(true);
    let ir_src = det_f64(&[3, 2], 6.0, 1.5, cpu)?.with_requires_grad(true);
    let ir_idx = Tensor::from_i64(&[0, 2, 0], &[3], cpu)?;
    gradcheck(
        |ins| ins[0].index_reduce(0, &ir_idx, &ins[1], ScatterReduceMode::Mean, true),
        &[&ir_in, &ir_src],
        cfg,
    )?;

    // segment_reduce: lengths, offsets, empty segment, and gradcheck
    let seg_data =
        Tensor::from_f64(&[1.2, 2.5, 0.7, 3.9, 1.8], &[5], cpu)?.with_requires_grad(true);
    let seg_lens = Tensor::from_i64(&[2, 3], &[2], cpu)?;
    let seg_offs = Tensor::from_i64(&[0, 2, 5], &[3], cpu)?;
    for mode in [
        SegmentReduceMode::Sum,
        SegmentReduceMode::Prod,
        SegmentReduceMode::Mean,
        SegmentReduceMode::Max,
        SegmentReduceMode::Min,
    ] {
        let by_len = seg_data.segment_reduce(mode, Some(&seg_lens), None, 0, None)?;
        let by_off = seg_data.segment_reduce(mode, None, Some(&seg_offs), 0, None)?;
        assert_close_f64(
            &format!("segment_reduce {mode:?} lengths vs offsets"),
            &by_len.to_f64_vec()?,
            &by_off.to_f64_vec()?,
            1e-12,
        );
        gradcheck(
            |ins| ins[0].segment_reduce(mode, Some(&seg_lens), None, 0, None),
            &[&seg_data],
            cfg,
        )?;
    }
    // Empty segment handling with initial value
    let empty_lens = Tensor::from_i64(&[2, 0, 3], &[3], cpu)?;
    let empty_out = seg_data.segment_reduce(
        SegmentReduceMode::Sum,
        Some(&empty_lens),
        None,
        0,
        Some(10.0),
    )?;
    assert_close_f64(
        "segment_reduce empty initial",
        &empty_out.to_f64_vec()?,
        &[13.7, 10.0, 16.4],
        1e-12,
    );

    // take, put, put_, masked_scatter, unique_consecutive, select_scatter, slice_scatter, diagonal_scatter + gradcheck
    let t_in = det_f64(&[2, 3], 7.0, 1.5, cpu)?.with_requires_grad(true);
    let t_idx = Tensor::from_i64(&[0, 5, 2, 0], &[2, 2], cpu)?;
    gradcheck(|ins| ins[0].take(&t_idx), &[&t_in], cfg)?;

    let p_idx = Tensor::from_i64(&[0, 5, 0], &[3], cpu)?;
    let p_src = Tensor::from_f64(&[1.5, -2.0, 0.7], &[3], cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| ins[0].put(&p_idx, &ins[1], true),
        &[&t_in, &p_src],
        cfg,
    )?;

    // In-place put_
    let mut mut_t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], cpu)?;
    mut_t.put_(
        &Tensor::from_i64(&[1, 3], &[2], cpu)?,
        &Tensor::from_f32(&[10.0, 20.0], &[2], cpu)?,
        true,
    )?;
    assert_close_f32(
        "put_ in-place",
        &mut_t.to_f32_vec()?,
        &[1.0, 12.0, 3.0, 24.0],
        1e-6,
    );

    // masked_scatter + gradcheck
    let ms_mask = Tensor::from_bool(&[true, false, true, false, true, false], &[2, 3], cpu)?;
    let ms_src = Tensor::from_f64(&[9.0, 8.0, 7.0, 6.0], &[4], cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| ins[0].masked_scatter(&ms_mask, &ins[1]),
        &[&t_in, &ms_src],
        cfg,
    )?;

    // unique_consecutive
    let uc_in = Tensor::from_f32(&[1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 3.0], &[7], cpu)?;
    let (uvals, uinv, ucnts) = uc_in.unique_consecutive(true, true, None)?;
    assert_close_f32(
        "unique_consecutive vals",
        &uvals.to_f32_vec()?,
        &[1.0, 2.0, 1.0, 3.0],
        0.0,
    );
    assert_eq!(uinv.expect("inv").to_i64_vec()?, vec![0, 0, 1, 1, 1, 2, 3]);
    assert_eq!(ucnts.expect("cnts").to_i64_vec()?, vec![2, 3, 1, 1]);

    // select_scatter, slice_scatter, diagonal_scatter + gradcheck
    let ss_src = Tensor::from_f64(&[7.0, 8.0], &[2], cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| ins[0].select_scatter(&ins[1], 1, 1),
        &[&t_in, &ss_src],
        cfg,
    )?;

    let sl_in = det_f64(&[2, 6], 8.0, 1.0, cpu)?.with_requires_grad(true);
    let sl_src = det_f64(&[2, 2], 9.0, 1.0, cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| ins[0].slice_scatter(&ins[1], 1, Some(1), Some(5), 2),
        &[&sl_in, &sl_src],
        cfg,
    )?;

    let ds_in = det_f64(&[3, 3], 10.0, 1.0, cpu)?.with_requires_grad(true);
    let ds_src = Tensor::from_f64(&[9.0, 10.0], &[2], cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| ins[0].diagonal_scatter(&ins[1], 1, 0, 1),
        &[&ds_in, &ds_src],
        cfg,
    )?;

    Ok(())
}

#[test]
fn group24_blas_contractions_complex_vdot_and_gradcheck() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = GradcheckConfig {
        eps: 1e-5,
        atol: 1e-4,
        rtol: 1e-3,
    };

    let b_inp = det_f64(&[2, 2, 3], 1.0, 0.7, cpu)?.with_requires_grad(true);
    let b1 = det_f64(&[2, 2, 4], 2.0, 0.7, cpu)?.with_requires_grad(true);
    let b2 = det_f64(&[2, 4, 3], 3.0, 0.7, cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].bmm(&ins[1]), &[&b1, &b2], cfg)?;
    gradcheck(
        |ins| ins[0].baddbmm(&ins[1], &ins[2], 0.5, 1.5),
        &[&b_inp, &b1, &b2],
        cfg,
    )?;

    let m1 = det_f64(&[2, 3], 4.0, 1.0, cpu)?.with_requires_grad(true);
    let m2 = det_f64(&[3, 4], 5.0, 1.0, cpu)?.with_requires_grad(true);
    let v3 = det_f64(&[3], 6.0, 1.0, cpu)?.with_requires_grad(true);
    let v3b = det_f64(&[3], 7.0, 1.0, cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].mm(&ins[1]), &[&m1, &m2], cfg)?;
    gradcheck(|ins| ins[0].mv(&ins[1]), &[&m1, &v3], cfg)?;
    gradcheck(|ins| ins[0].dot(&ins[1]), &[&v3, &v3b], cfg)?;
    gradcheck(|ins| ins[0].vdot(&ins[1]), &[&v3, &v3b], cfg)?;
    gradcheck(|ins| ins[0].inner(&ins[1]), &[&m1, &v3], cfg)?;

    let a_in = det_f64(&[2, 3], 8.0, 0.8, cpu)?.with_requires_grad(true);
    let av1 = det_f64(&[2], 9.0, 1.0, cpu)?.with_requires_grad(true);
    let av2 = det_f64(&[3], 10.0, 1.0, cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| ins[0].addr(&ins[1], &ins[2], 0.5, 2.0),
        &[&a_in, &av1, &av2],
        cfg,
    )?;

    // Complex Hermitian vdot: sum(conj(a) * b)
    let za = complex(
        &Tensor::from_f32(&[1.0, 2.0], &[2], cpu)?,
        &Tensor::from_f32(&[3.0, -1.0], &[2], cpu)?,
    )?;
    let zb = complex(
        &Tensor::from_f32(&[2.0, -1.0], &[2], cpu)?,
        &Tensor::from_f32(&[1.0, 4.0], &[2], cpu)?,
    )?;
    // conj(1+3i)*(2+1i) + conj(2-1i)*(-1+4i) = (5-5i) + (-6+7i) = -1 + 2i
    let zv = za.vdot(&zb)?;
    assert_close_f32(
        "complex vdot real",
        &real(&zv)?.to_f32_vec()?,
        &[-1.0],
        1e-5,
    );
    assert_close_f32("complex vdot imag", &imag(&zv)?.to_f32_vec()?, &[2.0], 1e-5);

    // pdist + gradcheck
    let px = det_f64(&[4, 3], 11.0, 1.5, cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].pdist(2.0), &[&px], cfg)?;

    // Strict rank enforcement
    assert!(matches!(m1.bmm(&m2), Err(FireError::ShapeMismatch(_))));
    assert!(matches!(m1.dot(&m1), Err(FireError::ShapeMismatch(_))));

    Ok(())
}

// ============================================================================
// Group 25: Mock CUDA(99) & ROCm(99) End-to-End Execution & Fallback Telemetry
// ============================================================================

fn verify_mock_discrete_gpu(dev: Device, is_cuda: bool) -> FireResult<()> {
    let cpu = Device::Cpu;
    let label = if is_cuda { "cuda:99" } else { "rocm:99" };

    // 1. Unavailable ordinal must cleanly report BackendUnavailable
    let unavail = if is_cuda {
        Device::Cuda(55)
    } else {
        Device::Rocm(55)
    };
    let unavail_err = Tensor::zeros(&[4], DType::F32, unavail)
        .expect_err("unavailable discrete GPU ordinal must return BackendUnavailable");
    assert!(
        matches!(unavail_err, FireError::BackendUnavailable(_)),
        "{label}: expected BackendUnavailable for ordinal 55, got {unavail_err:?}"
    );

    // 2. Prepare CPU reference inputs
    let x_a_c = det_f32(&[4, 6], 1.0, 1.2, cpu)?;
    let x_b_c = det_f32(&[6, 5], 2.0, 1.2, cpu)?;
    let b3_a_c = det_f32(&[2, 3, 4], 3.0, 0.9, cpu)?;
    let b3_b_c = det_f32(&[2, 4, 5], 4.0, 0.9, cpu)?;
    let norm_x_c = det_f32(&[3, 8], 5.0, 1.3, cpu)?;
    let ln_c = LayerNorm::new(8, 1e-5, cpu)?;
    let rms_c = RMSNorm::new(8, 1e-5, cpu)?;

    let cd1_c = det_f32(&[4, 6], 6.0, 1.1, cpu)?;
    let cd2_c = det_f32(&[5, 6], 7.0, 1.1, cpu)?;

    let sp_pos_c = Tensor::from_f32(&[0.25, 0.75, 1.5, 2.5], &[4], cpu)?;
    let sp_y_c = Tensor::from_f32(&[1.2, 2.0, 0.5, 3.0], &[4], cpu)?;

    let bw_a_c = Tensor::from_i64(&[0x0F0F, 0x1234, -7, 1023], &[4], cpu)?;
    let bw_b_c = Tensor::from_i64(&[0x00FF, 0x0FF0, 15, 255], &[4], cpu)?;

    // Symmetric Int4Linear (zeros = None) runs natively on BOTH CUDA and ROCm
    let lin_q_src = Linear::new(8, 4, true, 99, cpu)?;
    let int4_c = Int4Linear::quantize_from_linear(&lin_q_src, 4, true)?;
    let int4_x_c = det_f32(&[3, 8], 8.0, 1.0, cpu)?;

    // Move inputs to target mock device
    let x_a_d = x_a_c.to_device(dev)?;
    let x_b_d = x_b_c.to_device(dev)?;
    let b3_a_d = b3_a_c.to_device(dev)?;
    let b3_b_d = b3_b_c.to_device(dev)?;
    let norm_x_d = norm_x_c.to_device(dev)?;
    let ln_d = ln_c.to_device(dev)?;
    let rms_d = rms_c.to_device(dev)?;
    let cd1_d = cd1_c.to_device(dev)?;
    let cd2_d = cd2_c.to_device(dev)?;
    let sp_pos_d = sp_pos_c.to_device(dev)?;
    let sp_y_d = sp_y_c.to_device(dev)?;
    let bw_a_d = bw_a_c.to_device(dev)?;
    let bw_b_d = bw_b_c.to_device(dev)?;
    let int4_x_d = int4_x_c.to_device(dev)?;
    let int4_wp_d = int4_c.weight_packed().to_device(dev)?;
    let int4_sc_d = int4_c.scales().to_device(dev)?;
    let int4_bias_d = int4_c.bias().expect("int4 bias").to_device(dev)?;

    // 3. Execute all natively covered ops and assert cpu_fallback_ops == 0
    let before = execution_stats();

    let mm2_d = x_a_d.matmul(&x_b_d)?;
    let mm3_d = b3_a_d.matmul(&b3_b_d)?;
    let sm_d = x_a_d.softmax(-1)?;
    let ln_out_d = ln_d.forward(&norm_x_d)?;
    let rms_out_d = rms_d.forward(&norm_x_d)?;
    let cd_d = cdist(&cd1_d, &cd2_d, 2.0)?;
    let entr_d = special::entr(&sp_pos_d)?;
    let exp2_d = special::exp2(&sp_pos_d)?;
    let ndtr_d = special::ndtr(&sp_pos_d)?;
    let sinc_d = special::sinc(&sp_pos_d)?;
    let i0_d = special::i0(&sp_pos_d)?;
    let xlogy_d = special::xlogy(&sp_pos_d, &sp_y_d)?;
    let hypot_d = hypot(&sp_pos_d, &sp_y_d)?;
    let copysign_d = copysign(&sp_pos_d, &sp_y_d)?;
    let band_d = bitwise_and(&bw_a_d, &bw_b_d)?;
    let bor_d = bitwise_or(&bw_a_d, &bw_b_d)?;
    let bxor_d = bitwise_xor(&bw_a_d, &bw_b_d)?;
    let int4_out_d =
        int4_x_d.int4_linear(&int4_wp_d, &int4_sc_d, None, Some(&int4_bias_d), 4, 8, 4)?;

    let after = execution_stats();
    assert_eq!(
        after
            .cpu_fallback_ops
            .saturating_sub(before.cpu_fallback_ops),
        0,
        "{label}: native covered ops must execute with zero CPU fallback (delta={})",
        after
            .cpu_fallback_ops
            .saturating_sub(before.cpu_fallback_ops)
    );
    let native_delta = if is_cuda {
        after.cuda_ops.saturating_sub(before.cuda_ops)
    } else {
        after.rocm_ops.saturating_sub(before.rocm_ops)
    };
    assert!(
        native_delta > 0,
        "{label}: expected native op counter > 0, got {native_delta}"
    );

    // 4. Verify exact numerical parity vs CPU
    assert_close_f32(
        &format!("{label} matmul 2d"),
        &mm2_d.to_f32_vec()?,
        &x_a_c.matmul(&x_b_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} matmul 3d"),
        &mm3_d.to_f32_vec()?,
        &b3_a_c.matmul(&b3_b_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} softmax"),
        &sm_d.to_f32_vec()?,
        &x_a_c.softmax(-1)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} LayerNorm"),
        &ln_out_d.to_f32_vec()?,
        &ln_c.forward(&norm_x_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} RMSNorm"),
        &rms_out_d.to_f32_vec()?,
        &rms_c.forward(&norm_x_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} cdist"),
        &cd_d.to_f32_vec()?,
        &cdist(&cd1_c, &cd2_c, 2.0)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} entr"),
        &entr_d.to_f32_vec()?,
        &special::entr(&sp_pos_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} exp2"),
        &exp2_d.to_f32_vec()?,
        &special::exp2(&sp_pos_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} ndtr"),
        &ndtr_d.to_f32_vec()?,
        &special::ndtr(&sp_pos_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} sinc"),
        &sinc_d.to_f32_vec()?,
        &special::sinc(&sp_pos_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} i0"),
        &i0_d.to_f32_vec()?,
        &special::i0(&sp_pos_c)?.to_f32_vec()?,
        1e-3,
    );
    assert_close_f32(
        &format!("{label} xlogy"),
        &xlogy_d.to_f32_vec()?,
        &special::xlogy(&sp_pos_c, &sp_y_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} hypot"),
        &hypot_d.to_f32_vec()?,
        &hypot(&sp_pos_c, &sp_y_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        &format!("{label} copysign"),
        &copysign_d.to_f32_vec()?,
        &copysign(&sp_pos_c, &sp_y_c)?.to_f32_vec()?,
        1e-6,
    );
    assert_eq!(
        band_d.to_i64_vec()?,
        bitwise_and(&bw_a_c, &bw_b_c)?.to_i64_vec()?
    );
    assert_eq!(
        bor_d.to_i64_vec()?,
        bitwise_or(&bw_a_c, &bw_b_c)?.to_i64_vec()?
    );
    assert_eq!(
        bxor_d.to_i64_vec()?,
        bitwise_xor(&bw_a_c, &bw_b_c)?.to_i64_vec()?
    );
    assert_close_f32(
        &format!("{label} int4_linear"),
        &int4_out_d.to_f32_vec()?,
        &int4_c.forward(&int4_x_c)?.to_f32_vec()?,
        1e-4,
    );

    // 5. End-to-end fire_nn::Linear + explicit host-fallback telemetry check
    let lin_c = Linear::new(6, 4, true, 123, cpu)?;
    let lin_d = lin_c.to_device(dev)?;
    let lin_out_d = lin_d.forward(&x_a_d)?;
    assert_close_f32(
        &format!("{label} Linear"),
        &lin_out_d.to_f32_vec()?,
        &lin_c.forward(&x_a_c)?.to_f32_vec()?,
        1e-4,
    );

    let fb_before = execution_stats();
    let argm_d = x_a_d.argmax_dim(1, false)?;
    let fb_after = execution_stats();
    if is_cuda {
        assert_eq!(
            fb_after.cpu_fallback_ops, fb_before.cpu_fallback_ops,
            "{label}: native CUDA argmax_dim must not increment cpu_fallback_ops"
        );
        assert!(
            fb_after.cuda_ops > fb_before.cuda_ops,
            "{label}: native CUDA argmax_dim must increment cuda_ops"
        );
        fire::backend::record_cpu_fallback_op();
        assert!(
            execution_stats().cpu_fallback_ops > fb_after.cpu_fallback_ops,
            "{label}: explicit host-fallback telemetry must increment cpu_fallback_ops cleanly"
        );
    } else {
        assert!(
            fb_after.cpu_fallback_ops > fb_before.cpu_fallback_ops,
            "{label}: host-fallback op (argmax_dim) must increment cpu_fallback_ops cleanly"
        );
    }
    assert_eq!(
        argm_d.to_i32_vec()?,
        x_a_c.argmax_dim(1, false)?.to_i32_vec()?
    );

    Ok(())
}

#[test]
fn group25_mock_cuda_and_rocm_end_to_end() -> FireResult<()> {
    let _telemetry = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    {
        let cuda_ctx = new_mock_cuda_context(99)?;
        let _prev = install_test_cuda_context(99, cuda_ctx);
        let _guard = MockCudaGuard(99);
        verify_mock_discrete_gpu(Device::Cuda(99), true)?;
    }

    {
        let rocm_ctx = new_mock_rocm_context(99)?;
        let _prev = install_test_rocm_context(99, rocm_ctx);
        let _guard = MockRocmGuard(99);
        verify_mock_discrete_gpu(Device::Rocm(99), false)?;
    }

    Ok(())
}

// ============================================================================
// Group 26: Linalg, Special/FFT/Windows/Masked, NN, Optim, Distributions, Sparse
// ============================================================================

#[test]
fn group26_linalg_completeness_and_gradcheck() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = GradcheckConfig {
        eps: 1e-5,
        atol: 1e-4,
        rtol: 1e-3,
    };

    // matrix_exp + Fréchet gradcheck
    let a_exp = Tensor::from_f64(
        &[0.2, -0.3, 0.1, 0.4, -0.1, 0.2, -0.2, 0.3, 0.15],
        &[3, 3],
        cpu,
    )?
    .with_requires_grad(true);
    let e_a = linalg_matrix_exp(&a_exp)?;
    let e_neg_a = linalg_matrix_exp(&a_exp.neg()?)?;
    let prod = e_a.matmul(&e_neg_a)?;
    let eye3 = eye(3, Some(3), DType::F64, cpu)?;
    assert_close_f64(
        "exp(A)*exp(-A) == I",
        &prod.to_f64_vec()?,
        &eye3.to_f64_vec()?,
        1e-10,
    );
    gradcheck(|ins| linalg_matrix_exp(&ins[0]), &[&a_exp], cfg)?;

    // matrix_power (-2, 0, 3) + gradcheck
    let a_spd = Tensor::from_f64(&[4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.5], &[3, 3], cpu)?
        .with_requires_grad(true);
    assert_close_f64(
        "matrix_power(0)",
        &linalg_matrix_power(&a_spd, 0)?.to_f64_vec()?,
        &eye3.to_f64_vec()?,
        1e-12,
    );
    gradcheck(|ins| linalg_matrix_power(&ins[0], -2), &[&a_spd], cfg)?;
    gradcheck(|ins| linalg_matrix_power(&ins[0], 3), &[&a_spd], cfg)?;

    // matrix_rank
    let rank2 = Tensor::from_f64(&[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 1.0, 2.0], &[3, 3], cpu)?;
    assert_eq!(
        linalg_matrix_rank(&rank2, None, None, false)?.to_i64_vec()?,
        vec![2]
    );

    // multi_dot + gradcheck
    let m1 = det_f64(&[2, 5], 21.0, 0.6, cpu)?.with_requires_grad(true);
    let m2 = det_f64(&[5, 3], 22.0, 0.6, cpu)?.with_requires_grad(true);
    let m3 = det_f64(&[3, 4], 23.0, 0.6, cpu)?.with_requires_grad(true);
    let md = linalg_multi_dot(&[&m1, &m2, &m3])?;
    assert_close_f64(
        "multi_dot",
        &md.to_f64_vec()?,
        &m1.matmul(&m2)?.matmul(&m3)?.to_f64_vec()?,
        1e-10,
    );
    gradcheck(
        |ins| linalg_multi_dot(&[&ins[0], &ins[1], &ins[2]]),
        &[&m1, &m2, &m3],
        cfg,
    )?;

    // vecdot (real & complex)
    let vx = det_f64(&[2, 3], 24.0, 1.0, cpu)?;
    let vy = det_f64(&[2, 3], 25.0, 1.0, cpu)?;
    assert_eq!(linalg_vecdot(&vx, &vy, -1)?.dims(), &[2]);
    let zx = complex(
        &det_f32(&[2, 3], 26.0, 1.0, cpu)?,
        &det_f32(&[2, 3], 27.0, 1.0, cpu)?,
    )?;
    let zy = complex(
        &det_f32(&[2, 3], 28.0, 1.0, cpu)?,
        &det_f32(&[2, 3], 29.0, 1.0, cpu)?,
    )?;
    assert_eq!(linalg_vecdot(&zx, &zy, -1)?.dims(), &[2]);

    // linalg_norm
    let nm_fro = linalg_norm(&a_spd, Some("fro"), None, false)?;
    let nm_nuc = linalg_norm(&a_spd, Some("nuc"), None, false)?;
    let nm_inf = linalg_norm(&a_spd, Some("inf"), None, false)?;
    assert!(nm_fro.to_f64_vec()?[0] > 0.0);
    assert!(nm_nuc.to_f64_vec()?[0] >= nm_fro.to_f64_vec()?[0]);
    assert!(nm_inf.to_f64_vec()?[0] > 0.0);

    // geqrf / householder_product / ormqr
    let rect = det_f64(&[4, 3], 30.0, 1.2, cpu)?;
    let (h, tau) = geqrf(&rect)?;
    let q = linalg_householder_product(&h, &tau)?;
    let r = h.narrow(0, 0, 3)?.triu(0)?;
    assert_close_f64(
        "geqrf Q@R == A",
        &q.matmul(&r)?.to_f64_vec()?,
        &rect.to_f64_vec()?,
        1e-10,
    );
    let c_rhs = det_f64(&[4, 2], 31.0, 1.0, cpu)?;
    let q_c = ormqr(&h, &tau, &c_rhs, true, false)?;
    let qt_c = ormqr(&h, &tau, &c_rhs, true, true)?;
    assert_close_f64(
        "ormqr Q^T(Q C) == C",
        &ormqr(&h, &tau, &q_c, true, true)?.to_f64_vec()?,
        &c_rhs.to_f64_vec()?,
        1e-10,
    );
    assert_close_f64(
        "ormqr Q(Q^T C) == C",
        &ormqr(&h, &tau, &qt_c, true, false)?.to_f64_vec()?,
        &c_rhs.to_f64_vec()?,
        1e-10,
    );

    // ldl_factor_ex / ldl_solve on indefinite symmetric matrix
    let sym_indef = Tensor::from_f64(
        &[2.0, 1.0, 0.0, 1.0, -3.0, 1.0, 0.0, 1.0, 4.0],
        &[3, 3],
        cpu,
    )?;
    let b_rhs = Tensor::from_f64(&[1.0, -2.0, 3.0], &[3, 1], cpu)?;
    let (ld, piv, ldl_info) = linalg_ldl_factor_ex(&sym_indef, false)?;
    assert_eq!(ldl_info.to_i32_vec()?, vec![0]);
    let x_ldl = linalg_ldl_solve(&ld, &piv, &b_rhs, false)?;
    assert_close_f64(
        "ldl_solve residual",
        &sym_indef.matmul(&x_ldl)?.to_f64_vec()?,
        &b_rhs.to_f64_vec()?,
        1e-10,
    );

    // cholesky_ex + cholesky_solve (SPD & non-SPD)
    let (chol_l, chol_info) = linalg_cholesky_ex(&a_spd, false)?;
    assert_eq!(chol_info.to_i32_vec()?, vec![0]);
    let x_chol = cholesky_solve(&b_rhs, &chol_l, false)?;
    assert_close_f64(
        "cholesky_solve residual",
        &a_spd.matmul(&x_chol)?.to_f64_vec()?,
        &b_rhs.to_f64_vec()?,
        1e-10,
    );
    let (_, bad_chol_info) = linalg_cholesky_ex(&sym_indef, false)?;
    assert!(bad_chol_info.to_i32_vec()?[0] > 0);

    // lu_factor_ex & solve_ex (nonsingular & singular)
    let (_, _, lu_info) = linalg_lu_factor_ex(&a_spd)?;
    assert_eq!(lu_info.to_i32_vec()?, vec![0]);
    let (x_sol, sol_info) = linalg_solve_ex(&a_spd, &b_rhs, true)?;
    assert_eq!(sol_info.to_i32_vec()?, vec![0]);
    assert_close_f64(
        "solve_ex residual",
        &a_spd.matmul(&x_sol)?.to_f64_vec()?,
        &b_rhs.to_f64_vec()?,
        1e-10,
    );
    let (_, sing_info) = linalg_solve_ex(&rank2, &b_rhs, true)?;
    assert!(sing_info.to_i32_vec()?[0] > 0);

    // tensorsolve & tensorinv
    let ta = Tensor::from_f64(
        &[
            3.0, 0.2, 0.1, 0.0, 0.1, 2.5, 0.0, 0.2, 0.0, 0.1, 2.8, 0.1, 0.2, 0.0, 0.1, 3.2,
        ],
        &[2, 2, 2, 2],
        cpu,
    )?;
    let tb = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], cpu)?;
    let tx = linalg_tensorsolve(&ta, &tb, None)?;
    assert_eq!(tx.dims(), &[2, 2]);
    let tinv = linalg_tensorinv(&ta, 2)?;
    assert_eq!(tinv.dims(), &[2, 2, 2, 2]);
    let tprod = ta.reshape(&[4, 4])?.matmul(&tinv.reshape(&[4, 4])?)?;
    assert_close_f64(
        "tensorinv identity",
        &tprod.to_f64_vec()?,
        &eye(4, Some(4), DType::F64, cpu)?.to_f64_vec()?,
        1e-10,
    );

    // svd_lowrank, pca_lowrank, lobpcg
    let low_mat = det_f64(&[6, 4], 35.0, 1.5, cpu)?;
    let (su, ss, sv) = svd_lowrank(&low_mat, Some(4), 6, None)?;
    let rec = su.matmul(&ss.diag(0)?)?.matmul(&sv.transpose(-2, -1)?)?;
    assert_close_f64(
        "svd_lowrank exact full q",
        &rec.to_f64_vec()?,
        &low_mat.to_f64_vec()?,
        1e-6,
    );

    let (pu, ps, pv) = pca_lowrank(&low_mat, Some(2), true, 4)?;
    assert_eq!(pu.dims(), &[6, 2]);
    assert_eq!(ps.dims(), &[2]);
    assert_eq!(pv.dims(), &[4, 2]);

    let (eigvals, eigvecs) = lobpcg(&a_spd, 2, None, None, None, true, 1e-8, 200)?;
    assert_eq!(eigvals.dims(), &[2]);
    assert_eq!(eigvecs.dims(), &[3, 2]);
    let lhs = a_spd.matmul(&eigvecs)?;
    let rhs = eigvecs.mul(&eigvals.unsqueeze(0)?)?;
    assert_close_f64(
        "lobpcg A V == V diag(lambda)",
        &lhs.to_f64_vec()?,
        &rhs.to_f64_vec()?,
        1e-5,
    );

    Ok(())
}

#[test]
fn group26_special_fft_windows_masked_tails() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = GradcheckConfig {
        eps: 1e-5,
        atol: 1e-4,
        rtol: 1e-3,
    };

    // Bessel / Airy + gradcheck
    let xp = Tensor::from_f64(&[0.4, 1.2, 2.5, 4.0], &[4], cpu)?.with_requires_grad(true);
    let _ = special::modified_bessel_i0(&xp)?;
    let _ = special::modified_bessel_i1(&xp)?;
    let _ = special::modified_bessel_k0(&xp)?;
    let _ = special::modified_bessel_k1(&xp)?;
    let _ = special::scaled_modified_bessel_k0(&xp)?;
    let _ = special::scaled_modified_bessel_k1(&xp)?;
    let _ = special::spherical_bessel_j0(&xp)?;
    let _ = special::airy_ai(&xp)?;

    gradcheck(|ins| special::modified_bessel_k0(&ins[0]), &[&xp], cfg)?;
    gradcheck(
        |ins| special::scaled_modified_bessel_k1(&ins[0]),
        &[&xp],
        cfg,
    )?;
    gradcheck(|ins| special::spherical_bessel_j0(&ins[0]), &[&xp], cfg)?;
    gradcheck(|ins| special::airy_ai(&ins[0]), &[&xp], cfg)?;

    // Chebyshev V/W and shifted T/U/V/W
    let cx = Tensor::from_f32(&[0.1, 0.5, 0.9], &[3], cpu)?;
    let cn = Tensor::from_i64(&[0, 2, 3], &[3], cpu)?;
    assert_eq!(special::chebyshev_polynomial_v(&cx, &cn)?.dims(), &[3]);
    assert_eq!(special::chebyshev_polynomial_w(&cx, &cn)?.dims(), &[3]);
    assert_eq!(
        special::shifted_chebyshev_polynomial_t(&cx, &cn)?.dims(),
        &[3]
    );
    assert_eq!(
        special::shifted_chebyshev_polynomial_u(&cx, &cn)?.dims(),
        &[3]
    );
    assert_eq!(
        special::shifted_chebyshev_polynomial_v(&cx, &cn)?.dims(),
        &[3]
    );
    assert_eq!(
        special::shifted_chebyshev_polynomial_w(&cx, &cn)?.dims(),
        &[3]
    );

    // Signal windows
    assert_eq!(sig_win::nuttall(7, true, DType::F32, cpu)?.dims(), &[7]);
    assert_eq!(
        sig_win::general_cosine(6, &[0.5, 0.5], false, DType::F32, cpu)?.dims(),
        &[6]
    );
    assert_eq!(
        sig_win::general_hamming(8, 0.54, true, DType::F32, cpu)?.dims(),
        &[8]
    );

    // Hermitian FFT 2D & ND round-trip
    let sig2 = det_f32(&[4, 4], 40.0, 1.0, cpu)?;
    let ih2 = ihfft2(&sig2, None, None, FftNorm::Backward)?;
    let h2 = hfft2(&ih2, Some([4, 4]), None, FftNorm::Backward)?;
    assert_close_f32(
        "hfft2(ihfft2(x)) == x",
        &h2.to_f32_vec()?,
        &sig2.to_f32_vec()?,
        1e-4,
    );

    let sig3 = det_f32(&[2, 4, 4], 41.0, 1.0, cpu)?;
    let ihn = ihfftn(&sig3, None, None, FftNorm::Ortho)?;
    let hn = hfftn(&ihn, Some(&[2, 4, 4]), None, FftNorm::Ortho)?;
    assert_close_f32(
        "hfftn(ihfftn(x)) == x",
        &hn.to_f32_vec()?,
        &sig3.to_f32_vec()?,
        1e-4,
    );

    // masked_median & masked_logaddexp with NaN isolation
    let mx = Tensor::from_f32(
        &[5.0, 1.0, f32::NAN, 9.0, 2.0, 8.0, 4.0, f32::NAN],
        &[2, 4],
        cpu,
    )?
    .with_requires_grad(true);
    let mm = Tensor::from_bool(
        &[true, true, false, true, false, true, true, false],
        &[2, 4],
        cpu,
    )?;
    let mmed = masked_median(&mx, &mm, Some(1), false)?;
    assert_close_f32(
        "masked_median",
        &mmed.data().to_f32_vec()?,
        &[5.0, 4.0],
        1e-6,
    );
    assert_eq!(mmed.mask().to_bool_vec()?, vec![true, true]);

    let ma_x = Tensor::from_f32(&[1.0, f32::NAN, 3.0, 4.0], &[4], cpu)?.with_requires_grad(true);
    let ma_m = Tensor::from_bool(&[true, false, true, true], &[4], cpu)?;
    let mb_x = Tensor::from_f32(&[0.5, 1.5, f32::NAN, 3.5], &[4], cpu)?.with_requires_grad(true);
    let mb_m = Tensor::from_bool(&[true, true, false, true], &[4], cpu)?;
    let mlae = masked_logaddexp(
        &MaskedTensor::new(ma_x.clone(), ma_m)?,
        &MaskedTensor::new(mb_x.clone(), mb_m)?,
    )?;
    assert_eq!(mlae.mask().to_bool_vec()?, vec![true, false, false, true]);
    mlae.data().sum_dims(&[], false)?.backward()?;
    let ga = ma_x.grad().expect("ma_x grad").to_f32_vec()?;
    assert!(
        ga.iter().all(|v| v.is_finite()),
        "masked_logaddexp grad must be finite"
    );

    Ok(())
}

#[test]
fn group26_nn_lazy_containers_pooling_pad3d_and_losses() -> FireResult<()> {
    let cpu = Device::Cpu;

    // Lazy* modules (deferred init on first forward)
    let ll = LazyLinear::new(5, true, 1, cpu)?;
    assert!(!ll.is_initialized());
    let yl = ll.forward(&det_f32(&[2, 4], 1.0, 1.0, cpu)?)?;
    assert!(ll.is_initialized());
    assert_eq!(yl.dims(), &[2, 5]);
    assert_eq!(ll.parameters().len(), 2);

    let lc1 = LazyConv1d::new(4, 3, 1, 1, 1, 1, true, 2, cpu)?;
    assert!(!lc1.is_initialized());
    assert_eq!(
        lc1.forward(&det_f32(&[2, 3, 6], 2.0, 1.0, cpu)?)?.dims(),
        &[2, 4, 6]
    );
    assert!(lc1.is_initialized());

    let lc2 = LazyConv2d::new(4, [3, 3], [1, 1], [1, 1], [1, 1], 1, true, 3, cpu)?;
    assert!(!lc2.is_initialized());
    assert_eq!(
        lc2.forward(&det_f32(&[1, 3, 4, 4], 3.0, 1.0, cpu)?)?.dims(),
        &[1, 4, 4, 4]
    );
    assert!(lc2.is_initialized());

    let lc3 = LazyConv3d::new(
        2,
        [2, 2, 2],
        [1, 1, 1],
        [0, 0, 0],
        [1, 1, 1],
        1,
        true,
        4,
        cpu,
    )?;
    assert!(!lc3.is_initialized());
    assert_eq!(
        lc3.forward(&det_f32(&[1, 2, 3, 3, 3], 4.0, 1.0, cpu)?)?
            .dims(),
        &[1, 2, 2, 2, 2]
    );
    assert!(lc3.is_initialized());

    let lbn1 = LazyBatchNorm1d::new(1e-5, 0.1, true, true, cpu)?;
    assert!(!lbn1.is_initialized());
    assert_eq!(
        lbn1.forward(&det_f32(&[2, 3, 5], 5.0, 1.0, cpu)?)?.dims(),
        &[2, 3, 5]
    );
    assert!(lbn1.is_initialized());

    let lbn2 = LazyBatchNorm2d::new(1e-5, 0.1, cpu)?;
    assert!(!lbn2.is_initialized());
    assert_eq!(
        lbn2.forward(&det_f32(&[2, 3, 4, 4], 6.0, 1.0, cpu)?)?
            .dims(),
        &[2, 3, 4, 4]
    );
    assert!(lbn2.is_initialized());

    let lbn3 = LazyBatchNorm3d::new(1e-5, 0.1, true, true, cpu)?;
    assert!(!lbn3.is_initialized());
    assert_eq!(
        lbn3.forward(&det_f32(&[2, 3, 2, 2, 2], 7.0, 1.0, cpu)?)?
            .dims(),
        &[2, 3, 2, 2, 2]
    );
    assert!(lbn3.is_initialized());

    // ParameterList & ParameterDict
    let mut plist = ParameterList::new();
    plist.push(Tensor::ones(&[2], DType::F32, cpu)?.with_requires_grad(true));
    plist.push(Tensor::zeros(&[3], DType::F32, cpu)?.with_requires_grad(true));
    assert_eq!(plist.len(), 2);
    assert_eq!(plist.parameters().len(), 2);

    let mut pdict = ParameterDict::new();
    pdict.insert(
        "alpha",
        Tensor::ones(&[2], DType::F32, cpu)?.with_requires_grad(true),
    );
    pdict.insert(
        "beta",
        Tensor::zeros(&[2], DType::F32, cpu)?.with_requires_grad(true),
    );
    assert_eq!(pdict.len(), 2);
    assert!(pdict.get("alpha").is_some());
    assert_eq!(pdict.named_parameters().len(), 2);

    // LPPool1d/2d/3d
    let lp1 = LPPool1d::new(2.0, 2, Some(2), false)?;
    assert_eq!(
        lp1.forward(&det_f32(&[1, 2, 6], 8.0, 1.0, cpu)?)?.dims(),
        &[1, 2, 3]
    );
    let lp2 = LPPool2d::new(2.0, [2, 2], Some([2, 2]), false)?;
    assert_eq!(
        lp2.forward(&det_f32(&[1, 2, 4, 4], 9.0, 1.0, cpu)?)?.dims(),
        &[1, 2, 2, 2]
    );
    let lp3 = LPPool3d::new(2.0, [2, 2, 2], Some([2, 2, 2]), false)?;
    assert_eq!(
        lp3.forward(&det_f32(&[1, 2, 4, 4, 4], 10.0, 1.0, cpu)?)?
            .dims(),
        &[1, 2, 2, 2, 2]
    );

    // FractionalMaxPool2d/3d
    let fmp2 = FractionalMaxPool2d::new([2, 2], [2, 2], 42)?;
    let (fo2, fi2) = fmp2.forward_with_indices(&det_f32(&[1, 2, 5, 5], 11.0, 1.0, cpu)?)?;
    assert_eq!(fo2.dims(), &[1, 2, 2, 2]);
    assert_eq!(fi2.dims(), &[1, 2, 2, 2]);
    let fmp3 = FractionalMaxPool3d::new([2, 2, 2], [2, 2, 2], 43)?;
    let (fo3, fi3) = fmp3.forward_with_indices(&det_f32(&[1, 1, 5, 5, 5], 12.0, 1.0, cpu)?)?;
    assert_eq!(fo3.dims(), &[1, 1, 2, 2, 2]);
    assert_eq!(fi3.dims(), &[1, 1, 2, 2, 2]);

    // MaxUnpool1d/3d
    let x1 = det_f32(&[1, 2, 6], 13.0, 1.5, cpu)?.with_requires_grad(true);
    let (p1, idx1) = x1.max_pool1d_with_indices(2, None, 0, 1, false)?;
    let un1 = MaxUnpool1d::new(2, None, 0)?.forward(&p1, &idx1, Some(6))?;
    assert_eq!(un1.dims(), &[1, 2, 6]);
    weighted_backward(&un1)?;
    assert!(x1.grad().is_some());

    let x3 = det_f32(&[1, 1, 4, 4, 4], 14.0, 1.5, cpu)?.with_requires_grad(true);
    let (p3, idx3) = x3.max_pool3d_with_indices([2, 2, 2], None, [0, 0, 0], [1, 1, 1], false)?;
    let un3 = MaxUnpool3d::new([2, 2, 2], None, [0, 0, 0])?.forward(&p3, &idx3, Some([4, 4, 4]))?;
    assert_eq!(un3.dims(), &[1, 1, 4, 4, 4]);
    weighted_backward(&un3)?;
    assert!(x3.grad().is_some());

    // 3D Padding layers + pad3d_mode
    let xp3 = det_f32(&[1, 1, 2, 2, 2], 15.0, 1.0, cpu)?;
    assert_eq!(
        ZeroPad3d::new([1, 1, 0, 1, 1, 0]).forward(&xp3)?.dims(),
        &[1, 1, 3, 3, 4]
    );
    assert_eq!(
        ConstantPad3d::new([1, 0, 1, 0, 1, 0], -1.0)
            .forward(&xp3)?
            .dims(),
        &[1, 1, 3, 3, 3]
    );
    assert_eq!(
        ReflectionPad3d::new([1, 1, 1, 1, 1, 1])
            .forward(&xp3)?
            .dims(),
        &[1, 1, 4, 4, 4]
    );
    assert_eq!(
        ReplicationPad3d::new([1, 1, 1, 0, 0, 1])
            .forward(&xp3)?
            .dims(),
        &[1, 1, 3, 3, 4]
    );
    assert_eq!(
        CircularPad3d::new([1, 1, 1, 1, 1, 1]).forward(&xp3)?.dims(),
        &[1, 1, 4, 4, 4]
    );
    assert_eq!(
        pad3d_mode(&xp3, [1, 1, 0, 0, 0, 0], "circular", 0.0)?.dims(),
        &[1, 1, 2, 2, 4]
    );

    // Margin losses (fwd + bwd)
    let sm_x = Tensor::from_f32(&[0.8, -0.5, 1.2, -1.0], &[4], cpu)?.with_requires_grad(true);
    let sm_y = Tensor::from_f32(&[1.0, -1.0, 1.0, 1.0], &[4], cpu)?;
    let l_sm = SoftMarginLoss::new(ReductionMode::Mean).forward(&sm_x, &sm_y)?;
    l_sm.backward()?;
    assert!(sm_x.grad().is_some());

    let mm_x = det_f32(&[3, 4], 16.0, 1.5, cpu)?.with_requires_grad(true);
    let mm_y = Tensor::from_i64(&[1, 3, 0], &[3], cpu)?;
    let l_mm = MultiMarginLoss::new(1, 1.0, None, ReductionMode::Mean)?.forward(&mm_x, &mm_y)?;
    l_mm.backward()?;
    assert!(mm_x.grad().is_some());

    let mls_x = det_f32(&[2, 4], 17.0, 1.2, cpu)?.with_requires_grad(true);
    let mls_y = Tensor::from_f32(&[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0], &[2, 4], cpu)?;
    let l_mls =
        MultiLabelSoftMarginLoss::new(None, ReductionMode::Mean)?.forward(&mls_x, &mls_y)?;
    l_mls.backward()?;
    assert!(mls_x.grad().is_some());

    let mlm_x = det_f32(&[2, 4], 18.0, 1.0, cpu)?.with_requires_grad(true);
    let mlm_y = Tensor::from_i64(&[3, 0, -1, 1, 1, 3, -1, -1], &[2, 4], cpu)?;
    let l_mlm = MultiLabelMarginLoss::new(ReductionMode::Mean).forward(&mlm_x, &mlm_y)?;
    l_mlm.backward()?;
    assert!(mlm_x.grad().is_some());

    let anc = det_f32(&[3, 4], 19.0, 1.0, cpu)?.with_requires_grad(true);
    let pos = det_f32(&[3, 4], 20.0, 1.0, cpu)?.with_requires_grad(true);
    let neg = det_f32(&[3, 4], 21.0, 1.0, cpu)?.with_requires_grad(true);
    let l_trip = TripletMarginWithDistanceLoss::new(None, 1.0, false, ReductionMode::Mean)?
        .forward(&anc, &pos, &neg)?;
    l_trip.backward()?;
    assert!(anc.grad().is_some());

    Ok(())
}

#[test]
fn group26_optim_and_schedulers_parity() -> FireResult<()> {
    let cpu = Device::Cpu;
    let init_vals = [1.0f32, -0.5, 0.25, 2.0];
    let grad_vals = [0.2f32, -0.4, 0.1, 0.3];
    let g = Tensor::from_f32(&grad_vals, &[4], cpu)?;

    // Adamax
    let p_ax = Tensor::from_f32(&init_vals, &[4], cpu)?.with_requires_grad(true);
    let mut opt_ax = Adamax::new(
        vec![p_ax.clone()],
        AdamaxConfig {
            lr: 0.05,
            ..AdamaxConfig::default()
        },
    )?;
    for _ in 0..3 {
        opt_ax.zero_grad();
        p_ax.set_grad(Some(g.clone()));
        opt_ax.step()?;
    }
    assert!(p_ax.to_f32_vec()?[0] < init_vals[0]);

    // ASGD
    let p_asgd = Tensor::from_f32(&init_vals, &[4], cpu)?.with_requires_grad(true);
    let mut opt_asgd = ASGD::new(
        vec![p_asgd.clone()],
        ASGDConfig {
            lr: 0.05,
            t0: 1.0,
            ..ASGDConfig::default()
        },
    )?;
    for _ in 0..3 {
        opt_asgd.zero_grad();
        p_asgd.set_grad(Some(g.clone()));
        opt_asgd.step()?;
    }
    assert!(p_asgd.to_f32_vec()?[0] < init_vals[0]);

    // Rprop
    let p_rp = Tensor::from_f32(&init_vals, &[4], cpu)?.with_requires_grad(true);
    let mut opt_rp = Rprop::new(
        vec![p_rp.clone()],
        RpropConfig {
            lr: 0.05,
            ..RpropConfig::default()
        },
    )?;
    for _ in 0..3 {
        opt_rp.zero_grad();
        p_rp.set_grad(Some(g.clone()));
        opt_rp.step()?;
    }
    assert!(p_rp.to_f32_vec()?[0] < init_vals[0]);

    // SparseAdam (sparse row-wise gradient update leaves zero-grad rows untouched)
    let p_sa = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], cpu)?.with_requires_grad(true);
    let g_sa = Tensor::from_f32(&[0.5, -0.5, 0.0, 0.0], &[2, 2], cpu)?;
    let mut opt_sa = SparseAdam::new(
        vec![p_sa.clone()],
        SparseAdamConfig {
            lr: 0.1,
            ..SparseAdamConfig::default()
        },
    )?;
    opt_sa.zero_grad();
    p_sa.set_grad(Some(g_sa));
    opt_sa.step()?;
    let sa_after = p_sa.to_f32_vec()?;
    assert!(sa_after[0] < 1.0 && sa_after[1] > 2.0);
    assert_close_f32(
        "SparseAdam untouched zero-grad row",
        &sa_after[2..4],
        &[3.0, 4.0],
        0.0,
    );

    // Schedulers: ConstantLR, MultiplicativeLR, CosineAnnealingWarmRestarts, CyclicLR, ChainedScheduler, SequentialLR
    let mut s_const = ConstantLR::new(0.1, 0.5, 2)?;
    assert_close_f64(
        "ConstantLR",
        &[s_const.get_last_lr(), s_const.step(), s_const.step()],
        &[0.05, 0.05, 0.1],
        1e-12,
    );

    let mut s_mult = MultiplicativeLR::new(0.1, |_| 0.8)?;
    assert_close_f64(
        "MultiplicativeLR",
        &[s_mult.get_last_lr(), s_mult.step(), s_mult.step()],
        &[0.1, 0.08, 0.064],
        1e-12,
    );

    let mut s_cos = CosineAnnealingWarmRestarts::new(0.1, 3, 1, 0.001)?;
    let c0 = s_cos.get_last_lr();
    let _ = s_cos.step();
    let _ = s_cos.step();
    let c3 = s_cos.step();
    assert_close_f64("CosineWarmRestarts restart", &[c0, c3], &[0.1, 0.1], 1e-12);

    let mut s_cyc = CyclicLR::new(0.01, 0.1, 2, None, "triangular", 1.0)?;
    assert_close_f64(
        "CyclicLR",
        &[
            s_cyc.get_last_lr(),
            s_cyc.step(),
            s_cyc.step(),
            s_cyc.step(),
            s_cyc.step(),
        ],
        &[0.01, 0.055, 0.1, 0.055, 0.01],
        1e-12,
    );

    let mut s_chain = ChainedScheduler::new(vec![
        AnyScheduler::Constant(ConstantLR::new(0.1, 0.5, 3)?),
        AnyScheduler::Exponential(ExponentialLR::new(0.1, 0.9)),
    ])?;
    assert_close_f64(
        "ChainedScheduler",
        &[
            s_chain.get_last_lr(),
            s_chain.step(),
            s_chain.step(),
            s_chain.step(),
        ],
        &[0.05, 0.045, 0.0405, 0.0729],
        1e-12,
    );

    let mut s_seq = SequentialLR::new(
        vec![
            AnyScheduler::Linear(LinearLR::new(0.1, 0.2, 1.0, 3)),
            AnyScheduler::Constant(ConstantLR::new(0.1, 0.5, 2)?),
        ],
        vec![3],
    )?;
    let seq_lrs = [
        s_seq.get_last_lr(),
        s_seq.step(),
        s_seq.step(),
        s_seq.step(),
        s_seq.step(),
        s_seq.step(),
    ];
    assert_close_f64(
        "SequentialLR",
        &seq_lrs,
        &[
            0.02,
            0.1 * (0.2 + 0.8 / 3.0),
            0.1 * (0.2 + 1.6 / 3.0),
            0.05,
            0.05,
            0.1,
        ],
        1e-12,
    );

    Ok(())
}

#[test]
fn group26_distributions_transforms_biject_and_all_22_extended() -> FireResult<()> {
    let cpu = Device::Cpu;
    let mut rng = Generator::new(2026);

    // 1. All 12 concrete transforms
    let u = Tensor::from_f32(&[-0.5, 0.2, 1.1], &[3], cpu)?;
    let u_pos = Tensor::from_f32(&[0.5, 1.2, 2.0], &[3], cpu)?;

    let t_id = IdentityTransform::new();
    let t_aff = AffineTransform::new(
        Tensor::full(&[], 1.0f32, cpu)?,
        Tensor::full(&[], 2.0f32, cpu)?,
        0,
    )?;
    let t_exp = ExpTransform;
    let t_pow = PowerTransform::new(Tensor::full(&[], 2.0f32, cpu)?)?;
    let t_sig = SigmoidTransform;
    let t_tanh = TanhTransform;
    let t_sp = SoftplusTransform;
    let t_abs = AbsTransform;
    let t_rsh = ReshapeTransform::new(vec![2, 2], vec![4])?;
    let t_sb = StickBreakingTransform;
    let t_chol = LowerCholeskyTransform;
    let t_comp = ComposeTransform::new(vec![t_aff.clone().into(), t_exp.into()]);

    for (name, tr, inp) in [
        ("Identity", AnyTransform::Identity(t_id), u.clone()),
        ("Affine", AnyTransform::Affine(t_aff), u.clone()),
        ("Exp", AnyTransform::Exp(t_exp), u.clone()),
        ("Power", AnyTransform::Power(t_pow), u_pos.clone()),
        ("Sigmoid", AnyTransform::Sigmoid(t_sig), u.clone()),
        ("Tanh", AnyTransform::Tanh(t_tanh), u.clone()),
        ("Softplus", AnyTransform::Softplus(t_sp), u.clone()),
        ("Compose", AnyTransform::Compose(t_comp), u.clone()),
    ] {
        let y = tr.call(&inp)?;
        let x_rec = tr.inv(&y)?;
        let ladj = tr.log_abs_det_jacobian(&inp, &y)?;
        assert_close_f32(
            &format!("{name} inv(call(x))"),
            &x_rec.to_f32_vec()?,
            &inp.to_f32_vec()?,
            1e-4,
        );
        assert!(ladj.to_f32_vec()?.iter().all(|v| v.is_finite()));
    }
    let abs_y = t_abs.call(&u)?;
    assert_close_f32("AbsTransform", &abs_y.to_f32_vec()?, &[0.5, 0.2, 1.1], 1e-6);
    let m22 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], cpu)?;
    assert_eq!(t_rsh.inv(&t_rsh.call(&m22)?)?.dims(), &[2, 2]);
    let sb_y = t_sb.call(&u)?;
    assert_close_f32(
        "StickBreaking inv",
        &t_sb.inv(&sb_y)?.to_f32_vec()?,
        &u.to_f32_vec()?,
        1e-4,
    );
    let lc_y = t_chol.call(&m22)?;
    assert_eq!(lc_y.dims(), &[2, 2]);
    assert!(Constraint::LowerCholesky.check(&lc_y)?.to_bool_vec()?[0]);

    // 2. biject_to across supported constraints
    let biject_cases: Vec<(Constraint, Tensor)> = vec![
        (Constraint::Real, u.clone()),
        (Constraint::Positive, u.clone()),
        (Constraint::GreaterThan(2.0), u.clone()),
        (Constraint::LessThan(5.0), u.clone()),
        (Constraint::UnitInterval, u.clone()),
        (Constraint::Interval(-1.0, 3.0), u.clone()),
        (Constraint::Simplex, u.clone()),
        (Constraint::LowerCholesky, m22.clone()),
    ];
    for (c, inp) in &biject_cases {
        let tr = biject_to(c)?;
        let out = tr.call(inp)?;
        let ok = c.check(&out)?.to_bool_vec()?;
        assert!(
            ok.iter().all(|&b| b),
            "biject_to({c:?}) violated constraint"
        );
    }

    // 3. TransformedDistribution (rsample + log_prob + backward)
    let td_loc = Tensor::from_f32(&[0.1, -0.2, 0.3], &[3], cpu)?.with_requires_grad(true);
    let td_sc = Tensor::from_f32(&[0.5, 1.0, 0.8], &[3], cpu)?.with_requires_grad(true);
    let td = TransformedDistribution::new(
        Normal::new(td_loc.clone(), td_sc.clone())?,
        vec![
            AffineTransform::new(
                Tensor::full(&[], 1.0f32, cpu)?,
                Tensor::full(&[], 2.0f32, cpu)?,
                0,
            )?
            .into(),
            ExpTransform.into(),
        ],
    )?;
    let td_s = td.rsample(&[2], &mut rng)?;
    assert_eq!(td_s.dims(), &[2, 3]);
    let td_lp = td.log_prob(&Tensor::from_f32(&[1.5, 2.5, 4.0], &[3], cpu)?)?;
    weighted_backward(&td_lp)?;
    assert!(td_loc.grad().is_some() && td_sc.grad().is_some());

    // 4. All 22 extended distributions: construct, sample, and verify finite log_prob
    let v3 = Tensor::from_f32(&[0.5, 1.2, 2.1], &[3], cpu)?;
    let loc3 = Tensor::from_f32(&[0.0, 0.5, -0.5], &[3], cpu)?;
    let sc3 = Tensor::from_f32(&[1.0, 0.7, 1.3], &[3], cpu)?;
    let p3 = Tensor::from_f32(&[0.25, 0.5, 0.75], &[3], cpu)?;

    let check_dist =
        |name: &str, d: &dyn Distribution, val: &Tensor, rng: &mut Generator| -> FireResult<()> {
            let s = d.sample(&[2], rng)?;
            assert_eq!(&s.dims()[0..1], &[2], "{name}: sample leading dim");
            let lp = d.log_prob(val)?;
            assert!(
                lp.to_f32_vec()?.iter().all(|x| x.is_finite()),
                "{name}: non-finite log_prob"
            );
            Ok(())
        };

    check_dist(
        "LogNormal",
        &LogNormal::new(loc3.clone(), sc3.clone())?,
        &v3,
        &mut rng,
    )?;
    check_dist(
        "LogisticNormal",
        &LogisticNormal::new(
            Tensor::from_f32(&[0.1, -0.2], &[2], cpu)?,
            Tensor::from_f32(&[0.5, 0.8], &[2], cpu)?,
        )?,
        &Tensor::from_f32(&[0.2, 0.3, 0.5], &[3], cpu)?,
        &mut rng,
    )?;
    check_dist(
        "StudentT",
        &StudentT::new(
            Tensor::from_f32(&[3.0, 5.0, 10.0], &[3], cpu)?,
            loc3.clone(),
            sc3.clone(),
        )?,
        &v3,
        &mut rng,
    )?;
    check_dist(
        "Chi2",
        &Chi2::new(Tensor::from_f32(&[2.0, 4.0, 6.0], &[3], cpu)?)?,
        &v3,
        &mut rng,
    )?;
    check_dist(
        "Cauchy",
        &Cauchy::new(loc3.clone(), sc3.clone())?,
        &v3,
        &mut rng,
    )?;
    check_dist("HalfNormal", &HalfNormal::new(sc3.clone())?, &v3, &mut rng)?;
    check_dist("HalfCauchy", &HalfCauchy::new(sc3.clone())?, &v3, &mut rng)?;
    check_dist(
        "Pareto",
        &Pareto::new(
            Tensor::from_f32(&[0.2, 0.5, 1.0], &[3], cpu)?,
            Tensor::from_f32(&[2.0, 3.0, 1.5], &[3], cpu)?,
        )?,
        &v3,
        &mut rng,
    )?;
    check_dist(
        "Weibull",
        &Weibull::new(sc3.clone(), Tensor::from_f32(&[1.5, 2.0, 0.8], &[3], cpu)?)?,
        &v3,
        &mut rng,
    )?;
    check_dist(
        "VonMises",
        &VonMises::new(loc3.clone(), sc3.clone())?,
        &v3,
        &mut rng,
    )?;
    check_dist(
        "Poisson",
        &Poisson::new(Tensor::from_f32(&[1.5, 3.0, 5.0], &[3], cpu)?)?,
        &Tensor::from_f32(&[1.0, 3.0, 4.0], &[3], cpu)?,
        &mut rng,
    )?;
    check_dist(
        "Geometric",
        &Geometric::from_probs(p3.clone())?,
        &Tensor::from_f32(&[0.0, 1.0, 2.0], &[3], cpu)?,
        &mut rng,
    )?;
    check_dist(
        "Binomial",
        &Binomial::from_probs(Tensor::full(&[], 10.0f32, cpu)?, p3.clone())?,
        &Tensor::from_f32(&[2.0, 5.0, 7.0], &[3], cpu)?,
        &mut rng,
    )?;
    check_dist(
        "NegativeBinomial",
        &NegativeBinomial::from_probs(Tensor::from_f32(&[3.0, 4.0, 5.0], &[3], cpu)?, p3.clone())?,
        &Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], cpu)?,
        &mut rng,
    )?;
    check_dist(
        "Multinomial",
        &Multinomial::from_probs(6, Tensor::from_f32(&[0.2, 0.3, 0.5], &[3], cpu)?)?,
        &Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], cpu)?,
        &mut rng,
    )?;
    check_dist(
        "Wishart",
        &Wishart::from_scale_tril(
            Tensor::full(&[], 5.0f32, cpu)?,
            Tensor::from_f32(&[1.5, 0.0, 0.3, 1.2], &[2, 2], cpu)?,
        )?,
        &Tensor::from_f32(&[4.0, 1.0, 1.0, 3.0], &[2, 2], cpu)?,
        &mut rng,
    )?;
    check_dist(
        "LKJCholesky",
        &LKJCholesky::new(3, Tensor::full(&[], 2.0f32, cpu)?)?,
        &eye(3, Some(3), DType::F32, cpu)?,
        &mut rng,
    )?;
    check_dist(
        "Independent",
        &Independent::new(Normal::new(loc3.clone(), sc3.clone())?, 1)?,
        &v3,
        &mut rng,
    )?;
    check_dist(
        "MixtureSameFamily",
        &MixtureSameFamily::from_probs(
            Tensor::from_f32(&[0.3, 0.7], &[2], cpu)?,
            Normal::new(
                Tensor::from_f32(&[-1.0, 2.0], &[2], cpu)?,
                Tensor::from_f32(&[0.5, 1.2], &[2], cpu)?,
            )?,
        )?,
        &v3,
        &mut rng,
    )?;
    check_dist(
        "OneHotCategorical",
        &OneHotCategorical::from_probs(Tensor::from_f32(&[0.2, 0.3, 0.5], &[3], cpu)?)?,
        &Tensor::from_f32(&[0.0, 1.0, 0.0], &[3], cpu)?,
        &mut rng,
    )?;
    check_dist(
        "RelaxedBernoulli",
        &RelaxedBernoulli::from_probs(Tensor::full(&[], 0.5f32, cpu)?, p3.clone())?,
        &Tensor::from_f32(&[0.3, 0.6, 0.8], &[3], cpu)?,
        &mut rng,
    )?;
    check_dist(
        "RelaxedOneHotCategorical",
        &RelaxedOneHotCategorical::from_probs(
            Tensor::full(&[], 0.5f32, cpu)?,
            Tensor::from_f32(&[0.2, 0.3, 0.5], &[3], cpu)?,
        )?,
        &Tensor::from_f32(&[0.2, 0.3, 0.5], &[3], cpu)?,
        &mut rng,
    )?;

    Ok(())
}

#[test]
fn group26_sparse_csc_spdiags_spsolve_gradcheck_and_softmax() -> FireResult<()> {
    let cpu = Device::Cpu;
    let cfg = GradcheckConfig {
        eps: 1e-5,
        atol: 1e-4,
        rtol: 1e-3,
    };

    // SparseCscTensor construction & conversions
    let ccol = Tensor::from_i64(&[0, 1, 2, 4], &[4], cpu)?;
    let row = Tensor::from_i64(&[0, 2, 0, 1], &[4], cpu)?;
    let vals = Tensor::from_f32(&[1.5, -2.0, 3.0, 4.5], &[4], cpu)?;
    let csc = SparseCscTensor::new(ccol, row, vals, Shape::try_new(&[3, 3])?)?;
    assert_eq!(csc.nnz(), 4);
    let dense = csc.to_dense()?;
    assert_close_f32(
        "csc to_dense",
        &dense.to_f32_vec()?,
        &[1.5, 0.0, 3.0, 0.0, 0.0, 4.5, 0.0, -2.0, 0.0],
        0.0,
    );
    assert_close_f32(
        "csc->coo->dense",
        &csc.to_coo()?.to_dense()?.to_f32_vec()?,
        &dense.to_f32_vec()?,
        0.0,
    );
    assert_close_f32(
        "csc->csr->dense",
        &csc.to_csr()?.to_dense()?.to_f32_vec()?,
        &dense.to_f32_vec()?,
        0.0,
    );

    // spdiags
    let diags = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], cpu)?;
    let offs = Tensor::from_i64(&[0, -1], &[2], cpu)?;
    let sp = spdiags(&diags, &offs, &[3, 3])?;
    assert_close_f32(
        "spdiags to_dense",
        &sp.to_dense()?.to_f32_vec()?,
        &[1.0, 0.0, 0.0, 4.0, 2.0, 0.0, 0.0, 5.0, 3.0],
        0.0,
    );

    // Differentiable spsolve + spsolve_csc + F64 gradcheck wrt BOTH a_values and b
    let crow = Tensor::from_i64(&[0, 2, 5, 7], &[4], cpu)?;
    let col = Tensor::from_i64(&[0, 1, 0, 1, 2, 1, 2], &[7], cpu)?;
    let a_vals =
        Tensor::from_f64(&[4.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0], &[7], cpu)?.with_requires_grad(true);
    let b = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], cpu)?.with_requires_grad(true);
    let a_csr = SparseCsrTensor::new(
        crow.clone(),
        col.clone(),
        a_vals.clone(),
        Shape::try_new(&[3, 3])?,
    )?;
    let x = spsolve(&a_csr, &b)?;
    let a_dense = a_csr.to_dense()?;
    assert_close_f64(
        "spsolve A@x == b",
        &a_dense.mv(&x)?.to_f64_vec()?,
        &b.to_f64_vec()?,
        1e-10,
    );
    let a_csc = SparseCscTensor::from_dense(&a_dense)?;
    assert_close_f64(
        "spsolve_csc parity",
        &spsolve_csc(&a_csc, &b)?.to_f64_vec()?,
        &x.to_f64_vec()?,
        1e-10,
    );

    gradcheck(
        |ins| {
            let csr = SparseCsrTensor::new(
                crow.clone(),
                col.clone(),
                ins[0].clone(),
                Shape::try_new(&[3, 3])?,
            )?;
            spsolve(&csr, &ins[1])
        },
        &[&a_vals, &b],
        cfg,
    )?;

    // sparse_sum, sparse_softmax, sparse_log_softmax
    let coo = SparseCooTensor::new(
        Tensor::from_i64(&[0, 0, 1, 1, 0, 2, 1, 2], &[2, 4], cpu)?,
        Tensor::from_f32(&[1.0, 2.0, -0.5, 0.5], &[4], cpu)?,
        Shape::try_new(&[2, 3])?,
    )?
    .coalesce()?;
    assert_close_f32(
        "sparse_sum all",
        &sparse_sum(&coo, None)?.to_f32_vec()?,
        &[3.0],
        1e-6,
    );
    assert_close_f32(
        "sparse_sum dim=1",
        &sparse_sum(&coo, Some(&[1]))?.to_f32_vec()?,
        &[3.0, 0.0],
        1e-6,
    );

    let ssm = sparse_softmax(&coo, 1)?;
    let slsm = sparse_log_softmax(&coo, 1)?;
    let ssm_dense = ssm.to_dense()?.to_f32_vec()?;
    // Unstored positions (0,1) and (1,0) remain structurally 0.0; stored row sums equal 1.0
    assert_close_f32(
        "sparse_softmax unstored zeros",
        &[ssm_dense[1], ssm_dense[3]],
        &[0.0, 0.0],
        0.0,
    );
    assert_close_f32(
        "sparse_softmax row sums",
        &[ssm_dense[0] + ssm_dense[2], ssm_dense[4] + ssm_dense[5]],
        &[1.0, 1.0],
        1e-5,
    );
    assert_close_f32(
        "exp(sparse_log_softmax) == sparse_softmax",
        &slsm.values().exp()?.to_f32_vec()?,
        &ssm.values().to_f32_vec()?,
        1e-5,
    );

    Ok(())
}

// ============================================================================
// Live OpenCL iGPU Zero-Fallback Gate (Wave 11 Covered Ops)
// ============================================================================

#[test]
fn dropin_igpu_zero_fallback_gate() -> FireResult<()> {
    let _telemetry = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    if !igpu_is_available() && std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
        return Ok(());
    }
    assert!(
        igpu_is_available(),
        "Expected local OpenCL iGPU to be available (set FIRE_ALLOW_NO_IGPU=1 on CPU-only runners)"
    );

    let cpu = Device::Cpu;
    let igpu = Device::Igpu;

    // Pre-stage CPU reference tensors & iGPU copies before telemetry snapshot
    let sp_c = Tensor::from_f32(
        &[0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
        &[5],
        cpu,
    )?;
    let sp_g = sp_c.to_device(igpu)?;

    let ba_c = Tensor::from_bool(&[true, true, false, false], &[4], cpu)?;
    let bb_c = Tensor::from_bool(&[true, false, true, false], &[4], cpu)?;
    let ba_g = ba_c.to_device(igpu)?;
    let bb_g = bb_c.to_device(igpu)?;

    let ca_c = Tensor::from_f32(&[1.0, f32::NAN, 3.0, f32::INFINITY], &[4], cpu)?;
    let cb_c = Tensor::from_f32(&[1.00001, f32::NAN, 4.0, f32::INFINITY], &[4], cpu)?;
    let ca_g = ca_c.to_device(igpu)?;
    let cb_g = cb_c.to_device(igpu)?;

    let stats_c = Tensor::from_f32(&[3.0, 1.0, 4.0, 2.0, 9.0, 5.0, 8.0, 6.0], &[2, 4], cpu)?;
    let stats_g = stats_c.to_device(igpu)?;

    let mode_c = Tensor::from_f32(&[2.0, 1.0, 2.0, 1.0, 5.0, 3.0, 5.0, 5.0], &[2, 4], cpu)?;
    let mode_g = mode_c.to_device(igpu)?;

    let nan_c = Tensor::from_f32(
        &[f32::NAN, 1.0, 3.0, 7.0, 2.0, f32::NAN, 6.0, f32::NAN],
        &[2, 4],
        cpu,
    )?;
    let nan_g = nan_c.to_device(igpu)?;

    let cov_c = det_f32(&[3, 5], 2.0, 2.0, cpu)?;
    let cov_g = cov_c.to_device(igpu)?;

    let pos_c = Tensor::from_f32(&[0.5, 1.25, 2.5, 4.0], &[4], cpu)?;
    let pos_g = pos_c.to_device(igpu)?;
    let math_b_c = Tensor::from_f32(&[1.0, 0.5, 3.0, 2.0], &[4], cpu)?;
    let math_b_g = math_b_c.to_device(igpu)?;

    let sc_in_c = Tensor::from_f32(&[10.0, 20.0, 30.0], &[3], cpu)?.with_requires_grad(true);
    let sc_src_c = Tensor::from_f32(&[2.0, 6.0, 4.0, 8.0], &[4], cpu)?.with_requires_grad(true);
    let sc_idx_c = Tensor::from_i64(&[0, 1, 0, 1], &[4], cpu)?;
    let sc_in_g = sc_in_c.detach().to_device(igpu)?.with_requires_grad(true);
    let sc_src_g = sc_src_c.detach().to_device(igpu)?.with_requires_grad(true);
    let sc_idx_g = sc_idx_c.to_device(igpu)?;

    let seg_c = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], cpu)?.with_requires_grad(true);
    let seg_l_c = Tensor::from_i64(&[2, 3], &[2], cpu)?;
    let seg_g = seg_c.detach().to_device(igpu)?.with_requires_grad(true);
    let seg_l_g = seg_l_c.to_device(igpu)?;

    let sel_in_c = det_f32(&[2, 3], 7.0, 1.0, cpu)?.with_requires_grad(true);
    let sel_src_c = Tensor::from_f32(&[7.0, 8.0], &[2], cpu)?.with_requires_grad(true);
    let sel_in_g = sel_in_c.detach().to_device(igpu)?.with_requires_grad(true);
    let sel_src_g = sel_src_c.detach().to_device(igpu)?.with_requires_grad(true);

    let sl_in_c = det_f32(&[2, 6], 8.0, 1.0, cpu)?.with_requires_grad(true);
    let sl_src_c = det_f32(&[2, 2], 9.0, 1.0, cpu)?.with_requires_grad(true);
    let sl_in_g = sl_in_c.detach().to_device(igpu)?.with_requires_grad(true);
    let sl_src_g = sl_src_c.detach().to_device(igpu)?.with_requires_grad(true);

    let bmm1_c = det_f32(&[2, 3, 4], 10.0, 0.8, cpu)?.with_requires_grad(true);
    let bmm2_c = det_f32(&[2, 4, 3], 11.0, 0.8, cpu)?.with_requires_grad(true);
    let bmm1_g = bmm1_c.detach().to_device(igpu)?.with_requires_grad(true);
    let bmm2_g = bmm2_c.detach().to_device(igpu)?.with_requires_grad(true);

    let pd_c = det_f32(&[4, 3], 12.0, 1.5, cpu)?.with_requires_grad(true);
    let pd_g = pd_c.detach().to_device(igpu)?.with_requires_grad(true);

    let airy_c = Tensor::from_f32(&[-2.0, -0.5, 0.0, 1.0, 3.0], &[5], cpu)?;
    let airy_g = airy_c.to_device(igpu)?;
    let ch_x_c = Tensor::from_f32(&[-0.5, 0.25, 0.8], &[3], cpu)?;
    let ch_n_c = Tensor::from_i32(&[0, 2, 3], &[3], cpu)?;
    let ch_x_g = ch_x_c.to_device(igpu)?;
    let ch_n_g = ch_n_c.to_device(igpu)?;

    let mmed_x_c = Tensor::from_f32(&[5.0, 1.0, 3.0, 9.0, 2.0, 8.0, 4.0, 6.0], &[2, 4], cpu)?;
    let mmed_m_c = Tensor::from_bool(
        &[true, true, false, true, false, true, true, false],
        &[2, 4],
        cpu,
    )?;
    let mmed_x_g = mmed_x_c.to_device(igpu)?;
    let mmed_m_g = mmed_m_c.to_device(igpu)?;

    let mla_a_c = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], cpu)?;
    let mla_ma_c = Tensor::from_bool(&[true, true, false, true], &[4], cpu)?;
    let mla_b_c = Tensor::from_f32(&[0.5, 1.5, 2.5, 3.5], &[4], cpu)?;
    let mla_mb_c = Tensor::from_bool(&[true, false, true, true], &[4], cpu)?;
    let mla_a_g = mla_a_c.to_device(igpu)?;
    let mla_ma_g = mla_ma_c.to_device(igpu)?;
    let mla_b_g = mla_b_c.to_device(igpu)?;
    let mla_mb_g = mla_mb_c.to_device(igpu)?;

    let before = execution_stats();

    // Predicates, logical_xor, isclose
    let isf_g = isfinite(&sp_g)?;
    let isp_g = isposinf(&sp_g)?;
    let isn_g = isneginf(&sp_g)?;
    let sb_g = signbit(&sp_g)?;
    let xor_g = logical_xor(&ba_g, &bb_g)?;
    let ic_g = isclose(&ca_g, &cb_g, 1e-4, 1e-6, true)?;

    // Order stats, NaN reductions, cov, std_mean
    let (med_g, _) = stats_g.median_dim(1, false)?;
    let q_g = stats_g.quantile(&[0.25, 0.75], false, Some(1), false, QuantileInterp::Linear)?;
    let (mode_out_g, _) = mode_g.mode(1, false)?;
    let (kth_g, _) = stats_g.kthvalue(2, 1, false)?;
    let nsum_g = nan_g.nansum(Some(&[1]), false)?;
    let nmean_g = nan_g.nanmean(Some(&[1]), false)?;
    let (nmed_g, _) = nan_g.nanmedian_dim(1, false)?;
    let cov_out_g = cov_g.cov(1, None, None)?;
    let (std_g, mean_g) = cov_g.std_mean(Some(&[1]), 1, false)?;

    // Elementary math
    let l2_g = pos_g.log2()?;
    let lae_g = pos_g.logaddexp(&math_b_g)?;
    let fmax_g = pos_g.fmax(&math_b_g)?;

    // Scatter & segment reduce fwd + bwd
    let sc_out_g =
        sc_in_g.scatter_reduce(0, &sc_idx_g, &sc_src_g, ScatterReduceMode::Mean, true)?;
    weighted_backward(&sc_out_g)?;

    let seg_out_g = seg_g.segment_reduce(SegmentReduceMode::Mean, Some(&seg_l_g), None, 0, None)?;
    weighted_backward(&seg_out_g)?;

    // View scatters & BLAS fwd + bwd
    let sel_out_g = sel_in_g.select_scatter(&sel_src_g, 1, 1)?;
    weighted_backward(&sel_out_g)?;

    let sl_out_g = sl_in_g.slice_scatter(&sl_src_g, 1, Some(1), Some(5), 2)?;
    weighted_backward(&sl_out_g)?;

    let bmm_out_g = bmm1_g.bmm(&bmm2_g)?;
    weighted_backward(&bmm_out_g)?;

    let pd_out_g = pd_g.pdist(2.0)?;
    weighted_backward(&pd_out_g)?;

    // Special tails & masked ops
    let k0_g = special::modified_bessel_k0(&pos_g)?;
    let k1_g = special::modified_bessel_k1(&pos_g)?;
    let ai_g = special::airy_ai(&airy_g)?;
    let j0_g = special::spherical_bessel_j0(&pos_g)?;
    let chv_g = special::chebyshev_polynomial_v(&ch_x_g, &ch_n_g)?;
    let mmed_g = masked_median(&mmed_x_g, &mmed_m_g, Some(1), false)?;
    let mla_g = masked_logaddexp(
        &MaskedTensor::new(mla_a_g, mla_ma_g)?,
        &MaskedTensor::new(mla_b_g, mla_mb_g)?,
    )?;

    let after = execution_stats();

    assert_eq!(
        after
            .cpu_fallback_ops
            .saturating_sub(before.cpu_fallback_ops),
        0,
        "dropin_igpu_zero_fallback_gate failed: cpu_fallback_ops increased by {}",
        after
            .cpu_fallback_ops
            .saturating_sub(before.cpu_fallback_ops)
    );
    assert!(
        after.igpu_ops > before.igpu_ops,
        "Expected igpu_ops to advance ({} -> {})",
        before.igpu_ops,
        after.igpu_ops
    );

    // Numerical parity vs CPU across all tested iGPU ops
    assert_eq!(isf_g.to_bool_vec()?, isfinite(&sp_c)?.to_bool_vec()?);
    assert_eq!(isp_g.to_bool_vec()?, isposinf(&sp_c)?.to_bool_vec()?);
    assert_eq!(isn_g.to_bool_vec()?, isneginf(&sp_c)?.to_bool_vec()?);
    assert_eq!(sb_g.to_bool_vec()?, signbit(&sp_c)?.to_bool_vec()?);
    assert_eq!(
        xor_g.to_bool_vec()?,
        logical_xor(&ba_c, &bb_c)?.to_bool_vec()?
    );
    assert_eq!(
        ic_g.to_bool_vec()?,
        isclose(&ca_c, &cb_c, 1e-4, 1e-6, true)?.to_bool_vec()?
    );

    assert_close_f32(
        "igpu median",
        &med_g.to_f32_vec()?,
        &stats_c.median_dim(1, false)?.0.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "igpu quantile",
        &q_g.to_f32_vec()?,
        &stats_c
            .quantile(&[0.25, 0.75], false, Some(1), false, QuantileInterp::Linear)?
            .to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu mode",
        &mode_out_g.to_f32_vec()?,
        &mode_c.mode(1, false)?.0.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "igpu kthvalue",
        &kth_g.to_f32_vec()?,
        &stats_c.kthvalue(2, 1, false)?.0.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "igpu nansum",
        &nsum_g.to_f32_vec()?,
        &nan_c.nansum(Some(&[1]), false)?.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "igpu nanmean",
        &nmean_g.to_f32_vec()?,
        &nan_c.nanmean(Some(&[1]), false)?.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "igpu nanmedian",
        &nmed_g.to_f32_vec()?,
        &nan_c.nanmedian_dim(1, false)?.0.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "igpu cov",
        &cov_out_g.to_f32_vec()?,
        &cov_c.cov(1, None, None)?.to_f32_vec()?,
        1e-4,
    );
    let (std_c, mean_c) = cov_c.std_mean(Some(&[1]), 1, false)?;
    assert_close_f32(
        "igpu std_mean std",
        &std_g.to_f32_vec()?,
        &std_c.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu std_mean mean",
        &mean_g.to_f32_vec()?,
        &mean_c.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu log2",
        &l2_g.to_f32_vec()?,
        &pos_c.log2()?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu logaddexp",
        &lae_g.to_f32_vec()?,
        &pos_c.logaddexp(&math_b_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu fmax",
        &fmax_g.to_f32_vec()?,
        &pos_c.fmax(&math_b_c)?.to_f32_vec()?,
        1e-5,
    );

    let sc_out_c =
        sc_in_c.scatter_reduce(0, &sc_idx_c, &sc_src_c, ScatterReduceMode::Mean, true)?;
    weighted_backward(&sc_out_c)?;
    assert_close_f32(
        "igpu scatter_reduce fwd",
        &sc_out_g.to_f32_vec()?,
        &sc_out_c.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu scatter_reduce grad_in",
        &sc_in_g.grad().expect("g_in").to_f32_vec()?,
        &sc_in_c.grad().expect("c_in").to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu scatter_reduce grad_src",
        &sc_src_g.grad().expect("g_src").to_f32_vec()?,
        &sc_src_c.grad().expect("c_src").to_f32_vec()?,
        1e-4,
    );

    let seg_out_c = seg_c.segment_reduce(SegmentReduceMode::Mean, Some(&seg_l_c), None, 0, None)?;
    weighted_backward(&seg_out_c)?;
    assert_close_f32(
        "igpu segment_reduce fwd",
        &seg_out_g.to_f32_vec()?,
        &seg_out_c.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu segment_reduce bwd",
        &seg_g.grad().expect("g_seg").to_f32_vec()?,
        &seg_c.grad().expect("c_seg").to_f32_vec()?,
        1e-4,
    );

    let sel_out_c = sel_in_c.select_scatter(&sel_src_c, 1, 1)?;
    weighted_backward(&sel_out_c)?;
    assert_close_f32(
        "igpu select_scatter fwd",
        &sel_out_g.to_f32_vec()?,
        &sel_out_c.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu select_scatter bwd",
        &sel_in_g.grad().expect("g_sel").to_f32_vec()?,
        &sel_in_c.grad().expect("c_sel").to_f32_vec()?,
        1e-4,
    );

    let sl_out_c = sl_in_c.slice_scatter(&sl_src_c, 1, Some(1), Some(5), 2)?;
    weighted_backward(&sl_out_c)?;
    assert_close_f32(
        "igpu slice_scatter fwd",
        &sl_out_g.to_f32_vec()?,
        &sl_out_c.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu slice_scatter bwd",
        &sl_in_g.grad().expect("g_sl").to_f32_vec()?,
        &sl_in_c.grad().expect("c_sl").to_f32_vec()?,
        1e-4,
    );

    let bmm_out_c = bmm1_c.bmm(&bmm2_c)?;
    weighted_backward(&bmm_out_c)?;
    assert_close_f32(
        "igpu bmm fwd",
        &bmm_out_g.to_f32_vec()?,
        &bmm_out_c.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu bmm bwd",
        &bmm1_g.grad().expect("g_bmm").to_f32_vec()?,
        &bmm1_c.grad().expect("c_bmm").to_f32_vec()?,
        1e-4,
    );

    let pd_out_c = pd_c.pdist(2.0)?;
    weighted_backward(&pd_out_c)?;
    assert_close_f32(
        "igpu pdist fwd",
        &pd_out_g.to_f32_vec()?,
        &pd_out_c.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu pdist bwd",
        &pd_g.grad().expect("g_pd").to_f32_vec()?,
        &pd_c.grad().expect("c_pd").to_f32_vec()?,
        1e-3,
    );

    assert_close_f32(
        "igpu k0",
        &k0_g.to_f32_vec()?,
        &special::modified_bessel_k0(&pos_c)?.to_f32_vec()?,
        1e-3,
    );
    assert_close_f32(
        "igpu k1",
        &k1_g.to_f32_vec()?,
        &special::modified_bessel_k1(&pos_c)?.to_f32_vec()?,
        1e-3,
    );
    assert_close_f32(
        "igpu airy_ai",
        &ai_g.to_f32_vec()?,
        &special::airy_ai(&airy_c)?.to_f32_vec()?,
        1e-3,
    );
    assert_close_f32(
        "igpu spherical_bessel_j0",
        &j0_g.to_f32_vec()?,
        &special::spherical_bessel_j0(&pos_c)?.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "igpu chebyshev_v",
        &chv_g.to_f32_vec()?,
        &special::chebyshev_polynomial_v(&ch_x_c, &ch_n_c)?.to_f32_vec()?,
        1e-4,
    );

    let mmed_c = masked_median(&mmed_x_c, &mmed_m_c, Some(1), false)?;
    assert_close_f32(
        "igpu masked_median",
        &mmed_g.data().to_f32_vec()?,
        &mmed_c.data().to_f32_vec()?,
        1e-5,
    );
    assert_eq!(mmed_g.mask().to_bool_vec()?, mmed_c.mask().to_bool_vec()?);

    let mla_c = masked_logaddexp(
        &MaskedTensor::new(mla_a_c, mla_ma_c)?,
        &MaskedTensor::new(mla_b_c, mla_mb_c)?,
    )?;
    assert_close_f32(
        "igpu masked_logaddexp",
        &mla_g.data().to_f32_vec()?,
        &mla_c.data().to_f32_vec()?,
        1e-4,
    );
    assert_eq!(mla_g.mask().to_bool_vec()?, mla_c.mask().to_bool_vec()?);

    Ok(())
}
