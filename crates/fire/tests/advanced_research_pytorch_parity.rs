#![forbid(unsafe_code)]
//! Comprehensive Wave 9 Advanced Research / LLM / Vision Subsystems (Groups 15-18) Rust
//! integration tests: `fire-func` composable transforms, INT4/NF4/QAT/PTQ/LoRA/DoRA, FSDP ZeRO-3
//! & ZeRO-2, 2D `DeviceMesh`/`DTensor`/TP/SP, GPipe & 1F1B pipelines, `SyncBatchNorm`, sharded
//! Safetensors checkpoints, 4D/5D `affine_grid`/`grid_sample` (`F64` gradcheck), metric/NLL
//! losses, 1D/3D pooling & `MaxUnpool2d`, 3D norms, dropouts, structural modules, packed RNNs,
//! pruning, and the iGPU `cpu_fallback_ops == 0` gate.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use fire::backend::{
    execution_stats, igpu_is_available, synchronize, GridSampleMode, GridSamplePaddingMode,
    LossReduction,
};
use fire::distributed::{
    consolidate_sharded_checkpoint, load_sharded_checkpoint, read_sharded_checkpoint_metadata,
    save_sharded_checkpoint, ColwiseParallelLinear, DTensor, DeviceMesh, DistBackend,
    FullyShardedDataParallel, PipelineStage, Placement, ProcessGroup, RowwiseParallelLinear,
    Schedule1F1B, ScheduleGPipe, SequenceParallelLayerNorm, SequenceParallelRMSNorm,
    ShardingStrategy, SyncBatchNorm,
};
use fire::func::{
    functional_call, grad, grad_and_value, hessian, hessian_rev, jacfwd, jacrev, jvp,
    stack_module_state, vjp, vmap, vmap_batched, vmap_functional_call, vmap_grad, DualTensor,
    ParamMap,
};
use fire::nn::{
    gru_forward_packed, l1_unstructured, ln_structured, lstm_forward_packed, pack_padded_sequence,
    pad_packed_sequence, pad_sequence, random_unstructured, remove_prune, rnn_forward_packed,
    AdaptiveAvgPool1d, AdaptiveAvgPool3d, AdaptiveMaxPool1d, AdaptiveMaxPool3d, AlphaDropout,
    AvgPool1d, AvgPool3d, BatchNorm2d, BatchNorm3d, Bilinear, ChannelShuffle, CosineSimilarity,
    DoRALinear, Dropout1d, Dropout2d, Dropout3d, DynamicQuantizedLinear, FakeQuantize, Flatten,
    GaussianNLLLoss, HingeEmbeddingLoss, HistogramObserver, Identity, InstanceNorm3d, Int4Linear,
    Int8Linear, Linear, LoRABase, LoRALinear, LocalResponseNorm, MarginRankingLoss, MaxPool1d,
    MaxPool3d, MaxUnpool2d, MinMaxObserver, Module, MovingAverageMinMaxObserver, Nf4Linear,
    PairwiseDistance, PerChannelMinMaxObserver, PoissonNLLLoss, QScheme, RNNNonlinearity,
    TripletMarginLoss, Unflatten, GRU, LSTM, RNN,
};
use fire::optim::{AdamW, AdamWConfig, Sgd};
use fire::prelude::*;
use fire::tensor::ops::losses_ext::mse_loss;

static TEST_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Shared Helpers
// ============================================================================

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
        let diff = (a - e).abs();
        assert!(
            diff <= tol + tol * e.abs(),
            "{label}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

fn gc_cfg() -> GradcheckConfig {
    GradcheckConfig {
        eps: 1e-6,
        atol: 1e-4,
        rtol: 1e-3,
    }
}

fn weighted_backward(out: &Tensor) -> FireResult<()> {
    if out.rank() == 0 {
        out.backward()
    } else {
        let w = Tensor::deterministic_sin(out.dims(), 77.0, 1.0, out.device())?;
        let w = if w.dtype() == out.dtype() {
            w
        } else {
            w.to_dtype(out.dtype())?
        };
        out.mul(&w)?.sum_dims(&[], false)?.backward()
    }
}

fn make_groups(backend: DistBackend, world_size: usize) -> Vec<Arc<ProcessGroup>> {
    match backend {
        DistBackend::InProc => ProcessGroup::init_inproc(world_size).expect("init_inproc"),
        DistBackend::Tcp => {
            ProcessGroup::init_tcp_ephemeral(world_size).expect("init_tcp_ephemeral")
        }
    }
}

fn run_ranks<T, F>(groups: Vec<Arc<ProcessGroup>>, f: F) -> Vec<T>
where
    T: Send + 'static,
    F: Fn(Arc<ProcessGroup>) -> FireResult<T> + Send + Sync + 'static,
{
    let f = Arc::new(f);
    let handles: Vec<_> = groups
        .into_iter()
        .map(|pg| {
            let f = Arc::clone(&f);
            thread::spawn(move || f(pg))
        })
        .collect();
    handles
        .into_iter()
        .map(|h| h.join().expect("rank panicked").expect("rank returned Err"))
        .collect()
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = TEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        Self(std::env::temp_dir().join(format!("fire_test_{prefix}_{pid}_{nanos}_{seq}")))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ============================================================================
// 1. Group 15: fire-func Composable Functional Transforms
// ============================================================================

#[test]
fn adv_func_transforms_end_to_end() -> FireResult<()> {
    // 1a. JVP (poly_sin & mlp_silu) + adjointness against VJP
    let x = det_f64(&[2, 4], 3.0, 0.6);
    let v = det_f64(&[2, 4], 4.0, 0.5);
    let w = det_f64(&[3, 4], 5.0, 0.5);
    let b = det_f64(&[3], 6.0, 0.3);

    let (p_poly, t_poly) = jvp(
        |args| {
            let t = &args[0];
            let t3 = t.mul(t)?.mul(t)?;
            t.sin()?
                .add(&t3.mul_scalar(0.5)?)?
                .sub(&t.mul_scalar(0.25)?)
        },
        std::slice::from_ref(&x),
        std::slice::from_ref(&v),
    )?;
    let x_vec = x.to_f64_vec()?;
    let v_vec = v.to_f64_vec()?;
    let exp_p: Vec<f64> = x_vec
        .iter()
        .map(|&a| a.sin() + 0.5 * a * a * a - 0.25 * a)
        .collect();
    let exp_t: Vec<f64> = x_vec
        .iter()
        .zip(&v_vec)
        .map(|(&a, &dv)| (a.cos() + 1.5 * a * a - 0.25) * dv)
        .collect();
    assert_close_f64("jvp.poly_sin.p", &p_poly.to_f64_vec()?, &exp_p, 1e-12);
    assert_close_f64("jvp.poly_sin.t", &t_poly.to_f64_vec()?, &exp_t, 1e-12);

    let w_c = DualTensor::constant(w.clone())?;
    let b_c = DualTensor::constant(b.clone())?;
    let (p_mlp, t_mlp) = jvp(
        |args| args[0].linear(&w_c, Some(&b_c))?.silu(),
        std::slice::from_ref(&x),
        std::slice::from_ref(&v),
    )?;
    let cot = det_f64(&[2, 3], 10.0, 0.8);
    let (p_vjp, vjp_fn) = vjp(
        |args| args[0].matmul(&args[1].t()?)?.add(&b)?.silu(),
        &[x.clone(), w.clone()],
    )?;
    let vjp_grads = vjp_fn.apply(&cot)?;
    assert_close_f64(
        "jvp_vs_vjp.primal",
        &p_mlp.to_f64_vec()?,
        &p_vjp.to_f64_vec()?,
        1e-12,
    );
    let lhs = cot.mul(&t_mlp)?.sum_dims(&[], false)?.to_f64_vec()?[0];
    let rhs = vjp_grads[0].mul(&v)?.sum_dims(&[], false)?.to_f64_vec()?[0];
    assert!(
        (lhs - rhs).abs() < 1e-11,
        "JVP-VJP adjoint mismatch: {lhs} vs {rhs}"
    );

    // 1b. grad & grad_and_value + non-scalar error
    let (grads, val) = grad_and_value(
        |args| {
            let h = args[0].matmul(&w.t()?)?.silu()?;
            h.mul(&h)?.sum_dims(&[], false)
        },
        &[0],
        std::slice::from_ref(&x),
    )?;
    let g_only = grad(
        |args| {
            let h = args[0].matmul(&w.t()?)?.silu()?;
            h.mul(&h)?.sum_dims(&[], false)
        },
        &[0],
        std::slice::from_ref(&x),
    )?;
    assert_eq!(val.rank(), 0);
    assert_close_f64(
        "grad_vs_grad_and_value",
        &grads[0].to_f64_vec()?,
        &g_only[0].to_f64_vec()?,
        1e-12,
    );
    let two = Tensor::full_with_dtype(&[1], 2.0, DType::F64, Device::Cpu)?;
    assert!(matches!(
        grad(|a| a[0].mul(&two), &[0], std::slice::from_ref(&x)),
        Err(FireError::InvalidArgument(_))
    ));

    // 1c. vmap, nested vmap, and vmap_grad (per-sample grad mean == full-batch grad)
    let xs = det_f32(&[4, 3], 13.0, 0.8, Device::Cpu);
    let ys = det_f32(&[4, 2], 14.0, 0.7, Device::Cpu);
    let wl = det_f32(&[2, 3], 15.0, 0.6, Device::Cpu);
    let bl = det_f32(&[2], 16.0, 0.2, Device::Cpu);

    let vmap_out = vmap(
        |args| args[0].linear(&args[1], Some(&args[2]))?.silu(),
        &[Some(0), None, None],
        0,
        &[xs.clone(), wl.clone(), bl.clone()],
    )?;
    let direct_out = xs.matmul(&wl.t()?)?.add(&bl)?.silu()?;
    assert_close_f32(
        "vmap_linear_silu",
        &vmap_out.to_f32_vec()?,
        &direct_out.to_f32_vec()?,
        1e-5,
    );

    let a3 = det_f32(&[2, 3, 4], 40.0, 1.0, Device::Cpu);
    let c2 = det_f32(&[3, 4], 50.0, 0.5, Device::Cpu);
    let nested = vmap(
        |outer| {
            vmap_batched(
                |inner| inner[0].mul(&inner[1])?.sum_all(),
                &[Some(0), Some(0)],
                0,
                outer,
            )
        },
        &[Some(0), None],
        0,
        &[a3.clone(), c2.clone()],
    )?;
    let nested_ref = a3.mul(&c2.unsqueeze(0)?)?.sum_dim(-1, false)?;
    assert_close_f32(
        "nested_vmap",
        &nested.to_f32_vec()?,
        &nested_ref.to_f32_vec()?,
        1e-5,
    );

    let psg = vmap_grad(
        |args| {
            let pred = args[2].matmul(&args[0].t()?)?.add(&args[1])?;
            pred.sub(&args[3])?.square()?.mean_dims(&[], false)
        },
        &[0, 1],
        &[None, None, Some(0), Some(0)],
        0,
        &[wl.clone(), bl.clone(), xs.clone(), ys.clone()],
    )?;
    assert_eq!(psg[0].dims(), &[4, 2, 3]);
    assert_eq!(psg[1].dims(), &[4, 2]);
    let wl_r = wl.detach().with_requires_grad(true);
    let bl_r = bl.detach().with_requires_grad(true);
    xs.matmul(&wl_r.t()?)?
        .add(&bl_r)?
        .sub(&ys)?
        .square()?
        .mean_dims(&[], false)?
        .backward()?;
    assert_close_f32(
        "vmap_grad_mean_w",
        &psg[0].mean_dim(0, false)?.to_f32_vec()?,
        &wl_r.grad().expect("wl grad").to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "vmap_grad_mean_b",
        &psg[1].mean_dim(0, false)?.to_f32_vec()?,
        &bl_r.grad().expect("bl grad").to_f32_vec()?,
        1e-5,
    );

    // 1d. jacrev == jacfwd & hessian == hessian_rev in F64
    let x1d = det_f64(&[4], 17.0, 0.7);
    let w2d = det_f64(&[3, 4], 18.0, 0.5);
    let m = 3usize;
    let jr = jacrev(
        |args| {
            let half = Tensor::full_with_dtype(&[1], 0.5, DType::F64, Device::Cpu)?;
            args[1]
                .matmul(&args[0])?
                .tanh()?
                .add(&args[0].narrow(0, 0, m)?.square()?.mul(&half)?)
        },
        0,
        &[x1d.clone(), w2d.clone()],
    )?;
    let jf = jacfwd(
        |args| {
            args[1]
                .matmul(&args[0])?
                .tanh()?
                .add(&args[0].narrow(0, 0, m)?.square()?.mul_scalar(0.5)?)
        },
        0,
        &[x1d.clone(), w2d.clone()],
    )?;
    assert_close_f64(
        "jacrev_vs_jacfwd",
        &jr.to_f64_vec()?,
        &jf.to_f64_vec()?,
        1e-12,
    );

    let h_fr = hessian(
        |args| {
            let y = args[1].matmul(&args[0])?;
            y.mul(&y)?.mul(&y)?.sum_all()
        },
        0,
        &[x1d.clone(), w2d.clone()],
    )?;
    let h_rr = hessian_rev(
        |args| {
            let y = args[1].matmul(&args[0])?;
            y.mul(&y)?.mul(&y)?.sum_dims(&[], false)
        },
        0,
        &[x1d, w2d],
    )?;
    assert_close_f64(
        "hessian_vs_hessian_rev",
        &h_fr.to_f64_vec()?,
        &h_rr.to_f64_vec()?,
        1e-11,
    );

    // 1e. stack_module_state + vmap_functional_call ensemble + functional_call stateless autograd
    let models: Vec<Linear> = (0..3)
        .map(|i| Linear::new(4, 2, true, 200 + i as u64, Device::Cpu))
        .collect::<FireResult<_>>()?;
    let base_w_before = models[0].weight().to_f32_vec()?;
    let model_refs: Vec<&Linear> = models.iter().collect();
    let (params, buffers) = stack_module_state(&model_refs)?;
    let ens_x = det_f32(&[5, 4], 19.0, 0.7, Device::Cpu);
    let ens_out = vmap_functional_call(&models[0], &params, &buffers, &ens_x, None, 0)?;
    assert_eq!(ens_out.dims(), &[3, 5, 2]);
    for (idx, m_i) in models.iter().enumerate() {
        let exp = m_i.forward(&ens_x)?;
        assert_close_f32(
            "ensemble_member",
            &ens_out.select(0, idx as isize)?.to_f32_vec()?,
            &exp.to_f32_vec()?,
            1e-5,
        );
    }
    assert_eq!(models[0].weight().to_f32_vec()?, base_w_before);

    let w_ov = det_f32(&[2, 4], 21.0, 0.5, Device::Cpu).with_requires_grad(true);
    let mut pmap = ParamMap::new();
    pmap.insert("weight".into(), w_ov.clone());
    functional_call(&models[0], &pmap, &ens_x)?
        .square()?
        .sum_dims(&[], false)?
        .backward()?;
    assert!(w_ov.grad().is_some());
    assert!(models[0].weight().grad().is_none());

    Ok(())
}

// ============================================================================
// 2. Group 16: INT4 / NF4 / FakeQuant / Observers / DynamicQuant / LoRA / DoRA
// ============================================================================

#[test]
fn adv_quant_observers_lora_dora_end_to_end() -> FireResult<()> {
    let dev = Device::Cpu;
    let x = det_f32(&[2, 8], 30.0, 0.8, dev);
    let w = det_f32(&[6, 8], 31.0, 0.9, dev);
    let b = det_f32(&[6], 32.0, 0.2, dev);

    // 2a. Int4Linear (sym & asym) + invalid group_size
    for sym in [true, false] {
        let i4 = Int4Linear::quantize_from_tensors(&w, Some(&b), 4, sym)?;
        assert!(i4.weight_bytes() < w.numel() * 4);
        let x_g = x.clone_tensor()?.with_requires_grad(true);
        let out = i4.forward(&x_g)?;
        let w_hat = i4.dequantize_weight(DType::F32)?;
        let x_ref = x.clone_tensor()?.with_requires_grad(true);
        let out_ref = x_ref.matmul(&w_hat.t()?)?.add(&b)?;
        assert_close_f32("int4_fwd", &out.to_f32_vec()?, &out_ref.to_f32_vec()?, 1e-5);
        weighted_backward(&out)?;
        weighted_backward(&out_ref)?;
        assert_close_f32(
            "int4_gx",
            &x_g.grad().unwrap().to_f32_vec()?,
            &x_ref.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
    }
    assert!(matches!(
        Int4Linear::quantize_from_tensors(&w, None, 3, true),
        Err(FireError::InvalidArgument(_))
    ));

    // 2b. Nf4Linear (single & double quant) + invalid block_size
    let nf4_s = Nf4Linear::quantize_from_tensors(&w, Some(&b), 4, false, 4)?;
    let nf4_d = Nf4Linear::quantize_from_tensors(&w, Some(&b), 4, true, 4)?;
    assert!(nf4_d.weight_bytes() < nf4_s.weight_bytes());
    for nf4 in [&nf4_s, &nf4_d] {
        let x_g = x.clone_tensor()?.with_requires_grad(true);
        let out = nf4.forward(&x_g)?;
        let w_hat = nf4.dequantize_weight(DType::F32)?;
        let x_ref = x.clone_tensor()?.with_requires_grad(true);
        let out_ref = x_ref.matmul(&w_hat.t()?)?.add(&b)?;
        assert_close_f32("nf4_fwd", &out.to_f32_vec()?, &out_ref.to_f32_vec()?, 1e-5);
        weighted_backward(&out)?;
        weighted_backward(&out_ref)?;
        assert_close_f32(
            "nf4_gx",
            &x_g.grad().unwrap().to_f32_vec()?,
            &x_ref.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
    }
    assert!(matches!(
        Nf4Linear::quantize_from_tensors(&w, None, 5, false, 4),
        Err(FireError::InvalidArgument(_))
    ));

    // 2c. FakeQuantize ops + all 4 observers + FakeQuantize module + DynamicQuantizedLinear
    let xf = Tensor::from_f32(
        &[-3.2, -0.73, -0.11, 0.0, 0.24, 0.89, 2.5, 4.1],
        &[2, 4],
        dev,
    )?
    .with_requires_grad(true);
    let fq_out = xf.fake_quantize_per_tensor_affine(0.25, 0, -8, 7)?;
    assert_close_f32(
        "fq_pt",
        &fq_out.to_f32_vec()?,
        &[-2.0, -0.75, 0.0, 0.0, 0.25, 1.0, 1.75, 1.75],
        1e-6,
    );
    weighted_backward(&fq_out)?;
    let gx_fq = xf.grad().unwrap().to_f32_vec()?;
    assert_eq!(gx_fq[0], 0.0);
    assert_eq!(gx_fq[6], 0.0);
    assert_eq!(gx_fq[7], 0.0);
    assert!(gx_fq[3].abs() > 0.1);
    assert!(matches!(
        xf.fake_quantize_per_tensor_affine(0.0, 0, -8, 7),
        Err(FireError::InvalidArgument(_))
    ));

    let xc = det_f32(&[2, 3, 4], 65.0, 2.2, dev).with_requires_grad(true);
    let sc = Tensor::from_f32(&[0.1, 0.25, 0.5], &[3], dev)?;
    let zp = Tensor::from_i32(&[0, 2, -1], &[3], dev)?;
    let fqc = xc.fake_quantize_per_channel_affine(&sc, &zp, 1, -8, 7)?;
    weighted_backward(&fqc)?;
    assert!(xc.grad().is_some());

    let obs_x1 = det_f32(&[3, 4], 67.0, 1.8, dev);
    let obs_x2 = det_f32(&[3, 4], 68.0, 2.5, dev);
    let mut mm = MinMaxObserver::new(0, 255, false, 1e-7)?;
    mm.observe(&obs_x1)?;
    let (s_mm, z_mm) = mm.calculate_qparams()?;
    assert!(s_mm > 0.0 && (0..=255).contains(&z_mm));

    let mut ma = MovingAverageMinMaxObserver::new(-128, 127, true, 1e-7, 0.1)?;
    ma.observe(&obs_x1)?;
    ma.observe(&obs_x2)?;
    let (s_ma, z_ma) = ma.calculate_qparams()?;
    assert!(s_ma > 0.0 && z_ma == 0);

    let mut pc = PerChannelMinMaxObserver::new(1, -128, 127, true, 1e-7)?;
    pc.observe(&det_f32(&[2, 3, 4], 69.0, 1.5, dev))?;
    let (s_pc, z_pc) = pc.calculate_qparams()?;
    assert_eq!(s_pc.dims(), &[3]);
    assert_eq!(z_pc.dims(), &[3]);

    let mut hist = HistogramObserver::new(64, 0, 255, false, 1e-7)?;
    hist.observe(&obs_x1)?;
    hist.observe(&obs_x2)?;
    let (s_h, z_h) = hist.calculate_qparams()?;
    assert!(s_h > 0.0 && (0..=255).contains(&z_h));

    let mut fq_mod = FakeQuantize::new_per_tensor(QScheme::PerTensorAffine, 0, 255, 1e-7)?;
    let fq_in = obs_x1.clone_tensor()?.with_requires_grad(true);
    let fq_y = fq_mod.forward(&fq_in)?;
    weighted_backward(&fq_y)?;
    assert!(fq_in.grad().is_some());
    fq_mod.disable_observer();
    fq_mod.disable_fake_quant();
    assert_close_f32(
        "fq_disabled",
        &fq_mod.forward(&obs_x1)?.to_f32_vec()?,
        &obs_x1.to_f32_vec()?,
        1e-6,
    );

    let fp_lin = Linear::from_tensors(w.clone(), Some(b.clone()))?;
    let dyn_lin = DynamicQuantizedLinear::from_linear(&fp_lin)?;
    let dyn_out = dyn_lin.forward(&x)?;
    let fp_out = fp_lin.forward(&x)?;
    assert_close_f32(
        "dynamic_quant_linear",
        &dyn_out.to_f32_vec()?,
        &fp_out.to_f32_vec()?,
        0.15,
    );

    // 2d. LoRALinear over FP / Int8 / Int4 / NF4 + merge/unmerge
    let la = det_f32(&[2, 8], 48.0, 0.4, dev);
    let lb = det_f32(&[6, 2], 49.0, 0.4, dev);
    let mut lora_fp = LoRALinear::from_tensors(
        LoRABase::Fp(Linear::from_tensors(w.clone(), Some(b.clone()))?),
        la.clone_tensor()?.with_requires_grad(true),
        lb.clone_tensor()?.with_requires_grad(true),
        4.0,
        0.0,
    )?;
    let unmerged = lora_fp.forward(&x)?;
    lora_fp.merge()?;
    assert!(lora_fp.is_merged());
    let merged = lora_fp.forward(&x)?;
    assert_close_f32(
        "lora_merge",
        &merged.to_f32_vec()?,
        &unmerged.to_f32_vec()?,
        1e-5,
    );
    lora_fp.unmerge()?;
    assert!(!lora_fp.is_merged());
    assert_close_f32(
        "lora_unmerge",
        &lora_fp.forward(&x)?.to_f32_vec()?,
        &unmerged.to_f32_vec()?,
        1e-5,
    );

    let int8_base = Int8Linear::quantize_from_linear(&fp_lin)?;
    let int4_base = Int4Linear::quantize_from_tensors(&w, Some(&b), 4, true)?;
    let nf4_base = Nf4Linear::quantize_from_tensors(&w, Some(&b), 4, true, 4)?;
    for base in [
        LoRABase::Int8(int8_base),
        LoRABase::Int4(int4_base),
        LoRABase::Nf4(nf4_base),
    ] {
        let la_q = la.clone_tensor()?.with_requires_grad(true);
        let lb_q = lb.clone_tensor()?.with_requires_grad(true);
        let mut ql = LoRALinear::from_tensors(base, la_q.clone(), lb_q.clone(), 3.0, 0.0)?;
        assert!(matches!(ql.merge(), Err(FireError::InvalidArgument(_))));
        let xq = x.clone_tensor()?.with_requires_grad(true);
        let yq = ql.forward(&xq)?;
        weighted_backward(&yq)?;
        assert!(xq.grad().is_some() && la_q.grad().is_some() && lb_q.grad().is_some());
    }

    // 2e. DoRALinear forward + backward + F64 gradcheck
    let xd = det_f64(&[2, 4], 54.0, 0.7).with_requires_grad(true);
    let wd = det_f64(&[3, 4], 55.0, 0.8);
    let bd = det_f64(&[3], 56.0, 0.15);
    let lad = det_f64(&[2, 4], 57.0, 0.35).with_requires_grad(true);
    let lbd = det_f64(&[3, 2], 58.0, 0.35).with_requires_grad(true);
    let magd = Tensor::from_f64(&[1.1, 0.9, 1.3], &[3], dev)?.with_requires_grad(true);
    gradcheck(
        |ins| {
            let dora = DoRALinear::from_tensors(
                wd.clone(),
                Some(bd.clone()),
                ins[1].clone(),
                ins[2].clone(),
                ins[3].clone(),
                2.0,
            )?;
            dora.forward(&ins[0])
        },
        &[&xd, &lad, &lbd, &magd],
        gc_cfg(),
    )?;

    Ok(())
}

// ============================================================================
// 3. Group 17: FSDP, 2D DeviceMesh/DTensor, TP/SP, GPipe/1F1B, SyncBN, Ckpt
// ============================================================================

struct SimpleTwoLayer {
    fc1: Linear,
    fc2: Linear,
}

impl SimpleTwoLayer {
    fn new(w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor) -> FireResult<Self> {
        Ok(Self {
            fc1: Linear::from_tensors(w1, Some(b1))?,
            fc2: Linear::from_tensors(w2, Some(b2))?,
        })
    }
}

impl Module for SimpleTwoLayer {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.fc1.forward(x)?.relu()?;
        self.fc2.forward(&h)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut p = self.fc1.parameters();
        p.extend(self.fc2.parameters());
        p
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("w1".into(), self.fc1.weight().clone()),
            ("b1".into(), self.fc1.bias().unwrap().clone()),
            ("w2".into(), self.fc2.weight().clone()),
            ("b2".into(), self.fc2.bias().unwrap().clone()),
        ]
    }
}

#[test]
fn adv_fsdp_zero3_and_zero2_inproc_and_tcp() -> FireResult<()> {
    let w1 = det_f32(&[6, 4], 70.0, 0.5, Device::Cpu);
    let b1 = det_f32(&[6], 71.0, 0.2, Device::Cpu);
    let w2 = det_f32(&[3, 6], 72.0, 0.5, Device::Cpu);
    let b2 = det_f32(&[3], 73.0, 0.1, Device::Cpu);
    let xs = vec![
        det_f32(&[2, 4], 74.0, 0.8, Device::Cpu),
        det_f32(&[2, 4], 75.0, 0.8, Device::Cpu),
    ];
    let ys = vec![
        det_f32(&[2, 3], 76.0, 0.6, Device::Cpu),
        det_f32(&[2, 3], 77.0, 0.6, Device::Cpu),
    ];
    let cfg = AdamWConfig {
        lr: 0.05,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };

    // Single-rank reference (AdamW)
    let ref_m = SimpleTwoLayer::new(
        w1.clone_tensor()?.with_requires_grad(true),
        b1.clone_tensor()?.with_requires_grad(true),
        w2.clone_tensor()?.with_requires_grad(true),
        b2.clone_tensor()?.with_requires_grad(true),
    )?;
    let mut ref_opt = AdamW::new(ref_m.parameters(), cfg);
    let half = Tensor::full(&[], 0.5, Device::Cpu)?;
    for _ in 0..2 {
        ref_opt.zero_grad();
        let l0 = mse_loss(&ref_m.forward(&xs[0])?, &ys[0], LossReduction::Mean)?;
        let l1 = mse_loss(&ref_m.forward(&xs[1])?, &ys[1], LossReduction::Mean)?;
        l0.add(&l1)?.mul(&half)?.backward()?;
        ref_opt.step()?;
    }
    let ref_w1 = ref_m.fc1.weight().to_f32_vec()?;
    let ref_w2 = ref_m.fc2.weight().to_f32_vec()?;

    // Also single-rank SGD reference for FullShard SGD check
    let ref_sgd_m = SimpleTwoLayer::new(
        w1.clone_tensor()?.with_requires_grad(true),
        b1.clone_tensor()?.with_requires_grad(true),
        w2.clone_tensor()?.with_requires_grad(true),
        b2.clone_tensor()?.with_requires_grad(true),
    )?;
    let mut ref_sgd = Sgd::new(ref_sgd_m.parameters(), 0.1, 0.0, 0.0);
    let l0 = mse_loss(&ref_sgd_m.forward(&xs[0])?, &ys[0], LossReduction::Mean)?;
    let l1 = mse_loss(&ref_sgd_m.forward(&xs[1])?, &ys[1], LossReduction::Mean)?;
    l0.add(&l1)?.mul(&half)?.backward()?;
    ref_sgd.step()?;
    let ref_sgd_w1 = ref_sgd_m.fc1.weight().to_f32_vec()?;

    for (backend, strat) in [
        (DistBackend::InProc, ShardingStrategy::FullShard),
        (DistBackend::InProc, ShardingStrategy::ShardGradOp),
        (DistBackend::Tcp, ShardingStrategy::FullShard),
    ] {
        let groups = make_groups(backend, 2);
        let xs_arc = Arc::new(xs.clone());
        let ys_arc = Arc::new(ys.clone());
        let (w1c, b1c, w2c, b2c) = (w1.clone(), b1.clone(), w2.clone(), b2.clone());
        let outs = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let m = SimpleTwoLayer::new(
                w1c.clone_tensor()?.with_requires_grad(true),
                b1c.clone_tensor()?.with_requires_grad(true),
                w2c.clone_tensor()?.with_requires_grad(true),
                b2c.clone_tensor()?.with_requires_grad(true),
            )?;
            let mut fsdp = FullyShardedDataParallel::new(m, pg, strat)?;
            for _ in 0..2 {
                fsdp.zero_grad();
                let pred = fsdp.forward(&xs_arc[r])?;
                mse_loss(&pred, &ys_arc[r], LossReduction::Mean)?.backward()?;
                fsdp.post_backward_and_reshard()?;
                fsdp.step_adamw(cfg)?;
            }
            assert!(fsdp.sharded_memory_bytes() < fsdp.full_memory_bytes());
            let sd = fsdp.full_state_dict()?;
            Ok((sd["w1"].to_f32_vec()?, sd["w2"].to_f32_vec()?))
        });
        assert_eq!(outs[0], outs[1]);
        assert_close_f32("fsdp.w1", &outs[0].0, &ref_w1, 1e-4);
        assert_close_f32("fsdp.w2", &outs[0].1, &ref_w2, 1e-4);
    }

    // FSDP SGD parity check
    let groups_sgd = make_groups(DistBackend::InProc, 2);
    let xs_arc = Arc::new(xs);
    let ys_arc = Arc::new(ys);
    let sgd_outs = run_ranks(groups_sgd, move |pg| {
        let r = pg.rank();
        let m = SimpleTwoLayer::new(
            w1.clone_tensor()?.with_requires_grad(true),
            b1.clone_tensor()?.with_requires_grad(true),
            w2.clone_tensor()?.with_requires_grad(true),
            b2.clone_tensor()?.with_requires_grad(true),
        )?;
        let mut fsdp = FullyShardedDataParallel::new(m, pg, ShardingStrategy::FullShard)?;
        let pred = fsdp.forward(&xs_arc[r])?;
        mse_loss(&pred, &ys_arc[r], LossReduction::Mean)?.backward()?;
        fsdp.post_backward_and_reshard()?;
        fsdp.step_sgd(0.1, 0.0)?;
        fsdp.full_state_dict()?["w1"].to_f32_vec()
    });
    assert_close_f32("fsdp_sgd.w1", &sgd_outs[0], &ref_sgd_w1, 1e-5);
    Ok(())
}

#[test]
fn adv_dtensor_2d_tp_mlp_and_sp_norms() -> FireResult<()> {
    // 3a. 2D DeviceMesh + DTensor redistribute roundtrip
    let global = det_f32(&[4, 6], 80.0, 1.0, Device::Cpu);
    let global_vals = global.to_f32_vec()?;
    let meshes = DeviceMesh::init_inproc_2d(2, 2)?;
    let handles: Vec<_> = meshes
        .into_iter()
        .map(|mesh| {
            let g = global.clone_tensor().unwrap();
            thread::spawn(move || -> FireResult<Vec<f32>> {
                let dt = DTensor::distribute_tensor(
                    &g,
                    mesh,
                    vec![Placement::Shard(0), Placement::Shard(1)],
                )?;
                assert_eq!(dt.to_local().dims(), &[2, 3]);
                let dt2 = dt.redistribute(&[Placement::Replicate, Placement::Shard(0)])?;
                assert_eq!(dt2.to_local().dims(), &[2, 6]);
                dt2.full_tensor()?.to_f32_vec()
            })
        })
        .collect();
    for h in handles {
        let vals = h.join().unwrap()?;
        assert_close_f32("dtensor_2d", &vals, &global_vals, 1e-6);
    }

    // 3b. TP MLP matching single-rank reference + odd-hidden error
    let x = det_f32(&[2, 4], 86.0, 0.7, Device::Cpu);
    let w_col = det_f32(&[6, 4], 87.0, 0.5, Device::Cpu);
    let b_col = det_f32(&[6], 88.0, 0.2, Device::Cpu);
    let w_row = det_f32(&[4, 6], 89.0, 0.5, Device::Cpu);
    let b_row = det_f32(&[4], 90.0, 0.1, Device::Cpu);

    let x_ref = x.clone_tensor()?.with_requires_grad(true);
    let wc_ref = w_col.clone_tensor()?.with_requires_grad(true);
    let bc_ref = b_col.clone_tensor()?.with_requires_grad(true);
    let wr_ref = w_row.clone_tensor()?.with_requires_grad(true);
    let br_ref = b_row.clone_tensor()?.with_requires_grad(true);
    let h_ref = x_ref.matmul(&wc_ref.t()?)?.add(&bc_ref)?.gelu()?;
    let out_ref = h_ref.matmul(&wr_ref.t()?)?.add(&br_ref)?;
    weighted_backward(&out_ref)?;

    let groups = make_groups(DistBackend::InProc, 2);
    let bad_w = det_f32(&[5, 4], 94.0, 0.5, Device::Cpu);
    assert!(matches!(
        ColwiseParallelLinear::from_full_tensors(&bad_w, None, Arc::clone(&groups[0]), false),
        Err(FireError::InvalidArgument(_))
    ));
    let (xc, wcc, bcc, wrc, brc) = (
        x.clone(),
        w_col.clone(),
        b_col.clone(),
        w_row.clone(),
        b_row.clone(),
    );
    let tp_outs = run_ranks(groups, move |pg| {
        let xr = xc.clone_tensor()?.with_requires_grad(true);
        let col = ColwiseParallelLinear::from_full_tensors(
            &wcc.clone_tensor()?.with_requires_grad(true),
            Some(&bcc.clone_tensor()?.with_requires_grad(true)),
            Arc::clone(&pg),
            false,
        )?;
        let row = RowwiseParallelLinear::from_full_tensors(
            &wrc.clone_tensor()?.with_requires_grad(true),
            Some(&brc.clone_tensor()?.with_requires_grad(true)),
            pg,
            true,
        )?;
        let out = row.forward(&col.forward(&xr)?.gelu()?)?;
        weighted_backward(&out)?;
        Ok((
            out.to_f32_vec()?,
            xr.grad().unwrap().to_f32_vec()?,
            col.full_grad_weight()?.unwrap().to_f32_vec()?,
            row.full_grad_weight()?.unwrap().to_f32_vec()?,
        ))
    });
    assert_close_f32("tp.out", &tp_outs[0].0, &out_ref.to_f32_vec()?, 1e-5);
    assert_close_f32(
        "tp.gx",
        &tp_outs[0].1,
        &x_ref.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "tp.gwc",
        &tp_outs[0].2,
        &wc_ref.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "tp.gwr",
        &tp_outs[0].3,
        &wr_ref.grad().unwrap().to_f32_vec()?,
        1e-5,
    );

    // 3c. SequenceParallelRMSNorm & SequenceParallelLayerNorm
    let xs_sp = det_f32(&[2, 4, 6], 91.0, 0.9, Device::Cpu);
    let ws_sp = det_f32(&[6], 92.0, 0.5, Device::Cpu);
    let bs_sp = det_f32(&[6], 93.0, 0.2, Device::Cpu);
    let gw_all = Tensor::deterministic_sin(&[2, 4, 6], 77.0, 1.0, Device::Cpu)?;

    let xr1 = xs_sp.clone_tensor()?.with_requires_grad(true);
    let wr1 = ws_sp.clone_tensor()?.with_requires_grad(true);
    let br1 = bs_sp.clone_tensor()?.with_requires_grad(true);
    let rn_ref = xr1.rms_norm(&wr1, 1e-5)?;
    weighted_backward(&rn_ref)?;
    let xr2 = xs_sp.clone_tensor()?.with_requires_grad(true);
    let wr2 = ws_sp.clone_tensor()?.with_requires_grad(true);
    let ln_ref = xr2.layer_norm(&wr2, &br1, 1e-5)?;
    weighted_backward(&ln_ref)?;

    let groups_sp = make_groups(DistBackend::InProc, 2);
    let sp_outs = run_ranks(groups_sp, move |pg| {
        let r = pg.rank();
        let x_sh1 = xs_sp
            .narrow(1, r * 2, 2)?
            .clone_tensor()?
            .with_requires_grad(true);
        let w_sh1 = ws_sp.clone_tensor()?.with_requires_grad(true);
        let wg_sh = gw_all.narrow(1, r * 2, 2)?.clone_tensor()?;
        let sp_rms = SequenceParallelRMSNorm::from_weight(w_sh1.clone(), 1e-5, Arc::clone(&pg))?;
        let o_rms = sp_rms.forward(&x_sh1)?;
        o_rms.mul(&wg_sh)?.sum_dims(&[], false)?.backward()?;

        let x_sh2 = xs_sp
            .narrow(1, r * 2, 2)?
            .clone_tensor()?
            .with_requires_grad(true);
        let w_sh2 = ws_sp.clone_tensor()?.with_requires_grad(true);
        let b_sh2 = bs_sp.clone_tensor()?.with_requires_grad(true);
        let sp_ln =
            SequenceParallelLayerNorm::from_tensors(w_sh2.clone(), b_sh2.clone(), 1e-5, pg)?;
        let o_ln = sp_ln.forward(&x_sh2)?;
        o_ln.mul(&wg_sh)?.sum_dims(&[], false)?.backward()?;

        Ok((
            o_rms,
            x_sh1.grad().unwrap(),
            w_sh1.grad().unwrap(),
            o_ln,
            x_sh2.grad().unwrap(),
            w_sh2.grad().unwrap(),
            b_sh2.grad().unwrap(),
        ))
    });
    let rms_out = Tensor::cat(&[&sp_outs[0].0, &sp_outs[1].0], 1)?;
    let rms_gx = Tensor::cat(&[&sp_outs[0].1, &sp_outs[1].1], 1)?;
    let ln_out = Tensor::cat(&[&sp_outs[0].3, &sp_outs[1].3], 1)?;
    let ln_gx = Tensor::cat(&[&sp_outs[0].4, &sp_outs[1].4], 1)?;
    assert_close_f32(
        "sp_rms.out",
        &rms_out.to_f32_vec()?,
        &rn_ref.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "sp_rms.gx",
        &rms_gx.to_f32_vec()?,
        &xr1.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "sp_rms.gw",
        &sp_outs[0].2.to_f32_vec()?,
        &wr1.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "sp_ln.out",
        &ln_out.to_f32_vec()?,
        &ln_ref.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "sp_ln.gx",
        &ln_gx.to_f32_vec()?,
        &xr2.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "sp_ln.gw",
        &sp_outs[0].5.to_f32_vec()?,
        &wr2.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "sp_ln.gb",
        &sp_outs[0].6.to_f32_vec()?,
        &br1.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    Ok(())
}

struct ReluStage(Linear);

impl Module for ReluStage {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.0.forward(x)?.relu()
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.0.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.0.named_parameters()
    }
}

#[test]
fn adv_pipeline_2_and_3_stages_sync_bn_and_sharded_ckpt() -> FireResult<()> {
    // 3d. 3-stage GPipe & 1F1B pipeline matching single-device reference
    let x = det_f32(&[8, 4], 100.0, 0.8, Device::Cpu);
    let y = det_f32(&[8, 2], 101.0, 0.6, Device::Cpu);
    let w0 = det_f32(&[6, 4], 102.0, 0.5, Device::Cpu);
    let b0 = det_f32(&[6], 103.0, 0.1, Device::Cpu);
    let w1 = det_f32(&[6, 6], 104.0, 0.5, Device::Cpu);
    let b1 = det_f32(&[6], 105.0, 0.1, Device::Cpu);
    let w2 = det_f32(&[2, 6], 106.0, 0.5, Device::Cpu);
    let b2 = det_f32(&[2], 107.0, 0.1, Device::Cpu);

    let w0r = w0.clone_tensor()?.with_requires_grad(true);
    let b0r = b0.clone_tensor()?.with_requires_grad(true);
    let w1r = w1.clone_tensor()?.with_requires_grad(true);
    let b1r = b1.clone_tensor()?.with_requires_grad(true);
    let w2r = w2.clone_tensor()?.with_requires_grad(true);
    let b2r = b2.clone_tensor()?.with_requires_grad(true);
    let h0 = x.matmul(&w0r.t()?)?.add(&b0r)?.relu()?;
    let h1 = h0.matmul(&w1r.t()?)?.add(&b1r)?.relu()?;
    let pred = h1.matmul(&w2r.t()?)?.add(&b2r)?;
    let ref_loss = mse_loss(&pred, &y, LossReduction::Mean)?;
    let ref_loss_val = ref_loss.item_f32()?;
    ref_loss.backward()?;

    for (backend, use_1f1b) in [
        (DistBackend::InProc, false),
        (DistBackend::InProc, true),
        (DistBackend::Tcp, true),
    ] {
        let num_mb = 4usize;
        let mb_x: Vec<Tensor> = (0..num_mb)
            .map(|i| x.narrow(0, i * 2, 2).unwrap().clone_tensor().unwrap())
            .collect();
        let mb_y: Vec<Tensor> = (0..num_mb)
            .map(|i| y.narrow(0, i * 2, 2).unwrap().clone_tensor().unwrap())
            .collect();
        let groups = make_groups(backend, 3);
        let (w0c, b0c, w1c, b1c, w2c, b2c) = (
            w0.clone(),
            b0.clone(),
            w1.clone(),
            b1.clone(),
            w2.clone(),
            b2.clone(),
        );
        let outs = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let loss_fn = |p: &Tensor, t: &Tensor| mse_loss(p, t, LossReduction::Mean);
            match r {
                0 => {
                    let s = PipelineStage::new(
                        0,
                        3,
                        ReluStage(Linear::from_tensors(
                            w0c.clone_tensor()?.with_requires_grad(true),
                            Some(b0c.clone_tensor()?.with_requires_grad(true)),
                        )?),
                        pg,
                    )?;
                    if use_1f1b {
                        Schedule1F1B::new(num_mb)?.step(
                            &s,
                            Some(&mb_x),
                            None,
                            &[2, 6],
                            DType::F32,
                            Device::Cpu,
                            loss_fn,
                        )?;
                    } else {
                        ScheduleGPipe::new(num_mb)?.step(
                            &s,
                            Some(&mb_x),
                            None,
                            &[2, 6],
                            DType::F32,
                            Device::Cpu,
                            loss_fn,
                        )?;
                    }
                    Ok((None, s.module().0.weight().grad().unwrap().to_f32_vec()?))
                }
                1 => {
                    let s = PipelineStage::new(
                        1,
                        3,
                        ReluStage(Linear::from_tensors(
                            w1c.clone_tensor()?.with_requires_grad(true),
                            Some(b1c.clone_tensor()?.with_requires_grad(true)),
                        )?),
                        pg,
                    )?;
                    if use_1f1b {
                        Schedule1F1B::new(num_mb)?.step(
                            &s,
                            None,
                            None,
                            &[2, 6],
                            DType::F32,
                            Device::Cpu,
                            loss_fn,
                        )?;
                    } else {
                        ScheduleGPipe::new(num_mb)?.step(
                            &s,
                            None,
                            None,
                            &[2, 6],
                            DType::F32,
                            Device::Cpu,
                            loss_fn,
                        )?;
                    }
                    Ok((None, s.module().0.weight().grad().unwrap().to_f32_vec()?))
                }
                _ => {
                    let s = PipelineStage::new(
                        2,
                        3,
                        Linear::from_tensors(
                            w2c.clone_tensor()?.with_requires_grad(true),
                            Some(b2c.clone_tensor()?.with_requires_grad(true)),
                        )?,
                        pg,
                    )?;
                    let out = if use_1f1b {
                        Schedule1F1B::new(num_mb)?.step(
                            &s,
                            None,
                            Some(&mb_y),
                            &[2, 6],
                            DType::F32,
                            Device::Cpu,
                            loss_fn,
                        )?
                    } else {
                        ScheduleGPipe::new(num_mb)?.step(
                            &s,
                            None,
                            Some(&mb_y),
                            &[2, 6],
                            DType::F32,
                            Device::Cpu,
                            loss_fn,
                        )?
                    };
                    Ok((out.loss, s.module().weight().grad().unwrap().to_f32_vec()?))
                }
            }
        });
        assert!((outs[2].0.unwrap() - ref_loss_val).abs() < 1e-5);
        assert_close_f32(
            "pipe.gw0",
            &outs[0].1,
            &w0r.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close_f32(
            "pipe.gw1",
            &outs[1].1,
            &w1r.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close_f32(
            "pipe.gw2",
            &outs[2].1,
            &w2r.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
    }

    // 3e. SyncBatchNorm matching full-batch BatchNorm2d (forward + backward + running stats)
    let x0 = det_f32(&[2, 3, 2, 2], 112.0, 1.0, Device::Cpu);
    let x1 = det_f32(&[2, 3, 2, 2], 113.0, 1.0, Device::Cpu);
    let x_full = Tensor::cat(&[&x0, &x1], 0)?.with_requires_grad(true);
    let w_bn = Tensor::from_f32(&[1.1, 0.9, 1.2], &[3], Device::Cpu)?;
    let b_bn = Tensor::from_f32(&[0.1, -0.2, 0.3], &[3], Device::Cpu)?;
    let bn_ref = BatchNorm2d::new(3, 1e-5, 0.1, Device::Cpu)?;
    no_grad(|| -> FireResult<()> {
        bn_ref.weight.copy_(&w_bn)?;
        bn_ref.bias.copy_(&b_bn)?;
        Ok(())
    })?;
    let bn_out = bn_ref.forward(&x_full)?;
    weighted_backward(&bn_out)?;

    let gw_full = Tensor::deterministic_sin(&[4, 3, 2, 2], 77.0, 1.0, Device::Cpu)?;
    let xs_bn = Arc::new(vec![x0, x1]);
    let w_bn_c = w_bn.clone();
    let b_bn_c = b_bn.clone();
    let sbn_outs = run_ranks(make_groups(DistBackend::InProc, 2), move |pg| {
        let r = pg.rank();
        let xr = xs_bn[r].clone_tensor()?.with_requires_grad(true);
        let wr = w_bn_c.clone_tensor()?.with_requires_grad(true);
        let br = b_bn_c.clone_tensor()?.with_requires_grad(true);
        let rm = Tensor::zeros(&[3], DType::F32, Device::Cpu)?;
        let rv = Tensor::ones(&[3], DType::F32, Device::Cpu)?;
        let sbn = SyncBatchNorm::from_tensors(
            Some(wr.clone()),
            Some(br.clone()),
            Some(rm.clone()),
            Some(rv.clone()),
            1e-5,
            0.1,
            pg,
        )?;
        let out_r = sbn.forward(&xr)?;
        let wg_r = gw_full.narrow(0, r * 2, 2)?.clone_tensor()?;
        out_r.mul(&wg_r)?.sum_dims(&[], false)?.backward()?;
        Ok((
            out_r,
            xr.grad().unwrap(),
            wr.grad().unwrap(),
            br.grad().unwrap(),
            rm.to_f32_vec()?,
            rv.to_f32_vec()?,
        ))
    });
    let sbn_y = Tensor::cat(&[&sbn_outs[0].0, &sbn_outs[1].0], 0)?;
    let sbn_gx = Tensor::cat(&[&sbn_outs[0].1, &sbn_outs[1].1], 0)?;
    let sbn_gw = sbn_outs[0].2.add(&sbn_outs[1].2)?;
    let sbn_gb = sbn_outs[0].3.add(&sbn_outs[1].3)?;
    assert_close_f32("sbn.out", &sbn_y.to_f32_vec()?, &bn_out.to_f32_vec()?, 1e-5);
    assert_close_f32(
        "sbn.gx",
        &sbn_gx.to_f32_vec()?,
        &x_full.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "sbn.gw",
        &sbn_gw.to_f32_vec()?,
        &bn_ref.weight.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "sbn.gb",
        &sbn_gb.to_f32_vec()?,
        &bn_ref.bias.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "sbn.rm",
        &sbn_outs[0].4,
        &bn_ref.running_mean.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "sbn.rv",
        &sbn_outs[0].5,
        &bn_ref.running_var.to_f32_vec()?,
        1e-5,
    );

    // 3f. Sharded checkpoints (InProc & Tcp) + load_sharded + consolidate
    for backend in [DistBackend::InProc, DistBackend::Tcp] {
        let tmp = TempDirGuard::new("adv_ckpt");
        let dir = Arc::new(tmp.0.join("shards"));
        let out_file = tmp.0.join("merged.safetensors");
        let t1 = det_f32(&[4, 4], 114.0, 0.7, Device::Cpu);
        let t2 = det_f32(&[3, 4], 115.0, 0.7, Device::Cpu);
        let (t1c, t2c, dirc) = (t1.clone(), t2.clone(), Arc::clone(&dir));
        let loaded_ranks = run_ranks(make_groups(backend, 2), move |pg| {
            let r = pg.rank();
            let mut local = BTreeMap::new();
            local.insert("w1".into(), t1c.narrow(0, r * 2, 2)?.clone_tensor()?);
            let (s2, l2) = if r == 0 { (0, 2) } else { (2, 1) };
            local.insert("w2".into(), t2c.narrow(0, s2, l2)?.clone_tensor()?);
            save_sharded_checkpoint(dirc.as_path(), &pg, &local)?;
            let loaded = load_sharded_checkpoint(dirc.as_path(), &pg, Device::Cpu)?;
            loaded["w1"].to_bytes()
        });
        assert_eq!(loaded_ranks[0], t1.narrow(0, 0, 2)?.to_bytes()?);
        assert_eq!(loaded_ranks[1], t1.narrow(0, 2, 2)?.to_bytes()?);
        let meta = read_sharded_checkpoint_metadata(dir.as_path())?;
        assert_eq!(meta.world_size, 2);
        let merged = consolidate_sharded_checkpoint(dir.as_path(), &out_file, Device::Cpu)?;
        assert_eq!(merged["w1"].to_bytes()?, t1.to_bytes()?);
        assert_eq!(merged["w2"].to_bytes()?, t2.to_bytes()?);
    }

    Ok(())
}

// ============================================================================
// 4. Group 18: 4D/5D Grid Sample, Metric/NLL Losses, 1D/3D Pool, Norms, RNN, Prune
// ============================================================================

#[test]
fn adv_grid_sample_4d_5d_and_f64_gradcheck() -> FireResult<()> {
    // 4D affine_grid gradcheck
    let theta4 = Tensor::from_f64(
        &[0.9, -0.1, 0.05, 0.1, 0.85, -0.04],
        &[1, 2, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    for ac in [false, true] {
        gradcheck(
            |ins| ins[0].affine_grid(&[1, 2, 3, 4], ac),
            &[&theta4],
            gc_cfg(),
        )?;
    }

    // 5D affine_grid gradcheck
    let theta5 = Tensor::from_f64(
        &[
            0.9, 0.05, 0.0, 0.02, -0.05, 0.95, 0.04, -0.01, 0.0, -0.04, 0.85, 0.03,
        ],
        &[1, 3, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |ins| ins[0].affine_grid(&[1, 2, 2, 3, 3], false),
        &[&theta5],
        gc_cfg(),
    )?;

    // 4D grid_sample gradcheck across Bilinear & Bicubic + Zeros/Border/Reflection
    let inp4 = det_f64(&[1, 2, 4, 4], 120.0, 1.0).with_requires_grad(true);
    // Keep grid away from non-differentiable integer pixel corners for smooth F64 FD.
    let grid4 = Tensor::from_f64(
        &[-0.43, 0.27, 0.31, -0.62, 0.17, 0.48, -0.29, -0.18],
        &[1, 2, 2, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    for mode in [GridSampleMode::Bilinear, GridSampleMode::Bicubic] {
        for pad in [
            GridSamplePaddingMode::Zeros,
            GridSamplePaddingMode::Border,
            GridSamplePaddingMode::Reflection,
        ] {
            for ac in [false, true] {
                gradcheck(
                    |ins| ins[0].grid_sample(&ins[1], mode, pad, ac),
                    &[&inp4, &grid4],
                    gc_cfg(),
                )?;
            }
        }
    }

    // 4D Nearest mode forward/backward (grad_grid == 0)
    let inp4_n = inp4.detach().with_requires_grad(true);
    let grid4_n = grid4.detach().with_requires_grad(true);
    let out_n = inp4_n.grid_sample(
        &grid4_n,
        GridSampleMode::Nearest,
        GridSamplePaddingMode::Zeros,
        false,
    )?;
    weighted_backward(&out_n)?;
    assert!(inp4_n.grad().is_some());
    assert!(grid4_n
        .grad()
        .unwrap()
        .to_f64_vec()?
        .iter()
        .all(|&v| v == 0.0));

    // 5D grid_sample Bilinear gradcheck + Bicubic 5D InvalidArgument error
    let inp5 = det_f64(&[1, 2, 3, 3, 3], 136.0, 1.0).with_requires_grad(true);
    let grid5 = Tensor::from_f64(
        &[-0.37, 0.21, -0.14, 0.28, -0.42, 0.33],
        &[1, 1, 1, 2, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |ins| {
            ins[0].grid_sample(
                &ins[1],
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Border,
                false,
            )
        },
        &[&inp5, &grid5],
        gc_cfg(),
    )?;
    assert!(matches!(
        inp5.grid_sample(
            &grid5,
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Zeros,
            false
        ),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn adv_metric_losses_pools_norms_dropouts_structural_rnn_prune() -> FireResult<()> {
    let dev = Device::Cpu;

    // 4a. All 7 metric / ranking / NLL losses (modules + F64 gradcheck)
    let x1 = det_f64(&[3, 4], 150.0, 1.0).with_requires_grad(true);
    let x2 = det_f64(&[3, 4], 151.0, 1.0).with_requires_grad(true);
    let x3 = det_f64(&[3, 4], 152.0, 1.0).with_requires_grad(true);
    let cos_mod = CosineSimilarity::new(1, 1e-8)?;
    gradcheck(
        |ins| cos_mod.forward(&ins[0], &ins[1]),
        &[&x1, &x2],
        gc_cfg(),
    )?;
    let pd_mod = PairwiseDistance::new(2.0, 1e-6, false)?;
    gradcheck(
        |ins| pd_mod.forward(&ins[0], &ins[1]),
        &[&x1, &x2],
        gc_cfg(),
    )?;
    let tri_mod = TripletMarginLoss::new(1.5, 2.0, 1e-6, true, LossReduction::Mean)?;
    gradcheck(
        |ins| tri_mod.forward(&ins[0], &ins[1], &ins[2]),
        &[&x1, &x2, &x3],
        gc_cfg(),
    )?;

    let r1 = Tensor::from_f64(&[0.2, 1.5, -0.4, 0.8], &[4], dev)?.with_requires_grad(true);
    let r2 = Tensor::from_f64(&[0.9, 0.3, -1.2, 1.4], &[4], dev)?.with_requires_grad(true);
    let ry = Tensor::from_f64(&[1.0, -1.0, 1.0, -1.0], &[4], dev)?;
    let mr_mod = MarginRankingLoss::new(0.5, LossReduction::Mean)?;
    gradcheck(
        |ins| mr_mod.forward(&ins[0], &ins[1], &ry),
        &[&r1, &r2],
        gc_cfg(),
    )?;

    let hi = Tensor::from_f64(&[0.6, 0.3, -0.2, 0.4], &[4], dev)?.with_requires_grad(true);
    let he_mod = HingeEmbeddingLoss::new(1.0, LossReduction::Mean)?;
    gradcheck(|ins| he_mod.forward(&ins[0], &ry), &[&hi], gc_cfg())?;

    let pi = Tensor::from_f64(&[0.5, 1.2, 2.1, 0.8], &[4], dev)?.with_requires_grad(true);
    let pt = Tensor::from_f64(&[0.0, 1.0, 2.5, 3.0], &[4], dev)?;
    let p_log = PoissonNLLLoss::new(true, true, 1e-8, LossReduction::Mean)?;
    let p_raw = PoissonNLLLoss::new(false, false, 1e-8, LossReduction::Sum)?;
    gradcheck(|ins| p_log.forward(&ins[0], &pt), &[&pi], gc_cfg())?;
    gradcheck(|ins| p_raw.forward(&ins[0], &pt), &[&pi], gc_cfg())?;

    let gi = det_f64(&[2, 3], 166.0, 0.9).with_requires_grad(true);
    let gt = det_f64(&[2, 3], 167.0, 0.9);
    let gv =
        Tensor::from_f64(&[0.5, 1.0, 1.5, 0.25, 0.8, 2.0], &[2, 3], dev)?.with_requires_grad(true);
    let g_mod = GaussianNLLLoss::new(true, 1e-6, LossReduction::Mean)?;
    gradcheck(
        |ins| g_mod.forward(&ins[0], &gt, &ins[1]),
        &[&gi, &gv],
        gc_cfg(),
    )?;
    let neg_v = Tensor::from_f64(&[0.5, -0.1, 0.5, 0.5, 0.5, 0.5], &[2, 3], dev)?;
    assert!(matches!(
        g_mod.forward(&gi, &gt, &neg_v),
        Err(FireError::InvalidArgument(_))
    ));

    // 4b. 1D/3D Pooling + MaxUnpool2d modules & F64 gradchecks
    let p1x = det_f64(&[2, 2, 7], 168.0, 1.1).with_requires_grad(true);
    let mp1 = MaxPool1d::new(3, Some(2), 1, 1, false)?;
    let ap1 = AvgPool1d::new(3, Some(2), 1, false, false)?;
    let aap1 = AdaptiveAvgPool1d::new(3)?;
    let amp1 = AdaptiveMaxPool1d::new(3)?;
    gradcheck(|ins| mp1.forward(&ins[0]), &[&p1x], gc_cfg())?;
    gradcheck(|ins| ap1.forward(&ins[0]), &[&p1x], gc_cfg())?;
    gradcheck(|ins| aap1.forward(&ins[0]), &[&p1x], gc_cfg())?;
    gradcheck(|ins| amp1.forward(&ins[0]), &[&p1x], gc_cfg())?;

    let p3x = det_f64(&[1, 2, 3, 4, 4], 173.0, 1.0).with_requires_grad(true);
    let mp3 = MaxPool3d::new([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], [1, 1, 1], false)?;
    let ap3 = AvgPool3d::new([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], false, true)?;
    let aap3 = AdaptiveAvgPool3d::new([2, 2, 2])?;
    let amp3 = AdaptiveMaxPool3d::new([2, 2, 2])?;
    gradcheck(|ins| mp3.forward(&ins[0]), &[&p3x], gc_cfg())?;
    gradcheck(|ins| ap3.forward(&ins[0]), &[&p3x], gc_cfg())?;
    gradcheck(|ins| aap3.forward(&ins[0]), &[&p3x], gc_cfg())?;
    gradcheck(|ins| amp3.forward(&ins[0]), &[&p3x], gc_cfg())?;

    let u2x = det_f64(&[1, 2, 4, 4], 178.0, 1.2).with_requires_grad(true);
    let unpool = MaxUnpool2d::new([2, 2], Some([2, 2]), [0, 0])?;
    gradcheck(
        |ins| {
            let (pooled, idx) = ins[0].max_pool2d([2, 2], [2, 2], [0, 0])?;
            unpool.forward(&pooled, &idx, Some([4, 4]))
        },
        &[&u2x],
        gc_cfg(),
    )?;

    // 4c. BatchNorm3d, InstanceNorm3d, LocalResponseNorm, ChannelShuffle, Dropouts, Bilinear, Flatten/Unflatten/Identity
    let x5 = det_f32(&[2, 2, 2, 2, 2], 180.0, 1.0, dev).with_requires_grad(true);
    let bn3 = BatchNorm3d::new(2, 1e-5, 0.1, true, true, dev)?;
    let bn3_y = bn3.forward(&x5)?;
    weighted_backward(&bn3_y)?;
    assert!(x5.grad().is_some());

    let x5i = det_f32(&[2, 2, 2, 2, 2], 181.0, 1.0, dev).with_requires_grad(true);
    let in3 = InstanceNorm3d::new(2, 1e-5, 0.1, true, true, dev)?;
    let in3_y = in3.forward(&x5i)?;
    weighted_backward(&in3_y)?;
    assert!(x5i.grad().is_some());

    let x_lrn = det_f64(&[1, 4, 3, 3], 182.0, 1.0).with_requires_grad(true);
    let lrn = LocalResponseNorm::new(3, 1e-4, 0.75, 1.0)?;
    gradcheck(|ins| lrn.forward(&ins[0]), &[&x_lrn], gc_cfg())?;

    let cs = ChannelShuffle::new(3)?;
    let x_cs = det_f32(&[2, 6, 2, 2], 183.0, 1.0, dev).with_requires_grad(true);
    let y_cs = cs.forward(&x_cs)?;
    assert_eq!(y_cs.dims(), &[2, 6, 2, 2]);
    weighted_backward(&y_cs)?;
    assert!(x_cs.grad().is_some());
    assert!(matches!(
        ChannelShuffle::new(2)?.forward(&det_f32(&[1, 5, 2, 2], 1.0, 1.0, dev)),
        Err(FireError::InvalidArgument(_))
    ));

    let mut d1 = Dropout1d::new(0.5, 11)?;
    let mut d2 = Dropout2d::new(0.5, 12)?;
    let mut d3 = Dropout3d::new(0.5, 13)?;
    let mut ad = AlphaDropout::new(0.4, 14)?;
    assert_eq!(
        d1.forward(&det_f32(&[2, 4, 5], 1.0, 1.0, dev))?.dims(),
        &[2, 4, 5]
    );
    assert_eq!(
        d2.forward(&det_f32(&[2, 4, 3, 3], 2.0, 1.0, dev))?.dims(),
        &[2, 4, 3, 3]
    );
    assert_eq!(
        d3.forward(&det_f32(&[2, 4, 2, 2, 2], 3.0, 1.0, dev))?
            .dims(),
        &[2, 4, 2, 2, 2]
    );
    assert_eq!(
        ad.forward(&det_f32(&[4, 8], 4.0, 1.0, dev))?.dims(),
        &[4, 8]
    );
    d1.eval();
    d2.eval();
    d3.eval();
    ad.eval();
    let e_in = det_f32(&[2, 4, 3], 5.0, 1.0, dev);
    assert_close_f32(
        "d1_eval",
        &d1.forward(&e_in)?.to_f32_vec()?,
        &e_in.to_f32_vec()?,
        0.0,
    );
    assert_close_f32(
        "ad_eval",
        &ad.forward(&e_in)?.to_f32_vec()?,
        &e_in.to_f32_vec()?,
        0.0,
    );

    let bil = Bilinear::new(3, 4, 5, true, 99, dev)?;
    let bx1 = det_f32(&[2, 3], 184.0, 0.8, dev).with_requires_grad(true);
    let bx2 = det_f32(&[2, 4], 185.0, 0.8, dev).with_requires_grad(true);
    let by = bil.forward(&bx1, &bx2)?;
    assert_eq!(by.dims(), &[2, 5]);
    weighted_backward(&by)?;
    assert!(bx1.grad().is_some() && bx2.grad().is_some() && bil.weight.grad().is_some());

    let flat = Flatten::new(1, -1);
    let unflat = Unflatten::new(1, vec![2, 3])?;
    let ident = Identity::new();
    let xf_in = det_f32(&[2, 2, 3], 186.0, 1.0, dev);
    let flattened = flat.forward(&xf_in)?;
    assert_eq!(flattened.dims(), &[2, 6]);
    let restored = unflat.forward(&ident.forward(&flattened)?)?;
    assert_eq!(restored.dims(), &[2, 2, 3]);
    assert_close_f32(
        "flat_unflat",
        &restored.to_f32_vec()?,
        &xf_in.to_f32_vec()?,
        0.0,
    );

    // 4d. PackedSequence + packed RNN / LSTM / GRU (unidirectional & bidirectional)
    let s0 = det_f32(&[2, 3], 188.0, 0.7, dev);
    let s1 = det_f32(&[4, 3], 189.0, 0.7, dev);
    let s2 = det_f32(&[1, 3], 190.0, 0.7, dev);
    let padded = pad_sequence(&[s0.clone(), s1.clone(), s2.clone()], true, 0.0)?;
    let packed = pack_padded_sequence(&padded, &[2, 4, 1], true, false)?;
    assert_eq!(packed.batch_sizes, vec![3, 2, 1, 1]);

    let rnn = RNN::new(
        3,
        2,
        1,
        RNNNonlinearity::Tanh,
        true,
        true,
        0.0,
        true,
        50,
        dev,
    )?;
    let (p_rnn_out, h_rnn) = rnn_forward_packed(&rnn, &packed, None)?;
    let (u_rnn, lens_rnn) = pad_packed_sequence(&p_rnn_out, true, 0.0, None)?;
    assert_eq!(lens_rnn, vec![2, 4, 1]);
    assert_eq!(u_rnn.dims(), &[3, 4, 4]);
    assert_eq!(h_rnn.dims(), &[2, 3, 2]);
    // Unpacked sequence 1 (len 4) must match direct single-sequence forward!
    let (direct_s1, _) = rnn.forward_seq(&s1.unsqueeze(0)?, None)?;
    assert_close_f32(
        "packed_rnn_vs_direct",
        &u_rnn.select(0, 1)?.to_f32_vec()?,
        &direct_s1.squeeze_dim(0)?.to_f32_vec()?,
        1e-5,
    );

    let lstm = LSTM::new(3, 2, 1, true, true, 0.0, false, 51, dev)?;
    let (p_lstm_out, (hl, cl)) = lstm_forward_packed(&lstm, &packed, None)?;
    let (u_lstm, _) = pad_packed_sequence(&p_lstm_out, true, 0.0, None)?;
    assert_eq!(hl.dims(), &[1, 3, 2]);
    assert_eq!(cl.dims(), &[1, 3, 2]);
    let (direct_lstm_s1, _) = lstm.forward_seq(&s1.unsqueeze(0)?, None)?;
    assert_close_f32(
        "packed_lstm_vs_direct",
        &u_lstm.select(0, 1)?.to_f32_vec()?,
        &direct_lstm_s1.squeeze_dim(0)?.to_f32_vec()?,
        1e-5,
    );

    let gru = GRU::new(3, 2, 1, true, true, 0.0, false, 52, dev)?;
    let (p_gru_out, hg) = gru_forward_packed(&gru, &packed, None)?;
    let (u_gru, _) = pad_packed_sequence(&p_gru_out, true, 0.0, None)?;
    assert_eq!(hg.dims(), &[1, 3, 2]);
    let (direct_gru_s1, _) = gru.forward_seq(&s1.unsqueeze(0)?, None)?;
    assert_close_f32(
        "packed_gru_vs_direct",
        &u_gru.select(0, 1)?.to_f32_vec()?,
        &direct_gru_s1.squeeze_dim(0)?.to_f32_vec()?,
        1e-5,
    );

    // 4e. Pruning: l1_unstructured, ln_structured, random_unstructured, remove_prune
    let pw = Tensor::from_f32(&[0.1, -0.9, 0.3, -0.05, 0.8, -0.2, 0.7, -0.4], &[2, 4], dev)?;
    let (p_l1, st_l1) = l1_unstructured(&pw, 0.5)?;
    assert_close_f32(
        "prune_l1",
        &p_l1.to_f32_vec()?,
        &[0.0, -0.9, 0.0, 0.0, 0.8, 0.0, 0.7, -0.4],
        1e-6,
    );
    assert_eq!(
        st_l1.mask.sum_dims(&[], false)?.item_f32()?.round() as i32,
        4
    );
    let mat_l1 = remove_prune(&st_l1)?;
    assert_close_f32(
        "remove_prune",
        &mat_l1.to_f32_vec()?,
        &p_l1.to_f32_vec()?,
        1e-6,
    );

    let pw2 = Tensor::from_f32(
        &[0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 0.3, 0.3, 0.3, 2.0, 2.0, 2.0],
        &[4, 3],
        dev,
    )?;
    let (p_ln, st_ln) = ln_structured(&pw2, 0.5, 2.0, 0)?;
    assert_eq!(
        st_ln.mask.sum_dims(&[], false)?.item_f32()?.round() as i32,
        6
    );
    assert_close_f32(
        "prune_ln",
        &p_ln.to_f32_vec()?,
        &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
        1e-6,
    );

    let mut rng = Generator::new(42);
    let (_p_rand, st_rand) = random_unstructured(&pw, 0.5, &mut rng)?;
    assert_eq!(
        st_rand.mask.sum_dims(&[], false)?.item_f32()?.round() as i32,
        4
    );
    assert!(matches!(
        l1_unstructured(&pw, 1.5),
        Err(FireError::InvalidArgument(_))
    ));

    Ok(())
}

// ============================================================================
// 5. Wave 9 iGPU Zero-Fallback Gate (`igpu_ops_delta > 0 && cpu_fallback_ops_delta == 0`)
// ============================================================================

#[test]
fn adv_igpu_zero_fallback_gate() -> FireResult<()> {
    if !igpu_is_available() {
        return Ok(());
    }

    let cpu = Device::Cpu;
    let igpu = Device::Igpu;

    // Pre-build quantized layers on CPU & move to iGPU (quantization itself is host-side packing).
    let w_q_cpu = det_f32(&[6, 8], 35.0, 0.9, cpu);
    let b_q_cpu = det_f32(&[6], 37.0, 0.2, cpu);
    let int4_cpu = Int4Linear::quantize_from_tensors(&w_q_cpu, Some(&b_q_cpu), 4, true)?;
    let int4_gpu = int4_cpu.to_device(igpu)?;
    let int4_asym_cpu = Int4Linear::quantize_from_tensors(&w_q_cpu, None, 4, false)?;
    let int4_asym_gpu = int4_asym_cpu.to_device(igpu)?;
    let nf4_cpu = Nf4Linear::quantize_from_tensors(&w_q_cpu, Some(&b_q_cpu), 4, true, 4)?;
    let nf4_gpu = nf4_cpu.to_device(igpu)?;

    let la_cpu = det_f32(&[2, 8], 48.0, 0.4, cpu);
    let lb_cpu = det_f32(&[6, 2], 49.0, 0.4, cpu);
    let mag_cpu = Tensor::from_f32(&[1.1, 0.9, 1.3, 0.8, 1.0, 1.2], &[6], cpu)?;

    let before = execution_stats();

    // 1. int4_linear (sym & asym) forward + backward
    for (label, l_cpu, l_gpu) in [
        ("int4_sym", &int4_cpu, &int4_gpu),
        ("int4_asym", &int4_asym_cpu, &int4_asym_gpu),
    ] {
        let xc = det_f32(&[2, 8], 36.0, 0.8, cpu).with_requires_grad(true);
        let xg = xc.detach().to_device(igpu)?.with_requires_grad(true);
        let yc = l_cpu.forward(&xc)?;
        let yg = l_gpu.forward(&xg)?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32(label, &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
        assert_close_f32(
            &format!("{label}.gx"),
            &xg.grad().unwrap().to_f32_vec()?,
            &xc.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
    }

    // 2. nf4_linear forward + backward
    {
        let xc = det_f32(&[2, 8], 43.0, 0.8, cpu).with_requires_grad(true);
        let xg = xc.detach().to_device(igpu)?.with_requires_grad(true);
        let yc = nf4_cpu.forward(&xc)?;
        let yg = nf4_gpu.forward(&xg)?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("nf4", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
        assert_close_f32(
            "nf4.gx",
            &xg.grad().unwrap().to_f32_vec()?,
            &xc.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
    }

    // 3. fake_quantize_per_tensor_affine & fake_quantize_per_channel_affine
    {
        let xc = Tensor::from_f32(
            &[-3.2, -0.73, -0.11, 0.0, 0.24, 0.89, 2.5, 4.1],
            &[2, 4],
            cpu,
        )?
        .with_requires_grad(true);
        let xg = xc.detach().to_device(igpu)?.with_requires_grad(true);
        let yc = xc.fake_quantize_per_tensor_affine(0.25, 2, 0, 15)?;
        let yg = xg.fake_quantize_per_tensor_affine(0.25, 2, 0, 15)?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("fq_pt", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-5);
        assert_close_f32(
            "fq_pt.gx",
            &xg.grad().unwrap().to_f32_vec()?,
            &xc.grad().unwrap().to_f32_vec()?,
            1e-5,
        );

        let xcc = det_f32(&[2, 3, 4], 66.0, 2.2, cpu).with_requires_grad(true);
        let xcg = xcc.detach().to_device(igpu)?.with_requires_grad(true);
        let sc_c = Tensor::from_f32(&[0.1, 0.25, 0.5], &[3], cpu)?;
        let zp_c = Tensor::from_i32(&[0, 2, -1], &[3], cpu)?;
        let sc_g = sc_c.to_device(igpu)?;
        let zp_g = zp_c.to_device(igpu)?;
        let ycc = xcc.fake_quantize_per_channel_affine(&sc_c, &zp_c, 1, -8, 7)?;
        let ycg = xcg.fake_quantize_per_channel_affine(&sc_g, &zp_g, 1, -8, 7)?;
        weighted_backward(&ycc)?;
        weighted_backward(&ycg)?;
        synchronize(igpu)?;
        assert_close_f32("fq_pc", &ycg.to_f32_vec()?, &ycc.to_f32_vec()?, 1e-5);
        assert_close_f32(
            "fq_pc.gx",
            &xcg.grad().unwrap().to_f32_vec()?,
            &xcc.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
    }

    // 4. LoRALinear & DoRALinear forward + backward
    {
        let xc = det_f32(&[2, 8], 50.0, 0.7, cpu).with_requires_grad(true);
        let xg = xc.detach().to_device(igpu)?.with_requires_grad(true);
        let la_c = la_cpu.clone_tensor()?.with_requires_grad(true);
        let lb_c = lb_cpu.clone_tensor()?.with_requires_grad(true);
        let la_g = la_cpu.to_device(igpu)?.with_requires_grad(true);
        let lb_g = lb_cpu.to_device(igpu)?.with_requires_grad(true);
        let lora_c = LoRALinear::from_tensors(
            LoRABase::Nf4(nf4_cpu.clone()),
            la_c.clone(),
            lb_c.clone(),
            3.0,
            0.0,
        )?;
        let lora_g = LoRALinear::from_tensors(
            LoRABase::Nf4(nf4_gpu.clone()),
            la_g.clone(),
            lb_g.clone(),
            3.0,
            0.0,
        )?;
        let yc = lora_c.forward(&xc)?;
        let yg = lora_g.forward(&xg)?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("lora_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
        assert_close_f32(
            "lora_igpu.ga",
            &la_g.grad().unwrap().to_f32_vec()?,
            &la_c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "lora_igpu.gb",
            &lb_g.grad().unwrap().to_f32_vec()?,
            &lb_c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );

        let xd_c = det_f32(&[2, 8], 54.0, 0.7, cpu).with_requires_grad(true);
        let xd_g = xd_c.detach().to_device(igpu)?.with_requires_grad(true);
        let da_c = la_cpu.clone_tensor()?.with_requires_grad(true);
        let db_c = lb_cpu.clone_tensor()?.with_requires_grad(true);
        let dm_c = mag_cpu.clone_tensor()?.with_requires_grad(true);
        let da_g = la_cpu.to_device(igpu)?.with_requires_grad(true);
        let db_g = lb_cpu.to_device(igpu)?.with_requires_grad(true);
        let dm_g = mag_cpu.to_device(igpu)?.with_requires_grad(true);
        let dora_c = DoRALinear::from_tensors(
            w_q_cpu.clone(),
            Some(b_q_cpu.clone()),
            da_c.clone(),
            db_c.clone(),
            dm_c.clone(),
            2.0,
        )?;
        let dora_g = DoRALinear::from_tensors(
            w_q_cpu.to_device(igpu)?,
            Some(b_q_cpu.to_device(igpu)?),
            da_g.clone(),
            db_g.clone(),
            dm_g.clone(),
            2.0,
        )?;
        let yd_c = dora_c.forward(&xd_c)?;
        let yd_g = dora_g.forward(&xd_g)?;
        weighted_backward(&yd_c)?;
        weighted_backward(&yd_g)?;
        synchronize(igpu)?;
        assert_close_f32("dora_igpu", &yd_g.to_f32_vec()?, &yd_c.to_f32_vec()?, 1e-4);
        assert_close_f32(
            "dora_igpu.gm",
            &dm_g.grad().unwrap().to_f32_vec()?,
            &dm_c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
    }

    // 5. 4D/5D affine_grid & grid_sample (all modes x padding modes)
    {
        let t4c = Tensor::from_f32(&[0.9, -0.1, 0.05, 0.1, 0.85, -0.04], &[1, 2, 3], cpu)?
            .with_requires_grad(true);
        let t4g = t4c.detach().to_device(igpu)?.with_requires_grad(true);
        let a4c = t4c.affine_grid(&[1, 2, 3, 4], true)?;
        let a4g = t4g.affine_grid(&[1, 2, 3, 4], true)?;
        weighted_backward(&a4c)?;
        weighted_backward(&a4g)?;
        synchronize(igpu)?;
        assert_close_f32("ag4", &a4g.to_f32_vec()?, &a4c.to_f32_vec()?, 1e-5);
        assert_close_f32(
            "ag4.gt",
            &t4g.grad().unwrap().to_f32_vec()?,
            &t4c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );

        let t5c = Tensor::from_f32(
            &[
                0.9, 0.05, 0.0, 0.02, -0.05, 0.95, 0.04, -0.01, 0.0, -0.04, 0.85, 0.03,
            ],
            &[1, 3, 4],
            cpu,
        )?
        .with_requires_grad(true);
        let t5g = t5c.detach().to_device(igpu)?.with_requires_grad(true);
        let a5c = t5c.affine_grid(&[1, 2, 2, 3, 3], false)?;
        let a5g = t5g.affine_grid(&[1, 2, 2, 3, 3], false)?;
        weighted_backward(&a5c)?;
        weighted_backward(&a5g)?;
        synchronize(igpu)?;
        assert_close_f32("ag5", &a5g.to_f32_vec()?, &a5c.to_f32_vec()?, 1e-5);

        let inp4 = det_f32(&[2, 2, 4, 4], 134.0, 1.0, cpu);
        let grid4 = det_f32(&[2, 3, 3, 2], 135.0, 1.1, cpu);
        for (mode, pad, ac) in [
            (
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
            ),
            (
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Reflection,
                false,
            ),
            (GridSampleMode::Nearest, GridSamplePaddingMode::Border, true),
            (GridSampleMode::Bicubic, GridSamplePaddingMode::Zeros, false),
            (GridSampleMode::Bicubic, GridSamplePaddingMode::Border, true),
        ] {
            let ic = inp4.clone_tensor()?.with_requires_grad(true);
            let gc = grid4.clone_tensor()?.with_requires_grad(true);
            let ig = inp4.to_device(igpu)?.with_requires_grad(true);
            let gg = grid4.to_device(igpu)?.with_requires_grad(true);
            let yc = ic.grid_sample(&gc, mode, pad, ac)?;
            let yg = ig.grid_sample(&gg, mode, pad, ac)?;
            weighted_backward(&yc)?;
            weighted_backward(&yg)?;
            synchronize(igpu)?;
            assert_close_f32("gs4", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
            assert_close_f32(
                "gs4.gi",
                &ig.grad().unwrap().to_f32_vec()?,
                &ic.grad().unwrap().to_f32_vec()?,
                1e-4,
            );
            assert_close_f32(
                "gs4.gg",
                &gg.grad().unwrap().to_f32_vec()?,
                &gc.grad().unwrap().to_f32_vec()?,
                1e-4,
            );
        }

        let inp5c = det_f32(&[1, 2, 3, 3, 3], 138.0, 1.0, cpu).with_requires_grad(true);
        let grd5c = det_f32(&[1, 2, 2, 2, 3], 139.0, 1.1, cpu).with_requires_grad(true);
        let inp5g = inp5c.detach().to_device(igpu)?.with_requires_grad(true);
        let grd5g = grd5c.detach().to_device(igpu)?.with_requires_grad(true);
        let y5c = inp5c.grid_sample(
            &grd5c,
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            true,
        )?;
        let y5g = inp5g.grid_sample(
            &grd5g,
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            true,
        )?;
        weighted_backward(&y5c)?;
        weighted_backward(&y5g)?;
        synchronize(igpu)?;
        assert_close_f32("gs5", &y5g.to_f32_vec()?, &y5c.to_f32_vec()?, 1e-4);
        assert_close_f32(
            "gs5.gi",
            &inp5g.grad().unwrap().to_f32_vec()?,
            &inp5c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "gs5.gg",
            &grd5g.grad().unwrap().to_f32_vec()?,
            &grd5c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
    }

    // 6. All 7 metric / ranking / NLL losses on iGPU
    {
        let a_c = det_f32(&[3, 4], 156.0, 1.0, cpu);
        let p_c = det_f32(&[3, 4], 157.0, 1.0, cpu);
        let n_c = det_f32(&[3, 4], 158.0, 1.0, cpu);

        let (x1c, x2c) = (
            a_c.clone_tensor()?.with_requires_grad(true),
            p_c.clone_tensor()?.with_requires_grad(true),
        );
        let (x1g, x2g) = (
            a_c.to_device(igpu)?.with_requires_grad(true),
            p_c.to_device(igpu)?.with_requires_grad(true),
        );
        let yc = x1c.cosine_similarity(&x2c, 1, 1e-8)?;
        let yg = x1g.cosine_similarity(&x2g, 1, 1e-8)?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("cos_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);

        let (x1c, x2c) = (
            a_c.clone_tensor()?.with_requires_grad(true),
            p_c.clone_tensor()?.with_requires_grad(true),
        );
        let (x1g, x2g) = (
            a_c.to_device(igpu)?.with_requires_grad(true),
            p_c.to_device(igpu)?.with_requires_grad(true),
        );
        let yc = x1c.pairwise_distance(&x2c, 2.0, 1e-6, false)?;
        let yg = x1g.pairwise_distance(&x2g, 2.0, 1e-6, false)?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("pd_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);

        let (ac, pc, nc) = (
            a_c.clone_tensor()?.with_requires_grad(true),
            p_c.clone_tensor()?.with_requires_grad(true),
            n_c.clone_tensor()?.with_requires_grad(true),
        );
        let (ag, pg, ng) = (
            a_c.to_device(igpu)?.with_requires_grad(true),
            p_c.to_device(igpu)?.with_requires_grad(true),
            n_c.to_device(igpu)?.with_requires_grad(true),
        );
        let yc = ac.triplet_margin_loss(&pc, &nc, 1.0, 2.0, 1e-6, true, LossReduction::Mean)?;
        let yg = ag.triplet_margin_loss(&pg, &ng, 1.0, 2.0, 1e-6, true, LossReduction::Mean)?;
        yc.backward()?;
        yg.backward()?;
        synchronize(igpu)?;
        assert_close_f32("tri_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);

        let r1c = det_f32(&[4], 162.0, 1.2, cpu).with_requires_grad(true);
        let r2c = det_f32(&[4], 163.0, 1.2, cpu).with_requires_grad(true);
        let ryc = Tensor::from_f32(&[1.0, -1.0, 1.0, -1.0], &[4], cpu)?;
        let (r1g, r2g, ryg) = (
            r1c.detach().to_device(igpu)?.with_requires_grad(true),
            r2c.detach().to_device(igpu)?.with_requires_grad(true),
            ryc.to_device(igpu)?,
        );
        let yc = r1c.margin_ranking_loss(&r2c, &ryc, 0.4, LossReduction::Mean)?;
        let yg = r1g.margin_ranking_loss(&r2g, &ryg, 0.4, LossReduction::Mean)?;
        yc.backward()?;
        yg.backward()?;
        synchronize(igpu)?;
        assert_close_f32("mr_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);

        let hic = det_f32(&[4], 164.0, 1.3, cpu).with_requires_grad(true);
        let hig = hic.detach().to_device(igpu)?.with_requires_grad(true);
        let yc = hic.hinge_embedding_loss(&ryc, 1.0, LossReduction::Mean)?;
        let yg = hig.hinge_embedding_loss(&ryg, 1.0, LossReduction::Mean)?;
        yc.backward()?;
        yg.backward()?;
        synchronize(igpu)?;
        assert_close_f32("he_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);

        let pic = det_f32(&[2, 3], 165.0, 0.8, cpu).with_requires_grad(true);
        let ptc = Tensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 0.5, 4.0], &[2, 3], cpu)?;
        let (pig, ptg) = (
            pic.detach().to_device(igpu)?.with_requires_grad(true),
            ptc.to_device(igpu)?,
        );
        let yc = pic.poisson_nll_loss(&ptc, true, true, 1e-8, LossReduction::Mean)?;
        let yg = pig.poisson_nll_loss(&ptg, true, true, 1e-8, LossReduction::Mean)?;
        yc.backward()?;
        yg.backward()?;
        synchronize(igpu)?;
        assert_close_f32("pois_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);

        let gic = det_f32(&[2, 3], 166.0, 0.9, cpu).with_requires_grad(true);
        let gtc = det_f32(&[2, 3], 167.0, 0.9, cpu);
        let gvc = Tensor::from_f32(&[0.5, 1.0, 1.5, 0.25, 0.8, 2.0], &[2, 3], cpu)?
            .with_requires_grad(true);
        let (gig, gtg, gvg) = (
            gic.detach().to_device(igpu)?.with_requires_grad(true),
            gtc.to_device(igpu)?,
            gvc.detach().to_device(igpu)?.with_requires_grad(true),
        );
        let yc = gic.gaussian_nll_loss(&gtc, &gvc, true, 1e-6, LossReduction::Mean)?;
        let yg = gig.gaussian_nll_loss(&gtg, &gvg, true, 1e-6, LossReduction::Mean)?;
        yc.backward()?;
        yg.backward()?;
        synchronize(igpu)?;
        assert_close_f32("gauss_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
    }

    // 7. All 8 1D/3D pooling ops + max_unpool2d on iGPU
    {
        let p1 = det_f32(&[2, 2, 7], 169.0, 1.1, cpu);
        for idx in 0..4 {
            let xc = p1.clone_tensor()?.with_requires_grad(true);
            let xg = p1.to_device(igpu)?.with_requires_grad(true);
            let (yc, yg) = match idx {
                0 => (
                    xc.max_pool1d(3, Some(2), 1, 1, false)?,
                    xg.max_pool1d(3, Some(2), 1, 1, false)?,
                ),
                1 => (
                    xc.avg_pool1d(3, Some(2), 1, false, false)?,
                    xg.avg_pool1d(3, Some(2), 1, false, false)?,
                ),
                2 => (xc.adaptive_avg_pool1d(3)?, xg.adaptive_avg_pool1d(3)?),
                _ => (xc.adaptive_max_pool1d(3)?.0, xg.adaptive_max_pool1d(3)?.0),
            };
            weighted_backward(&yc)?;
            weighted_backward(&yg)?;
            synchronize(igpu)?;
            assert_close_f32("pool1d_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
            assert_close_f32(
                "pool1d_igpu.gx",
                &xg.grad().unwrap().to_f32_vec()?,
                &xc.grad().unwrap().to_f32_vec()?,
                1e-4,
            );
        }

        let p3 = det_f32(&[1, 2, 4, 4, 4], 174.0, 1.0, cpu);
        for idx in 0..4 {
            let xc = p3.clone_tensor()?.with_requires_grad(true);
            let xg = p3.to_device(igpu)?.with_requires_grad(true);
            let (yc, yg) = match idx {
                0 => (
                    xc.max_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], [1, 1, 1], false)?,
                    xg.max_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], [1, 1, 1], false)?,
                ),
                1 => (
                    xc.avg_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], false, true)?,
                    xg.avg_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], false, true)?,
                ),
                2 => (
                    xc.adaptive_avg_pool3d([2, 2, 2])?,
                    xg.adaptive_avg_pool3d([2, 2, 2])?,
                ),
                _ => (
                    xc.adaptive_max_pool3d([2, 2, 2])?.0,
                    xg.adaptive_max_pool3d([2, 2, 2])?.0,
                ),
            };
            weighted_backward(&yc)?;
            weighted_backward(&yg)?;
            synchronize(igpu)?;
            assert_close_f32("pool3d_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
            assert_close_f32(
                "pool3d_igpu.gx",
                &xg.grad().unwrap().to_f32_vec()?,
                &xc.grad().unwrap().to_f32_vec()?,
                1e-4,
            );
        }

        let ux_c = det_f32(&[1, 2, 4, 4], 179.0, 1.2, cpu).with_requires_grad(true);
        let ux_g = ux_c.detach().to_device(igpu)?.with_requires_grad(true);
        let (pc, ic) = ux_c.max_pool2d([2, 2], [2, 2], [0, 0])?;
        let (pg, ig) = ux_g.max_pool2d([2, 2], [2, 2], [0, 0])?;
        let yc = pc.max_unpool2d(&ic, [2, 2], Some([2, 2]), [0, 0], Some([4, 4]))?;
        let yg = pg.max_unpool2d(&ig, [2, 2], Some([2, 2]), [0, 0], Some([4, 4]))?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("unpool2d_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);
        assert_close_f32(
            "unpool2d_igpu.gx",
            &ux_g.grad().unwrap().to_f32_vec()?,
            &ux_c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
    }

    // 8. batch_norm3d, instance_norm3d, local_response_norm, channel_shuffle, bilinear, dropouts
    {
        let x5c = det_f32(&[2, 2, 2, 2, 2], 180.0, 1.0, cpu).with_requires_grad(true);
        let x5g = x5c.detach().to_device(igpu)?.with_requires_grad(true);
        let wc = Tensor::from_f32(&[1.1, 0.9], &[2], cpu)?.with_requires_grad(true);
        let bc = Tensor::from_f32(&[0.1, -0.1], &[2], cpu)?.with_requires_grad(true);
        let rmc = Tensor::zeros(&[2], DType::F32, cpu)?;
        let rvc = Tensor::ones(&[2], DType::F32, cpu)?;
        let (wg, bg, rmg, rvg) = (
            wc.detach().to_device(igpu)?.with_requires_grad(true),
            bc.detach().to_device(igpu)?.with_requires_grad(true),
            rmc.to_device(igpu)?,
            rvc.to_device(igpu)?,
        );
        let yc = x5c.batch_norm3d(
            Some(&rmc),
            Some(&rvc),
            Some(&wc),
            Some(&bc),
            true,
            0.1,
            1e-5,
        )?;
        let yg = x5g.batch_norm3d(
            Some(&rmg),
            Some(&rvg),
            Some(&wg),
            Some(&bg),
            true,
            0.1,
            1e-5,
        )?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("bn3d_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);

        let x5ic = det_f32(&[2, 2, 2, 2, 2], 181.0, 1.0, cpu).with_requires_grad(true);
        let x5ig = x5ic.detach().to_device(igpu)?.with_requires_grad(true);
        let yc = x5ic.instance_norm3d(None, None, None, None, true, 0.1, 1e-5)?;
        let yg = x5ig.instance_norm3d(None, None, None, None, true, 0.1, 1e-5)?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("in3d_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);

        let lrnc = det_f32(&[1, 4, 3, 3], 182.0, 1.0, cpu).with_requires_grad(true);
        let lrng = lrnc.detach().to_device(igpu)?.with_requires_grad(true);
        let yc = lrnc.local_response_norm(3, 1e-4, 0.75, 1.0)?;
        let yg = lrng.local_response_norm(3, 1e-4, 0.75, 1.0)?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("lrn_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);

        let csc = det_f32(&[2, 6, 2, 2], 183.0, 1.0, cpu).with_requires_grad(true);
        let csg = csc.detach().to_device(igpu)?.with_requires_grad(true);
        let yc = csc.channel_shuffle(3)?;
        let yg = csg.channel_shuffle(3)?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("cs_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-5);

        let b1c = det_f32(&[2, 3], 184.0, 0.8, cpu).with_requires_grad(true);
        let b2c = det_f32(&[2, 4], 185.0, 0.8, cpu).with_requires_grad(true);
        let bwc = det_f32(&[5, 3, 4], 186.0, 0.5, cpu).with_requires_grad(true);
        let bbc = det_f32(&[5], 187.0, 0.2, cpu).with_requires_grad(true);
        let (b1g, b2g, bwg, bbg) = (
            b1c.detach().to_device(igpu)?.with_requires_grad(true),
            b2c.detach().to_device(igpu)?.with_requires_grad(true),
            bwc.detach().to_device(igpu)?.with_requires_grad(true),
            bbc.detach().to_device(igpu)?.with_requires_grad(true),
        );
        let yc = b1c.bilinear(&b2c, &bwc, Some(&bbc))?;
        let yg = b1g.bilinear(&b2g, &bwg, Some(&bbg))?;
        weighted_backward(&yc)?;
        weighted_backward(&yg)?;
        synchronize(igpu)?;
        assert_close_f32("bil_igpu", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-4);

        // Dropouts on iGPU (forward + backward)
        let d1g = Dropout1d::new(0.4, 21)?;
        let d2g = Dropout2d::new(0.4, 22)?;
        let d3g = Dropout3d::new(0.4, 23)?;
        let adg = AlphaDropout::new(0.4, 24)?;
        for (y_opt, x_g) in [
            (
                d1g.forward(&det_f32(&[2, 4, 5], 1.0, 1.0, igpu).with_requires_grad(true))?,
                "d1",
            ),
            (
                d2g.forward(&det_f32(&[2, 4, 3, 3], 2.0, 1.0, igpu).with_requires_grad(true))?,
                "d2",
            ),
            (
                d3g.forward(&det_f32(&[2, 4, 2, 2, 2], 3.0, 1.0, igpu).with_requires_grad(true))?,
                "d3",
            ),
            (
                adg.forward(&det_f32(&[4, 8], 4.0, 1.0, igpu).with_requires_grad(true))?,
                "ad",
            ),
        ] {
            weighted_backward(&y_opt)?;
            assert!(y_opt.numel() > 0, "{x_g}");
        }
        synchronize(igpu)?;
    }

    let after = execution_stats();
    let igpu_ops_delta = after.igpu_ops.saturating_sub(before.igpu_ops);
    let cpu_fallback_delta = after
        .cpu_fallback_ops
        .saturating_sub(before.cpu_fallback_ops);
    assert!(
        igpu_ops_delta > 0,
        "Expected igpu_ops_delta > 0, got {igpu_ops_delta}"
    );
    assert_eq!(
        cpu_fallback_delta, 0,
        "Wave 9 iGPU zero-fallback gate failed: cpu_fallback_ops_delta = {cpu_fallback_delta}"
    );
    Ok(())
}
