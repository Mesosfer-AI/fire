#![forbid(unsafe_code)]
//! Comprehensive full PyTorch-to-Rust migration unit, numerical gradcheck, compiler, data,
//! and OpenCL iGPU zero-fallback parity test suite.

use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;

use fire::backend::{execution_stats, igpu_is_available, reset_execution_stats, synchronize};
use fire::nn::conv_norm::{batch_norm2d_fn, group_norm_fn};
use fire::nn::init;
use fire::nn::rope_kv::apply_rotary_emb;
use fire::prelude::*;

fn det_f64(shape: &[usize], seed: f64, scale: f64) -> Tensor {
    let numel: usize = shape.iter().product();
    let vals: Vec<f64> = (0..numel)
        .map(|i| ((i + 1) as f64 * 0.37 + seed * 1.13).sin() * scale)
        .collect();
    Tensor::from_f64(&vals, shape, Device::Cpu).expect("from_f64")
}

fn det_f32(shape: &[usize], seed: f64, scale: f64, dev: Device) -> Tensor {
    Tensor::deterministic_sin(shape, seed, scale, dev).expect("deterministic_sin")
}

fn assert_close_f32(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: len mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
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

#[test]
fn full_gradcheck_math_linalg_and_multi_reductions() -> FireResult<()> {
    let cfg = gc_cfg();
    let x = det_f64(&[2, 3], 10.0, 1.1).with_requires_grad(true);
    gradcheck(|ins| ins[0].sin(), &[&x], cfg)?;
    gradcheck(|ins| ins[0].cos(), &[&x], cfg)?;
    gradcheck(|ins| ins[0].square(), &[&x], cfg)?;

    let r = Tensor::from_f64(&[0.6, 1.3, -0.8, 2.2, -1.7, 3.1], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(|ins| ins[0].reciprocal(), &[&r], cfg)?;

    let c = Tensor::from_f64(&[-1.2, -0.2, 0.3, 0.9, -0.7, 0.15], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(|ins| ins[0].clamp(Some(-0.5), Some(0.5)), &[&c], cfg)?;

    // 4D broadcast matmul and 1D @ 2D matmul
    let a4 = det_f64(&[2, 2, 3, 4], 11.0, 0.6).with_requires_grad(true);
    let b4 = det_f64(&[1, 2, 4, 2], 12.0, 0.6).with_requires_grad(true);
    gradcheck(|ins| ins[0].matmul(&ins[1]), &[&a4, &b4], cfg)?;

    let v1 = det_f64(&[4], 13.0, 0.7).with_requires_grad(true);
    let m2 = det_f64(&[4, 3], 14.0, 0.7).with_requires_grad(true);
    gradcheck(|ins| ins[0].matmul(&ins[1]), &[&v1, &m2], cfg)?;

    // addmm and outer
    let bias = det_f64(&[1, 3], 15.0, 0.4).with_requires_grad(true);
    let m1 = det_f64(&[2, 4], 16.0, 0.6).with_requires_grad(true);
    let m2b = det_f64(&[4, 3], 17.0, 0.6).with_requires_grad(true);
    gradcheck(
        |ins| ins[0].addmm(&ins[1], &ins[2], 0.5, 1.5),
        &[&bias, &m1, &m2b],
        cfg,
    )?;

    let oa = det_f64(&[3], 18.0, 0.8).with_requires_grad(true);
    let ob = det_f64(&[4], 19.0, 0.8).with_requires_grad(true);
    gradcheck(|ins| ins[0].outer(&ins[1]), &[&oa, &ob], cfg)?;

    // sum_dims, mean_dims, var_ext, vector_norm
    let x4 = det_f64(&[2, 3, 2, 3], 20.0, 1.1).with_requires_grad(true);
    gradcheck(|ins| ins[0].sum_dims(&[1, 3], true), &[&x4], cfg)?;
    gradcheck(|ins| ins[0].mean_dims(&[0, 2], false), &[&x4], cfg)?;
    gradcheck(|ins| ins[0].var_ext(&[-1], 1, false), &[&x4], cfg)?;
    gradcheck(|ins| ins[0].vector_norm(2.0, &[-1], false), &[&x4], cfg)?;
    Ok(())
}

#[test]
fn full_gradcheck_conv_pool_pad_loss_norm_sdpa_and_nn_layers() -> FireResult<()> {
    let cfg = gc_cfg();

    // Conv1d (grouped + bias)
    let x1 = det_f64(&[1, 4, 6], 30.0, 0.7).with_requires_grad(true);
    let w1 = det_f64(&[4, 2, 3], 31.0, 0.5).with_requires_grad(true);
    let b1 = det_f64(&[4], 32.0, 0.2).with_requires_grad(true);
    gradcheck(
        |ins| ins[0].conv1d(&ins[1], Some(&ins[2]), 2, 1, 1, 2),
        &[&x1, &w1, &b1],
        cfg,
    )?;

    // Conv2d (dilated + bias)
    let x2 = det_f64(&[1, 2, 5, 5], 33.0, 0.6).with_requires_grad(true);
    let w2 = det_f64(&[3, 2, 3, 2], 34.0, 0.5).with_requires_grad(true);
    let b2 = det_f64(&[3], 35.0, 0.2).with_requires_grad(true);
    gradcheck(
        |ins| ins[0].conv2d(&ins[1], Some(&ins[2]), [1, 2], [1, 1], [2, 1], 1),
        &[&x2, &w2, &b2],
        cfg,
    )?;

    // MaxPool2d (distinct values so argmax is smooth locally), AvgPool2d, Pad
    let mp_vals: Vec<f64> = (0..16)
        .map(|i| (i as f64) * 0.37 - 2.1 + ((i * 5) % 7) as f64 * 0.13)
        .collect();
    let xp = Tensor::from_f64(&mp_vals, &[1, 1, 4, 4], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| Ok(ins[0].max_pool2d([2, 2], [2, 2], [0, 0])?.0),
        &[&xp],
        cfg,
    )?;
    gradcheck(
        |ins| ins[0].avg_pool2d([2, 2], [1, 2], [1, 0], false),
        &[&xp],
        cfg,
    )?;
    gradcheck(|ins| ins[0].pad(&[1, 2, 1, 1], -0.25), &[&xp], cfg)?;

    // RMSNorm (weighted + parameterless) & LayerNorm
    let xn = det_f64(&[2, 3, 4], 36.0, 1.1).with_requires_grad(true);
    let wn = det_f64(&[4], 37.0, 0.8).with_requires_grad(true);
    let bn = det_f64(&[4], 38.0, 0.2).with_requires_grad(true);
    gradcheck(
        |ins| ins[0].rms_norm_opt(Some(&ins[1]), 1e-5),
        &[&xn, &wn],
        cfg,
    )?;
    gradcheck(|ins| ins[0].rms_norm_opt(None, 1e-5), &[&xn], cfg)?;
    gradcheck(
        |ins| ins[0].layer_norm(&ins[1], &ins[2], 1e-5),
        &[&xn, &wn, &bn],
        cfg,
    )?;

    // CrossEntropyExt & FusedLinearCrossEntropy
    let logits = det_f64(&[4, 5], 39.0, 1.2).with_requires_grad(true);
    let targets = Tensor::from_i32(&[1, -100, 4, 0], &[4], Device::Cpu)?;
    let ce_opts = CrossEntropyOpts {
        ignore_index: -100,
        reduction: ReductionMode::Mean,
        label_smoothing: 0.1,
    };
    gradcheck(
        |ins| ins[0].cross_entropy_ext(&ins[1], ce_opts),
        &[&logits, &targets],
        cfg,
    )?;

    let fx = det_f64(&[4, 3], 40.0, 0.7).with_requires_grad(true);
    let fw = det_f64(&[5, 3], 41.0, 0.5).with_requires_grad(true);
    let fb = det_f64(&[5], 42.0, 0.2).with_requires_grad(true);
    gradcheck(
        |ins| ins[0].fused_linear_cross_entropy(&ins[1], Some(&ins[2]), &ins[3], ce_opts, 2),
        &[&fx, &fw, &fb, &targets],
        cfg,
    )?;

    // SDPA (causal + GQA + sliding window)
    let q = det_f64(&[1, 4, 5, 4], 43.0, 0.7).with_requires_grad(true);
    let k = det_f64(&[1, 2, 5, 4], 44.0, 0.7).with_requires_grad(true);
    let v = det_f64(&[1, 2, 5, 4], 45.0, 0.7).with_requires_grad(true);
    let sdpa_opts = SdpaOpts {
        is_causal: true,
        enable_gqa: true,
        window_size: Some(3),
        scale: Some(0.45),
    };
    gradcheck(
        |ins| ins[0].sdpa_ext(&ins[1], &ins[2], sdpa_opts),
        &[&q, &k, &v],
        cfg,
    )?;

    // RoPE, BatchNorm2d, GroupNorm
    let xr = det_f64(&[1, 2, 4, 6], 46.0, 0.8).with_requires_grad(true);
    gradcheck(|ins| apply_rotary_emb(&ins[0], 10000.0, 2), &[&xr], cfg)?;

    let xbn = det_f64(&[2, 2, 3, 3], 47.0, 1.0).with_requires_grad(true);
    let wbn = det_f64(&[2], 48.0, 0.8).with_requires_grad(true);
    let bbn = det_f64(&[2], 49.0, 0.2).with_requires_grad(true);
    gradcheck(
        |ins| {
            let rm = Tensor::zeros(&[2], DType::F64, Device::Cpu)?;
            let rv = Tensor::ones(&[2], DType::F64, Device::Cpu)?;
            batch_norm2d_fn(
                &ins[0],
                &rm,
                &rv,
                Some(&ins[1]),
                Some(&ins[2]),
                true,
                0.1,
                1e-5,
            )
        },
        &[&xbn, &wbn, &bbn],
        cfg,
    )?;

    let xgn = det_f64(&[2, 4, 2, 2], 50.0, 1.0).with_requires_grad(true);
    let wgn = det_f64(&[4], 51.0, 0.8).with_requires_grad(true);
    let bgn = det_f64(&[4], 52.0, 0.2).with_requires_grad(true);
    gradcheck(
        |ins| group_norm_fn(&ins[0], 2, Some(&ins[1]), Some(&ins[2]), 1e-5),
        &[&xgn, &wgn, &bgn],
        cfg,
    )?;
    Ok(())
}

#[test]
fn full_autograd_grad_retain_inference_checkpoint_and_amp() -> FireResult<()> {
    // autograd::grad does not mutate leaf .grad and respects allow_unused
    let a = det_f32(&[2, 3], 60.0, 1.0, Device::Cpu).with_requires_grad(true);
    let b = det_f32(&[2, 3], 61.0, 1.0, Device::Cpu).with_requires_grad(true);
    let unused = det_f32(&[2, 3], 62.0, 1.0, Device::Cpu).with_requires_grad(true);
    let y = a.mul(&b)?.sum_dims(&[], false)?;
    let gs = grad(&[&y], &[&a, &unused], None, true, true)?;
    assert!(a.grad().is_none());
    assert!(gs[1].is_none());
    assert_close_f32(
        "grad_a",
        &gs[0].as_ref().unwrap().to_f32_vec()?,
        &b.to_f32_vec()?,
        1e-5,
    );

    // retain_graph=true allows a second backward; retain_graph=false rejects a subsequent backward
    let x = det_f32(&[3], 63.0, 1.0, Device::Cpu).with_requires_grad(true);
    let loss = x.square()?.sum_dims(&[], false)?;
    loss.backward_ext(true)?;
    let g1 = x.grad().unwrap().to_f32_vec()?;
    loss.backward_ext(false)?;
    let g2 = x.grad().unwrap().to_f32_vec()?;
    for (v1, v2) in g1.iter().zip(g2.iter()) {
        assert!((v2 - 2.0 * v1).abs() < 1e-5);
    }
    assert!(loss.backward().is_err());

    // InferenceModeGuard
    assert!(!is_inference_mode());
    {
        let _ig = InferenceModeGuard::new();
        assert!(is_inference_mode());
        assert!(!is_grad_enabled());
        let z = x.sin()?;
        assert!(!z.requires_grad());
    }
    assert!(!is_inference_mode());
    assert!(is_grad_enabled());

    // checkpoint_multi parity vs uncheckpointed
    let cx = det_f32(&[2, 4], 64.0, 0.8, Device::Cpu).with_requires_grad(true);
    let cw = det_f32(&[4, 4], 65.0, 0.5, Device::Cpu).with_requires_grad(true);
    let outs_ckpt = checkpoint_multi(&[&cx, &cw], |ins| {
        let h = ins[0].matmul(&ins[1])?.silu()?;
        Ok(vec![h.sin()?, h.cos()?])
    })?;
    let loss_ckpt = outs_ckpt[0].add(&outs_ckpt[1])?.sum_dims(&[], false)?;
    loss_ckpt.backward()?;

    let ex = cx.detach().with_requires_grad(true);
    let ew = cw.detach().with_requires_grad(true);
    let eh = ex.matmul(&ew)?.silu()?;
    let loss_eager = eh.sin()?.add(&eh.cos()?)?.sum_dims(&[], false)?;
    loss_eager.backward()?;
    assert_close_f32(
        "ckpt_gx",
        &cx.grad().unwrap().to_f32_vec()?,
        &ex.grad().unwrap().to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "ckpt_gw",
        &cw.grad().unwrap().to_f32_vec()?,
        &ew.grad().unwrap().to_f32_vec()?,
        1e-5,
    );

    // autocast + GradScaler (inf backoff + growth interval)
    assert!(!is_autocast_enabled());
    autocast(DType::BF16, || {
        assert!(is_autocast_enabled());
        assert_eq!(autocast_dtype(), Some(DType::BF16));
    })?;
    assert!(!is_autocast_enabled());

    let p = Tensor::from_f32(&[1.0, -0.5, 0.25, 2.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let g = Tensor::from_f32(&[0.2, -0.4, 0.1, 0.3], &[4], Device::Cpu)?;
    let mut opt = Sgd::new(vec![p.clone()], 0.1, 0.0, 0.0);
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 1024.0,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 2,
        enabled: true,
    })?;
    let mut skipped = 0usize;
    for step_idx in 0..5 {
        opt.zero_grad();
        let l = p.mul(&g)?.sum_dims(&[], false)?;
        scaler.scale(&l)?.backward()?;
        if step_idx == 1 {
            p.set_grad(Some(Tensor::full(&[4], f32::INFINITY, Device::Cpu)?));
        }
        if !scaler.step_with(std::slice::from_ref(&p), || opt.step())? {
            skipped += 1;
        }
        scaler.update();
    }
    assert_eq!(skipped, 1);
    assert!((scaler.get_scale() - 1024.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn full_nn_module_lifecycle_kv_cache_and_gpt() -> FireResult<()> {
    // Sequential + state_dict / load_state_dict + init
    let mut s1 = Sequential::new();
    s1.push(Linear::new(4, 6, true, 1, Device::Cpu)?);
    s1.push(RMSNorm::new(6, 1e-5, Device::Cpu)?);
    let mut s2 = Sequential::new();
    s2.push(Linear::new(4, 6, true, 2, Device::Cpu)?);
    s2.push(RMSNorm::new(6, 1e-5, Device::Cpu)?);

    let sd1: BTreeMap<String, Tensor> = s1.state_dict();
    let rep = s2.load_state_dict(&sd1, true)?;
    assert!(rep.missing_keys.is_empty() && rep.unexpected_keys.is_empty());

    let mut bad_sd = sd1.clone();
    bad_sd.remove("0.weight");
    assert!(s2.load_state_dict(&bad_sd, true).is_err());
    let non_strict = s2.load_state_dict(&bad_sd, false)?;
    assert_eq!(non_strict.missing_keys, vec!["0.weight".to_string()]);

    let w_init = Tensor::zeros(&[4, 4], DType::F32, Device::Cpu)?;
    let mut rng = Generator::new(7);
    init::xavier_uniform_(&w_init, 1.0, &mut rng)?;
    assert!(w_init.vector_norm(2.0, &[], false)?.item_f32()? > 0.0);

    // KVCache incremental decode == full causal GQA SDPA
    let q_full = det_f32(&[1, 4, 5, 4], 70.0, 0.6, Device::Cpu);
    let k_full = det_f32(&[1, 2, 5, 4], 71.0, 0.6, Device::Cpu);
    let v_full = det_f32(&[1, 2, 5, 4], 72.0, 0.6, Device::Cpu);
    let full_sdpa = q_full.sdpa_ext(
        &k_full,
        &v_full,
        SdpaOpts {
            is_causal: true,
            enable_gqa: true,
            window_size: None,
            scale: None,
        },
    )?;

    let mut cache = KVCache::new(1, 1, 2, 16, 4, DType::F32, Device::Cpu)?;
    let (kp, vp) =
        cache.update_and_advance(0, &k_full.narrow(2, 0, 4)?, &v_full.narrow(2, 0, 4)?)?;
    let pre = q_full.narrow(2, 0, 4)?.sdpa_ext(
        &kp,
        &vp,
        SdpaOpts {
            is_causal: true,
            enable_gqa: true,
            window_size: None,
            scale: None,
        },
    )?;
    let (ka, va) =
        cache.update_and_advance(0, &k_full.narrow(2, 4, 1)?, &v_full.narrow(2, 4, 1)?)?;
    let dec = q_full.narrow(2, 4, 1)?.sdpa_ext(
        &ka,
        &va,
        SdpaOpts {
            is_causal: false,
            enable_gqa: true,
            window_size: None,
            scale: None,
        },
    )?;
    assert_eq!(cache.seq_len(), 5);
    assert_close_f32(
        "kv_prefill",
        &pre.to_f32_vec()?,
        &full_sdpa.narrow(2, 0, 4)?.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "kv_decode",
        &dec.to_f32_vec()?,
        &full_sdpa.narrow(2, 4, 1)?.to_f32_vec()?,
        1e-5,
    );

    // Mini-GPT forward + backward + greedy KV-cached generate
    let cfg = GPTConfig {
        vocab_size: 17,
        max_seq_len: 16,
        n_layer: 2,
        n_head: 4,
        n_kv_head: 2,
        n_embd: 8,
        mlp_hidden: 12,
        rope_theta: 10000.0,
        rms_eps: 1e-5,
        qk_norm: true,
        window_size: None,
    };
    let gpt = GPT::new(cfg, 42, Device::Cpu)?;
    let toks = Tensor::from_i32(&[1, 3, 5, 7, 2, 4, 6, 8], &[2, 4], Device::Cpu)?;
    let tgts = Tensor::from_i32(&[3, 5, 7, 9, 4, 6, 8, 10], &[2, 4], Device::Cpu)?;
    let (logits, loss) = gpt.forward_loss(&toks, &tgts)?;
    assert_eq!(logits.dims(), &[2, 4, 17]);
    loss.backward()?;
    assert!(gpt.wte.weight().grad().is_some());
    assert!(gpt.lm_head.weight().grad().is_some());
    let prompt = Tensor::from_i32(&[1, 2, 3], &[1, 3], Device::Cpu)?;
    let gen = gpt.generate(&prompt, 4)?;
    assert_eq!(gen.dims(), &[1, 7]);
    Ok(())
}

#[test]
fn full_optimizers_clipping_schedulers_compiler_and_data() -> FireResult<()> {
    // AdamW param groups + state_dict roundtrip
    let p0 = det_f32(&[2, 3], 80.0, 1.0, Device::Cpu).with_requires_grad(true);
    let p1 = det_f32(&[4], 81.0, 1.0, Device::Cpu).with_requires_grad(true);
    let g0 = det_f32(&[2, 3], 82.0, 0.2, Device::Cpu);
    let g1 = det_f32(&[4], 83.0, 0.2, Device::Cpu);
    let mut adamw = AdamW::from_groups(vec![
        ParamGroup::new(vec![p0.clone()], 0.05).with_weight_decay(0.01),
        ParamGroup::new(vec![p1.clone()], 0.01).with_weight_decay(0.0),
    ])?;
    p0.set_grad(Some(g0.clone()));
    p1.set_grad(Some(g1.clone()));
    adamw.step()?;
    let sd = adamw.state_dict();
    assert!(!sd.tensors.is_empty());
    adamw.load_state_dict(&sd)?;

    // SGD Nesterov & Muon (Original + MatchRmsAdamW) + 1D rejection
    let ps = det_f32(&[2, 3], 84.0, 1.0, Device::Cpu).with_requires_grad(true);
    let mut sgd = Sgd::new_with_nesterov(vec![ps.clone()], 0.05, 0.9, 0.01, true)?;
    ps.set_grad(Some(g0.clone()));
    sgd.step()?;

    for adj in [AdjustLrFn::Original, AdjustLrFn::MatchRmsAdamW] {
        let pm = det_f32(&[4, 6], 85.0, 0.8, Device::Cpu).with_requires_grad(true);
        let gm = det_f32(&[4, 6], 86.0, 0.3, Device::Cpu);
        let mut muon = Muon::new(
            vec![pm.clone()],
            MuonConfig {
                lr: 0.02,
                adjust_lr_fn: adj,
                ..MuonConfig::default()
            },
        )?;
        pm.set_grad(Some(gm));
        muon.step()?;
    }
    let bad_1d = det_f32(&[4], 87.0, 1.0, Device::Cpu).with_requires_grad(true);
    assert!(matches!(
        Muon::new(vec![bad_1d], MuonConfig::default()),
        Err(FireError::ShapeMismatch(_))
    ));

    // clip_grad_norm_ (L2 & Inf) + clip_grad_value_ + LR schedulers
    let pc = Tensor::zeros(&[4], DType::F32, Device::Cpu)?.with_requires_grad(true);
    pc.set_grad(Some(Tensor::from_f32(
        &[3.0, -4.0, 0.0, 0.0],
        &[4],
        Device::Cpu,
    )?));
    let l2 = clip_grad_norm_(std::slice::from_ref(&pc), 2.5, 2.0)?;
    assert!((l2 - 5.0).abs() < 1e-4);
    pc.set_grad(Some(Tensor::from_f32(
        &[3.0, -4.0, 1.0, 0.5],
        &[4],
        Device::Cpu,
    )?));
    let linf = clip_grad_norm_(std::slice::from_ref(&pc), 2.0, f64::INFINITY)?;
    assert!((linf - 4.0).abs() < 1e-4);
    clip_grad_value_(std::slice::from_ref(&pc), 1.0)?;
    assert!(pc
        .grad()
        .unwrap()
        .to_f32_vec()?
        .iter()
        .all(|v| v.abs() <= 1.0 + 1e-6));

    let mut lin_lr = LinearLR::new(0.1, 0.5, 1.0, 2);
    assert!((lin_lr.step() - 0.075).abs() < 1e-9);
    let mut cos_lr = CosineAnnealingLR::new(0.1, 4, 0.0);
    assert!((cos_lr.step() - cos_lr.lr_at(1)).abs() < 1e-9);
    assert!((cos_lr.lr_at(4) - 0.0).abs() < 1e-9);
    let mut step_lr = StepLR::new(0.1, 2, 0.5);
    step_lr.step();
    assert!((step_lr.step() - 0.05).abs() < 1e-9);

    // trace_fn + CompiledTrainingGraph parity vs eager autograd + memory plan check
    let x = det_f32(&[3, 4], 90.0, 0.7, Device::Cpu);
    let w1 = det_f32(&[6, 4], 91.0, 0.5, Device::Cpu);
    let b1 = det_f32(&[6], 92.0, 0.2, Device::Cpu);
    let w2 = det_f32(&[5, 6], 93.0, 0.5, Device::Cpu);
    let tgt = Tensor::from_i32(&[1, 4, 2], &[3], Device::Cpu)?;

    let ir = trace_fn(&[&x, &w1, &b1, &w2, &tgt], |ins| {
        let h = ins[0].linear(&ins[1], Some(&ins[2]))?.silu()?;
        let logits = h.linear(&ins[3], None)?;
        Ok(vec![logits.cross_entropy(&ins[4])?])
    })?;
    let compiled = compile_training_graph(ir, vec![0, 1, 2, 3])?;
    let (c_loss, c_grads, report) = compiled.run_step(&[&x, &w1, &b1, &w2, &tgt])?;
    assert!(report.peak_planned_bytes <= report.naive_bytes);

    let ex = x.with_requires_grad(true);
    let ew1 = w1.with_requires_grad(true);
    let eb1 = b1.with_requires_grad(true);
    let ew2 = w2.with_requires_grad(true);
    let eh = ex.matmul(&ew1.transpose(0, 1)?)?.add(&eb1)?.silu()?;
    let e_loss = eh.matmul(&ew2.transpose(0, 1)?)?.cross_entropy(&tgt)?;
    e_loss.backward()?;
    assert!((c_loss.item_f32()? - e_loss.item_f32()?).abs() < 1e-5);
    assert_close_f32(
        "aot_gx",
        &c_grads[0].as_ref().unwrap().to_f32_vec()?,
        &ex.grad().unwrap().to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "aot_gw1",
        &c_grads[1].as_ref().unwrap().to_f32_vec()?,
        &ew1.grad().unwrap().to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "aot_gb1",
        &c_grads[2].as_ref().unwrap().to_f32_vec()?,
        &eb1.grad().unwrap().to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "aot_gw2",
        &c_grads[3].as_ref().unwrap().to_f32_vec()?,
        &ew2.grad().unwrap().to_f32_vec()?,
        1e-4,
    );

    // fire-data: TensorDataset + multi-worker DataLoader + TokenBatchLoader .bin shard
    let ds = Arc::new(TensorDataset::new(vec![
        det_f32(&[12, 3], 95.0, 1.0, Device::Cpu),
        Tensor::from_i32(&(0..12).collect::<Vec<_>>(), &[12], Device::Cpu)?,
    ])?);
    let mut dl0 = DataLoader::new(
        Arc::clone(&ds),
        DataLoaderConfig {
            batch_size: 4,
            shuffle: true,
            drop_last: false,
            num_workers: 0,
            prefetch_factor: 2,
            seed: 77,
            device: Device::Cpu,
        },
    )?;
    let mut dl2 = DataLoader::new(
        ds,
        DataLoaderConfig {
            batch_size: 4,
            shuffle: true,
            drop_last: false,
            num_workers: 2,
            prefetch_factor: 2,
            seed: 77,
            device: Device::Cpu,
        },
    )?;
    let b0: Vec<Vec<i32>> = dl0
        .iter_epoch()
        .map(|r| r?.remove(1).to_i32_vec())
        .collect::<FireResult<_>>()?;
    let b2: Vec<Vec<i32>> = dl2
        .iter_epoch()
        .map(|r| r?.remove(1).to_i32_vec())
        .collect::<FireResult<_>>()?;
    assert_eq!(b0, b2);

    let bin_path = std::env::temp_dir().join(format!("fire_parity_tok_{}.bin", std::process::id()));
    let bin_bytes: Vec<u8> = (10u16..27u16).flat_map(u16::to_le_bytes).collect();
    fs::write(&bin_path, &bin_bytes).map_err(|e| FireError::IoError(e.to_string()))?;
    let mut tbl = TokenBatchLoader::from_bin_file(
        &bin_path,
        TokenFileFormat::U16Le,
        2,
        4,
        true,
        false,
        0,
        Device::Cpu,
    )?;
    let _ = fs::remove_file(&bin_path);
    let (bx, by) = tbl.next_batch()?.expect("token batch");
    assert_eq!(bx.to_i32_vec()?, vec![10, 11, 12, 13, 14, 15, 16, 17]);
    assert_eq!(by.to_i32_vec()?, vec![11, 12, 13, 14, 15, 16, 17, 18]);
    Ok(())
}

#[test]
fn full_igpu_zero_fallback_gate() -> FireResult<()> {
    if !igpu_is_available() {
        return Ok(());
    }
    let dev = Device::Igpu;

    // Prepare inputs and models before resetting stats (so host->device uploads are outside the gate).
    let cfg = GPTConfig {
        vocab_size: 16,
        max_seq_len: 8,
        n_layer: 1,
        n_head: 4,
        n_kv_head: 2,
        n_embd: 8,
        mlp_hidden: 12,
        rope_theta: 10000.0,
        rms_eps: 1e-5,
        qk_norm: true,
        window_size: None,
    };
    let gpt = GPT::new(cfg, 123, dev)?;
    let toks = Tensor::from_i32(&[1, 3, 5, 7], &[1, 4], dev)?;
    let tgts = Tensor::from_i32(&[3, 5, 7, 9], &[1, 4], dev)?;

    let ln = LayerNorm::new(8, 1e-5, dev)?;
    let ln_in = det_f32(&[2, 8], 110.0, 1.0, dev).with_requires_grad(true);

    let conv_x = det_f32(&[1, 2, 5, 5], 111.0, 0.7, dev).with_requires_grad(true);
    let conv_w = det_f32(&[3, 2, 3, 3], 112.0, 0.5, dev).with_requires_grad(true);
    let conv_b = det_f32(&[3], 113.0, 0.2, dev).with_requires_grad(true);

    let f16_a = det_f32(&[4, 4], 114.0, 0.5, Device::Cpu)
        .to_dtype(DType::F16)?
        .to_device(dev)?;
    let f16_b = det_f32(&[4, 4], 115.0, 0.5, Device::Cpu)
        .to_dtype(DType::F16)?
        .to_device(dev)?;
    let bf16_a = det_f32(&[4, 4], 116.0, 0.5, Device::Cpu)
        .to_dtype(DType::BF16)?
        .to_device(dev)?;
    let bf16_b = det_f32(&[4, 4], 117.0, 0.5, Device::Cpu)
        .to_dtype(DType::BF16)?
        .to_device(dev)?;

    let mut params = gpt.parameters();
    params.push(conv_w.clone());
    params.push(conv_b.clone());
    params.extend(ln.parameters());
    let mut opt = AdamW::new(params, AdamWConfig::default());

    // Additional iGPU zero-fallback fixtures prepared before resetting stats.
    let muon_w = det_f32(&[4, 6], 120.0, 0.5, dev).with_requires_grad(true);
    let muon_x = det_f32(&[2, 6], 121.0, 0.5, dev);
    let mut muon_opt = Muon::new(
        vec![muon_w.clone()],
        MuonConfig {
            lr: 0.02,
            ..MuonConfig::default()
        },
    )?;

    let sgd_p = det_f32(&[2, 4], 122.0, 0.5, dev).with_requires_grad(true);
    let mut sgd_opt = Sgd::new_with_nesterov(vec![sgd_p.clone()], 0.05, 0.9, 0.01, true)?;

    let clip_p = det_f32(&[2, 4], 123.0, 1.5, dev).with_requires_grad(true);

    let rope = RotaryEmbedding::new(4, 16, 10000.0, dev)?;
    let rope_x_bf16 = det_f32(&[1, 2, 4, 4], 124.0, 0.6, Device::Cpu)
        .to_dtype(DType::BF16)?
        .to_device(dev)?;

    let cg_x = det_f32(&[3, 4], 125.0, 0.7, dev);
    let cg_w = det_f32(&[5, 4], 126.0, 0.5, dev);
    let cg_b = det_f32(&[5], 127.0, 0.2, dev);
    let cg_tgt = Tensor::from_i32(&[1, 4, 2], &[3], dev)?;
    let cg_ir = trace_fn(&[&cg_x, &cg_w, &cg_b, &cg_tgt], |ins| {
        let h = ins[0].linear(&ins[1], Some(&ins[2]))?.silu()?;
        Ok(vec![h.cross_entropy(&ins[3])?])
    })?;
    let compiled_train = compile_training_graph(cg_ir, vec![0, 1, 2])?;

    let fl_x = det_f32(&[4, 4], 128.0, 0.6, dev).with_requires_grad(true);
    let fl_w = det_f32(&[6, 4], 129.0, 0.5, dev).with_requires_grad(true);
    let fl_b = det_f32(&[6], 130.0, 0.2, dev).with_requires_grad(true);
    let fl_tgt = Tensor::from_i32(&[1, 4, -100, 2], &[4], dev)?;

    let gs_p = det_f32(&[4], 131.0, 0.5, dev).with_requires_grad(true);
    let gs_c = det_f32(&[4], 132.0, 0.2, dev);
    let mut gs_opt = Sgd::new(vec![gs_p.clone()], 0.05, 0.0, 0.0);
    let mut gs_scaler = GradScaler::new(GradScalerConfig {
        init_scale: 1024.0,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 2,
        enabled: true,
    })?;

    let act_x = det_f32(&[2, 8], 133.0, 1.1, dev).with_requires_grad(true);

    let mut kv_cache = KVCache::new(1, 1, 2, 8, 4, DType::F32, dev)?;
    let kv_k = det_f32(&[1, 2, 2, 4], 134.0, 0.5, dev);
    let kv_v = det_f32(&[1, 2, 2, 4], 135.0, 0.5, dev);

    reset_execution_stats();

    // 1. Full Transformer forward (Embedding + RMSNorm + RoPE + GQA SDPA + SwiGLU + CrossEntropy) + backward
    let (_logits, gpt_loss) = gpt.forward_loss(&toks, &tgts)?;
    gpt_loss.backward()?;

    // 2. LayerNorm forward + backward
    let ln_out = ln.forward(&ln_in)?;
    ln_out.square()?.sum_dims(&[], false)?.backward()?;

    // 3. Conv2d forward + backward
    let conv_out = conv_x.conv2d(&conv_w, Some(&conv_b), [1, 1], [1, 1], [1, 1], 1)?;
    conv_out.square()?.sum_dims(&[], false)?.backward()?;

    // 4. Device-resident AdamW, Muon, Sgd, and clip_grad_norm_
    opt.step()?;

    muon_x
        .matmul(&muon_w.transpose(0, 1)?)?
        .square()?
        .sum_dims(&[], false)?
        .backward()?;
    muon_opt.step()?;

    sgd_p.square()?.sum_dims(&[], false)?.backward()?;
    sgd_opt.step()?;

    clip_p.square()?.sum_dims(&[], false)?.backward()?;
    let _clip_norm = clip_grad_norm_(std::slice::from_ref(&clip_p), 1.0, 2.0)?;

    // 5. BF16 RotaryEmbedding, KVCache::update, CompiledTrainingGraph, fused_linear_cross_entropy
    let _rope_out = rope.apply(&rope_x_bf16, 2)?;
    let (_k_ctx, _v_ctx) = kv_cache.update_and_advance(0, &kv_k, &kv_v)?;
    let (_cg_loss, _cg_grads, _cg_rep) =
        compiled_train.run_step(&[&cg_x, &cg_w, &cg_b, &cg_tgt])?;
    fl_x.fused_linear_cross_entropy(&fl_w, Some(&fl_b), &fl_tgt, CrossEntropyOpts::default(), 2)?
        .backward()?;

    // 6. Native iGPU GradScaler (scale + backward + unscale + inf check + step) & ReLU/GELU/Clamp backward
    let gs_loss = gs_p.mul(&gs_c)?.sum_dims(&[], false)?;
    gs_scaler.scale(&gs_loss)?.backward()?;
    let gs_stepped = gs_scaler.step_with(std::slice::from_ref(&gs_p), || gs_opt.step())?;
    assert!(gs_stepped);
    gs_scaler.update();

    act_x
        .relu()?
        .gelu()?
        .clamp(Some(-0.5), Some(0.5))?
        .sum_dims(&[], false)?
        .backward()?;

    // 6b. Native iGPU max_dim / min_dim backward (zero CPU fallback via arange_i64 + eq + where)
    act_x.max_dim(-1, false)?.sum_dims(&[], false)?.backward()?;
    act_x
        .min_dim(-1, false)?
        .0
        .sum_dims(&[], false)?
        .backward()?;

    // 7. Native F16 & BF16 ops on iGPU
    let _f16_out = f16_a.matmul(&f16_b)?.silu()?.add(&f16_a)?;
    let _bf16_out = bf16_a.matmul(&bf16_b)?.silu()?.add(&bf16_a)?;

    synchronize(dev)?;
    let stats = execution_stats();
    assert!(
        stats.igpu_ops > 0,
        "Expected native iGPU kernel execution, got {stats:?}"
    );
    assert_eq!(
        stats.cpu_fallback_ops, 0,
        "iGPU zero-fallback gate failed! Execution stats: {stats:?}"
    );
    Ok(())
}

#[test]
fn remediation_types_and_backend_edge_cases() -> FireResult<()> {
    // 1. IEEE-754 F16 subnormal round-to-nearest-even & zero-sized contiguous strides
    assert_eq!(DType::f32_to_f16_bits(2.0_f32.powi(-25)), 0x0000);
    assert_eq!(DType::f32_to_f16_bits(f32::from_bits(0x3300_0001)), 0x0001);
    assert_eq!(DType::f32_to_f16_bits(3.0 * 2.0_f32.powi(-25)), 0x0002);
    assert_eq!(
        Strides::contiguous(&Shape::new(&[2, 0, 3])).as_slice(),
        &[3, 3, 1]
    );

    let devices = if igpu_is_available() {
        vec![Device::Cpu, Device::Igpu]
    } else {
        vec![Device::Cpu]
    };

    for &dev in &devices {
        // 2. SDPA NaN propagation and -inf first-key handling (CPU + iGPU)
        let q_nan = Tensor::from_f32(&[f32::NAN, 1.0, 0.5, -0.5], &[1, 1, 2, 2], dev)?;
        let k_ok = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[1, 1, 2, 2], dev)?;
        let v_ok = Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], &[1, 1, 2, 2], dev)?;
        let out_nan = q_nan
            .sdpa_ext(&k_ok, &v_ok, SdpaOpts::default())?
            .to_f32_vec()?;
        assert!(out_nan[0].is_nan() && out_nan[1].is_nan());
        assert!(out_nan[2].is_finite() && out_nan[3].is_finite());

        let q1 = Tensor::from_f32(&[1.0, 0.0], &[1, 1, 1, 2], dev)?;
        let k_inf = Tensor::from_f32(&[f32::NEG_INFINITY, 0.0, 0.0, 0.0], &[1, 1, 2, 2], dev)?;
        let v_inf = Tensor::from_f32(&[99.0, 99.0, 3.0, -5.0], &[1, 1, 2, 2], dev)?;
        let out_inf = q1
            .sdpa_ext(&k_inf, &v_inf, SdpaOpts::default())?
            .to_f32_vec()?;
        assert_close_f32("sdpa_neginf_k0", &out_inf, &[3.0, -5.0], 1e-4);

        // 3. CrossEntropy label_smoothing=0 with -inf non-target logit (CPU + iGPU)
        let ce_logits = Tensor::from_f32(&[0.0, f32::NEG_INFINITY, 0.0], &[1, 3], dev)?;
        let ce_targets = Tensor::from_i32(&[0], &[1], dev)?;
        let ce_loss = ce_logits
            .cross_entropy_ext(
                &ce_targets,
                CrossEntropyOpts {
                    ignore_index: -100,
                    reduction: ReductionMode::Mean,
                    label_smoothing: 0.0,
                },
            )?
            .item_f32()?;
        assert!(
            ce_loss.is_finite() && (ce_loss - 2.0_f32.ln()).abs() < 1e-4,
            "CE -inf logit on {dev}: got {ce_loss}"
        );

        // 4. run_pad over-crop error & run_lp_norm empty-dim errors (CPU + iGPU)
        let pad_in = Tensor::ones(&[2, 4], DType::F32, dev)?;
        assert!(pad_in.pad(&[-3, -3], 0.0).is_err());

        let empty_norm = Tensor::zeros(&[2, 0], DType::F32, dev)?;
        assert!(empty_norm.vector_norm(f64::INFINITY, &[-1], false).is_err());
        assert!(empty_norm
            .vector_norm(f64::NEG_INFINITY, &[-1], false)
            .is_err());
        assert!(empty_norm.vector_norm(-1.0, &[-1], false).is_err());
    }

    // 4b. CPU vs iGPU embedding forward + backward exact parity (verifies row 0 untouched & OOB rejection)
    if igpu_is_available() {
        let emb_w_cpu = det_f32(&[16, 8], 145.0, 0.7, Device::Cpu).with_requires_grad(true);
        let emb_w_igpu = emb_w_cpu
            .detach()
            .to_device(Device::Igpu)?
            .with_requires_grad(true);
        let emb_idx_cpu = Tensor::from_i32(&[1, 3, 5, 7], &[1, 4], Device::Cpu)?;
        let emb_idx_igpu = Tensor::from_i32(&[1, 3, 5, 7], &[1, 4], Device::Igpu)?;
        let emb_scale_cpu = det_f32(&[1, 4, 8], 146.0, 0.9, Device::Cpu);
        let emb_scale_igpu = emb_scale_cpu.to_device(Device::Igpu)?;

        let emb_out_cpu = emb_w_cpu.embedding(&emb_idx_cpu)?;
        let emb_out_igpu = emb_w_igpu.embedding(&emb_idx_igpu)?;
        assert_close_f32(
            "embed_fwd_igpu_vs_cpu",
            &emb_out_igpu.to_f32_vec()?,
            &emb_out_cpu.to_f32_vec()?,
            1e-5,
        );
        emb_out_cpu
            .mul(&emb_scale_cpu)?
            .sum_dims(&[], false)?
            .backward()?;
        emb_out_igpu
            .mul(&emb_scale_igpu)?
            .sum_dims(&[], false)?
            .backward()?;
        let gw_cpu = emb_w_cpu.grad().unwrap().to_f32_vec()?;
        let gw_igpu = emb_w_igpu.grad().unwrap().to_f32_vec()?;
        assert_eq!(gw_igpu.len(), 128);
        assert!(gw_igpu[..8].iter().all(|&v| v == 0.0));
        assert_close_f32("embed_bwd_igpu_vs_cpu", &gw_igpu, &gw_cpu, 1e-5);

        let bad_idx_igpu = Tensor::from_i32(&[1, 16, 5, 7], &[1, 4], Device::Igpu)?;
        let emb_bad_err = emb_w_igpu.embedding(&bad_idx_igpu);
        assert!(matches!(emb_bad_err, Err(FireError::OutOfBounds(_))));
    }

    // 5. argmax NaN propagation, addmm alpha=0 NaN suppression, pool2d C/H/W=0 rejection
    let am_nan = Tensor::from_f32(&[1.0, f32::NAN, 5.0, 2.0], &[1, 4], Device::Cpu)?;
    assert_eq!(am_nan.argmax_dim(-1, false)?.to_i32_vec()?, vec![1]);

    let bias = Tensor::from_f32(&[1.5, -2.5], &[1, 2], Device::Cpu)?;
    let m1 = Tensor::from_f32(&[f32::NAN, 1.0], &[1, 2], Device::Cpu)?;
    let m2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    assert_close_f32(
        "addmm_alpha0_nan",
        &bias.addmm(&m1, &m2, 1.0, 0.0)?.to_f32_vec()?,
        &[1.5, -2.5],
        1e-6,
    );

    for bad_shape in [&[1, 0, 4, 4][..], &[1, 2, 0, 4][..], &[1, 2, 4, 0][..]] {
        let z = Tensor::zeros(bad_shape, DType::F32, Device::Cpu)?;
        assert!(z.max_pool2d([2, 2], [2, 2], [0, 0]).is_err());
        assert!(z.avg_pool2d([2, 2], [2, 2], [0, 0], true).is_err());
    }

    // 6. F64 SDPA lse gradcheck with large scores (exceeding F32 exp range)
    let q_big = det_f64(&[1, 2, 4, 4], 151.0, 12.0).with_requires_grad(true);
    let k_big = det_f64(&[1, 2, 4, 4], 152.0, 12.0).with_requires_grad(true);
    let v_big = det_f64(&[1, 2, 4, 4], 153.0, 0.8).with_requires_grad(true);
    gradcheck(
        |ins| {
            ins[0].sdpa_ext(
                &ins[1],
                &ins[2],
                SdpaOpts {
                    is_causal: true,
                    enable_gqa: false,
                    window_size: None,
                    scale: None,
                },
            )
        },
        &[&q_big, &k_big, &v_big],
        gc_cfg(),
    )?;
    Ok(())
}

#[test]
fn remediation_autograd_amp_nn_optim_and_aot_regressions() -> FireResult<()> {
    // 1. GradScaler on F16 with default init_scale=65536.0 + multi-optimizer (Muon + AdamW)
    // Matches PyTorch 2.14.1: `scale(l16)` promotes F16 loss to finite F32 (never overflows to +Inf);
    // backward through an F16 loss node at scale=65536 overflows F16 grad -> found_inf=true + backoff to 32768;
    // the next step at scale=32768 succeeds with exact unscaled gradients.
    let p16 = Tensor::from_f32(&[0.5, -0.25, 0.75, -0.5], &[4], Device::Cpu)?
        .to_dtype(DType::F16)?
        .with_requires_grad(true);
    let c16 =
        Tensor::from_f32(&[0.01, -0.02, 0.015, -0.01], &[4], Device::Cpu)?.to_dtype(DType::F16)?;
    let mut sc16 = GradScaler::default();
    let l16 = p16.mul(&c16)?.sum_dims(&[], false)?;
    let scaled16 = sc16.scale(&l16)?;
    assert_eq!(scaled16.dtype(), DType::F32);
    assert!(scaled16.item_f32()?.is_finite());
    scaled16.backward()?;
    assert!(sc16.unscale_grads(std::slice::from_ref(&p16))?);
    sc16.update();
    assert!((sc16.get_scale() - 32768.0).abs() < 1e-6);
    p16.zero_grad();
    let l16_step2 = p16.mul(&c16)?.sum_dims(&[], false)?;
    let scaled16_step2 = sc16.scale(&l16_step2)?;
    assert!(scaled16_step2.item_f32()?.is_finite());
    scaled16_step2.backward()?;
    assert!(!sc16.unscale_grads(std::slice::from_ref(&p16))?);
    assert_close_f32(
        "f16_grad_scaler",
        &p16.grad().unwrap().to_f32_vec()?,
        &[0.01, -0.02, 0.015, -0.01],
        2e-3,
    );
    sc16.update();

    let mw = det_f32(&[4, 4], 160.0, 0.5, Device::Cpu).with_requires_grad(true);
    let ab = det_f32(&[4], 161.0, 0.5, Device::Cpu).with_requires_grad(true);
    let mut muon_opt = Muon::new(
        vec![mw.clone()],
        MuonConfig {
            lr: 0.02,
            ..MuonConfig::default()
        },
    )?;
    let mut adam_opt = AdamW::new(
        vec![ab.clone()],
        AdamWConfig {
            lr: 0.01,
            ..AdamWConfig::default()
        },
    );
    let mut msc = GradScaler::new(GradScalerConfig {
        init_scale: 1024.0,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 2,
        enabled: true,
    })?;
    let l_ok = mw
        .square()?
        .sum_dims(&[], false)?
        .add(&ab.square()?.sum_dims(&[], false)?)?;
    msc.scale(&l_ok)?.backward()?;
    assert!(!msc.unscale_grads(std::slice::from_ref(&mw))?);
    assert!(!msc.unscale_grads(std::slice::from_ref(&ab))?);
    assert!(msc.step_with(std::slice::from_ref(&mw), || muon_opt.step())?);
    assert!(msc.step_with(std::slice::from_ref(&ab), || adam_opt.step())?);
    msc.update();

    muon_opt.zero_grad();
    adam_opt.zero_grad();
    let mw_before = mw.to_f32_vec()?;
    let ab_before = ab.to_f32_vec()?;
    let l_bad = mw
        .square()?
        .sum_dims(&[], false)?
        .add(&ab.square()?.sum_dims(&[], false)?)?;
    msc.scale(&l_bad)?.backward()?;
    ab.set_grad(Some(Tensor::full(&[4], f32::INFINITY, Device::Cpu)?));
    assert!(!msc.unscale_grads(std::slice::from_ref(&mw))?);
    assert!(msc.unscale_grads(std::slice::from_ref(&ab))?);
    assert!(!msc.step_with(std::slice::from_ref(&mw), || muon_opt.step())?);
    assert!(!msc.step_with(std::slice::from_ref(&ab), || adam_opt.step())?);
    msc.update();
    assert_close_f32("muon_skip_inf", &mw.to_f32_vec()?, &mw_before, 0.0);
    assert_close_f32("adam_skip_inf", &ab.to_f32_vec()?, &ab_before, 0.0);
    assert!((msc.get_scale() - 512.0).abs() < 1e-6);

    // 2. fused_linear_cross_entropy on F16
    let fx32 = det_f32(&[4, 4], 170.0, 0.6, Device::Cpu);
    let fw32 = det_f32(&[6, 4], 171.0, 0.5, Device::Cpu);
    let fb32 = det_f32(&[6], 172.0, 0.2, Device::Cpu);
    let ftgt = Tensor::from_i32(&[1, 4, -100, 2], &[4], Device::Cpu)?;
    let ce_opts = CrossEntropyOpts {
        ignore_index: -100,
        reduction: ReductionMode::Mean,
        label_smoothing: 0.05,
    };
    let fx16 = fx32.to_dtype(DType::F16)?.with_requires_grad(true);
    let fw16 = fw32.to_dtype(DType::F16)?.with_requires_grad(true);
    let fb16 = fb32.to_dtype(DType::F16)?.with_requires_grad(true);
    let fl16 = fx16.fused_linear_cross_entropy(&fw16, Some(&fb16), &ftgt, ce_opts, 2)?;
    assert!(fl16.item_f32()?.is_finite());
    fl16.backward()?;
    let ref_x = fx32.with_requires_grad(true);
    let ref_w = fw32.with_requires_grad(true);
    let ref_b = fb32.with_requires_grad(true);
    let ref_l = ref_x
        .matmul(&ref_w.transpose(0, 1)?)?
        .add(&ref_b)?
        .cross_entropy_ext(&ftgt, ce_opts)?;
    ref_l.backward()?;
    assert!((fl16.item_f32()? - ref_l.item_f32()?).abs() < 5e-2);
    assert_close_f32(
        "flce_f16_gx",
        &fx16.grad().unwrap().to_f32_vec()?,
        &ref_x.grad().unwrap().to_f32_vec()?,
        5e-2,
    );
    assert_close_f32(
        "flce_f16_gw",
        &fw16.grad().unwrap().to_f32_vec()?,
        &ref_w.grad().unwrap().to_f32_vec()?,
        5e-2,
    );
    assert_close_f32(
        "flce_f16_gb",
        &fb16.grad().unwrap().to_f32_vec()?,
        &ref_b.grad().unwrap().to_f32_vec()?,
        5e-2,
    );

    // 3. ClampBackward at exact 0.1_f32 boundary (grad_x == 0.0)
    let clx =
        Tensor::from_f32(&[0.1_f32, 0.3_f32, 0.5_f32], &[3], Device::Cpu)?.with_requires_grad(true);
    clx.clamp(Some(0.1), Some(0.5))?
        .sum_dims(&[], false)?
        .backward()?;
    let clg = clx.grad().unwrap().to_f32_vec()?;
    assert_eq!(clg[0], 0.0);
    assert!((clg[1] - 1.0).abs() < 1e-6);
    assert_eq!(clg[2], 0.0);

    // 4. VarExtBackward with correction >= count
    let v1 = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
    v1.var_ext(&[], 1, false)?.backward()?;
    assert!(v1.grad().unwrap().to_f32_vec()?[0].is_nan());
    let v2 = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    v2.var_ext(&[], 2, false)?.backward()?;
    assert!(v2
        .grad()
        .unwrap()
        .to_f32_vec()?
        .iter()
        .all(|v| !v.is_finite()));

    // 5. MaxBackward F64 precision & NaN propagation
    let mx64 =
        Tensor::from_f64(&[1.0, 4.0, 2.0, -3.0], &[1, 4], Device::Cpu)?.with_requires_grad(true);
    let mscale = Tensor::from_f64(&[1.000_000_000_123_f64], &[1], Device::Cpu)?;
    mx64.max_dim(-1, false)?
        .mul(&mscale)?
        .sum_dims(&[], false)?
        .backward()?;
    let mg64 = mx64.grad().unwrap().to_f64_vec()?;
    assert_eq!(mg64[0], 0.0);
    assert!((mg64[1] - 1.000_000_000_123_f64).abs() < 1e-12);

    let mx_nan = Tensor::from_f32(&[1.0, f32::NAN, 5.0, 2.0], &[1, 4], Device::Cpu)?
        .with_requires_grad(true);
    mx_nan
        .max_dim(-1, false)?
        .sum_dims(&[], false)?
        .backward()?;
    let mgn = mx_nan.grad().unwrap().to_f32_vec()?;
    assert_eq!(mgn[0], 0.0);
    assert!((mgn[1] - 1.0).abs() < 1e-6);
    assert_eq!(mgn[2], 0.0);

    // 6. checkpoint pre-forward in-place mutation VersionMismatch + inference_mode rejection
    let cpx = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let cpy = checkpoint(
        |ins| {
            let out = ins[0].square()?.sum_dims(&[], false)?;
            ins[0].add_scaled_(&Tensor::ones(&[4], DType::F32, Device::Cpu)?, 1.0)?;
            Ok(out)
        },
        std::slice::from_ref(&cpx),
    )?;
    assert!(matches!(cpy.backward(), Err(FireError::VersionMismatch(_))));

    let inf_x =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let inf_y = checkpoint(
        |ins| ins[0].square()?.sum_dims(&[], false),
        std::slice::from_ref(&inf_x),
    )?;
    assert!(inference_mode(|| inf_y.backward()).is_err());

    let inf_c = inference_mode(|| Tensor::ones(&[4], DType::F32, Device::Cpu))?;
    let req_c =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
    assert!(checkpoint(
        |ins| ins[0].mul(&ins[1])?.sum_dims(&[], false),
        &[req_c, inf_c]
    )
    .is_err());

    // 7. to_device leaf autograd
    let td_x = det_f32(&[2, 3], 185.0, 0.8, Device::Cpu).with_requires_grad(true);
    let expected_td_g: Vec<f32> = td_x.to_f32_vec()?.iter().map(|v| 2.0 * v).collect();
    if igpu_is_available() {
        let td_loss = td_x
            .to_device(Device::Igpu)?
            .square()?
            .sum_dims(&[], false)?;
        td_loss.backward()?;
        let gx = td_x.grad().expect("to_device leaf grad");
        assert_eq!(gx.device(), Device::Cpu);
        assert_close_f32(
            "to_device_leaf_grad",
            &gx.to_f32_vec()?,
            &expected_td_g,
            1e-4,
        );
    } else {
        let td_loss = td_x
            .to_device(Device::Cpu)?
            .square()?
            .sum_dims(&[], false)?;
        td_loss.backward()?;
        assert_close_f32(
            "to_device_same_grad",
            &td_x.grad().unwrap().to_f32_vec()?,
            &expected_td_g,
            1e-5,
        );
    }

    // 8. Abs/Relu NaN backward & Reciprocal F16 large-x backward
    let nx =
        Tensor::from_f32(&[-2.0, 0.0, 3.0, f32::NAN], &[4], Device::Cpu)?.with_requires_grad(true);
    nx.relu()?.sum_dims(&[], false)?.backward()?;
    let g_relu = nx.grad().unwrap().to_f32_vec()?;
    assert_eq!(g_relu[0], 0.0);
    assert_eq!(g_relu[1], 0.0);
    assert_eq!(g_relu[2], 1.0);
    // Matches PyTorch threshold_backward (`x <= 0 ? 0 : grad`): `NaN <= 0` is false -> returns `grad` (1.0).
    assert_eq!(g_relu[3], 1.0);

    nx.zero_grad();
    nx.abs()?.sum_dims(&[], false)?.backward()?;
    let g_abs = nx.grad().unwrap().to_f32_vec()?;
    assert_eq!(g_abs[0], -1.0);
    assert_eq!(g_abs[1], 0.0);
    assert_eq!(g_abs[2], 1.0);
    assert!(g_abs[3].is_nan());

    let rx16 = Tensor::from_f32(&[300.0_f32, -400.0_f32], &[2], Device::Cpu)?
        .to_dtype(DType::F16)?
        .with_requires_grad(true);
    rx16.reciprocal()?.sum_dims(&[], false)?.backward()?;
    let rg16 = rx16.grad().unwrap().to_f32_vec()?;
    assert!(rg16[0] < -5e-6 && (rg16[0] - (-1.0 / 90000.0)).abs() < 2e-6);
    assert!(rg16[1] < -3e-6 && (rg16[1] - (-1.0 / 160000.0)).abs() < 2e-6);

    // 9. autocast(DType::BF16) casts matmul to BF16 and keeps layer_norm in F32
    let ac_a = det_f32(&[2, 4], 190.0, 0.7, Device::Cpu);
    let ac_b = det_f32(&[4, 4], 191.0, 0.7, Device::Cpu);
    let ac_w = Tensor::ones(&[4], DType::F32, Device::Cpu)?;
    let ac_bias = Tensor::zeros(&[4], DType::F32, Device::Cpu)?;
    let (mm_dt, ln_dt) = autocast(DType::BF16, || -> FireResult<(DType, DType)> {
        let mm = ac_a.matmul(&ac_b)?;
        let ln = mm.layer_norm(&ac_w, &ac_bias, 1e-5)?;
        Ok((mm.dtype(), ln.dtype()))
    })??;
    assert_eq!(mm_dt, DType::BF16);
    assert_eq!(ln_dt, DType::F32);

    // 10. Tensor::maximum / minimum autograd (including exact ties & broadcasting)
    let ma = Tensor::from_f32(&[1.0, 3.0, -2.0, 4.0, 1.0, 0.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let mb = Tensor::from_f32(&[1.0, 2.0, 0.5], &[1, 3], Device::Cpu)?.with_requires_grad(true);
    ma.maximum(&mb)?.sum_dims(&[], false)?.backward()?;
    assert_close_f32(
        "maximum_ga",
        &ma.grad().unwrap().to_f32_vec()?,
        &[0.5, 1.0, 0.0, 1.0, 0.0, 0.0],
        1e-6,
    );
    assert_close_f32(
        "maximum_gb",
        &mb.grad().unwrap().to_f32_vec()?,
        &[0.5, 1.0, 2.0],
        1e-6,
    );

    ma.zero_grad();
    mb.zero_grad();
    ma.minimum(&mb)?.sum_dims(&[], false)?.backward()?;
    assert_close_f32(
        "minimum_ga",
        &ma.grad().unwrap().to_f32_vec()?,
        &[0.5, 0.0, 1.0, 0.0, 1.0, 1.0],
        1e-6,
    );
    assert_close_f32(
        "minimum_gb",
        &mb.grad().unwrap().to_f32_vec()?,
        &[1.5, 1.0, 0.0],
        1e-6,
    );

    // 11. Embedding + Int8Linear in Sequential::to_device_dtype
    let mut seq_ed = Sequential::new();
    seq_ed.push(Embedding::new(8, 4, 31, Device::Cpu)?);
    seq_ed.push(Int8Linear::quantize_from_linear(&Linear::new(
        4,
        6,
        true,
        32,
        Device::Cpu,
    )?)?);
    seq_ed.to_device_dtype(Some(Device::Meta), None)?;
    for (_, p) in seq_ed.named_parameters() {
        assert_eq!(p.device(), Device::Meta);
    }
    let mut seq_emb = Sequential::new();
    seq_emb.push(Embedding::new(8, 4, 33, Device::Cpu)?);
    seq_emb.to_device_dtype(None, Some(DType::BF16))?;
    assert_eq!(seq_emb.parameters()[0].dtype(), DType::BF16);

    // 12. Muon::state_dict preserving adjust_lr_fn across load_state_dict
    let pm1 = det_f32(&[4, 6], 200.0, 0.6, Device::Cpu).with_requires_grad(true);
    let pm2 = pm1.detach().clone_tensor()?.with_requires_grad(true);
    let gm = det_f32(&[4, 6], 201.0, 0.3, Device::Cpu);
    let mut muon_src = Muon::new(
        vec![pm1.clone()],
        MuonConfig {
            lr: 0.02,
            adjust_lr_fn: AdjustLrFn::MatchRmsAdamW,
            ..MuonConfig::default()
        },
    )?;
    pm1.set_grad(Some(gm.clone()));
    muon_src.step()?;
    let sd_muon = muon_src.state_dict();
    assert!(sd_muon.scalars.contains_key("adjust_lr_fn"));

    let mut muon_dst = Muon::new(
        vec![pm2.clone()],
        MuonConfig {
            lr: 0.02,
            adjust_lr_fn: AdjustLrFn::Original,
            ..MuonConfig::default()
        },
    )?;
    pm2.copy_(&pm1.detach())?;
    muon_dst.load_state_dict(&sd_muon)?;
    pm1.set_grad(Some(gm.clone()));
    pm2.set_grad(Some(gm));
    muon_src.step()?;
    muon_dst.step()?;
    assert_close_f32(
        "muon_sd_adjust_lr_fn",
        &pm2.to_f32_vec()?,
        &pm1.to_f32_vec()?,
        1e-6,
    );

    // 13. AOT Autograd on F16 subnormals + ±Inf + mixed-dtype (F16 + F32)
    let sub_pos = 2.0_f32.powi(-18);
    let sub_neg = -2.0_f32.powi(-18);
    let f16_edge = Tensor::from_f32(
        &[sub_pos, sub_neg, f32::INFINITY, f32::NEG_INFINITY, 0.0],
        &[5],
        Device::Cpu,
    )?
    .to_dtype(DType::F16)?;
    let ir_relu = trace_fn(&[&f16_edge], |ins| {
        Ok(vec![ins[0].relu()?.sum_dims(&[], false)?])
    })?;
    let jt_relu = compile_training_graph(ir_relu, vec![0])?;
    let (_, g_relu_aot, _) = jt_relu.run_step(&[&f16_edge])?;
    assert_close_f32(
        "aot_f16_relu_subnormal_inf",
        &g_relu_aot[0].as_ref().unwrap().to_f32_vec()?,
        &[1.0, 0.0, 1.0, 0.0, 0.0],
        1e-6,
    );
    let ir_abs = trace_fn(&[&f16_edge], |ins| {
        Ok(vec![ins[0].abs()?.sum_dims(&[], false)?])
    })?;
    let jt_abs = compile_training_graph(ir_abs, vec![0])?;
    let (_, g_abs_aot, _) = jt_abs.run_step(&[&f16_edge])?;
    assert_close_f32(
        "aot_f16_abs_subnormal_inf",
        &g_abs_aot[0].as_ref().unwrap().to_f32_vec()?,
        &[1.0, -1.0, 1.0, -1.0, 0.0],
        1e-6,
    );

    let mut gb_mix = GraphBuilder::new();
    let v16 = gb_mix.input(Shape::new(&[2, 3]), DType::F16);
    let v32 = gb_mix.input(Shape::new(&[2, 3]), DType::F32);
    let vsum = gb_mix.binary(fire::backend::BinaryOp::Add, v16, v32)?;
    let vout = gb_mix.reduce(fire::backend::ReduceOp::Sum, vsum, vec![], false)?;
    let jt_mix = compile_training_graph(gb_mix.finish(vout)?, vec![0, 1])?;
    let a_mix = det_f32(&[2, 3], 205.0, 0.7, Device::Cpu).to_dtype(DType::F16)?;
    let b_mix = det_f32(&[2, 3], 206.0, 0.7, Device::Cpu);
    let (l_mix, g_mix, _) = jt_mix.run_step(&[&a_mix, &b_mix])?;
    assert_eq!(l_mix.dtype(), DType::F32);
    assert_eq!(g_mix[0].as_ref().unwrap().dtype(), DType::F16);
    assert_eq!(g_mix[1].as_ref().unwrap().dtype(), DType::F32);
    assert_close_f32(
        "aot_mix_ga",
        &g_mix[0].as_ref().unwrap().to_f32_vec()?,
        &[1.0; 6],
        1e-3,
    );
    assert_close_f32(
        "aot_mix_gb",
        &g_mix[1].as_ref().unwrap().to_f32_vec()?,
        &[1.0; 6],
        1e-6,
    );

    // 14. load_state_dict atomic rejection on Meta
    let mut seq_m = Sequential::new();
    seq_m.push(Linear::new(4, 3, true, 40, Device::Cpu)?);
    let orig_w = seq_m.state_dict()["0.weight"].to_f32_vec()?;
    let orig_b = seq_m.state_dict()["0.bias"].to_f32_vec()?;
    let mut bad_meta = BTreeMap::new();
    bad_meta.insert(
        "0.weight".to_string(),
        Tensor::ones(&[3, 4], DType::F32, Device::Cpu)?,
    );
    bad_meta.insert(
        "0.bias".to_string(),
        Tensor::zeros(&[3], DType::F32, Device::Meta)?,
    );
    assert!(seq_m.load_state_dict(&bad_meta, true).is_err());
    assert_close_f32(
        "meta_atomic_w",
        &seq_m.state_dict()["0.weight"].to_f32_vec()?,
        &orig_w,
        0.0,
    );
    assert_close_f32(
        "meta_atomic_b",
        &seq_m.state_dict()["0.bias"].to_f32_vec()?,
        &orig_b,
        0.0,
    );

    // 15. Auditor 2 Major #1: autograd::grad on partially consumed diamond/skip graph
    {
        let x = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let y = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let a = x.mul(&x)?;
        let b = a.sum_dims(&[], false)?;
        let c = a.add(&x)?;
        let z = a.mul(&Tensor::from_f32(&[3.0], &[1], Device::Cpu)?)?;
        b.backward()?;

        // Path c -> a -> x passes through consumed node `a`: must error (not silently return 1.0)
        assert!(grad(&[&c], &[&x], None, false, false).is_err());
        // Path z -> a -> x with allow_unused=true must still error (consumed ancestor)
        assert!(grad(&[&z], &[&x], None, false, true).is_err());
        // Unrelated target y with allow_unused=true returns Ok([None])
        let gy_unused = grad(&[&z], &[&y], None, false, true)?;
        assert_eq!(gy_unused.len(), 1);
        assert!(gy_unused[0].is_none());
        // Unrelated target y with allow_unused=false returns unused-tensor error
        let err_unused =
            grad(&[&z], &[&y], None, false, false).expect_err("unused target y must error");
        assert!(
            err_unused.to_string().contains("not have been used"),
            "unexpected error for genuinely unused target y: {err_unused}"
        );
    }

    // 16. Auditor 2 Major #2: autocast(BF16) across Linear(bias=true), residual add, and cat + backward
    {
        let ac_x = det_f32(&[2, 4], 220.0, 0.7, Device::Cpu).with_requires_grad(true);
        let ac_lin = Linear::new(4, 4, true, 41, Device::Cpu)?;
        let (lin_dt, res_dt, cat_dt, loss) = autocast(
            DType::BF16,
            || -> FireResult<(DType, DType, DType, Tensor)> {
                let yl = ac_lin.forward(&ac_x)?;
                let res = ac_x.add(&yl)?;
                let cat_t = Tensor::cat(&[&yl, &ac_x], -1)?;
                let l = res
                    .sum_dims(&[], false)?
                    .add(&cat_t.sum_dims(&[], false)?)?;
                Ok((yl.dtype(), res.dtype(), cat_t.dtype(), l))
            },
        )??;
        assert_eq!(lin_dt, DType::BF16);
        assert_eq!(res_dt, DType::F32);
        assert_eq!(cat_dt, DType::F32);
        loss.backward()?;
        assert_eq!(ac_x.grad().unwrap().dtype(), DType::F32);
        assert!(ac_x
            .grad()
            .unwrap()
            .to_f32_vec()?
            .iter()
            .all(|v| v.is_finite()));
        for p in ac_lin.parameters() {
            assert_eq!(p.grad().unwrap().dtype(), DType::F32);
            assert!(p
                .grad()
                .unwrap()
                .to_f32_vec()?
                .iter()
                .all(|v| v.is_finite()));
        }
    }

    // 17. Auditor 2 Major #3: chunked fused_linear_cross_entropy on direct F16 where chunk sum > 65504
    {
        let n_big = 7000usize;
        let x_data: Vec<f32> = (0..n_big).flat_map(|_| [1.0f32, 0.0f32]).collect();
        let x16 = Tensor::from_f32(&x_data, &[n_big, 2], Device::Cpu)?.to_dtype(DType::F16)?;
        let w16 = Tensor::from_f32(
            &[0.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0],
            &[4, 2],
            Device::Cpu,
        )?
        .to_dtype(DType::F16)?;
        let t_big = Tensor::from_i32(&vec![0i32; n_big], &[n_big], Device::Cpu)?;
        let l_big =
            x16.fused_linear_cross_entropy(&w16, None, &t_big, CrossEntropyOpts::default(), n_big)?;
        let v_big = l_big.item_f32()?;
        let expected_ce = (1.0f64 + 3.0 * 10.0f64.exp()).ln() as f32;
        assert!(
            v_big.is_finite() && (v_big - expected_ce).abs() < 0.1,
            "chunked F16 fused_linear_cross_entropy overflowed: got {v_big}, expected ~{expected_ce}"
        );
    }

    // 18. Auditor 2 Minor #2 & #5: 0-D var_ext(dim=0, correction=2) NaN grad & non-float/inference requires_grad clamping
    {
        let s0 = Tensor::from_f32(&[3.0], &[], Device::Cpu)?.with_requires_grad(true);
        s0.var_ext(&[0], 2, false)?.backward()?;
        assert!(s0.grad().unwrap().to_f32_vec()?[0].is_nan());

        let i32_t = Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?.with_requires_grad(true);
        assert!(!i32_t.requires_grad());
        let inf_t = inference_mode(|| Tensor::ones(&[2], DType::F32, Device::Cpu))?;
        assert!(!inf_t.with_requires_grad(true).requires_grad());
    }
    Ok(())
}
