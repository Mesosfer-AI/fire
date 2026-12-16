#![forbid(unsafe_code)]

use std::sync::Mutex;

use fire::backend::cuda::kernels_wave10::CudaReduceOp;
use fire::backend::cuda::ops_dispatch::{
    existing_cuda_context, install_test_cuda_context, new_mock_cuda_context,
    remove_test_cuda_context,
};
use fire::backend::{execution_stats, CrossEntropyOpts, ReduceOp, ReductionMode, SdpaOpts};
use fire::nn::rope_kv::{apply_rotary_emb, KVCache};
use fire::nn::{Embedding, Linear, RMSNorm};
use fire::optim::{AdamW, AdamWConfig, Muon, MuonConfig};
use fire::tensor::{flex_attention_with_lse, no_grad, CompareOp, FlexScoreMod, Tensor};
use fire::types::{DType, Device, FireResult};

static FULL_NANOCHAT_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn cuda_muon_subtract_reuses_parameter_storage() -> FireResult<()> {
    let ordinal = 982;
    let _guard = MockCudaGuard::install(ordinal)?;
    let ctx = existing_cuda_context(ordinal).unwrap();
    let dev = Device::Cuda(ordinal);
    let p = Tensor::deterministic_sin(&[4, 13, 16], 7., 1., dev)?;
    let delta = Tensor::deterministic_sin(&[4, 13, 16], 5., 0.1, dev)?;
    let expected = p.sub(&delta)?.to_f32_vec()?;
    let version = p.storage_version();
    let before = ctx.memory_stats().alloc_calls;
    no_grad(|| p.sub_(&delta, 1.0))?;
    assert_eq!(ctx.memory_stats().alloc_calls, before);
    assert_eq!(p.storage_version(), version + 1);
    assert_eq!(p.to_f32_vec()?, expected);
    Ok(())
}

#[test]
fn cuda_attention_pack_preserves_offsets_and_head_order() -> FireResult<()> {
    let ordinal = 981;
    let _guard = MockCudaGuard::install(ordinal)?;
    for dtype in [DType::F16, DType::F32] {
        for d in [63, 64, 128] {
            let run = |dev| -> FireResult<Vec<u8>> {
                Tensor::deterministic_sin(&[3, 17, 6, d], 17., 0.5, dev)?
                    .to_dtype(dtype)?
                    .narrow(0, 1, 2)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .to_bytes()
            };
            assert_eq!(run(Device::Cuda(ordinal))?, run(Device::Cpu)?);
        }
    }
    Ok(())
}

#[test]
fn cuda_projection_backward_avoids_per_batch_weight_gradients() -> FireResult<()> {
    let _lock = FULL_NANOCHAT_LOCK.lock().unwrap();
    let ordinal = 984;
    let _guard = MockCudaGuard::install(ordinal)?;
    let ctx = existing_cuda_context(ordinal).unwrap();
    for dtype in [DType::F32, DType::F16] {
        for transposed in [false, true] {
            let run = |dev| -> FireResult<(Vec<f32>, Vec<f32>)> {
                let x = Tensor::deterministic_sin(&[5, 3, 16], 7., 0.2, dev)?
                    .to_dtype(dtype)?
                    .narrow(0, 1, 4)?
                    .detach()
                    .with_requires_grad(true);
                let shape = if transposed { [32, 16] } else { [16, 32] };
                let w = Tensor::deterministic_sin(&shape, 11., 0.3, dev)?
                    .to_dtype(dtype)?
                    .with_requires_grad(true);
                let rhs = if transposed {
                    w.transpose(0, 1)?
                } else {
                    w.clone()
                };
                let y = x.matmul(&rhs)?;
                let dy = Tensor::deterministic_sin(&[4, 3, 32], 31., 0.15, dev)?.to_dtype(dtype)?;
                ctx.reset_peak_memory();
                let base = ctx.memory_stats().active_bytes;
                y.backward_with_grad(dy)?;
                let dx = x.grad().unwrap();
                let dw = w.grad().unwrap();
                if dev == Device::Cuda(ordinal) {
                    let extra = ctx.memory_stats().peak_active_bytes - base;
                    assert!(
                        extra < 4 * 16 * 32 * dtype.byte_size(),
                        "projection used {extra} bytes"
                    );
                    assert!(dw.is_contiguous());
                }
                Ok((
                    dx.to_dtype(DType::F32)?.to_f32_vec()?,
                    dw.to_dtype(DType::F32)?.to_f32_vec()?,
                ))
            };
            let (dx, dw) = run(Device::Cpu)?;
            let (gx, gw) = run(Device::Cuda(ordinal))?;
            let tol = if dtype == DType::F32 { 1e-6 } else { 0.001 };
            assert_f32_close("projection input", &dx, &gx, tol);
            assert_f32_close("projection weight", &dw, &gw, tol);
        }
    }
    Ok(())
}

#[test]
fn fp16_query_tiles_preserve_lse_and_accumulate_key_gradients() -> FireResult<()> {
    let _lock = FULL_NANOCHAT_LOCK.lock().unwrap();
    let ordinal = 986;
    let _cuda = MockCudaGuard::install(ordinal)?;
    let ctx = existing_cuda_context(ordinal).unwrap();
    let tiled =
        std::env::var_os("FIRE_CUDA_TILED_ATTN").as_deref() == Some(std::ffi::OsStr::new("1"));
    for (len, mask) in [
        (512, FlexScoreMod::Causal),
        (273, FlexScoreMod::SlidingWindow { window: 37 }),
        (265, FlexScoreMod::Noop),
    ] {
        let run = |dev| -> FireResult<Vec<Vec<f32>>> {
            let make = |seed| -> FireResult<Tensor> {
                Ok(Tensor::deterministic_sin(&[1, 2, len, 4], seed, 0.4, dev)?
                    .to_dtype(DType::F16)?
                    .with_requires_grad(true))
            };
            let (q, k, v) = (make(3.)?, make(7.)?, make(11.)?);
            let bias;
            let score = if matches!(mask, FlexScoreMod::Noop) {
                bias = FlexScoreMod::BiasTensor {
                    bias: Tensor::deterministic_sin(&[len, len], 31., 0.8, dev)?
                        .to_dtype(DType::F16)?,
                };
                &bias
            } else {
                &mask
            };
            let (out, lse) = flex_attention_with_lse(&q, &k, &v, Some(score), None, None, false)?;
            let go = Tensor::deterministic_sin(&[1, 2, len, 4], 13., 0.25, dev)?;
            let loss = out.to_dtype(DType::F32)?.mul(&go)?.sum_dims(&[], false)?;
            ctx.reset_peak_memory();
            let base = ctx.memory_stats().active_bytes;
            loss.backward()?;
            if dev == Device::Cuda(ordinal) && tiled && len == 512 {
                let extra = ctx.memory_stats().peak_active_bytes - base;
                assert!(
                    extra < 3 * 1024 * 1024,
                    "expected tiled scratch, got {extra}"
                );
            }
            [
                out,
                lse,
                q.grad().unwrap(),
                k.grad().unwrap(),
                v.grad().unwrap(),
            ]
            .iter()
            .map(|x| x.to_dtype(DType::F32)?.to_f32_vec())
            .collect()
        };
        let cpu = run(Device::Cpu)?;
        let before = execution_stats().cpu_fallback_ops;
        let gpu = run(Device::Cuda(ordinal))?;
        assert_eq!(execution_stats().cpu_fallback_ops, before);
        for (name, (expected, got)) in ["out", "lse", "dq", "dk", "dv"]
            .iter()
            .zip(cpu.iter().zip(&gpu))
        {
            assert_f32_close(name, expected, got, 0.002);
        }
    }
    Ok(())
}

#[test]
fn fp16_attention_reuses_dp_for_probabilities_across_tiles() -> FireResult<()> {
    let _lock = FULL_NANOCHAT_LOCK.lock().unwrap();
    let ordinal = 985;
    let _cuda = MockCudaGuard::install(ordinal)?;
    let ctx = existing_cuda_context(ordinal).unwrap();
    // Odd sequence length, multiple KV heads and GQA exercise both row and batch pitches.
    let run = |device| -> FireResult<Vec<Vec<f32>>> {
        let make = |heads, seed| -> FireResult<Tensor> {
            Ok(
                Tensor::deterministic_sin(&[1, heads, 257, 4], seed, 0.4, device)?
                    .to_dtype(DType::F16)?
                    .with_requires_grad(true),
            )
        };
        let (q, k, v) = (make(4, 3.)?, make(2, 5.)?, make(2, 7.)?);
        let (out, _) =
            flex_attention_with_lse(&q, &k, &v, Some(&FlexScoreMod::Causal), None, None, true)?;
        let loss = out.to_dtype(DType::F32)?.sum_dims(&[], false)?;
        ctx.reset_peak_memory();
        let base = ctx.memory_stats().active_bytes;
        loss.backward()?;
        if device == Device::Cuda(ordinal) {
            let extra = ctx.memory_stats().peak_active_bytes - base;
            // Two FP32 score matrices plus linear-sized casts and outputs.
            assert!(extra < 9 * 4 * 257 * 257, "backward scratch {extra} bytes");
        }
        [&q, &k, &v]
            .iter()
            .map(|x| x.grad().unwrap().to_dtype(DType::F32)?.to_f32_vec())
            .collect()
    };
    let reference = run(Device::Cpu)?;
    let actual = run(Device::Cuda(ordinal))?;
    for (expected, got) in reference.iter().zip(&actual) {
        assert_f32_close("fp16 GQA backward", expected, got, 0.005);
    }
    Ok(())
}

struct MockCudaGuard {
    ordinal: usize,
}

impl MockCudaGuard {
    fn install(ordinal: usize) -> FireResult<Self> {
        let ctx = new_mock_cuda_context(ordinal)?;
        install_test_cuda_context(ordinal, ctx);
        Ok(Self { ordinal })
    }
}

impl Drop for MockCudaGuard {
    fn drop(&mut self) {
        let _ = remove_test_cuda_context(self.ordinal);
    }
}

#[test]
fn cuda_fused_adamw_matches_eager_moments_and_parameter_updates() -> FireResult<()> {
    let ordinal = 886;
    let _cuda = MockCudaGuard::install(ordinal)?;
    let device = Device::Cuda(ordinal);
    let context = existing_cuda_context(ordinal).expect("installed CUDA context");
    let param = Tensor::from_f32(&[-1., 0.25, 2., -0.25], &[4], device)?;
    let first = Tensor::zeros(&[4], DType::F32, device)?;
    let second = Tensor::zeros(&[4], DType::F32, device)?;
    let eager_p = param.clone_tensor()?;
    let eager_m = first.clone_tensor()?;
    let eager_v = second.clone_tensor()?;

    no_grad(|| -> FireResult<()> {
        for (step, lerp) in [0.2f32, 0.75, 0.5].into_iter().enumerate() {
            let grad = Tensor::from_f32(&[-0.5, 0., 2.0 - step as f32, 0.125], &[4], device)?;
            let c = [
                0.9999f32,
                lerp,
                0.04,
                0.08 + step as f32 * 0.02,
                1e-8,
                -0.01,
            ];
            let calls = context.memory_stats().alloc_calls;
            let versions = [
                param.storage_version(),
                first.storage_version(),
                second.storage_version(),
            ];
            assert!(param.try_adamw_f32_cuda_(&grad, &first, &second, c)?);
            assert_eq!(context.memory_stats().alloc_calls, calls);
            assert_eq!(grad.storage_version(), 0);
            assert_eq!(
                [
                    param.storage_version(),
                    first.storage_version(),
                    second.storage_version()
                ],
                versions.map(|v| v + 1)
            );

            eager_p.mul_scalar_(f64::from(c[0]))?;
            eager_m.lerp_scalar_(&grad, f64::from(c[1]))?;
            eager_v.lerp_scalar_(&grad.square()?, f64::from(c[2]))?;
            let denom = eager_v
                .div(&Tensor::full(&[], c[3], device)?)?
                .sqrt()?
                .add(&Tensor::full(&[], c[4], device)?)?;
            eager_p.add_(&eager_m.div(&denom)?, f64::from(c[5]))?;
            for (actual, reference) in [(&param, &eager_p), (&first, &eager_m), (&second, &eager_v)]
            {
                for (a, b) in actual
                    .to_f32_vec()?
                    .into_iter()
                    .zip(reference.to_f32_vec()?)
                {
                    assert!((a - b).abs() <= 2e-7, "step {step}: {a} vs {b}");
                }
            }
        }

        let grad = Tensor::ones(&[4], DType::F32, device)?;
        let version = param.storage_version();
        let c = [1., 0.2, 0.04, 0.04, 1e-8, -0.01];
        assert!(!param.try_adamw_f32_cuda_(&grad, &param, &second, c)?);
        assert!(!param.try_adamw_f32_cuda_(&grad, &first, &second, [f32::NAN; 6])?);
        assert_eq!(param.storage_version(), version);
        Ok(())
    })
}

#[test]
fn cuda_fused_adamw_rounds_the_update_like_python_add_inplace() -> FireResult<()> {
    let ordinal = 887;
    let _cuda = MockCudaGuard::install(ordinal)?;
    check_cuda_fused_adamw_rounding(Device::Cuda(ordinal))
}

#[test]
#[ignore = "requires a physical CUDA device and NVRTC"]
fn cuda_fused_adamw_rounds_the_update_on_real_device() -> FireResult<()> {
    check_cuda_fused_adamw_rounding(Device::Cuda(0))
}

fn check_cuda_fused_adamw_rounding(device: Device) -> FireResult<()> {
    no_grad(|| -> FireResult<()> {
        let c = [1.0, 0.2, 0.05, 0.05, 1e-10, -0.1];
        let grad = Tensor::from_f32(&[2.0f32.powi(-24); 2], &[2], device)?;
        let first = Tensor::zeros(&[2], DType::F32, device)?;
        let second = Tensor::zeros(&[2], DType::F32, device)?;
        let eager_m = first.clone_tensor()?;
        let eager_v = second.clone_tensor()?;
        eager_m.lerp_scalar_(&grad, f64::from(c[1]))?;
        eager_v.lerp_scalar_(&grad.square()?, f64::from(c[2]))?;
        let denom = eager_v
            .div(&Tensor::full(&[], c[3], device)?)?
            .sqrt()?
            .add(&Tensor::full(&[], c[4], device)?)?;
        let update = eager_m.div(&denom)?;
        // The first element cancels the rounded multiply. The second lands at an
        // FP16 midpoint when rounded like eager, but just above it with FMA.
        let cancellation = -update
            .mul(&Tensor::full(&[], c[5], device)?)?
            .to_f32_vec()?[0];
        let param = Tensor::from_f32(&[cancellation, f32::from_bits(0x3da8f433)], &[2], device)?;
        let eager_param = param.clone_tensor()?;
        eager_param.add_(&update, f64::from(c[5]))?;
        assert_eq!(eager_param.to_f32_vec()?[0], 0.0);
        assert_eq!(
            eager_param.to_dtype(DType::F16)?.to_f32_vec()?,
            [0.0, 0.0625]
        );

        assert!(param.try_adamw_f32_cuda_(&grad, &first, &second, c)?);
        assert_eq!(param.to_f32_vec()?, eager_param.to_f32_vec()?);
        assert_eq!(param.to_dtype(DType::F16)?.to_f32_vec()?, [0.0, 0.0625]);
        assert_eq!(first.to_f32_vec()?, eager_m.to_f32_vec()?);
        assert_eq!(second.to_f32_vec()?, eager_v.to_f32_vec()?);
        Ok(())
    })
}

#[test]
fn cuda_copy_stacked_slices_without_temporary() -> FireResult<()> {
    let ordinal = 983;
    let _guard = MockCudaGuard::install(ordinal)?;
    let dev = Device::Cuda(ordinal);
    let ctx = existing_cuda_context(ordinal).unwrap();
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let stack = Tensor::from_f32(&[1., 2., 3., 4., 5., 6.], &[3, 2], dev)?.to_dtype(dtype)?;
        let dst = Tensor::zeros(&[2], dtype, dev)?;
        let version = dst.storage_version();
        let before = ctx.memory_stats().alloc_calls;
        for i in 0..3 {
            let slice = stack.narrow(0, i, 1)?.view(&[2])?;
            dst.copy_(&slice)?;
        }
        assert_eq!(ctx.memory_stats().alloc_calls, before);
        assert_eq!(dst.storage_version(), version + 3);
        assert_eq!(dst.to_dtype(DType::F32)?.to_f32_vec()?, [5., 6.]);
        stack.narrow(0, 1, 1)?.copy_(&dst.view(&[1, 2])?)?;
        assert_eq!(
            stack.to_dtype(DType::F32)?.to_f32_vec()?,
            [1., 2., 5., 6., 5., 6.]
        );
        stack.narrow(0, 1, 2)?.copy_(&stack.narrow(0, 0, 2)?)?;
        assert_eq!(
            stack.to_dtype(DType::F32)?.to_f32_vec()?,
            [1., 2., 1., 2., 5., 6.]
        );
    }
    Ok(())
}

#[test]
fn cuda_lerp_scalar_inplace_updates_contiguous_views_without_allocating() -> FireResult<()> {
    let ordinal = 884;
    let _cuda = MockCudaGuard::install(ordinal)?;
    let device = Device::Cuda(ordinal);
    let context = existing_cuda_context(ordinal).expect("installed CUDA context");
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let base = Tensor::from_f32(&[9., 0., 2., 4., 9.], &[5], device)?.to_dtype(dtype)?;
        let end = Tensor::from_f32(&[6., 6., 8., 10., 6.], &[5], device)?.to_dtype(dtype)?;
        let dst = base.narrow(0, 1, 3)?;
        let src = end.narrow(0, 1, 3)?;
        let version = base.storage_version();
        let alloc_calls = context.memory_stats().alloc_calls;

        dst.lerp_scalar_(&src, 0.25)?;

        assert_eq!(context.memory_stats().alloc_calls, alloc_calls, "{dtype}");
        assert_eq!(base.storage_version(), version + 1);
        assert_eq!(base.to_f32_vec()?, [9., 1.5, 3.5, 5.5, 9.]);
        assert_eq!(end.to_f32_vec()?, [6., 6., 8., 10., 6.]);
    }

    let empty = Tensor::zeros(&[0, 2], DType::F32, device)?;
    let end = Tensor::zeros(&[0, 2], DType::F32, device)?;
    let version = empty.storage_version();
    empty.lerp_scalar_(&end, 0.25)?;
    assert_eq!(empty.storage_version(), version + 1);
    Ok(())
}

struct NanoChatStepOut {
    loss: f32,
    wq: Vec<f32>,
    kv: Vec<f32>,
    manual_rope: Vec<f32>,
}

fn run_nanochat_step(dev: Device) -> FireResult<NanoChatStepOut> {
    let (b, t, d, h_q, h_kv, head_dim, vocab) =
        (2usize, 6usize, 16usize, 4usize, 2usize, 4usize, 32usize);

    let tokens_i64: Vec<i64> = (0..(b * t)).map(|i| ((i * 5 + 1) % vocab) as i64).collect();
    let targets_i64: Vec<i64> = (0..(b * t))
        .map(|i| {
            if i % 5 == 0 {
                -1
            } else {
                ((i * 7 + 3) % vocab) as i64
            }
        })
        .collect();

    let emb_f32 = Embedding::new(vocab, d, 201, dev)?;
    let emb_f16 = Embedding::from_weight(
        emb_f32
            .weight()
            .detach()
            .to_dtype(DType::F16)?
            .with_requires_grad(true),
    )?;
    let norm_in = RMSNorm::new(d, 1e-5, dev)?;
    let norm_qk = RMSNorm::new_unweighted(head_dim, 1e-5)?;
    let wq = Linear::new(d, h_q * head_dim, false, 202, dev)?;
    let wk = Linear::new(d, h_kv * head_dim, false, 203, dev)?;
    let wv = Linear::new(d, h_kv * head_dim, false, 204, dev)?;
    let wo = Linear::new(h_q * head_dim, d, false, 205, dev)?;
    let fc1 = Linear::new(d, 2 * d, false, 206, dev)?;
    let fc2 = Linear::new(2 * d, d, false, 207, dev)?;
    let lm_head = Linear::new(d, vocab, false, 208, dev)?;

    let tokens = Tensor::from_i64(&tokens_i64, &[b, t], dev)?;
    let targets = Tensor::from_i64(&targets_i64, &[b * t], dev)?;
    let cos_manual = Tensor::deterministic_sin(&[1, 1, t, head_dim / 2], 31.0, 0.5, dev)?;
    let sin_manual = Tensor::deterministic_sin(&[1, 1, t, head_dim / 2], 37.0, 0.5, dev)?;
    let k_new = Tensor::deterministic_sin(&[b, h_kv, 2, head_dim], 41.0, 0.4, dev)?;
    let kv_buf = Tensor::zeros(&[b, h_kv, 6, head_dim], DType::F32, dev)?;
    let mut kv_cache = KVCache::new(1, b, h_kv, 6, head_dim, DType::F32, dev)?;

    let mut adamw = AdamW::new(
        vec![
            emb_f32.weight().clone(),
            emb_f16.weight().clone(),
            norm_in.weight().expect("weighted rmsnorm").clone(),
            lm_head.weight().clone(),
        ],
        AdamWConfig {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
        },
    );
    let mut muon = Muon::new(
        vec![
            wq.weight().clone(),
            wk.weight().clone(),
            wv.weight().clone(),
            wo.weight().clone(),
            fc1.weight().clone(),
            fc2.weight().clone(),
        ],
        MuonConfig {
            lr: 2e-2,
            weight_decay: 0.01,
            momentum: 0.95,
            nesterov: true,
            ns_steps: 3,
            ..MuonConfig::default()
        },
    )?;

    // Snapshot fallback counter right before the full training step.
    let before = execution_stats();

    // 1. Embedding lookup (I64 -> F32 and F16)
    let h = emb_f32
        .forward_indices(&tokens)?
        .add(&emb_f16.forward_indices(&tokens)?.to_dtype(DType::F32)?)?;

    // 2. RMSNorm (weighted) + 3D Linear (x @ w.t())
    let h_norm = norm_in.forward(&h)?;
    let q = wq
        .forward(&h_norm)?
        .reshape(&[b, t, h_q, head_dim])?
        .transpose(1, 2)?;
    let k = wk
        .forward(&h_norm)?
        .reshape(&[b, t, h_kv, head_dim])?
        .transpose(1, 2)?;
    let v = wv
        .forward(&h_norm)?
        .reshape(&[b, t, h_kv, head_dim])?
        .transpose(1, 2)?;

    // 3. RMSNorm (weightless QK-Norm) + Fused CUDA RoPE (forward + backward)
    //    and Manual NanoChat RoPE forward (`narrow` + broadcast `mul`/`add`/`sub` + `cat`).
    let q_norm = norm_qk.forward(&q)?;
    let k_norm = norm_qk.forward(&k)?;
    let q_rope = apply_rotary_emb(&q_norm, 10_000.0, 0)?;
    let k_rope = apply_rotary_emb(&k_norm, 10_000.0, 0)?;
    let manual_rope_out = no_grad(|| -> FireResult<Tensor> {
        let half = head_dim / 2;
        let q1 = q_norm.narrow(3, 0, half)?;
        let q2 = q_norm.narrow(3, half, half)?;
        Tensor::cat(
            &[
                &q1.mul(&cos_manual)?.sub(&q2.mul(&sin_manual)?)?,
                &q2.mul(&cos_manual)?.add(&q1.mul(&sin_manual)?)?,
            ],
            3,
        )
    })?;

    // 4. SDPA (is_causal=true, enable_gqa=true, window_size=Some(4))
    let attn = q_rope.sdpa_ext(
        &k_rope,
        &v,
        SdpaOpts {
            is_causal: true,
            scale: None,
            enable_gqa: true,
            window_size: Some(4),
        },
    )?;
    let x1 = h.add(&wo.forward(&attn.transpose(1, 2)?.contiguous()?.reshape(&[b, t, d])?)?)?;

    // 5. MLP ReLU^2 via both relu().square() and relu().pow_scalar(2.0)
    let mlp_pre = fc1.forward(&x1)?;
    let mlp_act = mlp_pre
        .relu()?
        .square()?
        .add(&mlp_pre.relu()?.pow_scalar(2.0)?)?;
    let x2 = x1.add(&fc2.forward(&mlp_act)?)?;

    // 6. Logit softcap (tanh) + CrossEntropy (ignore_index = -1)
    let cap = Tensor::full(&[1], 15.0, dev)?;
    let logits = lm_head
        .forward(&x2)?
        .reshape(&[b * t, vocab])?
        .div(&cap)?
        .tanh()?
        .mul(&cap)?;
    let loss = logits.cross_entropy_ext(
        &targets,
        CrossEntropyOpts {
            ignore_index: -1,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.0,
        },
    )?;

    // 7. Full backward
    loss.backward()?;

    // 8. AdamW::step() + Muon::step() (BF16 Newton-Schulz) + manual NanoChat inplace/norm ops
    adamw.step()?;
    muon.step()?;

    no_grad(|| -> FireResult<()> {
        let m_buf = Tensor::zeros(&[2, 4, 4], DType::F32, dev)?;
        let g_buf = Tensor::full(&[2, 4, 4], 0.5, dev)?;
        m_buf.lerp_scalar_(&g_buf, 0.05)?;
        m_buf.mul_(&Tensor::full(&[1], 0.99, dev)?)?;
        m_buf.add_(&g_buf, 0.1)?;
        let _norm = m_buf
            .vector_norm(2.0, &[-2, -1], false)?
            .clamp(Some(1e-7), None)?;

        // 9. Strided KV-cache slice write (direct narrow().copy_() + KVCache::update_and_advance)
        kv_buf.narrow(2, 2, 2)?.copy_(&k_new)?;
        let _ = kv_cache.update_and_advance(0, &k_new, &k_new)?;
        let _ = kv_cache.update_and_advance(0, &k_new, &k_new)?;
        Ok(())
    })?;

    let after = execution_stats();
    if matches!(dev, Device::Cuda(_)) {
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "Full mock-CUDA NanoChat training step must hit 0 CPU fallbacks"
        );
        assert!(after.cuda_ops > before.cuda_ops);
    }

    let loss_val = loss.item_f32()?;
    let wq_vals = wq.weight().to_f32_vec()?;
    let kv_vals = kv_buf.narrow(2, 2, 2)?.contiguous()?.to_f32_vec()?;
    let manual_rope_vals = manual_rope_out.to_f32_vec()?;
    Ok(NanoChatStepOut {
        loss: loss_val,
        wq: wq_vals,
        kv: kv_vals,
        manual_rope: manual_rope_vals,
    })
}

#[test]
fn full_nanochat_training_step_mock_cuda_zero_fallback_and_cpu_parity() -> FireResult<()> {
    let _lock = FULL_NANOCHAT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ord = 885;
    let _guard = MockCudaGuard::install(ord)?;
    let cuda_dev = Device::Cuda(ord);

    let cpu = run_nanochat_step(Device::Cpu)?;
    let cuda = run_nanochat_step(cuda_dev)?;

    assert!(
        (cpu.loss - cuda.loss).abs() <= 1e-3,
        "loss mismatch cpu={} vs cuda={}",
        cpu.loss,
        cuda.loss
    );
    assert_eq!(cpu.wq.len(), cuda.wq.len());
    for (i, (&a, &b)) in cpu.wq.iter().zip(&cuda.wq).enumerate() {
        assert!(
            (a - b).abs() <= 5e-3,
            "wq[{i}] mismatch cpu={a} vs cuda={b}"
        );
    }
    assert_eq!(cpu.kv.len(), cuda.kv.len());
    for (i, (&a, &b)) in cpu.kv.iter().zip(&cuda.kv).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6,
            "kv[{i}] mismatch cpu={a} vs cuda={b}"
        );
    }
    assert_eq!(cpu.manual_rope.len(), cuda.manual_rope.len());
    for (i, (&a, &b)) in cpu.manual_rope.iter().zip(&cuda.manual_rope).enumerate() {
        assert!(
            (a - b).abs() <= 1e-5,
            "manual_rope[{i}] mismatch cpu={a} vs cuda={b}"
        );
    }
    Ok(())
}

type AttnRunOut = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

struct Wave2Out {
    bools: Vec<Vec<bool>>,
    f32_vecs: Vec<Vec<f32>>,
    i64_vecs: Vec<Vec<i64>>,
    attn_runs: Vec<AttnRunOut>,
}

fn cmp_scalar(t: &Tensor, op: CompareOp, val: f64) -> FireResult<Tensor> {
    match op {
        CompareOp::Eq => t.eq_scalar(val),
        CompareOp::Ne => t.ne_scalar(val),
        CompareOp::Lt => t.lt_scalar(val),
        CompareOp::Le => t.le_scalar(val),
        CompareOp::Gt => t.gt_scalar(val),
        CompareOp::Ge => t.ge_scalar(val),
    }
}

fn run_wave2_p2_suite(dev: Device) -> FireResult<Wave2Out> {
    let mut bools = Vec::new();
    let mut f32_vecs = Vec::new();
    let mut i64_vecs = Vec::new();
    let mut attn_runs = Vec::new();

    // Pre-build host-uploaded test fixtures before snapshotting `cpu_fallback_ops` so we only
    // verify the Wave 2 on-device ops themselves hit zero CPU fallbacks.
    let f32_special = Tensor::from_f32(
        &[
            -2.0,
            -0.0,
            0.0,
            1.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            3.0,
        ],
        &[2, 4],
        dev,
    )?;
    let f16_vals = Tensor::from_f32(&[-1.5, -0.25, 0.0, 0.25, 1.0, 2.5], &[2, 3], dev)?
        .to_dtype(DType::F16)?;
    let i32_vals = Tensor::from_i32(&[-5, 0, 2, 3, 10, i32::MAX], &[2, 3], dev)?;
    let u8_vals = Tensor::from_bytes(&[0u8, 1, 2, 3, 254, 255], &[2, 3], DType::U8, dev)?;
    let i64_vals = Tensor::from_i64(&[i64::MIN, -1, 0, 1, i64::MAX - 1, i64::MAX], &[6], dev)?;
    let u64_vals = Tensor::from_u64(&[0, 1, 2, (i64::MAX as u64), u64::MAX], &[5], dev)?;
    let f64_edge = Tensor::from_f64(
        &[
            (i64::MAX as f64) - 2048.0,
            i64::MAX as f64, // 2^63 > i64::MAX!
            (i64::MIN as f64),
            f64::NAN,
            f64::INFINITY,
            0.0,
        ],
        &[6],
        dev,
    )?;
    let red_f32 = Tensor::deterministic_sin(&[2, 64, 128], 11.0, 0.7, dev)?;
    let red_f16 = red_f32.to_dtype(DType::F16)?;
    let q_base = Tensor::deterministic_sin(&[1, 4, 36, 16], 13.0, 0.35, dev)?;
    let k_base = Tensor::deterministic_sin(&[1, 2, 36, 16], 17.0, 0.35, dev)?;
    let v_base = Tensor::deterministic_sin(&[1, 2, 36, 16], 19.0, 0.35, dev)?;
    let dy_base = Tensor::deterministic_sin(&[1, 4, 36, 16], 23.0, 0.25, dev)?;

    let mut bias_all_masked_row0 = vec![0.0f32; 36 * 36];
    for val in bias_all_masked_row0.iter_mut().take(36) {
        *val = f32::NEG_INFINITY;
    }
    for r in 1..36 {
        for c in 0..36 {
            if c > r || r - c >= 8 {
                bias_all_masked_row0[r * 36 + c] = f32::NEG_INFINITY;
            } else {
                bias_all_masked_row0[r * 36 + c] = -0.05 * ((r - c) as f32);
            }
        }
    }
    let bias_2d_f32 = Tensor::from_f32(&bias_all_masked_row0, &[36, 36], dev)?;

    let before = execution_stats();

    // 1. On-device arange / arange_i64 + broadcast sliding-window mask pattern
    let row = Tensor::arange_i64(0, 8, 1, DType::I64, dev)?.reshape(&[8, 1])?;
    let col = Tensor::arange_i64(0, 8, 1, DType::I64, dev)?.reshape(&[1, 8])?;
    let causal_mask = col.compare(CompareOp::Le, &row)?;
    let diff = row.to_dtype(DType::F32)?.sub(&col.to_dtype(DType::F32)?)?;
    let win_mask = diff.compare_scalar_i64(CompareOp::Lt, 4)?;
    let sw_mask = causal_mask.logical_and(&win_mask)?;
    let inv_sw = sw_mask.logical_not()?;
    let or_mask = sw_mask.logical_or(&inv_sw)?;
    bools.push(sw_mask.to_bool_vec()?);
    bools.push(inv_sw.to_bool_vec()?);
    bools.push(or_mask.to_bool_vec()?);

    let ar_f32 = Tensor::arange(-1.5, 4.5, 0.75, DType::F32, dev)?;
    let ar_i64 = Tensor::arange_i64(10, -4, -3, DType::I64, dev)?;
    f32_vecs.push(ar_f32.to_f32_vec()?);
    i64_vecs.push(ar_i64.to_i64_vec()?);

    // 2. Scalar & tensor comparisons, NaN/Inf predicates, integer/f64 boundary exactness
    bools.push(f32_special.isnan()?.to_bool_vec()?);
    bools.push(f32_special.isinf()?.to_bool_vec()?);
    bools.push(f32_special.ge_scalar(0.0)?.to_bool_vec()?);
    bools.push(f32_special.ne_scalar(0.0)?.to_bool_vec()?);
    bools.push(f32_special.lt_scalar(f64::NAN)?.to_bool_vec()?);
    bools.push(f32_special.ne_scalar(f64::NAN)?.to_bool_vec()?);
    bools.push(f16_vals.ge_scalar(0.0)?.to_bool_vec()?);
    for op in [
        CompareOp::Eq,
        CompareOp::Ne,
        CompareOp::Lt,
        CompareOp::Le,
        CompareOp::Gt,
        CompareOp::Ge,
    ] {
        bools.push(cmp_scalar(&i32_vals, op, 2.5)?.to_bool_vec()?);
        bools.push(cmp_scalar(&u8_vals, op, 2.5)?.to_bool_vec()?);
        bools.push(i64_vals.compare_scalar_i64(op, i64::MAX)?.to_bool_vec()?);
        bools.push(u64_vals.compare_scalar_i64(op, -1)?.to_bool_vec()?);
        bools.push(f64_edge.compare_scalar_i64(op, i64::MAX)?.to_bool_vec()?);
    }

    // 3. Broadcast where_cond, masked_fill, strided masked_fill_, and self-aliased masked_fill_
    let zeros_8x8 = Tensor::zeros(&[8, 8], DType::F32, dev)?;
    let masked_bias = zeros_8x8.masked_fill(&inv_sw, f64::NEG_INFINITY)?;
    let row_f = Tensor::arange(0.0, 8.0, 1.0, DType::F32, dev)?.reshape(&[8, 1])?;
    let where_out = Tensor::where_cond(&sw_mask, &row_f, &zeros_8x8)?;
    f32_vecs.push(masked_bias.to_f32_vec()?);
    f32_vecs.push(where_out.to_f32_vec()?);

    no_grad(|| -> FireResult<()> {
        let buf = Tensor::zeros(&[4, 4], DType::F32, dev)?;
        let strided_view = buf.transpose(0, 1)?;
        let m4 = Tensor::from_bool(&[true, false, true, false], &[1, 4], dev)?;
        strided_view.masked_fill_(&m4, 7.5)?;
        f32_vecs.push(buf.to_f32_vec()?);

        // Self-aliased `masked_fill_` (`mask` shares the exact same storage as `self`).
        let self_bool = Tensor::from_bool(&[true, false, true, false], &[4], dev)?;
        let alias_mask = self_bool.reshape(&[4])?;
        self_bool.masked_fill_(&alias_mask, 0.0)?;
        bools.push(self_bool.to_bool_vec()?);
        Ok(())
    })?;

    // 4. Parallel 2-stage multi-axis & global reductions + contiguous axis coalescing (`axis = 8192`)
    f32_vecs.push(red_f32.sum_dims(&[-2, -1], true)?.to_f32_vec()?);
    f32_vecs.push(red_f32.mean_dims(&[-2, -1], false)?.to_f32_vec()?);
    f32_vecs.push(red_f32.sum_dims(&[], false)?.to_f32_vec()?);
    f32_vecs.push(red_f32.mean_dims(&[], false)?.to_f32_vec()?);
    f32_vecs.push(red_f32.vector_norm(2.0, &[-2, -1], true)?.to_f32_vec()?);
    f32_vecs.push(
        red_f16
            .sum_dims(&[-2, -1], true)?
            .to_dtype(DType::F32)?
            .to_f32_vec()?,
    );
    f32_vecs.push(
        red_f16
            .vector_norm(2.0, &[-2, -1], true)?
            .to_dtype(DType::F32)?
            .to_f32_vec()?,
    );
    let max_f32 = red_f32.with_view(|vx| {
        let (sh, buf) = fire::backend::run_reduce_dims(ReduceOp::Max, vx, &[1, 2], false)?;
        Ok(Tensor::from_storage_buffer(buf, sh, DType::F32))
    })?;
    f32_vecs.push(max_f32.to_f32_vec()?);

    // 5. FlashAttention-2 P2 forward + backward (multi-tile T=36 > 32, GQA 4/2, F32/F16/BF16,
    //    Noop/Causal/SlidingWindow/non-diff BiasTensor + all-masked row 0)
    for dt in [DType::F32, DType::F16, DType::BF16] {
        let bias_dt = bias_2d_f32.to_dtype(dt)?; // requires_grad == false -> exercises need_dbias == false!
        let dy_dt = dy_base.to_dtype(dt)?;
        let modes = [
            FlexScoreMod::Noop,
            FlexScoreMod::Causal,
            FlexScoreMod::SlidingWindow { window: 8 },
            FlexScoreMod::BiasTensor { bias: bias_dt },
        ];
        for sm in &modes {
            let q = q_base.detach().to_dtype(dt)?.with_requires_grad(true);
            let k = k_base.detach().to_dtype(dt)?.with_requires_grad(true);
            let v = v_base.detach().to_dtype(dt)?.with_requires_grad(true);
            let (out, lse) = flex_attention_with_lse(&q, &k, &v, Some(sm), None, None, true)?;
            let loss = out.mul(&dy_dt)?.sum_dims(&[], false)?;
            loss.backward()?;
            let out_v = out.to_dtype(DType::F32)?.to_f32_vec()?;
            let lse_v = lse.to_f32_vec()?;
            let dq_v = q
                .grad()
                .expect("q grad")
                .to_dtype(DType::F32)?
                .to_f32_vec()?;
            let dk_v = k
                .grad()
                .expect("k grad")
                .to_dtype(DType::F32)?
                .to_f32_vec()?;
            let dv_v = v
                .grad()
                .expect("v grad")
                .to_dtype(DType::F32)?
                .to_f32_vec()?;
            attn_runs.push((out_v, lse_v, dq_v, dk_v, dv_v));
        }
    }

    let after = execution_stats();
    if matches!(dev, Device::Cuda(_)) {
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "Wave 2 P2 mock-CUDA suite must hit 0 CPU fallbacks"
        );
        assert!(after.cuda_ops > before.cuda_ops);
    }

    Ok(Wave2Out {
        bools,
        f32_vecs,
        i64_vecs,
        attn_runs,
    })
}

fn assert_f32_close(label: &str, cpu: &[f32], cuda: &[f32], tol: f32) {
    assert_eq!(cpu.len(), cuda.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in cpu.iter().zip(cuda).enumerate() {
        if a.is_infinite() && b.is_infinite() && a.signum() == b.signum() {
            continue;
        }
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= tol,
            "{label}[{i}] mismatch cpu={a} vs cuda={b} (tol={tol})"
        );
    }
}

#[test]
fn wave2_p2_zero_fallback_compare_reduce_and_flash_attn_parity() -> FireResult<()> {
    let _lock = FULL_NANOCHAT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ord = 886;
    let _guard = MockCudaGuard::install(ord)?;
    let cuda_dev = Device::Cuda(ord);

    let cpu = run_wave2_p2_suite(Device::Cpu)?;
    let cuda = run_wave2_p2_suite(cuda_dev)?;

    assert_eq!(cpu.bools, cuda.bools, "Wave 2 bool outputs diverged");
    assert_eq!(cpu.i64_vecs, cuda.i64_vecs, "Wave 2 i64 outputs diverged");
    assert_eq!(cpu.f32_vecs.len(), cuda.f32_vecs.len());
    for (idx, (a, b)) in cpu.f32_vecs.iter().zip(&cuda.f32_vecs).enumerate() {
        assert_f32_close(&format!("f32_vec[{idx}]"), a, b, 1e-2);
    }

    assert_eq!(cpu.attn_runs.len(), cuda.attn_runs.len());
    for (idx, ((co, cl, cdq, cdk, cdv), (go, gl, gdq, gdk, gdv))) in
        cpu.attn_runs.iter().zip(&cuda.attn_runs).enumerate()
    {
        let dtype_idx = idx / 4; // 0=F32, 1=F16, 2=BF16
        let mode_idx = idx % 4; // 3 = BiasTensor with all-masked row 0
        let tol = match dtype_idx {
            0 => 1e-3,
            1 => 2e-2,
            _ => 4e-2,
        };
        assert_f32_close(&format!("attn[{idx}].out"), co, go, tol);
        assert_f32_close(&format!("attn[{idx}].lse"), cl, gl, tol);
        assert_f32_close(&format!("attn[{idx}].dq"), cdq, gdq, tol);
        assert_f32_close(&format!("attn[{idx}].dk"), cdk, gdk, tol);
        assert_f32_close(&format!("attn[{idx}].dv"), cdv, gdv, tol);
        if mode_idx == 3 {
            // Verify all-masked row 0 has exact zero output and zero dq across all 4 heads (no NaN).
            for h in 0..4 {
                let row0 = h * 36 * 16;
                for d in 0..16 {
                    assert_eq!(go[row0 + d], 0.0, "attn[{idx}] row0 out must be 0");
                    assert_eq!(gdq[row0 + d], 0.0, "attn[{idx}] row0 dq must be 0");
                }
            }
        }
    }

    // Directly verify 2-stage parallel `CudaReduceOp::Min` on `axis = 8192` vs CPU `min_dim`.
    let red_cpu = Tensor::deterministic_sin(&[2, 8192], 11.0, 0.7, Device::Cpu)?;
    let (min_cpu, _) = red_cpu.min_dim(-1, false)?;
    let ctx = existing_cuda_context(ord).expect("mock cuda ctx");
    let in_buf = ctx.alloc_from_bytes(&red_cpu.to_bytes()?)?;
    let mut out_buf = ctx.alloc_uninit(2 * 4)?;
    let _ = ctx.launch_reduce_axis(
        &in_buf,
        &mut out_buf,
        0,
        2,
        8192,
        1,
        CudaReduceOp::Min,
        DType::F32,
    )?;
    let out_bytes = fire::backend::StorageBuffer::Cuda(out_buf).copy_to_host_bytes()?;
    let min_cuda: Vec<f32> = out_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_f32_close(
        "reduce_axis_min_2stage",
        &min_cpu.to_f32_vec()?,
        &min_cuda,
        1e-6,
    );

    // Regression H3: Complex64 -> Bool must honor non-zero / NaN imaginary parts with 0 fallbacks.
    let c64_bytes: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, f32::NAN, 2.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let c64_cuda = Tensor::from_bytes(&c64_bytes, &[4], DType::Complex64, cuda_dev)?;
    let fb_before = execution_stats().cpu_fallback_ops;
    let c64_bool = c64_cuda.to_dtype(DType::Bool)?.to_bool_vec()?;
    assert_eq!(execution_stats().cpu_fallback_ops - fb_before, 0);
    assert_eq!(c64_bool, vec![false, true, true, true]);

    // Regression M1: NaN bias score in FlashAttention-2 P2 must propagate NaN to out and lse.
    let q_nan = Tensor::ones(&[1, 1, 2, 4], DType::F32, cuda_dev)?;
    let k_nan = Tensor::ones(&[1, 1, 2, 4], DType::F32, cuda_dev)?;
    let v_nan = Tensor::ones(&[1, 1, 2, 4], DType::F32, cuda_dev)?;
    let b_nan = Tensor::from_f32(
        &[f32::NAN, f32::NEG_INFINITY, 0.0, f32::NAN],
        &[2, 2],
        cuda_dev,
    )?;
    let (out_nan, lse_nan) = flex_attention_with_lse(
        &q_nan,
        &k_nan,
        &v_nan,
        Some(&FlexScoreMod::BiasTensor { bias: b_nan }),
        None,
        None,
        false,
    )?;
    assert!(out_nan.to_f32_vec()?.iter().all(|v| v.is_nan()));
    assert!(lse_nan.to_f32_vec()?.iter().all(|v| v.is_nan()));

    // Wave 3 (P3-1): cuBLAS Attention with head_dim = 160 (> 128) & GQA + masked +Inf key immunity.
    for dev_run in [Device::Cpu, cuda_dev] {
        let fb0 = execution_stats().cpu_fallback_ops;
        let q160 = Tensor::deterministic_sin(&[1, 4, 8, 160], 29.0, 0.3, dev_run)?
            .with_requires_grad(true);
        let k160 = Tensor::deterministic_sin(&[1, 2, 8, 160], 31.0, 0.3, dev_run)?
            .with_requires_grad(true);
        let v160 = Tensor::deterministic_sin(&[1, 2, 8, 160], 37.0, 0.3, dev_run)?
            .with_requires_grad(true);
        let dy160 = Tensor::deterministic_sin(&[1, 4, 8, 160], 41.0, 0.2, dev_run)?;
        let (o160, _) = flex_attention_with_lse(
            &q160,
            &k160,
            &v160,
            Some(&FlexScoreMod::Causal),
            None,
            None,
            true,
        )?;
        o160.mul(&dy160)?.sum_dims(&[], false)?.backward()?;
        if matches!(dev_run, Device::Cuda(_)) {
            assert_eq!(execution_stats().cpu_fallback_ops - fb0, 0);
        }
        assert!(o160.to_f32_vec()?.iter().all(|v| v.is_finite()));
        assert!(q160
            .grad()
            .expect("dq160")
            .to_f32_vec()?
            .iter()
            .all(|v| v.is_finite()));
        assert!(k160
            .grad()
            .expect("dk160")
            .to_f32_vec()?
            .iter()
            .all(|v| v.is_finite()));
        assert!(v160
            .grad()
            .expect("dv160")
            .to_f32_vec()?
            .iter()
            .all(|v| v.is_finite()));
    }
    // Masked future +Inf key in Causal attention must NOT corrupt row 0 forward output/LSE
    // (cuBLAS dense backward follows IEEE-754 `0.0 * Inf = NaN` like PyTorch `math` SDPA).
    let q_inf = Tensor::ones(&[1, 1, 2, 4], DType::F32, cuda_dev)?.with_requires_grad(true);
    let k_inf = Tensor::from_f32(
        &[1.0, 0.5, -0.5, 0.25, f32::INFINITY, 1.0, 1.0, 1.0],
        &[1, 1, 2, 4],
        cuda_dev,
    )?
    .with_requires_grad(true);
    let v_inf = Tensor::from_f32(
        &[2.0, -1.0, 0.5, 3.0, 9.0, 9.0, 9.0, 9.0],
        &[1, 1, 2, 4],
        cuda_dev,
    )?
    .with_requires_grad(true);
    let (o_inf, lse_inf) = flex_attention_with_lse(
        &q_inf,
        &k_inf,
        &v_inf,
        Some(&FlexScoreMod::Causal),
        None,
        None,
        false,
    )?;
    let o_inf_v = o_inf.to_f32_vec()?;
    assert_f32_close(
        "causal_masked_inf_row0",
        &o_inf_v[0..4],
        &[2.0, -1.0, 0.5, 3.0],
        1e-5,
    );
    assert!(lse_inf.to_f32_vec()?[0].is_finite());

    // Wave 3 (P3-1 / H2): F16 cuBLAS attention backward keeps S/dP/dS in F32 so tiny dS (~1e-8)
    // does NOT flush to zero in F16 while dQ remains representable (~1e-4).
    {
        let q_c = Tensor::deterministic_sin(&[1, 2, 64, 16], 71.0, 0.002, Device::Cpu)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let k_c = Tensor::deterministic_sin(&[1, 2, 64, 16], 73.0, 200.0, Device::Cpu)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let v_c = Tensor::deterministic_sin(&[1, 2, 64, 16], 79.0, 0.05, Device::Cpu)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let go_c = Tensor::deterministic_sin(&[1, 2, 64, 16], 83.0, 2e-4, Device::Cpu)?
            .to_dtype(DType::F16)?;
        let (o_c, _) = flex_attention_with_lse(
            &q_c,
            &k_c,
            &v_c,
            Some(&FlexScoreMod::Causal),
            None,
            None,
            false,
        )?;
        o_c.to_dtype(DType::F32)?
            .mul(&go_c.to_dtype(DType::F32)?)?
            .sum_dims(&[], false)?
            .backward()?;

        let q_g = Tensor::deterministic_sin(&[1, 2, 64, 16], 71.0, 0.002, cuda_dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let k_g = Tensor::deterministic_sin(&[1, 2, 64, 16], 73.0, 200.0, cuda_dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let v_g = Tensor::deterministic_sin(&[1, 2, 64, 16], 79.0, 0.05, cuda_dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let go_g = Tensor::deterministic_sin(&[1, 2, 64, 16], 83.0, 2e-4, cuda_dev)?
            .to_dtype(DType::F16)?;
        let fb_f16 = execution_stats().cpu_fallback_ops;
        let (o_g, _) = flex_attention_with_lse(
            &q_g,
            &k_g,
            &v_g,
            Some(&FlexScoreMod::Causal),
            None,
            None,
            false,
        )?;
        o_g.to_dtype(DType::F32)?
            .mul(&go_g.to_dtype(DType::F32)?)?
            .sum_dims(&[], false)?
            .backward()?;
        assert_eq!(execution_stats().cpu_fallback_ops - fb_f16, 0);
        let dq_c = q_c
            .grad()
            .expect("cpu dq f16")
            .to_dtype(DType::F32)?
            .to_f32_vec()?;
        let dq_g = q_g
            .grad()
            .expect("gpu dq f16")
            .to_dtype(DType::F32)?
            .to_f32_vec()?;
        let dq_g_max = dq_g.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            dq_g_max > 1e-5,
            "F16 attention backward dQ underflowed: max={dq_g_max}"
        );
        assert_f32_close("f16_attn_bwd_small_ds_dq", &dq_c, &dq_g, 1e-4);
    }

    // Wave 3 (P3-2 / H1): Async F32-accumulated embedding backward (F16 & BF16) with duplicate
    // indices + 512-duplicate BF16 anti-swamping check vs CPU.
    for dt in [DType::F16, DType::BF16] {
        let idx_vals = [0i64, 2, 0, 2, 1, 0];
        let w_cpu = Tensor::deterministic_sin(&[4, 8], 43.0, 0.4, Device::Cpu)?
            .to_dtype(dt)?
            .with_requires_grad(true);
        let idx_cpu = Tensor::from_i64(&idx_vals, &[2, 3], Device::Cpu)?;
        let go_cpu = Tensor::deterministic_sin(&[2, 3, 8], 47.0, 0.3, Device::Cpu)?.to_dtype(dt)?;
        let e_cpu = Embedding::from_weight(w_cpu.clone())?;
        e_cpu
            .forward_indices(&idx_cpu)?
            .mul(&go_cpu)?
            .sum_dims(&[], false)?
            .backward()?;

        let w_gpu = Tensor::deterministic_sin(&[4, 8], 43.0, 0.4, cuda_dev)?
            .to_dtype(dt)?
            .with_requires_grad(true);
        let idx_gpu = Tensor::from_i64(&idx_vals, &[2, 3], cuda_dev)?;
        let go_gpu = Tensor::deterministic_sin(&[2, 3, 8], 47.0, 0.3, cuda_dev)?.to_dtype(dt)?;
        let fb_e = execution_stats().cpu_fallback_ops;
        let e_gpu = Embedding::from_weight(w_gpu.clone())?;
        e_gpu
            .forward_indices(&idx_gpu)?
            .mul(&go_gpu)?
            .sum_dims(&[], false)?
            .backward()?;
        assert_eq!(execution_stats().cpu_fallback_ops - fb_e, 0);
        let tol = if dt == DType::F16 { 5e-3 } else { 3e-2 };
        assert_f32_close(
            &format!("emb_bwd_f32_accum_{dt}"),
            &w_cpu
                .grad()
                .expect("cpu emb gw")
                .to_dtype(DType::F32)?
                .to_f32_vec()?,
            &w_gpu
                .grad()
                .expect("gpu emb gw")
                .to_dtype(DType::F32)?
                .to_f32_vec()?,
            tol,
        );
    }
    // 512 duplicates of token 0 with BF16 grad=0.0009 must accumulate to ~0.46 (not swamp at 0.25).
    {
        let w_bf = Tensor::zeros(&[4, 4], DType::BF16, cuda_dev)?.with_requires_grad(true);
        let idx_dup = Tensor::from_i64(&[0i64; 512], &[512], cuda_dev)?;
        let go_small = Tensor::full(&[512, 4], 0.0009, cuda_dev)?.to_dtype(DType::BF16)?;
        let e_bf = Embedding::from_weight(w_bf.clone())?;
        e_bf.forward_indices(&idx_dup)?
            .to_dtype(DType::F32)?
            .mul(&go_small.to_dtype(DType::F32)?)?
            .sum_dims(&[], false)?
            .backward()?;
        let gw0 = w_bf
            .grad()
            .expect("bf16 dup gw")
            .to_dtype(DType::F32)?
            .to_f32_vec()?[0];
        assert!(
            (0.40..=0.52).contains(&gw0),
            "BF16 512-duplicate embedding grad swamped: got {gw0}, expected ~0.46"
        );
    }

    // Wave 3 (P3-2): Async device-pointer CE backward (`Mean`, `Sum`, `None`, and all-ignored).
    for red in [ReductionMode::Mean, ReductionMode::Sum, ReductionMode::None] {
        let l_cpu =
            Tensor::deterministic_sin(&[4, 16], 53.0, 0.6, Device::Cpu)?.with_requires_grad(true);
        let t_cpu = Tensor::from_i64(&[-1, 3, 7, -1], &[4], Device::Cpu)?;
        let l_gpu =
            Tensor::deterministic_sin(&[4, 16], 53.0, 0.6, cuda_dev)?.with_requires_grad(true);
        let t_gpu = Tensor::from_i64(&[-1, 3, 7, -1], &[4], cuda_dev)?;
        let opts = CrossEntropyOpts {
            ignore_index: -1,
            reduction: red,
            label_smoothing: 0.1,
        };
        let loss_c = l_cpu.cross_entropy_ext(&t_cpu, opts)?;
        (if red == ReductionMode::None {
            loss_c.sum_dims(&[], false)?
        } else {
            loss_c
        })
        .backward()?;
        let fb_ce = execution_stats().cpu_fallback_ops;
        let loss_g = l_gpu.cross_entropy_ext(&t_gpu, opts)?;
        (if red == ReductionMode::None {
            loss_g.sum_dims(&[], false)?
        } else {
            loss_g
        })
        .backward()?;
        assert_eq!(execution_stats().cpu_fallback_ops - fb_ce, 0);
        assert_f32_close(
            &format!("ce_ext_bwd_p3_{red:?}"),
            &l_cpu.grad().expect("cpu ce gl").to_f32_vec()?,
            &l_gpu.grad().expect("gpu ce gl").to_f32_vec()?,
            1e-4,
        );
    }
    // All-ignored targets in Mean CE backward must produce exact finite zeros (no 0/0 NaN).
    let l_all_ign =
        Tensor::deterministic_sin(&[4, 8], 59.0, 0.5, cuda_dev)?.with_requires_grad(true);
    let t_all_ign = Tensor::from_i64(&[-1, -1, -1, -1], &[4], cuda_dev)?;
    let fb_ign = execution_stats().cpu_fallback_ops;
    let loss_ign = l_all_ign.cross_entropy_ext(
        &t_all_ign,
        CrossEntropyOpts {
            ignore_index: -1,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.0,
        },
    )?;
    loss_ign.backward()?;
    assert_eq!(execution_stats().cpu_fallback_ops - fb_ign, 0);
    assert!(l_all_ign
        .grad()
        .expect("all ign gl")
        .to_f32_vec()?
        .iter()
        .all(|&v| v == 0.0));

    // Wave 3 (P3-3): Shared-operand BF16 `X @ X.mT` GEMM parity with 0 fallbacks.
    let x_bf16_cpu =
        Tensor::deterministic_sin(&[2, 8, 16], 61.0, 0.4, Device::Cpu)?.to_dtype(DType::BF16)?;
    let x_bf16_gpu =
        Tensor::deterministic_sin(&[2, 8, 16], 61.0, 0.4, cuda_dev)?.to_dtype(DType::BF16)?;
    let fb_bf = execution_stats().cpu_fallback_ops;
    let xx_gpu = x_bf16_gpu.matmul(&x_bf16_gpu.transpose(-2, -1)?)?;
    assert_eq!(execution_stats().cpu_fallback_ops - fb_bf, 0);
    let xx_cpu = x_bf16_cpu.matmul(&x_bf16_cpu.transpose(-2, -1)?)?;
    assert_f32_close(
        "bf16_shared_operand_xxt",
        &xx_cpu.to_dtype(DType::F32)?.to_f32_vec()?,
        &xx_gpu.to_dtype(DType::F32)?.to_f32_vec()?,
        5e-2,
    );

    Ok(())
}

#[test]
fn cuda_tanh_backward_from_output_allocates_only_the_gradient() -> FireResult<()> {
    let ordinal = 889;
    let _cuda = MockCudaGuard::install(ordinal)?;
    let device = Device::Cuda(ordinal);
    let context = existing_cuda_context(ordinal).expect("installed CUDA context");
    let x = Tensor::from_f32(
        &[-0.5, 0., 0.5, f32::INFINITY, f32::NAN, -16.],
        &[2, 3],
        device,
    )?
    .with_requires_grad(true);
    let grad_storage = Tensor::from_f32(
        &[99., 0.75, -0., -2., f32::INFINITY, 1., -2., 99.],
        &[8],
        device,
    )?;
    let grad = grad_storage.narrow(0, 1, 6)?.reshape(&[2, 3])?;
    let y = x.tanh()?;
    let expected: Vec<_> = y
        .to_f32_vec()?
        .into_iter()
        .zip(grad.to_f32_vec()?)
        .map(|(output, upstream)| upstream * (1.0 - output * output))
        .collect();
    let alloc_calls = context.memory_stats().alloc_calls;
    y.backward_with_grad(grad)?;
    assert_eq!(context.memory_stats().alloc_calls - alloc_calls, 1);
    assert_eq!(x.grad().as_ref().map(Tensor::device), Some(device));
    let actual = x.grad().expect("input grad").to_f32_vec()?;
    for (a, e) in actual.into_iter().zip(expected) {
        assert!(a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan()));
    }
    Ok(())
}
