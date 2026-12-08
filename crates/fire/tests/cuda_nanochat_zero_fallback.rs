#![forbid(unsafe_code)]

use std::sync::Mutex;

use fire::backend::cuda::ops_dispatch::{
    install_test_cuda_context, new_mock_cuda_context, remove_test_cuda_context,
};
use fire::backend::{execution_stats, CrossEntropyOpts, ReductionMode, SdpaOpts};
use fire::nn::rope_kv::{apply_rotary_emb, KVCache};
use fire::nn::{Embedding, Linear, RMSNorm};
use fire::optim::{AdamW, AdamWConfig, Muon, MuonConfig};
use fire::tensor::{no_grad, Tensor};
use fire::types::{DType, Device, FireResult};

static FULL_NANOCHAT_LOCK: Mutex<()> = Mutex::new(());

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
