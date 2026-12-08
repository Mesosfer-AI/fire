#![forbid(unsafe_code)]

use std::sync::Mutex;

use fire_backend::cuda::ops_dispatch::{
    install_test_cuda_context, new_mock_cuda_context, remove_test_cuda_context,
};
use fire_backend::{execution_stats, CrossEntropyOpts, ReductionMode, SdpaOpts};
use fire_nn::rope_kv::{apply_rotary_emb, KVCache, RotaryEmbedding};
use fire_nn::{Embedding, Linear, RMSNorm};
use fire_tensor::autograd::grad_ext;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireResult};

static MOCK_CUDA_TEST_LOCK: Mutex<()> = Mutex::new(());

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

fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

#[test]
fn cuda_rope_fused_parity_backward_and_higher_order_zero_fallback() -> FireResult<()> {
    let _lock = MOCK_CUDA_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ord = 884;
    let _guard = MockCudaGuard::install(ord)?;
    let dev = Device::Cuda(ord);

    let x_cpu =
        Tensor::deterministic_sin(&[2, 3, 5, 8], 11.0, 0.7, Device::Cpu)?.with_requires_grad(true);
    let w_cpu = Tensor::deterministic_sin(&[2, 3, 5, 8], 29.0, 0.5, Device::Cpu)?;
    let y_cpu = apply_rotary_emb(&x_cpu, 10_000.0, 3)?;
    y_cpu.mul(&w_cpu)?.sum_dims(&[], false)?.backward()?;
    let gx_cpu = x_cpu.grad().expect("cpu rope grad").to_f32_vec()?;

    let x_cuda = x_cpu.detach().to_device(dev)?.with_requires_grad(true);
    let w_cuda = w_cpu.to_device(dev)?;

    let before = execution_stats();
    let y_cuda = apply_rotary_emb(&x_cuda, 10_000.0, 3)?;
    y_cuda.mul(&w_cuda)?.sum_dims(&[], false)?.backward()?;

    // Also verify RotaryEmbedding::apply uses the fused zero-fallback CUDA path.
    let rope = RotaryEmbedding::new(8, 16, 10_000.0, dev)?;
    let x_cuda2 = x_cpu.detach().to_device(dev)?.with_requires_grad(true);
    let y_rope_cuda = rope.apply(&x_cuda2, 3)?;
    y_rope_cuda.mul(&w_cuda)?.sum_dims(&[], false)?.backward()?;

    // Verify F16 and BF16 forward + backward with offset > 0 hit zero fallbacks.
    for (dt, tol) in [(DType::F16, 2e-2), (DType::BF16, 5e-2)] {
        let x_dt = x_cpu
            .detach()
            .to_dtype(dt)?
            .to_device(dev)?
            .with_requires_grad(true);
        let w_dt = w_cpu.to_dtype(dt)?.to_device(dev)?;
        let y_dt = apply_rotary_emb(&x_dt, 10_000.0, 3)?;
        y_dt.mul(&w_dt)?.sum_dims(&[], false)?.backward()?;
        let y_vals = y_dt.to_dtype(DType::F32)?.to_f32_vec()?;
        let g_vals = x_dt
            .grad()
            .expect("dt rope grad")
            .to_dtype(DType::F32)?
            .to_f32_vec()?;
        assert_close(
            &format!("rope_{dt}_fwd"),
            &y_vals,
            &y_cpu.to_f32_vec()?,
            tol,
        );
        assert_close(&format!("rope_{dt}_bwd"), &g_vals, &gx_cpu, tol);
    }

    // Verify higher-order create_graph = true stays zero-fallback on CUDA.
    let x_ho = x_cpu.detach().to_device(dev)?.with_requires_grad(true);
    let y_ho = apply_rotary_emb(&x_ho, 10_000.0, 3)?;
    let loss_ho = y_ho.square()?.sum_dims(&[], false)?;
    let g1 = grad_ext(
        &[loss_ho],
        std::slice::from_ref(&x_ho),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("g1");
    let g2 = grad_ext(
        &[g1.sum_dims(&[], false)?],
        &[x_ho],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("g2");
    let after = execution_stats();

    assert_eq!(
        after.cpu_fallback_ops - before.cpu_fallback_ops,
        0,
        "CUDA RoPE forward/backward/higher-order must incur 0 CPU fallbacks"
    );
    assert!(after.cuda_ops > before.cuda_ops);

    assert_close(
        "rope_f32_fwd",
        &y_cuda.to_f32_vec()?,
        &y_cpu.to_f32_vec()?,
        1e-5,
    );
    assert_close(
        "rope_f32_bwd",
        &x_cuda.grad().expect("cuda rope grad").to_f32_vec()?,
        &gx_cpu,
        1e-5,
    );
    assert_close(
        "rope_mod_fwd",
        &y_rope_cuda.to_f32_vec()?,
        &y_cpu.to_f32_vec()?,
        1e-5,
    );
    assert_close(
        "rope_mod_bwd",
        &x_cuda2.grad().expect("cuda rope mod grad").to_f32_vec()?,
        &gx_cpu,
        1e-5,
    );
    // Since R is orthogonal, ||R x||^2 = ||x||^2 => d/dx sum(2 x) = 2 everywhere!
    let expected_g2 = vec![2.0f32; g2.numel()];
    assert_close("rope_f32_g2", &g2.to_f32_vec()?, &expected_g2, 1e-4);
    Ok(())
}

#[test]
fn cuda_pow_inplace_factories_and_nanochat_forward_backward_zero_fallback() -> FireResult<()> {
    let _lock = MOCK_CUDA_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ord = 884;
    let _guard = MockCudaGuard::install(ord)?;
    let dev = Device::Cuda(ord);

    let (b, t, d, h_q, h_kv, head_dim, vocab) =
        (2usize, 6usize, 16usize, 4usize, 2usize, 4usize, 32usize);
    let tokens_i64: Vec<i64> = (0..(b * t))
        .map(|i| (i * 5 + 1) as i64 % vocab as i64)
        .collect();
    let targets_i64: Vec<i64> = (0..(b * t))
        .map(|i| {
            if i % 5 == 0 {
                -1
            } else {
                ((i * 7 + 3) % vocab) as i64
            }
        })
        .collect();

    let emb_f32 = Embedding::new(vocab, d, 101, dev)?;
    let emb_f16 = Embedding::from_weight(
        emb_f32
            .weight()
            .detach()
            .to_dtype(DType::F16)?
            .with_requires_grad(true),
    )?;
    let norm_weighted = RMSNorm::new(d, 1e-5, dev)?;
    let norm_unweighted = RMSNorm::new_unweighted(head_dim, 1e-5)?;
    let wq = Linear::new(d, h_q * head_dim, false, 102, dev)?;
    let wk = Linear::new(d, h_kv * head_dim, false, 103, dev)?;
    let wv = Linear::new(d, h_kv * head_dim, false, 104, dev)?;
    let wo = Linear::new(h_q * head_dim, d, false, 105, dev)?;
    let fc1 = Linear::new(d, 2 * d, false, 106, dev)?;
    let fc2 = Linear::new(2 * d, d, false, 107, dev)?;
    let lm_head = Linear::new(d, vocab, false, 108, dev)?;

    let tokens = Tensor::from_i64(&tokens_i64, &[b, t], dev)?;
    let targets = Tensor::from_i64(&targets_i64, &[b * t], dev)?;
    let cos_manual = Tensor::deterministic_sin(&[1, 1, t, head_dim / 2], 13.0, 0.5, dev)?;
    let sin_manual = Tensor::deterministic_sin(&[1, 1, t, head_dim / 2], 17.0, 0.5, dev)?;
    let kv_slice_src = Tensor::deterministic_sin(&[b, h_kv, 2, head_dim], 19.0, 0.4, dev)?;
    let mut kv_cache = KVCache::new(1, b, h_kv, 8, head_dim, DType::F32, dev)?;

    // Prepare pow / inplace test tensors before stat snapshot.
    let pow_x = Tensor::from_f32(&[0.0, 0.5, 1.5, 2.5], &[4], dev)?.with_requires_grad(true);
    let pow_e = Tensor::from_f32(&[0.0, 2.0, 1.5, 3.0], &[4], dev)?.with_requires_grad(true);
    let int_a = Tensor::from_i32(&[-4, 0, 3, 7], &[2, 2], dev)?;
    let int_b = Tensor::from_i32(&[2, -5], &[1, 2], dev)?;
    let flt_a = Tensor::from_f32(&[1.0, -2.0, 3.0, 4.0], &[2, 2], dev)?;
    let flt_b = Tensor::from_f32(&[0.5, -1.0, 2.0, 0.25], &[2, 2], dev)?;

    let before = execution_stats();

    let check_zero = |stage: &str| {
        let now = execution_stats();
        assert_eq!(
            now.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "stage '{stage}' incurred CPU fallback (total={})",
            now.cpu_fallback_ops - before.cpu_fallback_ops
        );
    };

    // 1. Embedding lookup (I64 -> F32 and F16)
    let h_f32 = emb_f32.forward_indices(&tokens)?;
    let h_f16 = emb_f16.forward_indices(&tokens)?;
    let h = h_f32.add(&h_f16.to_dtype(DType::F32)?)?;
    check_zero("embedding");

    // 2. Weighted RMSNorm + 3D Linear projections
    let h_norm = norm_weighted.forward(&h)?;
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
    check_zero("rmsnorm+linear3d");

    // 3. Weightless QK-Norm + Fused CUDA RoPE (differentiable) + Manual NanoChat RoPE (forward)
    let q_norm = norm_unweighted.forward(&q)?;
    let k_norm = norm_unweighted.forward(&k)?;
    let q_rope = apply_rotary_emb(&q_norm, 10_000.0, 0)?;
    let k_rope = apply_rotary_emb(&k_norm, 10_000.0, 0)?;
    no_grad(|| -> FireResult<()> {
        let k_half = head_dim / 2;
        let k1 = k_norm.narrow(3, 0, k_half)?;
        let k2 = k_norm.narrow(3, k_half, k_half)?;
        let ky1 = k1.mul(&cos_manual)?.sub(&k2.mul(&sin_manual)?)?;
        let ky2 = k2.mul(&cos_manual)?.add(&k1.mul(&sin_manual)?)?;
        let _k_manual = Tensor::cat(&[&ky1, &ky2], 3)?;
        Ok(())
    })?;
    check_zero("qk_norm+rope+manual_rope");

    // 4. SDPA with causal + GQA + sliding window=4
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
    let attn_out = wo.forward(&attn.transpose(1, 2)?.contiguous()?.reshape(&[b, t, d])?)?;
    let x1 = h.add(&attn_out)?;
    check_zero("sdpa+wo");

    // 5. MLP with both relu().square() and relu().pow_scalar(2.0)
    let mlp_pre = fc1.forward(&x1)?;
    let mlp_act = mlp_pre
        .relu()?
        .square()?
        .add(&mlp_pre.relu()?.pow_scalar(2.0)?)?;
    let x2 = x1.add(&fc2.forward(&mlp_act)?)?;
    check_zero("mlp");

    // 6. Logit softcap + CrossEntropy with ignore_index = -1
    let logits_raw = lm_head.forward(&x2)?.reshape(&[b * t, vocab])?;
    let cap = Tensor::full(&[1], 15.0, dev)?;
    let logits = logits_raw.div(&cap)?.tanh()?.mul(&cap)?;
    let ce_loss = logits.cross_entropy_ext(
        &targets,
        CrossEntropyOpts {
            ignore_index: -1,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.0,
        },
    )?;
    check_zero("softcap+ce");

    // 7. Additional pow_scalar (0, 1, 2, 3, -1, 0.5, -0.5, 2.5) + pow_tensor + backward
    let p_sum = pow_x
        .pow_scalar(0.0)?
        .add(&pow_x.pow_scalar(1.0)?)?
        .add(&pow_x.pow_scalar(2.0)?)?
        .add(&pow_x.pow_scalar(3.0)?)?
        .add(&pow_x.pow_scalar(2.5)?)?
        .add(&pow_x.pow_tensor(&pow_e)?)?
        .sum_dims(&[], false)?;
    let pos_x = Tensor::from_f32(&[1.0, 4.0, 9.0, 16.0], &[4], dev)?;
    let _p_neg = pos_x.pow_scalar(-1.0)?;
    let _p_sqrt = pos_x.pow_scalar(0.5)?;
    let _p_rsqrt = pos_x.pow_scalar(-0.5)?;
    check_zero("pow_fwd");

    let total_loss = ce_loss.add(&p_sum.mul(&Tensor::full(&[], 0.01, dev)?)?)?;
    total_loss.backward()?;
    check_zero("backward");

    // 8. In-place float + int mutators + factories + strided KV-cache copy_
    no_grad(|| -> FireResult<()> {
        let _ones = Tensor::ones(&[4, 4], DType::F32, dev)?;
        let _full = Tensor::full(&[4, 4], 3.25, dev)?;
        let _full_i64 = Tensor::full_i64(&[4], 42, DType::I64, dev)?;
        check_zero("factories");

        flt_a.add_scaled_(&flt_b, 0.5)?;
        flt_a.lerp_scalar_(&flt_b, 0.25)?;
        let w_lerp = Tensor::full(&[2, 2], 0.1, dev)?;
        flt_a.lerp_tensor_(&flt_b, &w_lerp)?;
        flt_a
            .add_(&flt_b, 1.0)?
            .sub_(&flt_b, 0.5)?
            .mul_(&flt_b)?
            .div_(&Tensor::full(&[2, 2], 2.0, dev)?)?
            .add_scalar_(1.0)?
            .sub_scalar_(0.25)?
            .mul_scalar_(2.0)?
            .div_scalar_(2.0)?
            .clamp_(Some(-5.0), Some(5.0))?;
        let _vn = flt_a
            .vector_norm(2.0, &[-2, -1], false)?
            .clamp(Some(1e-7), None)?;
        check_zero("float_inplace+norm");

        let strided_view = flt_a.t()?;
        strided_view.fill_(1.5)?;
        strided_view.add_scaled_(&flt_b, 0.25)?;
        strided_view.zero_()?;
        check_zero("strided_fill_axpy");

        int_a
            .add_(&int_b, 2.0)?
            .sub_(&int_b, 1.0)?
            .mul_(&int_b)?
            .add_scalar_(3.0)?
            .sub_scalar_(1.0)?
            .mul_scalar_(2.0)?
            .clamp_(Some(-50.0), Some(50.0))?
            .neg_()?
            .abs_()?
            .sign_()?;
        int_a.fill_i64_(7)?;
        check_zero("int_inplace");

        // Strided KV-cache slice write (raw narrow + copy_ AND KVCache::update_and_advance)
        let raw_cache = Tensor::zeros(&[b, h_kv, 6, head_dim], DType::F32, dev)?;
        raw_cache.narrow(2, 2, 2)?.copy_(&kv_slice_src)?;
        let (_k_v, _v_v) = kv_cache.update_and_advance(0, &kv_slice_src, &kv_slice_src)?;
        let (_k_v2, _v_v2) = kv_cache.update_and_advance(0, &kv_slice_src, &kv_slice_src)?;
        check_zero("kv_cache");
        Ok(())
    })?;

    let after = execution_stats();
    assert_eq!(
        after.cpu_fallback_ops - before.cpu_fallback_ops,
        0,
        "Full NanoChat forward/backward + pow + inplace + KVCache must record 0 CPU fallbacks on CUDA"
    );
    assert!(after.cuda_ops > before.cuda_ops);

    // Sanity check gradients exist and are finite.
    assert!(emb_f32.weight().grad().is_some());
    assert!(emb_f16.weight().grad().is_some());
    assert!(pow_x.grad().is_some());
    assert!(pow_e.grad().is_some());
    let gx_pow = pow_x.grad().expect("pow_x grad").to_f32_vec()?;
    assert!(
        gx_pow.iter().all(|v| v.is_finite()),
        "pow_x grad non-finite: {gx_pow:?}"
    );
    let ge_pow = pow_e.grad().expect("pow_e grad").to_f32_vec()?;
    assert!(
        ge_pow.iter().all(|v| v.is_finite()),
        "pow_e grad non-finite: {ge_pow:?}"
    );
    assert_eq!(int_a.to_i32_vec()?, vec![7, 7, 7, 7]);
    Ok(())
}

#[test]
fn cuda_pow_and_inplace_cpu_parity_zero_fallback() -> FireResult<()> {
    let _lock = MOCK_CUDA_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ord = 884;
    let _guard = MockCudaGuard::install(ord)?;
    let dev = Device::Cuda(ord);

    let before = execution_stats();

    // 1. pow_scalar forward + backward parity across special & general exponents (including x == 0.0).
    let base_vals = [0.0f32, 0.5, 1.5, 2.5];
    for exp in [0.0f64, 1.0, 2.0, 3.0, 2.5, 1.5] {
        let xc = Tensor::from_f32(&base_vals, &[4], Device::Cpu)?.with_requires_grad(true);
        let xg = Tensor::from_f32(&base_vals, &[4], dev)?.with_requires_grad(true);
        let yc = xc.pow_scalar(exp)?;
        let yg = xg.pow_scalar(exp)?;
        assert_close(
            &format!("pow_scalar_{exp}_fwd"),
            &yg.to_f32_vec()?,
            &yc.to_f32_vec()?,
            1e-5,
        );
        yc.sum_dims(&[], false)?.backward()?;
        yg.sum_dims(&[], false)?.backward()?;
        assert_close(
            &format!("pow_scalar_{exp}_bwd"),
            &xg.grad().expect("cuda pow grad").to_f32_vec()?,
            &xc.grad().expect("cpu pow grad").to_f32_vec()?,
            1e-5,
        );
    }
    // Positive-only exponents (-1.0, 0.5, -0.5) + negative base integer exponent (-2)^3.
    for exp in [-1.0f64, 0.5, -0.5] {
        let xc =
            Tensor::from_f32(&[0.25, 1.0, 4.0, 9.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let xg = Tensor::from_f32(&[0.25, 1.0, 4.0, 9.0], &[4], dev)?.with_requires_grad(true);
        let yc = xc.pow_scalar(exp)?;
        let yg = xg.pow_scalar(exp)?;
        assert_close(
            &format!("pow_pos_{exp}_fwd"),
            &yg.to_f32_vec()?,
            &yc.to_f32_vec()?,
            1e-5,
        );
        yc.sum_dims(&[], false)?.backward()?;
        yg.sum_dims(&[], false)?.backward()?;
        assert_close(
            &format!("pow_pos_{exp}_bwd"),
            &xg.grad().expect("cuda pow pos grad").to_f32_vec()?,
            &xc.grad().expect("cpu pow pos grad").to_f32_vec()?,
            1e-5,
        );
    }
    let neg_c = Tensor::from_f32(&[-2.0, -3.0], &[2], Device::Cpu)?;
    let neg_g = Tensor::from_f32(&[-2.0, -3.0], &[2], dev)?;
    assert_close(
        "pow_neg_cube",
        &neg_g.pow_scalar(3.0)?.to_f32_vec()?,
        &neg_c.pow_scalar(3.0)?.to_f32_vec()?,
        1e-5,
    );

    // 2. pow_tensor broadcast + edge-case zero-base/zero-exp forward & backward parity.
    let ac =
        Tensor::from_f32(&[0.0, 0.0, 2.0, 0.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let bc = Tensor::from_f32(&[0.0, 2.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
    let ag = Tensor::from_f32(&[0.0, 0.0, 2.0, 0.0], &[2, 2], dev)?.with_requires_grad(true);
    let bg = Tensor::from_f32(&[0.0, 2.0], &[1, 2], dev)?.with_requires_grad(true);
    let yc = ac.pow_tensor(&bc)?;
    let yg = ag.pow_tensor(&bg)?;
    assert_close("pow_tensor_fwd", &yg.to_f32_vec()?, &yc.to_f32_vec()?, 1e-5);
    yc.sum_dims(&[], false)?.backward()?;
    yg.sum_dims(&[], false)?.backward()?;
    assert_close(
        "pow_tensor_ga",
        &ag.grad().expect("ag").to_f32_vec()?,
        &ac.grad().expect("ac").to_f32_vec()?,
        1e-5,
    );
    assert_close(
        "pow_tensor_gb",
        &bg.grad().expect("bg").to_f32_vec()?,
        &bc.grad().expect("bc").to_f32_vec()?,
        1e-5,
    );

    // 3. Strided & self-aliasing inplace mutators + cross-dtype copy_ + integer inplace parity.
    no_grad(|| -> FireResult<()> {
        let sc = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let sg = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dev)?;
        sc.t()?.add_scaled_(&sc, 0.5)?;
        sg.t()?.add_scaled_(&sg, 0.5)?;
        assert_close(
            "self_alias_axpy",
            &sg.to_f32_vec()?,
            &sc.to_f32_vec()?,
            1e-6,
        );

        let bf16_dst = Tensor::zeros(&[2, 2], DType::BF16, dev)?;
        bf16_dst.copy_(&sg)?;
        assert_close(
            "cross_dtype_copy_bf16",
            &bf16_dst.to_dtype(DType::F32)?.to_f32_vec()?,
            &sc.to_f32_vec()?,
            5e-2,
        );

        let ic = Tensor::from_i32(&[-10, 0, 5, 25], &[2, 2], Device::Cpu)?;
        let ig = Tensor::from_i32(&[-10, 0, 5, 25], &[2, 2], dev)?;
        let rc = Tensor::from_i32(&[3, -4], &[1, 2], Device::Cpu)?;
        let rg = Tensor::from_i32(&[3, -4], &[1, 2], dev)?;
        ic.add_(&rc, 2.0)?
            .sub_(&rc, 1.0)?
            .mul_(&rc)?
            .clamp_(Some(-30.0), Some(30.0))?
            .neg_()?
            .abs_()?
            .sign_()?;
        ig.add_(&rg, 2.0)?
            .sub_(&rg, 1.0)?
            .mul_(&rg)?
            .clamp_(Some(-30.0), Some(30.0))?
            .neg_()?
            .abs_()?
            .sign_()?;
        assert_eq!(ig.to_i32_vec()?, ic.to_i32_vec()?);

        // Factories on CUDA (ones, full, full_i64)
        assert_close(
            "ones_cuda",
            &Tensor::ones(&[2, 3], DType::F32, dev)?.to_f32_vec()?,
            &[1.0; 6],
            0.0,
        );
        assert_eq!(
            Tensor::full_i64(&[3], -9_000_000_000, DType::I64, dev)?.to_i64_vec()?,
            vec![-9_000_000_000; 3]
        );
        Ok(())
    })?;

    let after = execution_stats();
    assert_eq!(
        after.cpu_fallback_ops - before.cpu_fallback_ops,
        0,
        "CUDA pow + inplace + factory parity test must record 0 CPU fallbacks"
    );
    Ok(())
}
