#![forbid(unsafe_code)]
//! Ported PyTorch unit tests checking raw unrounded float parity, view aliasing/offset semantics,
//! autograd gradients, checkpointing, compiled graph fusion/liveness, and iGPU backend provenance.

use std::path::PathBuf;
use std::sync::Mutex;

static TELEMETRY_TEST_LOCK: Mutex<()> = Mutex::new(());

use fire::backend::{
    clear_kernel_cache, device_name, execution_stats, igpu_is_available, memory_stats,
    reset_execution_stats, BinaryOp, UnaryOp,
};
use fire::prelude::*;
use serde_json::Value;

fn load_golden() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.migration/foundation/pytorch_raw_golden.json");
    let raw = std::fs::read_to_string(&path).expect("pytorch_raw_golden.json must exist");
    serde_json::from_str(&raw).expect("valid golden json")
}

fn json_f32_vec(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number") as f32)
        .collect()
}

fn json_usize_vec(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("u64") as usize)
        .collect()
}

/// Matches `torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)`.
fn assert_allclose(label: &str, actual: &[f32], expected: &[f32], rtol: f32, atol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    let mut max_diff = 0.0f32;
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let tol = atol + rtol * e.abs();
        let diff = (a - e).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        assert!(
            diff <= tol,
            "{label}[{idx}]: actual={a} expected={e} diff={diff} > tol={tol} (rtol={rtol}, atol={atol})"
        );
    }
    let _ = max_diff;
}

#[test]
fn ported_view_ops_offset_stride_aliasing_and_version_safety() {
    let g = load_golden();
    let expected = &g["view_narrow_transpose"];

    let base = Tensor::deterministic_sin(&[4, 5], 41.0, 1.0, Device::Cpu).expect("base");
    let v = base
        .narrow(0, 1, 3)
        .expect("narrow0")
        .narrow(1, 2, 3)
        .expect("narrow1")
        .transpose(0, 1)
        .expect("transpose");

    // Ported from pytorch/test/test_view_ops.py: is_view_of checks storage sharing & metadata.
    assert!(v.is_view());
    assert_eq!(v.storage_id(), base.storage_id());
    assert_eq!(v.dims(), json_usize_vec(&expected["shape"]).as_slice());
    assert_eq!(
        v.strides().as_slice(),
        json_usize_vec(&expected["strides"]).as_slice()
    );
    assert_eq!(
        v.storage_offset(),
        expected["storage_offset"].as_u64().expect("offset") as usize
    );
    assert_eq!(
        v.is_contiguous(),
        expected["is_contiguous"].as_bool().expect("contig")
    );
    assert_allclose(
        "view_narrow_transpose",
        &v.to_f32_vec().expect("f32"),
        &json_f32_vec(&expected["values"]),
        1e-5,
        1e-5,
    );

    // Zero-copy expand sets stride = 0 without growing storage.
    let col = Tensor::from_f32(&[1.5, -2.5], &[2, 1], Device::Cpu).expect("col");
    let exp = col.expand(&[2, 4]).expect("expand");
    assert!(exp.is_view());
    assert_eq!(exp.storage_id(), col.storage_id());
    assert_eq!(exp.strides().as_slice(), &[1, 0]);
    assert_eq!(exp.storage_numel(), 2);

    // Storage-level version counter catches illegal in-place mutation through an aliased view.
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
        .expect("x")
        .with_requires_grad(true);
    let alias = x.transpose(0, 1).expect("alias");
    let y = x
        .mul(&x)
        .expect("mul")
        .sum_dim(0, false)
        .expect("s0")
        .sum_dim(0, false)
        .expect("s1");
    let delta = Tensor::ones(&[2, 2], DType::F32, Device::Cpu).expect("ones");
    alias.add_scaled_(&delta, 0.5).expect("inplace");
    let err = y
        .backward()
        .expect_err("must detect aliased in-place mutation");
    assert!(matches!(err, FireError::VersionMismatch(_)));
}

#[test]
fn ported_raw_float_ops_cpu_parity() {
    let g = load_golden();

    let a_bc = Tensor::from_f32(&[1.0, -2.0, 3.0, 4.0, -5.0, 6.0], &[2, 3], Device::Cpu).unwrap();
    let b_bc = Tensor::from_f32(&[0.5, 1.5, -0.5], &[1, 3], Device::Cpu).unwrap();
    assert_allclose(
        "add_broadcast_cpu",
        &a_bc.add(&b_bc).unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["add_broadcast"]),
        1e-5,
        1e-5,
    );

    let x_act = Tensor::from_f32(
        &[-3.0, -1.5, -0.5, 0.0, 0.5, 1.0, 1.5, 2.5, -0.25, 3.0],
        &[2, 5],
        Device::Cpu,
    )
    .unwrap();
    assert_allclose(
        "silu_cpu",
        &x_act.silu().unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["silu"]),
        1e-5,
        1e-5,
    );
    assert_allclose(
        "gelu_cpu",
        &x_act.gelu().unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["gelu"]),
        1e-5,
        1e-5,
    );

    let m_a = Tensor::deterministic_sin(&[7, 13], 6.0, 0.6, Device::Cpu).unwrap();
    let m_b = Tensor::deterministic_sin(&[13, 5], 7.0, 0.6, Device::Cpu).unwrap();
    assert_allclose(
        "matmul_2d_cpu",
        &m_a.matmul(&m_b).unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["matmul_2d"]),
        1e-5,
        1e-5,
    );

    let bm_a = Tensor::deterministic_sin(&[2, 4, 6], 8.0, 0.5, Device::Cpu).unwrap();
    let bm_b = Tensor::deterministic_sin(&[2, 6, 3], 9.0, 0.5, Device::Cpu).unwrap();
    assert_allclose(
        "matmul_3d_cpu",
        &bm_a.matmul(&bm_b).unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["matmul_3d"]),
        1e-5,
        1e-5,
    );

    let rn_x = Tensor::deterministic_sin(&[2, 4, 6], 10.0, 1.2, Device::Cpu).unwrap();
    let rn_w = Tensor::deterministic_sin(&[6], 11.0, 0.8, Device::Cpu).unwrap();
    assert_allclose(
        "rms_norm_cpu",
        &rn_x.rms_norm(&rn_w, 1e-5).unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["rms_norm"]),
        1e-5,
        1e-5,
    );

    let ln_x = Tensor::deterministic_sin(&[3, 6], 12.0, 1.3, Device::Cpu).unwrap();
    let ln_w = Tensor::deterministic_sin(&[6], 13.0, 0.9, Device::Cpu).unwrap();
    let ln_b = Tensor::deterministic_sin(&[6], 14.0, 0.2, Device::Cpu).unwrap();
    assert_allclose(
        "layer_norm_cpu",
        &ln_x
            .layer_norm(&ln_w, &ln_b, 1e-5)
            .unwrap()
            .to_f32_vec()
            .unwrap(),
        &json_f32_vec(&g["layer_norm"]),
        1e-5,
        1e-5,
    );

    let sm_x = Tensor::from_f32(
        &[-2.0, 0.5, 1.5, -0.5, 3.0, 10.0, 10.5, 9.5, 11.0, 8.0],
        &[2, 5],
        Device::Cpu,
    )
    .unwrap();
    assert_allclose(
        "softmax_cpu",
        &sm_x.softmax(-1).unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["softmax"]),
        1e-5,
        1e-5,
    );

    let ce_logits = Tensor::deterministic_sin(&[4, 11], 15.0, 2.0, Device::Cpu).unwrap();
    let ce_targets = Tensor::from_i32(&[0, 5, 10, 3], &[4], Device::Cpu).unwrap();
    let ce_loss = ce_logits
        .cross_entropy(&ce_targets)
        .unwrap()
        .item_f32()
        .unwrap();
    let ce_exp = g["cross_entropy"].as_f64().unwrap() as f32;
    assert!(
        (ce_loss - ce_exp).abs() <= 1e-5,
        "ce_loss={ce_loss} vs {ce_exp}"
    );

    let q = Tensor::deterministic_sin(&[1, 2, 6, 4], 16.0, 0.7, Device::Cpu).unwrap();
    let k = Tensor::deterministic_sin(&[1, 2, 6, 4], 17.0, 0.7, Device::Cpu).unwrap();
    let v = Tensor::deterministic_sin(&[1, 2, 6, 4], 18.0, 0.7, Device::Cpu).unwrap();
    assert_allclose(
        "sdpa_causal_cpu",
        &q.sdpa(&k, &v, true).unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["sdpa_causal"]),
        1e-5,
        1e-5,
    );
}

#[test]
fn ported_autograd_mlp_and_checkpoint_raw_gradient_parity() {
    let g = load_golden();
    let ag = &g["autograd_mlp"];

    for use_ckpt in [false, true] {
        let x = Tensor::deterministic_sin(&[2, 4], 23.0, 0.6, Device::Cpu)
            .unwrap()
            .with_requires_grad(true);
        let w1 = Tensor::deterministic_sin(&[6, 4], 24.0, 0.5, Device::Cpu)
            .unwrap()
            .with_requires_grad(true);
        let b1 = Tensor::deterministic_sin(&[6], 25.0, 0.2, Device::Cpu)
            .unwrap()
            .with_requires_grad(true);
        let norm_w = Tensor::deterministic_sin(&[6], 26.0, 0.8, Device::Cpu)
            .unwrap()
            .with_requires_grad(true);
        let w2 = Tensor::deterministic_sin(&[5, 6], 27.0, 0.5, Device::Cpu)
            .unwrap()
            .with_requires_grad(true);
        let targets = Tensor::from_i32(&[1, 4], &[2], Device::Cpu).unwrap();

        let h3 = if use_ckpt {
            checkpoint(
                |ins| {
                    let h1 = ins[0].matmul(&ins[1].t()?)?.add(&ins[2])?;
                    let h2 = h1.silu()?;
                    h2.rms_norm(&ins[3], 1e-5)
                },
                &[x.clone(), w1.clone(), b1.clone(), norm_w.clone()],
            )
            .unwrap()
        } else {
            let h1 = x.matmul(&w1.t().unwrap()).unwrap().add(&b1).unwrap();
            let h2 = h1.silu().unwrap();
            h2.rms_norm(&norm_w, 1e-5).unwrap()
        };

        let logits = h3.matmul(&w2.t().unwrap()).unwrap();
        let loss = logits.cross_entropy(&targets).unwrap();
        loss.backward().unwrap();

        let label = if use_ckpt { "ckpt" } else { "eager" };
        let exp_loss = ag["loss"].as_f64().unwrap() as f32;
        assert!((loss.item_f32().unwrap() - exp_loss).abs() <= 1e-5);
        assert_allclose(
            &format!("{label}_grad_x"),
            &x.grad().unwrap().to_f32_vec().unwrap(),
            &json_f32_vec(&ag["grad_x"]),
            1e-5,
            1e-5,
        );
        assert_allclose(
            &format!("{label}_grad_w1"),
            &w1.grad().unwrap().to_f32_vec().unwrap(),
            &json_f32_vec(&ag["grad_w1"]),
            1e-5,
            1e-5,
        );
        assert_allclose(
            &format!("{label}_grad_b1"),
            &b1.grad().unwrap().to_f32_vec().unwrap(),
            &json_f32_vec(&ag["grad_b1"]),
            1e-5,
            1e-5,
        );
        assert_allclose(
            &format!("{label}_grad_norm_w"),
            &norm_w.grad().unwrap().to_f32_vec().unwrap(),
            &json_f32_vec(&ag["grad_norm_w"]),
            1e-5,
            1e-5,
        );
        assert_allclose(
            &format!("{label}_grad_w2"),
            &w2.grad().unwrap().to_f32_vec().unwrap(),
            &json_f32_vec(&ag["grad_w2"]),
            1e-5,
            1e-5,
        );
    }
}

#[test]
fn ported_adamw_adamw8bit_quant_safetensors_and_meta() {
    let g = load_golden();
    let p = Tensor::from_f32(&[1.0, -0.5, 0.25, 2.0, -1.5, 0.75], &[2, 3], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let grad = Tensor::from_f32(&[0.1, -0.2, 0.05, -0.3, 0.4, -0.1], &[2, 3], Device::Cpu).unwrap();
    let cfg = AdamWConfig {
        lr: 0.05,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    let mut opt = AdamW::new(vec![p.clone()], cfg);
    for _ in 0..5 {
        opt.zero_grad();
        p.set_grad(Some(grad.clone()));
        opt.step().unwrap();
    }
    assert_allclose(
        "adamw_5_steps",
        &p.to_f32_vec().unwrap(),
        &json_f32_vec(&g["adamw_5_steps"]),
        1e-5,
        1e-5,
    );

    // AdamW8bit cuts optimizer state memory by >65% on realistic tensor sizes.
    let big_p = Tensor::randn(&[64, 64], 99, Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let big_g = Tensor::randn(&[64, 64], 100, Device::Cpu).unwrap();
    let mut opt32 = AdamW::new(vec![big_p.clone()], cfg);
    let mut opt8 = AdamW8bit::new(vec![big_p.clone()], cfg);
    big_p.set_grad(Some(big_g.clone()));
    opt32.step().unwrap();
    big_p.set_grad(Some(big_g));
    opt8.step().unwrap();
    assert!(
        opt8.state_bytes() * 3 < opt32.state_bytes(),
        "expected AdamW8bit state ({}) < 1/3 of FP32 AdamW ({})",
        opt8.state_bytes(),
        opt32.state_bytes()
    );

    // Int8Linear cuts linear weight bytes by ~4x vs FP32 Linear.
    let lin = Linear::new(64, 32, true, 12, Device::Cpu).unwrap();
    let q_lin = Int8Linear::quantize_from_linear(&lin).unwrap();
    assert!(q_lin.weight_bytes() * 3 < 64 * 32 * 4);
    let x = Tensor::randn(&[4, 64], 13, Device::Cpu).unwrap();
    let y_fp = lin.forward(&x).unwrap().to_f32_vec().unwrap();
    let y_q = q_lin.forward(&x).unwrap().to_f32_vec().unwrap();
    assert_allclose("int8_linear_approx", &y_q, &y_fp, 0.05, 0.08);

    // Device::Meta allocates 0 physical bytes (serialized with global telemetry lock).
    {
        let _guard = TELEMETRY_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = memory_stats(Device::Cpu).active_bytes;
        let meta_lin = Linear::new(1024, 1024, true, 7, Device::Meta).unwrap();
        let meta_x = Tensor::zeros(&[8, 1024], DType::F32, Device::Meta).unwrap();
        let meta_y = meta_lin.forward(&meta_x).unwrap();
        assert_eq!(meta_y.dims(), &[8, 1024]);
        // Only check that our 4 MiB + 32 KiB Meta tensors did not allocate 4 MiB on CPU:
        assert!(
            memory_stats(Device::Cpu)
                .active_bytes
                .saturating_sub(before)
                < 64 * 1024,
            "Device::Meta must not allocate physical CPU tensor memory"
        );
    }

    // Safetensors round-trip.
    let tmp = std::env::temp_dir().join("fire_ported_roundtrip.safetensors");
    save_safetensors(
        &tmp,
        &[
            ("w", lin.weight()),
            (
                "idx",
                &Tensor::from_i32(&[1, 2, 3], &[3], Device::Cpu).unwrap(),
            ),
        ],
    )
    .unwrap();
    let loaded = load_safetensors(&tmp, Device::Cpu).unwrap();
    assert_allclose(
        "safetensors_w",
        &loaded["w"].to_f32_vec().unwrap(),
        &lin.weight().to_f32_vec().unwrap(),
        0.0,
        0.0,
    );
    assert_eq!(loaded["idx"].to_i32_vec().unwrap(), vec![1, 2, 3]);
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn ported_igpu_opencl_parity_compiled_fusion_and_no_silent_fallback() {
    if !igpu_is_available() && std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
        return;
    }
    assert!(
        igpu_is_available(),
        "Expected local Intel UHD Graphics OpenCL 3.0 iGPU to be available"
    );
    let dev_name = device_name(Device::Igpu);
    assert!(!dev_name.is_empty());

    let _guard = TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let g = load_golden();
    reset_execution_stats();

    let a_bc = Tensor::from_f32(&[1.0, -2.0, 3.0, 4.0, -5.0, 6.0], &[2, 3], Device::Igpu).unwrap();
    let b_bc = Tensor::from_f32(&[0.5, 1.5, -0.5], &[1, 3], Device::Igpu).unwrap();
    assert_allclose(
        "add_broadcast_igpu",
        &a_bc.add(&b_bc).unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["add_broadcast"]),
        5e-5,
        5e-5,
    );

    let m_a = Tensor::deterministic_sin(&[7, 13], 6.0, 0.6, Device::Igpu).unwrap();
    let m_b = Tensor::deterministic_sin(&[13, 5], 7.0, 0.6, Device::Igpu).unwrap();
    assert_allclose(
        "matmul_2d_igpu",
        &m_a.matmul(&m_b).unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["matmul_2d"]),
        5e-5,
        5e-5,
    );

    let bm_a = Tensor::deterministic_sin(&[2, 4, 6], 8.0, 0.5, Device::Igpu).unwrap();
    let bm_b = Tensor::deterministic_sin(&[2, 6, 3], 9.0, 0.5, Device::Igpu).unwrap();
    assert_allclose(
        "matmul_3d_igpu",
        &bm_a.matmul(&bm_b).unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["matmul_3d"]),
        5e-5,
        5e-5,
    );

    let rn_x = Tensor::deterministic_sin(&[2, 4, 6], 10.0, 1.2, Device::Igpu).unwrap();
    let rn_w = Tensor::deterministic_sin(&[6], 11.0, 0.8, Device::Igpu).unwrap();
    assert_allclose(
        "rms_norm_igpu",
        &rn_x.rms_norm(&rn_w, 1e-5).unwrap().to_f32_vec().unwrap(),
        &json_f32_vec(&g["rms_norm"]),
        5e-5,
        5e-5,
    );

    // Compiled fused chain on iGPU (cold + warm binary cache check).
    clear_kernel_cache();
    let build_graph = || {
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[3, 8]), DType::F32);
        let scale = gb.input(Shape::new(&[3, 8]), DType::F32);
        let bias = gb.input(Shape::new(&[3, 8]), DType::F32);
        let residual = gb.input(Shape::new(&[3, 8]), DType::F32);
        let norm_w = gb.input(Shape::new(&[8]), DType::F32);
        let t0 = gb.binary(BinaryOp::Mul, x, scale).unwrap();
        let t1 = gb.binary(BinaryOp::Add, t0, bias).unwrap();
        let t2 = gb.unary(UnaryOp::Silu, t1);
        let t3 = gb.binary(BinaryOp::Add, t2, residual).unwrap();
        let out = gb.rms_norm(t3, norm_w, 1e-5).unwrap();
        gb.finish(out).unwrap()
    };

    let compiled_cold = CompiledGraph::compile(build_graph(), Device::Igpu).unwrap();
    assert!(compiled_cold.report().fused_groups >= 1);
    assert!(
        compiled_cold.report().memory_plan.num_allocated_slots
            <= compiled_cold.report().memory_plan.num_ssa_intermediates
    );

    let compiled_warm = CompiledGraph::compile(build_graph(), Device::Igpu).unwrap();
    assert!(compiled_warm.report().kernel_cache_hit);

    let x = Tensor::deterministic_sin(&[3, 8], 30.0, 1.1, Device::Igpu).unwrap();
    let scale = Tensor::deterministic_sin(&[3, 8], 31.0, 0.7, Device::Igpu).unwrap();
    let bias = Tensor::deterministic_sin(&[3, 8], 32.0, 0.3, Device::Igpu).unwrap();
    let residual = Tensor::deterministic_sin(&[3, 8], 33.0, 0.5, Device::Igpu).unwrap();
    let norm_w = Tensor::deterministic_sin(&[8], 34.0, 0.9, Device::Igpu).unwrap();
    let out = compiled_warm
        .run(&[&x, &scale, &bias, &residual, &norm_w])
        .unwrap();
    assert_allclose(
        "compiled_fused_igpu",
        &out.to_f32_vec().unwrap(),
        &json_f32_vec(&g["compiled_fused_chain"]),
        5e-5,
        5e-5,
    );

    let stats = execution_stats();
    assert!(
        stats.igpu_ops >= 6,
        "expected native OpenCL iGPU dispatches, got {stats:?}"
    );
    assert_eq!(
        stats.cpu_fallback_ops, 0,
        "native iGPU ops must not silently fall back to CPU: {stats:?}"
    );
}

#[test]
fn ported_invalid_inputs_and_untested_discrete_gpu_errors() {
    let a = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu).unwrap();
    let b = Tensor::zeros(&[4, 2], DType::F32, Device::Cpu).unwrap();
    assert_eq!(a.matmul(&b).unwrap_err().error_code(), "SHAPE_MISMATCH");

    let w = Tensor::zeros(&[4, 3], DType::F32, Device::Cpu).unwrap();
    let bad_idx = Tensor::from_i32(&[0, 9], &[2], Device::Cpu).unwrap();
    assert_eq!(
        w.embedding(&bad_idx).unwrap_err().error_code(),
        "OUT_OF_BOUNDS"
    );

    let cuda_err = Tensor::zeros(&[2, 2], DType::F32, Device::Cuda(0)).unwrap_err();
    assert_eq!(cuda_err.error_code(), "BACKEND_UNAVAILABLE");

    let rocm_err = Tensor::zeros(&[2, 2], DType::F32, Device::Rocm(0)).unwrap_err();
    assert_eq!(rocm_err.error_code(), "BACKEND_UNAVAILABLE");

    // Regression test (Wave 4 / Wave 13): AdamW::step and native F64 iGPU casts run with 0 CPU
    // fallbacks on Device::Igpu, while explicit fallback telemetry still records `cpu_fallback_ops`.
    if igpu_is_available() {
        let _guard = TELEMETRY_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        reset_execution_stats();
        let p = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Igpu)
            .unwrap()
            .with_requires_grad(true);
        let g = Tensor::from_f32(&[0.1, 0.1, 0.1, 0.1], &[2, 2], Device::Igpu).unwrap();
        let mut opt = AdamW::new(vec![p.clone()], AdamWConfig::default());
        p.set_grad(Some(g));
        opt.step().unwrap();
        let st = execution_stats();
        assert!(
            st.igpu_ops > 0 && st.cpu_fallback_ops == 0,
            "Device-resident AdamW::step on Device::Igpu must run natively with 0 CPU fallbacks, got {st:?}"
        );
        // Wave 13: F64 casts now run natively on Device::Igpu via soft/hw OpenCL kernels (0 fallbacks).
        let _ = p.to_dtype(DType::F64).unwrap();
        let st_cast = execution_stats();
        assert!(
            st_cast.igpu_ops > st.igpu_ops && st_cast.cpu_fallback_ops == 0,
            "Native F64 cast on Device::Igpu must run with 0 CPU fallbacks, got {st_cast:?}"
        );
        // Verify host-CPU fallback telemetry is still recorded when an explicit fallback runs.
        fire::backend::record_cpu_fallback_op();
        let st_fb = execution_stats();
        assert!(
            st_fb.cpu_fallback_ops >= 1,
            "Host-CPU fallback op on Device::Igpu must record cpu_fallback_ops, got {st_fb:?}"
        );
        reset_execution_stats();
    }
}
