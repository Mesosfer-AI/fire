#![forbid(unsafe_code)]
//! Comprehensive Wave 7 High-Priority PyTorch 2.14.1 Rust integration, raw-precision parity,
//! numerical gradcheck, FP8, higher-order autograd, foreach, distributed, and iGPU zero-fallback tests.

use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use fire::backend::rocm::{
    require_rocm_device, rocm_device_count, rocm_device_name, rocm_is_available,
};
use fire::backend::{
    cuda_device_count, cuda_is_available, execution_stats, igpu_is_available,
    reset_execution_stats, synchronize,
};
use fire::distributed::{
    all_gather, all_gather_into_tensor, all_reduce, barrier, broadcast, recv,
    reduce_scatter_tensor, send, DistReduceOp, DistributedDataParallel, DistributedMuonAdamW,
    ProcessGroup,
};
use fire::nn::fp8_linear::{
    convert_to_float8_training, to_fp8_dynamic, Float8Linear, Float8LinearConfig,
};
use fire::nn::module::{call_with_hooks, ModuleHooks};
use fire::prelude::*;
use fire::tensor::autograd::grad_ext;
use fire::tensor::custom_fn::apply_custom_function;
use fire::tensor::ops::foreach::{
    foreach_abs, foreach_add_list, foreach_add_list_, foreach_add_scalar, foreach_add_scalar_,
    foreach_clamp_max, foreach_clamp_max_, foreach_clamp_min, foreach_clamp_min_, foreach_copy_,
    foreach_div_list, foreach_lerp_list, foreach_lerp_scalar, foreach_lerp_scalar_,
    foreach_mul_list, foreach_mul_list_, foreach_mul_scalar, foreach_mul_scalar_, foreach_neg,
    foreach_norm, foreach_reciprocal, foreach_sqrt, foreach_sub_list, foreach_zero_,
};
use fire::types::{finfo, iinfo};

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
    let w = Tensor::deterministic_sin(out.dims(), 77.0, 1.0, out.device())?;
    out.mul(&w)?.sum_dims(&[], false)?.backward()
}

struct TwoLayerMlp {
    fc1: Linear,
    fc2: Linear,
}

impl TwoLayerMlp {
    fn new(w1: Tensor, b1: Tensor, w2: Tensor) -> FireResult<Self> {
        Ok(Self {
            fc1: Linear::from_tensors(w1, Some(b1))?,
            fc2: Linear::from_tensors(w2, None)?,
        })
    }
}

impl Module for TwoLayerMlp {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.fc1.forward(x)?.silu()?;
        self.fc2.forward(&h)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut p = self.fc1.parameters();
        p.extend(self.fc2.parameters());
        p
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::with_capacity(3);
        for (k, v) in self.fc1.named_parameters() {
            out.push((format!("fc1.{k}"), v));
        }
        for (k, v) in self.fc2.named_parameters() {
            out.push((format!("fc2.{k}"), v));
        }
        out
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.fc1.to_device_dtype(device, dtype)?;
        self.fc2.to_device_dtype(device, dtype)
    }
}

/// Gate test verifying ALL iGPU-native Wave 7 ops execute natively on `Device::Igpu`
/// with strictly `igpu_ops > 0` and `cpu_fallback_ops == 0`.
#[test]
fn hp_igpu_zero_fallback_gate() -> FireResult<()> {
    if !igpu_is_available() {
        return Ok(());
    }
    let dev = Device::Igpu;

    // Pre-allocate inputs on iGPU before resetting counters.
    let x_unit = det_f32(&[4, 6], 401.0, 0.75, dev).with_requires_grad(true);
    let x_pos = Tensor::from_f32(&[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 0.8, 1.2], &[2, 4], dev)?
        .with_requires_grad(true);
    let y_bin = det_f32(&[4, 6], 402.0, 1.3, dev).with_requires_grad(true);
    let b_nz = Tensor::from_f32(
        &[
            1.5, -2.0, 0.75, -1.25, 2.5, -0.5, 1.2, 0.9, -1.8, 2.1, -0.7, 1.4, 0.6, -1.1, 2.2,
            -0.8, 1.7, -2.3, 0.85, -1.35, 1.9, -0.65, 2.4, -1.05,
        ],
        &[4, 6],
        dev,
    )?;
    let w_lerp =
        Tensor::from_f32(&[0.2, 0.4, 0.6, 0.8, 0.3, 0.7], &[1, 6], dev)?.with_requires_grad(true);
    let x_special = Tensor::from_f32(
        &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.5, 0.0, 2.5],
        &[2, 3],
        dev,
    )?;
    let cp_with_zero = Tensor::from_f32(&[1.5, 0.0, 2.0, -3.0, 0.5, 2.0, -1.0, 4.0], &[2, 4], dev)?
        .with_requires_grad(true);
    let oh_idx = Tensor::from_i32(&[0, 2, 4, 1, 3, 0], &[2, 3], dev)?;

    let sc_x = det_f32(&[3, 5], 444.0, 0.8, dev).with_requires_grad(true);
    let sc_src = det_f32(&[3, 2], 445.0, 1.1, dev).with_requires_grad(true);
    let sc_idx = Tensor::from_i32(&[4, 1, 0, 3, 2, 0], &[3, 2], dev)?;
    let sa_idx = Tensor::from_i32(&[0, 2, 0, 1, 1, 3], &[3, 2], dev)?;
    let ta_idx = Tensor::from_i32(&[4, 0, -1, 1, 3, 2], &[3, 2], dev)?;
    let ia_idx = Tensor::from_i32(&[2, 0, 2], &[3], dev)?;
    let ia_src = det_f32(&[3, 5], 451.0, 0.7, dev).with_requires_grad(true);
    let ic_idx = Tensor::from_i32(&[2, 0], &[2], dev)?;
    let ic_src = det_f32(&[2, 5], 453.0, 0.9, dev).with_requires_grad(true);

    let a_fp8 = det_f32(&[4, 6], 460.0, 2.0, dev).to_dtype(DType::F8E4M3Fn)?;
    let b_fp8 = det_f32(&[6, 5], 461.0, 2.0, dev)
        .to_dtype(DType::F8E4M3Fn)?
        .transpose(0, 1)?
        .contiguous()?
        .transpose(0, 1)?;
    let a_e5m2 = det_f32(&[4, 6], 462.0, 4.0, dev).to_dtype(DType::F8E5M2)?;
    let bias_mm = det_f32(&[5], 463.0, 0.2, dev);

    let fe_a0 = det_f32(&[3, 4], 470.0, 1.0, dev);
    let fe_a1 = det_f32(&[8], 471.0, 1.0, dev);
    let fe_b0 = Tensor::from_f32(&[1.2; 12], &[3, 4], dev)?;
    let fe_b1 = Tensor::from_f32(&[1.5; 8], &[8], dev)?;
    let fe_w0 = Tensor::from_f32(&[0.3; 12], &[3, 4], dev)?;
    let fe_w1 = Tensor::from_f32(&[0.7; 8], &[8], dev)?;

    let adv_x = det_f32(&[3, 4, 2], 472.0, 0.8, dev).with_requires_grad(true);
    let adv_r = Tensor::from_i32(&[0, -1], &[2, 1], dev)?;
    let adv_c = Tensor::from_i32(&[1, 3, -2], &[1, 3], dev)?;
    let put_r = Tensor::from_i32(&[0, 2, 1], &[3], dev)?;
    let put_c = Tensor::from_i32(&[1, 3, 0], &[3], dev)?;
    let put_v = det_f32(&[3, 2], 473.0, 0.6, dev).with_requires_grad(true);
    let ein_a = det_f32(&[2, 3, 4], 474.0, 0.7, dev).with_requires_grad(true);
    let ein_b = det_f32(&[2, 4, 5], 475.0, 0.7, dev).with_requires_grad(true);
    let fp8_x = det_f32(&[4, 6], 476.0, 0.9, dev).with_requires_grad(true);
    let fp8_w = det_f32(&[5, 6], 477.0, 0.7, dev).with_requires_grad(true);
    let fp8_b = det_f32(&[5], 478.0, 0.2, dev).with_requires_grad(true);
    let fp8_lin = Float8Linear::from_tensors(fp8_w, Some(fp8_b))?;
    let md_x = det_f32(&[2, 3, 4], 479.0, 0.8, dev).with_requires_grad(true);
    let sq_x = det_f32(&[4, 4], 480.0, 0.9, dev).with_requires_grad(true);
    let v1_x = det_f32(&[4], 481.0, 0.9, dev).with_requires_grad(true);

    synchronize(dev)?;
    reset_execution_stats();

    // 1. All 14 extended unary math ops (+ backward on smooth ones)
    for out in [
        x_unit.asin()?,
        x_unit.acos()?,
        x_unit.atan()?,
        x_unit.sinh()?,
        x_unit.cosh()?,
        x_unit.erf()?,
        x_unit.erfc()?,
        x_unit.expm1()?,
        x_unit.log1p()?,
    ] {
        weighted_backward(&out)?;
    }
    let _ = x_unit.floor()?;
    let _ = x_unit.ceil()?;
    let _ = x_unit.round()?;
    let _ = x_unit.trunc()?;
    let _ = x_unit.sign()?;

    // 2. Binary/ternary math & nan_to_num
    let out_atan2 = y_bin.atan2(&x_unit)?;
    weighted_backward(&out_atan2)?;
    let out_fmod = y_bin.fmod(&b_nz)?;
    weighted_backward(&out_fmod)?;
    let out_rem = y_bin.remainder(&b_nz)?;
    weighted_backward(&out_rem)?;
    let out_lerp_s = x_unit.lerp_scalar(&y_bin, 0.35)?;
    weighted_backward(&out_lerp_s)?;
    let out_lerp_t = x_unit.lerp_tensor(&y_bin, &w_lerp)?;
    weighted_backward(&out_lerp_t)?;
    let _ = x_special.nan_to_num(0.0, 1e4, -1e4)?;

    // 3. Scans, transforms, repeat, one_hot
    let out_cs = y_bin.cumsum(1)?;
    weighted_backward(&out_cs)?;
    let out_cp = cp_with_zero.cumprod(1)?;
    weighted_backward(&out_cp)?;
    let out_roll = y_bin.roll(&[1, -2], Some(&[0, 1]))?;
    weighted_backward(&out_roll)?;
    let out_flip = y_bin.flip(&[0, 1])?;
    weighted_backward(&out_flip)?;
    let out_rep = x_pos.repeat(&[2, 1, 2])?;
    weighted_backward(&out_rep)?;
    let _ = oh_idx.one_hot(5)?;

    // 4. Scatter, take_along_dim, index_add/copy/fill (+ backward)
    let out_sc = sc_x.scatter(1, &sc_idx, &sc_src)?;
    weighted_backward(&out_sc)?;
    let out_scs = sc_x.scatter_scalar(1, &sc_idx, -2.5)?;
    weighted_backward(&out_scs)?;
    let out_sa = sc_x.scatter_add(1, &sa_idx, &sc_src)?;
    weighted_backward(&out_sa)?;
    let out_ta = sc_x.take_along_dim(&ta_idx, 1)?;
    weighted_backward(&out_ta)?;
    let out_ia = sc_x.index_add(0, &ia_idx, &ia_src, 0.5)?;
    weighted_backward(&out_ia)?;
    let out_ic = sc_x.index_copy(0, &ic_idx, &ic_src)?;
    weighted_backward(&out_ic)?;
    let out_if = sc_x.index_fill(0, &ic_idx, -9.0)?;
    weighted_backward(&out_if)?;

    // 5. FP8 scaled_mm (E4M3xE4M3 + bias & E5M2xE4M3)
    let out_mm1 = Tensor::scaled_mm(&a_fp8, &b_fp8, 0.5, 0.25, Some(&bias_mm), DType::F32, false)?;
    let _out_mm2 = Tensor::scaled_mm(&a_e5m2, &b_fp8, 0.25, 0.125, None, DType::F32, true)?;

    // 6. Foreach multi-tensor ops
    let a_list = [fe_a0.clone(), fe_a1.clone()];
    let b_list = [fe_b0.clone(), fe_b1.clone()];
    let w_list = [fe_w0.clone(), fe_w1.clone()];
    let fe_add_out = foreach_add_list(&a_list, &b_list, 0.5)?;
    let _ = foreach_sub_list(&a_list, &b_list, 0.25)?;
    let _ = foreach_mul_list(&a_list, &b_list)?;
    let _ = foreach_div_list(&a_list, &b_list)?;
    let _ = foreach_add_scalar(&a_list, 1.25)?;
    let _ = foreach_mul_scalar(&a_list, 2.0)?;
    let _ = foreach_lerp_scalar(&a_list, &b_list, 0.3)?;
    let _ = foreach_lerp_list(&a_list, &b_list, &w_list)?;
    let _ = foreach_neg(&a_list)?;
    let _ = foreach_abs(&a_list)?;
    let _ = foreach_sqrt(&b_list)?;
    let _ = foreach_reciprocal(&b_list)?;
    let _ = foreach_clamp_min(&a_list, -0.5)?;
    let _ = foreach_clamp_max(&a_list, 0.5)?;
    let _ = foreach_norm(&a_list, 2.0)?;
    let _ = foreach_norm(&a_list, f64::INFINITY)?;

    let mut_list = [fe_a0.clone_tensor()?, fe_a1.clone_tensor()?];
    foreach_mul_scalar_(&mut_list, 1.5)?;
    foreach_add_scalar_(&mut_list, 0.5)?;
    foreach_clamp_min_(&mut_list, -1.0)?;
    foreach_clamp_max_(&mut_list, 1.0)?;
    foreach_copy_(&mut_list, &b_list)?;
    foreach_zero_(&mut_list)?;

    // 7. adv_index, adv_index_put, einsum, Float8Linear, movedim, diag, diagonal, trace (+ backward)
    let out_adv = adv_x.adv_index(&[adv_r, adv_c])?;
    weighted_backward(&out_adv)?;
    let out_put = adv_x.adv_index_put(&[put_r, put_c], &put_v, false)?;
    weighted_backward(&out_put)?;
    let out_ein = Tensor::einsum("bij,bjk->bik", &[&ein_a, &ein_b])?;
    weighted_backward(&out_ein)?;
    let out_fp8_lin = fp8_lin.forward(&fp8_x)?;
    weighted_backward(&out_fp8_lin)?;
    let out_md = md_x.movedim(&[0, 2], &[2, 1])?;
    weighted_backward(&out_md)?;
    let out_diag_2d = sq_x.diag(0)?;
    weighted_backward(&out_diag_2d)?;
    let out_diag_1d = v1_x.diag(1)?;
    weighted_backward(&out_diag_1d)?;
    let out_diagonal = sq_x.diagonal(0, 0, 1)?;
    weighted_backward(&out_diagonal)?;
    let out_trace = sq_x.trace()?;
    out_trace.backward()?;

    synchronize(dev)?;
    let stats = execution_stats();
    assert!(
        stats.igpu_ops > 0,
        "Expected igpu_ops > 0 on iGPU, got {stats:?}"
    );
    assert_eq!(
        stats.cpu_fallback_ops, 0,
        "Wave 7 iGPU zero-fallback gate failed! stats={stats:?}"
    );

    // Spot-check iGPU numerical parity against CPU reference.
    let cs_cpu = det_f32(&[4, 6], 402.0, 1.3, Device::Cpu).cumsum(1)?;
    assert_close_f32(
        "igpu cumsum",
        &out_cs.to_f32_vec()?,
        &cs_cpu.to_f32_vec()?,
        1e-4,
    );

    let cp_cpu = Tensor::from_f32(
        &[1.5, 0.0, 2.0, -3.0, 0.5, 2.0, -1.0, 4.0],
        &[2, 4],
        Device::Cpu,
    )?
    .cumprod(1)?;
    assert_close_f32(
        "igpu cumprod",
        &out_cp.to_f32_vec()?,
        &cp_cpu.to_f32_vec()?,
        1e-4,
    );

    let a_cpu_fp8 = det_f32(&[4, 6], 460.0, 2.0, Device::Cpu).to_dtype(DType::F8E4M3Fn)?;
    let b_cpu_fp8 = det_f32(&[6, 5], 461.0, 2.0, Device::Cpu)
        .to_dtype(DType::F8E4M3Fn)?
        .transpose(0, 1)?
        .contiguous()?
        .transpose(0, 1)?;
    let bias_cpu = det_f32(&[5], 463.0, 0.2, Device::Cpu);
    let mm_cpu = Tensor::scaled_mm(
        &a_cpu_fp8,
        &b_cpu_fp8,
        0.5,
        0.25,
        Some(&bias_cpu),
        DType::F32,
        false,
    )?;
    assert_close_f32(
        "igpu scaled_mm",
        &out_mm1.to_f32_vec()?,
        &mm_cpu.to_f32_vec()?,
        1e-3,
    );

    let fe_cpu = foreach_add_list(
        &[det_f32(&[3, 4], 470.0, 1.0, Device::Cpu)],
        &[Tensor::from_f32(&[1.2; 12], &[3, 4], Device::Cpu)?],
        0.5,
    )?;
    assert_close_f32(
        "igpu foreach_add_list",
        &fe_add_out[0].to_f32_vec()?,
        &fe_cpu[0].to_f32_vec()?,
        1e-5,
    );
    Ok(())
}

/// Verifies exhaustive 256-bit FP8 roundtrip & saturation, `finfo`/`iinfo`, `scaled_mm`,
/// `Float8Linear` fwd/bwd, `empty_like`, and Safetensors FP8 persistence.
#[test]
fn hp_fp8_exhaustive_finfo_scaled_mm_float8_linear_and_safetensors() -> FireResult<()> {
    // 1. Exhaustive 256-bit roundtrip for F8E4M3Fn and F8E5M2
    let mut e4m3_nans = Vec::new();
    let mut e4m3_max = 0.0f32;
    for b in 0u8..=255u8 {
        let f = DType::f8e4m3fn_bits_to_f32(b);
        assert!(
            !f.is_infinite(),
            "F8E4M3Fn has no infinities (byte=0x{b:02x})"
        );
        if f.is_nan() {
            e4m3_nans.push(b);
        } else {
            let back = DType::f32_to_f8e4m3fn_bits(f);
            assert_eq!(
                back, b,
                "F8E4M3Fn roundtrip failed at byte 0x{b:02x} (f={f})"
            );
            e4m3_max = e4m3_max.max(f.abs());
        }
    }
    assert_eq!(e4m3_nans, vec![0x7F, 0xFF]);
    assert_eq!(e4m3_max, 448.0);
    // Saturation & special cases matching PyTorch 2.14.1 Float8_e4m3fn
    assert_eq!(DType::f32_to_f8e4m3fn_bits(1000.0), 0x7E);
    assert_eq!(DType::f32_to_f8e4m3fn_bits(-1000.0), 0xFE);
    assert_eq!(DType::f32_to_f8e4m3fn_bits(f32::INFINITY), 0x7E);
    assert_eq!(DType::f32_to_f8e4m3fn_bits(f32::NEG_INFINITY), 0xFE);
    assert_eq!(DType::f32_to_f8e4m3fn_bits(f32::NAN), 0x7F);

    let mut e5m2_nans = Vec::new();
    let mut e5m2_infs = Vec::new();
    let mut e5m2_max = 0.0f32;
    for b in 0u8..=255u8 {
        let f = DType::f8e5m2_bits_to_f32(b);
        if f.is_nan() {
            e5m2_nans.push(b);
        } else if f.is_infinite() {
            e5m2_infs.push(b);
            assert_eq!(DType::f32_to_f8e5m2_bits(f), b);
        } else {
            let back = DType::f32_to_f8e5m2_bits(f);
            assert_eq!(back, b, "F8E5M2 roundtrip failed at byte 0x{b:02x} (f={f})");
            e5m2_max = e5m2_max.max(f.abs());
        }
    }
    assert_eq!(e5m2_infs, vec![0x7C, 0xFC]);
    assert_eq!(e5m2_nans, vec![0x7D, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF]);
    assert_eq!(e5m2_max, 57344.0);

    // 2. finfo / iinfo exact limits and bool rejection
    let f_e4 = finfo(DType::F8E4M3Fn)?;
    assert_eq!(f_e4.bits, 8);
    assert_eq!(f_e4.max, 448.0);
    assert_eq!(f_e4.min, -448.0);
    assert_eq!(f_e4.eps, 0.125);
    assert_eq!(f_e4.tiny, 0.015625);
    assert_eq!(f_e4.smallest_normal, 0.015625);

    let f_e5 = finfo(DType::F8E5M2)?;
    assert_eq!(f_e5.bits, 8);
    assert_eq!(f_e5.max, 57344.0);
    assert_eq!(f_e5.min, -57344.0);
    assert_eq!(f_e5.eps, 0.25);

    let i_64 = iinfo(DType::I64)?;
    assert_eq!(
        (i_64.bits, i_64.min, i_64.max),
        (64, i128::from(i64::MIN), i128::from(i64::MAX))
    );
    let i_u8 = iinfo(DType::U8)?;
    assert_eq!((i_u8.bits, i_u8.min, i_u8.max), (8, 0i128, 255i128));

    assert!(matches!(
        finfo(DType::Bool),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        iinfo(DType::Bool),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        finfo(DType::I32),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        iinfo(DType::F32),
        Err(FireError::DTypeMismatch(_))
    ));

    // 3. Tensor::scaled_mm parity against manual FP8-dequantized matmul
    let a_raw = det_f32(&[4, 6], 460.0, 2.0, Device::Cpu);
    let b_raw = det_f32(&[6, 5], 461.0, 2.0, Device::Cpu);
    let bias = det_f32(&[5], 462.0, 0.3, Device::Cpu);
    let a_q = a_raw.to_dtype(DType::F8E4M3Fn)?;
    let b_q = b_raw
        .to_dtype(DType::F8E4M3Fn)?
        .transpose(0, 1)?
        .contiguous()?
        .transpose(0, 1)?;
    let mm_out = Tensor::scaled_mm(&a_q, &b_q, 0.5, 0.25, Some(&bias), DType::F32, false)?;
    let scale_t = Tensor::full(&[1], 0.5 * 0.25, Device::Cpu)?;
    let mm_ref = a_q
        .to_dtype(DType::F32)?
        .matmul(&b_q.to_dtype(DType::F32)?)?
        .mul(&scale_t)?
        .add(&bias)?;
    assert_close_f32(
        "scaled_mm f32",
        &mm_out.to_f32_vec()?,
        &mm_ref.to_f32_vec()?,
        1e-4,
    );

    // 4. Float8Linear forward/backward + dynamic scaling + conversion helper
    let (z_q, z_inv) = to_fp8_dynamic(
        &Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?,
        DType::F8E4M3Fn,
    )?;
    assert_eq!(z_q.dtype(), DType::F8E4M3Fn);
    assert!(z_inv.is_finite() && z_inv > 0.0);

    let x = det_f32(&[4, 6], 464.0, 0.9, Device::Cpu).with_requires_grad(true);
    let w = det_f32(&[5, 6], 465.0, 0.7, Device::Cpu).with_requires_grad(true);
    let b = det_f32(&[5], 466.0, 0.2, Device::Cpu).with_requires_grad(true);
    let fp8_lin = Float8Linear::from_tensors(w.clone(), Some(b.clone()))?;
    let out = fp8_lin.forward(&x)?;
    weighted_backward(&out)?;
    assert_eq!(out.dims(), &[4, 5]);
    assert_close_f32(
        "Float8Linear grad_b",
        &b.grad().expect("grad_b").to_f32_vec()?,
        &[-0.54, -0.364, -0.139, 0.105, 0.335],
        2e-3,
    );

    assert!(Float8LinearConfig::from_recipe_name("tensorwise").is_ok());
    let l_ok = Linear::new(16, 16, true, 1, Device::Cpu)?;
    let l_skip = Linear::new(10, 16, false, 2, Device::Cpu)?;
    let orig_sid = l_ok.weight().storage_id();
    let converted = convert_to_float8_training(vec![l_ok, l_skip], 16)?;
    assert_eq!(converted.len(), 1);
    assert_eq!(converted[0].weight().storage_id(), orig_sid);

    // 5. empty_like
    let base = Tensor::zeros(&[2, 3, 4], DType::F32, Device::Cpu)?;
    let el = base.empty_like(Some(DType::F8E4M3Fn), None)?;
    assert_eq!(el.dims(), &[2, 3, 4]);
    assert_eq!(el.strides().as_slice(), &[12, 4, 1]);
    assert_eq!(el.dtype(), DType::F8E4M3Fn);

    // 6. Safetensors FP8 save/load roundtrip (clean up temp file)
    let all_u8: Vec<u8> = (0u8..=255u8).collect();
    let t_e4 = Tensor::from_bytes(&all_u8, &[16, 16], DType::F8E4M3Fn, Device::Cpu)?;
    let t_e5 = Tensor::from_bytes(&all_u8, &[16, 16], DType::F8E5M2, Device::Cpu)?;
    let mut map = BTreeMap::new();
    map.insert("fp8_e4m3".to_string(), t_e4);
    map.insert("fp8_e5m2".to_string(), t_e5);
    let tmp_path = std::env::temp_dir().join(format!(
        "fire_hp_fp8_roundtrip_{}.safetensors",
        std::process::id()
    ));
    let entries: Vec<(&str, &Tensor)> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
    save_safetensors(&tmp_path, &entries)?;
    let loaded = load_safetensors(&tmp_path, Device::Cpu)?;
    let _ = fs::remove_file(&tmp_path);
    assert_eq!(loaded["fp8_e4m3"].dtype(), DType::F8E4M3Fn);
    assert_eq!(loaded["fp8_e5m2"].dtype(), DType::F8E5M2);
    assert_eq!(loaded["fp8_e4m3"].to_bytes()?, all_u8);
    assert_eq!(loaded["fp8_e5m2"].to_bytes()?, all_u8);
    Ok(())
}

/// Verifies zero-safe `cumprod` backward (0/1/2 zeros), zero-copy `diagonal` view,
/// general `einsum`, and finite-difference `gradcheck` across scan/transform/einsum ops.
#[test]
fn hp_scan_cumprod_zeros_diagonal_view_einsum_and_gradcheck() -> FireResult<()> {
    let cfg = gc_cfg();

    // Zero-safe cumprod backward: 0 zeros, 1 zero, and 2 zeros along dim=1
    let cp_0 = Tensor::from_f64(
        &[1.2, -0.5, 0.8, 1.5, 0.7, 1.1, -0.4, 0.9],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let cp_1 = Tensor::from_f64(
        &[1.5, 0.0, 2.0, -3.0, 2.0, -1.0, 0.0, 4.0],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let cp_2 = Tensor::from_f64(
        &[1.2, 0.0, 2.5, 0.0, 3.0, 0.0, 1.5, 0.0, 2.0, -1.0],
        &[2, 5],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    for (label, t) in [("0-zero", &cp_0), ("1-zero", &cp_1), ("2-zero", &cp_2)] {
        gradcheck(|ins| ins[0].cumprod(1), &[t], cfg)?;
        let fresh = t.detach().with_requires_grad(true);
        let out = fresh.cumprod(1)?;
        out.sum_dims(&[], false)?.backward()?;
        let gx = fresh.grad().expect("cumprod grad").to_f64_vec()?;
        assert!(
            gx.iter().all(|v| v.is_finite()),
            "cumprod ({label}) produced non-finite grad: {gx:?}"
        );
    }

    // Scans & transforms gradcheck
    let x = det_f64(&[2, 3, 4], 410.0, 1.1).with_requires_grad(true);
    gradcheck(|ins| ins[0].cumsum(1), &[&x], cfg)?;
    gradcheck(|ins| ins[0].roll(&[1, -2], Some(&[0, 2])), &[&x], cfg)?;
    gradcheck(|ins| ins[0].roll(&[3], None), &[&x], cfg)?;
    gradcheck(|ins| ins[0].flip(&[0, 2]), &[&x], cfg)?;
    gradcheck(|ins| ins[0].movedim(&[0, 2], &[2, 1]), &[&x], cfg)?;

    let x2d = det_f64(&[2, 3], 411.0, 0.9).with_requires_grad(true);
    gradcheck(|ins| ins[0].repeat(&[2, 1, 2]), &[&x2d], cfg)?;
    gradcheck(|ins| ins[0].tile(&[2, 2]), &[&x2d], cfg)?;
    gradcheck(|ins| ins[0].diag(1), &[&x2d], cfg)?;
    let x1d = det_f64(&[4], 412.0, 0.9).with_requires_grad(true);
    gradcheck(|ins| ins[0].diag(-1), &[&x1d], cfg)?;
    let xsq = det_f64(&[4, 4], 413.0, 0.9).with_requires_grad(true);
    gradcheck(|ins| ins[0].trace(), &[&xsq], cfg)?;

    // Error checks on flip & repeat
    assert!(matches!(
        x2d.flip(&[1, 1]),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(x2d.repeat(&[2]), Err(FireError::ShapeMismatch(_))));

    // Zero-copy diagonal view metadata & shared storage proof
    let d3 = det_f64(&[2, 4, 5], 414.0, 1.0).with_requires_grad(true);
    let dv_pos = d3.diagonal(1, 1, 2)?;
    assert!(dv_pos.is_view());
    assert_eq!(dv_pos.storage_id(), d3.storage_id());
    assert_eq!(dv_pos.dims(), &[2, 4]);
    assert_eq!(dv_pos.strides().as_slice(), &[20, 6]);
    assert_eq!(dv_pos.storage_offset(), 1);
    let dv_neg = d3.diagonal(-1, 1, 2)?;
    assert_eq!(dv_neg.storage_id(), d3.storage_id());
    assert_eq!(dv_neg.dims(), &[2, 3]);
    assert_eq!(dv_neg.storage_offset(), 5);
    gradcheck(|ins| ins[0].diagonal(1, 1, 2), &[&d3], cfg)?;

    // General einsum forward + backward gradcheck
    let q = det_f64(&[2, 2, 3, 4], 415.0, 0.6).with_requires_grad(true);
    let k = det_f64(&[2, 2, 5, 4], 416.0, 0.6).with_requires_grad(true);
    gradcheck(
        |ins| Tensor::einsum("bhid,bhjd->bhij", &[&ins[0], &ins[1]]),
        &[&q, &k],
        cfg,
    )?;

    let batch_sq = det_f64(&[2, 3, 3, 3], 417.0, 0.7).with_requires_grad(true);
    gradcheck(
        |ins| Tensor::einsum("...ii->...", &[&ins[0]]),
        &[&batch_sq],
        cfg,
    )?;

    let m1 = det_f64(&[2, 3], 418.0, 0.6).with_requires_grad(true);
    let m2 = det_f64(&[3, 4], 419.0, 0.6).with_requires_grad(true);
    let m3 = det_f64(&[4, 2], 420.0, 0.6).with_requires_grad(true);
    gradcheck(
        |ins| Tensor::einsum("ij,jk,kl->il", &[&ins[0], &ins[1], &ins[2]]),
        &[&m1, &m2, &m3],
        cfg,
    )?;

    let va = det_f64(&[3], 421.0, 0.8).with_requires_grad(true);
    let vb = det_f64(&[4], 422.0, 0.8).with_requires_grad(true);
    gradcheck(
        |ins| Tensor::einsum("i,j->ij", &[&ins[0], &ins[1]]),
        &[&va, &vb],
        cfg,
    )?;
    Ok(())
}

/// Verifies extended math (`asin`..`sign`, `atan2`, `fmod`, `remainder`, `lerp`, `nan_to_num`)
/// gradchecks and set ops (`one_hot`, `nonzero`, `unique`, `bincount`) edge cases.
#[test]
fn hp_math_set_ops_gradcheck_and_edge_cases() -> FireResult<()> {
    let cfg = gc_cfg();

    let x_u = det_f64(&[2, 3], 425.0, 0.7).with_requires_grad(true);
    gradcheck(|ins| ins[0].asin(), &[&x_u], cfg)?;
    gradcheck(|ins| ins[0].acos(), &[&x_u], cfg)?;
    gradcheck(|ins| ins[0].atan(), &[&x_u], cfg)?;
    gradcheck(|ins| ins[0].sinh(), &[&x_u], cfg)?;
    gradcheck(|ins| ins[0].cosh(), &[&x_u], cfg)?;
    gradcheck(|ins| ins[0].erf(), &[&x_u], cfg)?;
    gradcheck(|ins| ins[0].erfc(), &[&x_u], cfg)?;
    gradcheck(|ins| ins[0].expm1(), &[&x_u], cfg)?;
    gradcheck(|ins| ins[0].log1p(), &[&x_u], cfg)?;

    // Zero-derivative piecewise ops
    for out in [
        x_u.floor()?,
        x_u.ceil()?,
        x_u.round()?,
        x_u.trunc()?,
        x_u.sign()?,
    ] {
        x_u.zero_grad();
        out.sum_dims(&[], false)?.backward()?;
        assert!(x_u
            .grad()
            .expect("zero grad")
            .to_f64_vec()?
            .iter()
            .all(|&v| v == 0.0));
    }

    // atan2, fmod, remainder, lerp_scalar, lerp_tensor gradchecks
    let ya = det_f64(&[2, 3], 430.0, 1.2).with_requires_grad(true);
    let xa = det_f64(&[2, 3], 431.0, 1.2).with_requires_grad(true);
    gradcheck(|ins| ins[0].atan2(&ins[1]), &[&ya, &xa], cfg)?;

    let fa =
        Tensor::from_f64(&[-5.3, -2.7, 3.4, 4.8], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let fb = Tensor::from_f64(&[2.0, -1.5, -1.2, 2.5], &[2, 2], Device::Cpu)?;
    gradcheck(|ins| ins[0].fmod(&fb), &[&fa], cfg)?;
    gradcheck(|ins| ins[0].remainder(&fb), &[&fa], cfg)?;

    let ls = det_f64(&[2, 3], 432.0, 1.0).with_requires_grad(true);
    let le = det_f64(&[2, 3], 433.0, 1.0).with_requires_grad(true);
    let lw = Tensor::from_f64(&[0.2, 0.5, 0.8], &[1, 3], Device::Cpu)?.with_requires_grad(true);
    gradcheck(|ins| ins[0].lerp_scalar(&ins[1], 0.35), &[&ls, &le], cfg)?;
    gradcheck(
        |ins| ins[0].lerp_tensor(&ins[1], &ins[2]),
        &[&ls, &le, &lw],
        cfg,
    )?;

    // nan_to_num
    let sp = Tensor::from_f32(
        &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.5],
        &[4],
        Device::Cpu,
    )?;
    assert_eq!(
        sp.nan_to_num(-2.0, 50.0, -50.0)?.to_f32_vec()?,
        vec![-2.0, 50.0, -50.0, 1.5]
    );

    // one_hot, nonzero, unique, bincount
    let oh_in = Tensor::from_i32(&[0, 2, 1], &[3], Device::Cpu)?;
    let oh_out = oh_in.one_hot(4)?;
    assert_eq!(oh_out.dims(), &[3, 4]);
    assert_eq!(
        oh_out.to_i64_vec()?,
        vec![1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0]
    );
    assert!(matches!(
        Tensor::from_i32(&[0, 4], &[2], Device::Cpu)?.one_hot(4),
        Err(FireError::OutOfBounds(_))
    ));

    let nz_in = Tensor::from_f32(&[0.0, 3.0, -1.0, 0.0], &[2, 2], Device::Cpu)?;
    let nz = nz_in.nonzero()?;
    assert_eq!(nz.dims(), &[2, 2]);
    assert_eq!(nz.to_i64_vec()?, vec![0, 1, 1, 0]);

    let u_in = Tensor::from_i32(&[3, 1, 2, 1, 3], &[5], Device::Cpu)?;
    let (uv, uinv, ucnt) = u_in.unique(true, true, true)?;
    assert_eq!(uv.to_i32_vec()?, vec![1, 2, 3]);
    assert_eq!(uinv.expect("inv").to_i64_vec()?, vec![2, 0, 1, 0, 2]);
    assert_eq!(ucnt.expect("cnt").to_i64_vec()?, vec![2, 1, 2]);

    let bc_in = Tensor::from_i32(&[0, 2, 2, 1], &[4], Device::Cpu)?;
    assert_eq!(bc_in.bincount(None, 4)?.to_i64_vec()?, vec![1, 1, 2, 0]);
    assert!(matches!(
        Tensor::from_i32(&[0, -1], &[2], Device::Cpu)?.bincount(None, 0),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

/// Verifies multi-tensor `adv_index`, `adv_index_put`, scatter/index gradchecks,
/// in-place version bump, and leaf-with-grad rejection.
#[test]
fn hp_adv_indexing_scatter_inplace_version_and_leaf_guard() -> FireResult<()> {
    let cfg = gc_cfg();

    // Gradchecks for scatter, scatter_scalar, scatter_add, take_along_dim, index_add/copy/fill
    let x = det_f64(&[3, 4], 444.0, 0.9).with_requires_grad(true);
    let src = det_f64(&[3, 2], 445.0, 0.8).with_requires_grad(true);
    let idx = Tensor::from_i32(&[3, 1, 0, 2, 1, 0], &[3, 2], Device::Cpu)?;
    let dup_idx = Tensor::from_i32(&[0, 0, 2, 1, 3, 3], &[3, 2], Device::Cpu)?;
    gradcheck(|ins| ins[0].scatter(1, &idx, &ins[1]), &[&x, &src], cfg)?;
    gradcheck(|ins| ins[0].scatter_scalar(1, &idx, -1.5), &[&x], cfg)?;
    gradcheck(
        |ins| ins[0].scatter_add(1, &dup_idx, &ins[1]),
        &[&x, &src],
        cfg,
    )?;

    let ta_idx = Tensor::from_i32(&[-1, 0, 2, -2, 1, 3], &[3, 2], Device::Cpu)?;
    gradcheck(|ins| ins[0].take_along_dim(&ta_idx, 1), &[&x], cfg)?;

    let idx1 = Tensor::from_i32(&[2, 0, 2], &[3], Device::Cpu)?;
    let src1 = det_f64(&[3, 4], 446.0, 0.7).with_requires_grad(true);
    gradcheck(
        |ins| ins[0].index_add(0, &idx1, &ins[1], 0.5),
        &[&x, &src1],
        cfg,
    )?;
    let idx_u = Tensor::from_i32(&[2, 0], &[2], Device::Cpu)?;
    let src_u = det_f64(&[2, 4], 447.0, 0.7).with_requires_grad(true);
    gradcheck(
        |ins| ins[0].index_copy(0, &idx_u, &ins[1]),
        &[&x, &src_u],
        cfg,
    )?;
    gradcheck(|ins| ins[0].index_fill(0, &idx_u, -4.25), &[&x], cfg)?;

    // Multi-tensor adv_index & adv_index_put (accumulate true & false) gradchecks
    let x3 = det_f64(&[3, 4, 2], 448.0, 0.8).with_requires_grad(true);
    let r_idx = Tensor::from_i32(&[0, -1], &[2, 1], Device::Cpu)?;
    let c_idx = Tensor::from_i32(&[1, 3, -2], &[1, 3], Device::Cpu)?;
    gradcheck(
        |ins| ins[0].adv_index(&[r_idx.clone(), c_idx.clone()]),
        &[&x3],
        cfg,
    )?;

    let put_r = Tensor::from_i32(&[0, 2, 0, 1], &[4], Device::Cpu)?;
    let put_c = Tensor::from_i32(&[1, 3, 1, 0], &[4], Device::Cpu)?;
    let put_v = det_f64(&[4, 2], 449.0, 0.6).with_requires_grad(true);
    gradcheck(
        |ins| ins[0].adv_index_put(&[put_r.clone(), put_c.clone()], &ins[1], true),
        &[&x3, &put_v],
        cfg,
    )?;

    let put_r_uniq = Tensor::from_i32(&[0, 2, 1], &[3], Device::Cpu)?;
    let put_c_uniq = Tensor::from_i32(&[1, 3, 0], &[3], Device::Cpu)?;
    let put_v_uniq = det_f64(&[3, 2], 449.5, 0.6).with_requires_grad(true);
    gradcheck(
        |ins| ins[0].adv_index_put(&[put_r_uniq.clone(), put_c_uniq.clone()], &ins[1], false),
        &[&x3, &put_v_uniq],
        cfg,
    )?;

    // In-place leaf-with-grad rejection & version counter bump
    let leaf =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let li = Tensor::from_i32(&[0, 1], &[2, 1], Device::Cpu)?;
    let ls = Tensor::from_f32(&[5.0, 6.0], &[2, 1], Device::Cpu)?;
    let li1 = Tensor::from_i32(&[1], &[1], Device::Cpu)?;
    let ls1 = Tensor::from_f32(&[7.0, 8.0], &[1, 2], Device::Cpu)?;
    assert!(matches!(
        leaf.scatter_(1, &li, &ls),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        leaf.scatter_scalar_(1, &li, 0.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        leaf.scatter_add_(1, &li, &ls),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        leaf.index_add_(0, &li1, &ls1, 1.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        leaf.index_copy_(0, &li1, &ls1),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        leaf.index_fill_(0, &li1, 0.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        leaf.adv_index_put_(
            &[li1.clone(), li1.clone()],
            &Tensor::from_f32(&[9.0], &[1], Device::Cpu)?,
            false
        ),
        Err(FireError::InvalidArgument(_))
    ));

    let v0 = leaf.storage_version();
    no_grad(|| leaf.index_fill_(0, &li1, -3.0))?;
    assert_eq!(leaf.storage_version(), v0 + 1);
    assert_eq!(leaf.to_f32_vec()?, vec![1.0, 2.0, -3.0, -3.0]);
    Ok(())
}

/// Verifies higher-order `grad_ext(..., create_graph=true)`, `Tensor::register_hook`,
/// `apply_custom_function`, and `ModuleHooks` / `call_with_hooks`.
#[test]
fn hp_autograd_higher_order_hooks_custom_fn_and_module_hooks() -> FireResult<()> {
    // 1. Higher-order derivatives for x^3, sin(x)^2, and sum((x @ w)^2)
    let x = Tensor::from_f32(&[-1.5, -0.5, 0.75, 2.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let y_cubic = x.mul(&x)?.mul(&x)?.sum_dims(&[], false)?;
    let g1 = grad_ext(
        &[y_cubic],
        std::slice::from_ref(&x),
        None,
        true,
        true,
        false,
    )?
    .remove(0)
    .expect("g1");
    assert!(g1.requires_grad());
    let g2 = grad_ext(
        &[g1.sum_dims(&[], false)?],
        std::slice::from_ref(&x),
        None,
        false,
        false,
        false,
    )?
    .remove(0)
    .expect("g2");
    assert_close_f32(
        "d(x^3)/dx",
        &g1.to_f32_vec()?,
        &[6.75, 0.75, 1.6875, 12.0],
        1e-4,
    );
    assert_close_f32(
        "d2(x^3)/dx2",
        &g2.to_f32_vec()?,
        &[-9.0, -3.0, 4.5, 12.0],
        1e-4,
    );

    let xs = Tensor::from_f32(&[0.3, -0.7, 1.1], &[3], Device::Cpu)?.with_requires_grad(true);
    let sin_x = xs.sin()?;
    let y_sin_sq = sin_x.mul(&sin_x)?.sum_dims(&[], false)?;
    let sg1 = grad_ext(
        &[y_sin_sq],
        std::slice::from_ref(&xs),
        None,
        true,
        true,
        false,
    )?
    .remove(0)
    .expect("sg1");
    let sg2 = grad_ext(
        &[sg1.sum_dims(&[], false)?],
        std::slice::from_ref(&xs),
        None,
        false,
        false,
        false,
    )?
    .remove(0)
    .expect("sg2");
    let exp_sg1: Vec<f32> = [0.3f32, -0.7, 1.1]
        .iter()
        .map(|&v| (2.0 * v).sin())
        .collect();
    let exp_sg2: Vec<f32> = [0.3f32, -0.7, 1.1]
        .iter()
        .map(|&v| 2.0 * (2.0 * v).cos())
        .collect();
    assert_close_f32("d(sin^2)/dx", &sg1.to_f32_vec()?, &exp_sg1, 1e-4);
    assert_close_f32("d2(sin^2)/dx2", &sg2.to_f32_vec()?, &exp_sg2, 1e-4);

    let xm = det_f32(&[2, 3], 452.0, 0.8, Device::Cpu).with_requires_grad(true);
    let wm = det_f32(&[3, 4], 453.0, 0.7, Device::Cpu);
    let proj = xm.matmul(&wm)?;
    let ym = proj.mul(&proj)?.sum_dims(&[], false)?;
    let mg1 = grad_ext(&[ym], std::slice::from_ref(&xm), None, true, true, false)?
        .remove(0)
        .expect("mg1");
    let wg = det_f32(&[2, 3], 77.0, 1.0, Device::Cpu);
    let mg2 = grad_ext(
        &[mg1.mul(&wg)?.sum_dims(&[], false)?],
        &[xm],
        None,
        false,
        false,
        false,
    )?
    .remove(0)
    .expect("mg2");
    // Analytic Hessian-vector product for y = ||X W||_F^2: H[wg] = 2 * wg @ W @ W^T
    let two = Tensor::full(&[1], 2.0, Device::Cpu)?;
    let exp_mg2 = wg.matmul(&wm)?.matmul(&wm.transpose(0, 1)?)?.mul(&two)?;
    assert_close_f32(
        "quadratic_mm g2",
        &mg2.to_f32_vec()?,
        &exp_mg2.to_f32_vec()?,
        1e-4,
    );

    // 2. Tensor::register_hook + HookHandle::remove
    let hx = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&calls);
    let h1 = hx.register_hook(move |g| {
        calls_ref.fetch_add(1, Ordering::SeqCst);
        let s = Tensor::full(&[1], 0.5, g.device())?;
        Ok(Some(g.mul(&s)?))
    })?;
    let h2 = hx.register_hook(|g| {
        let a = Tensor::full(&[1], 100.0, g.device())?;
        Ok(Some(g.add(&a)?))
    })?;
    h2.remove();
    h2.remove();
    hx.mul(&hx)?.sum_dims(&[], false)?.backward()?;
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_close_f32(
        "tensor hook grad",
        &hx.grad().unwrap().to_f32_vec()?,
        &[2.0, -3.0],
        1e-5,
    );
    h1.remove();

    // 3. apply_custom_function
    let cx = Tensor::from_f32(&[1.5, -2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let raw = no_grad(|| {
        let s = Tensor::full(&[1], 2.0, Device::Cpu)?;
        let b = Tensor::full(&[1], 0.5, Device::Cpu)?;
        cx.mul(&cx)?.mul(&s)?.add(&b)
    })?;
    let cy = apply_custom_function(
        std::slice::from_ref(&cx),
        raw,
        std::slice::from_ref(&cx),
        |saved, go| {
            let four = Tensor::full(&[1], 4.0, go.device())?;
            Ok(vec![Some(go.mul(&saved[0].mul(&four)?)?)])
        },
    )?;
    assert_close_f32("custom_fn fwd", &cy.to_f32_vec()?, &[5.0, 8.5, 18.5], 1e-5);
    cy.sum_dims(&[], false)?.backward()?;
    assert_close_f32(
        "custom_fn bwd",
        &cx.grad().unwrap().to_f32_vec()?,
        &[6.0, -8.0, 12.0],
        1e-5,
    );

    // 4. ModuleHooks + call_with_hooks on Linear
    let mx = Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
    let mw =
        Tensor::from_f32(&[3.0, -1.0, 0.5, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let mb = Tensor::from_f32(&[0.25, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
    let lin = Linear::from_tensors(mw, Some(mb))?;
    let hooks = ModuleHooks::new();
    let hp1 = hooks.register_forward_pre_hook(|inp| {
        let s = Tensor::full(&[1], 2.0, inp.device())?;
        Ok(Some(inp.mul(&s)?))
    });
    let hp2 = hooks.register_forward_hook(|_inp, out| {
        let a = Tensor::full(&[1], 1.0, out.device())?;
        Ok(Some(out.add(&a)?))
    });
    let hp3 = hooks.register_full_backward_hook(|gi| {
        let s = Tensor::full(&[1], 0.5, gi.device())?;
        Ok(Some(gi.mul(&s)?))
    });
    let mout = call_with_hooks(&lin, &hooks, &mx)?;
    // pre: [2, 4]; lin: [2*3 + 4*(-1) + 0.25, 2*0.5 + 4*4 - 0.5] = [2.25, 16.5]; post +1 = [3.25, 17.5]
    assert_close_f32("module_hooks out", &mout.to_f32_vec()?, &[3.25, 17.5], 1e-5);
    mout.sum_dims(&[], false)?.backward()?;
    // grad_b = [1, 1]; grad_w = outer([1,1], pre_x=[2,4]) = [[2,4],[2,4]]
    // grad_pre_x = [1,1] @ W = [3.5, 3.0] -> bwd_hook (*0.5) = [1.75, 1.5] -> pre_hook (*2.0) = [3.5, 3.0]
    assert_close_f32(
        "module_hooks grad_b",
        &lin.bias().unwrap().grad().unwrap().to_f32_vec()?,
        &[1.0, 1.0],
        1e-5,
    );
    assert_close_f32(
        "module_hooks grad_w",
        &lin.weight().grad().unwrap().to_f32_vec()?,
        &[2.0, 4.0, 2.0, 4.0],
        1e-5,
    );
    assert_close_f32(
        "module_hooks grad_x",
        &mx.grad().unwrap().to_f32_vec()?,
        &[3.5, 3.0],
        1e-5,
    );
    hp1.remove();
    hp2.remove();
    hp3.remove();
    assert!(hooks.is_empty());
    Ok(())
}

/// Verifies `foreach_*` atomic pre-validation (guaranteeing zero partial mutation on errors).
#[test]
fn hp_foreach_parity_and_atomic_prevalidation() -> FireResult<()> {
    let a0 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
    let a1 = Tensor::from_f32(&[4.0, 5.0], &[2], Device::Cpu)?;
    let b0 = Tensor::from_f32(&[10.0, 20.0, 30.0], &[3], Device::Cpu)?;
    let b1_bad_shape = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
    let b1_bad_dtype = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;

    let snap0 = a0.to_f32_vec()?;
    let ver0 = a0.storage_version();

    // Length mismatch must fail without mutating a0
    assert!(matches!(
        foreach_add_list_(&[a0.clone(), a1.clone()], std::slice::from_ref(&b0), 1.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(a0.to_f32_vec()?, snap0);
    assert_eq!(a0.storage_version(), ver0);

    // Shape mismatch in second tensor must fail atomically without mutating first tensor
    assert!(matches!(
        foreach_add_list_(
            &[a0.clone(), a1.clone()],
            &[b0.clone(), b1_bad_shape.clone()],
            1.0
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    assert_eq!(a0.to_f32_vec()?, snap0);
    assert_eq!(a0.storage_version(), ver0);

    assert!(matches!(
        foreach_mul_list_(
            &[a0.clone(), a1.clone()],
            &[b0.clone(), b1_bad_shape.clone()]
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    assert_eq!(a0.to_f32_vec()?, snap0);
    assert_eq!(a0.storage_version(), ver0);

    assert!(matches!(
        foreach_lerp_scalar_(
            &[a0.clone(), a1.clone()],
            &[b0.clone(), b1_bad_shape.clone()],
            0.5
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    assert_eq!(a0.to_f32_vec()?, snap0);
    assert_eq!(a0.storage_version(), ver0);

    // Dtype mismatch in foreach_mul_list_ must fail atomically without mutating first tensor
    assert!(matches!(
        foreach_mul_list_(&[a0.clone(), a1.clone()], &[b0.clone(), b1_bad_dtype]),
        Err(FireError::DTypeMismatch(_))
    ));
    assert_eq!(a0.to_f32_vec()?, snap0);
    assert_eq!(a0.storage_version(), ver0);

    // Shape mismatch in foreach_copy_ must fail atomically without mutating first tensor
    assert!(matches!(
        foreach_copy_(&[a0.clone(), a1.clone()], &[b0.clone(), b1_bad_shape]),
        Err(FireError::ShapeMismatch(_))
    ));
    assert_eq!(a0.to_f32_vec()?, snap0);
    assert_eq!(a0.storage_version(), ver0);

    // Valid foreach_norm (L2, L1, Inf)
    let norms_l2 = foreach_norm(&[a0.clone(), a1.clone()], 2.0)?;
    assert_close_f32(
        "foreach_norm L2[0]",
        &[norms_l2[0].item_f32()?],
        &[14.0f32.sqrt()],
        1e-5,
    );
    assert_close_f32(
        "foreach_norm L2[1]",
        &[norms_l2[1].item_f32()?],
        &[41.0f32.sqrt()],
        1e-5,
    );
    let norms_inf = foreach_norm(&[a0, a1], f64::INFINITY)?;
    assert_close_f32(
        "foreach_norm Inf[0]",
        &[norms_inf[0].item_f32()?],
        &[3.0],
        1e-5,
    );
    assert_close_f32(
        "foreach_norm Inf[1]",
        &[norms_inf[1].item_f32()?],
        &[5.0],
        1e-5,
    );
    Ok(())
}

/// Verifies `fire-distributed` multi-rank `inproc` + real loopback `tcp` collectives,
/// async `WorkHandle`, `DDP` matching single-rank global batch, and ZeRO-2 `DistributedMuonAdamW`.
#[test]
fn hp_distributed_inproc_tcp_collectives_ddp_and_zero2_muon_adamw() -> FireResult<()> {
    // 1. Multi-rank inproc (world_size=3) + real loopback TCP (world_size=2) collectives + async WorkHandle
    for (use_tcp, ws) in [(false, 3usize), (true, 2usize)] {
        let groups = if use_tcp {
            ProcessGroup::init_tcp_ephemeral(ws)?
        } else {
            ProcessGroup::init_inproc(ws)?
        };
        let rank_vals: Vec<Vec<f32>> = (0..ws)
            .map(|r| {
                vec![
                    (r as f32) + 1.0,
                    (r as f32) * 2.0 - 1.0,
                    3.0,
                    -0.5 * (r as f32 + 1.0),
                ]
            })
            .collect();

        type CollectiveOutputs = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
        let outputs: Vec<FireResult<CollectiveOutputs>> = std::thread::scope(|scope| {
            let mut hs = Vec::with_capacity(ws);
            for (r, pg) in groups.into_iter().enumerate() {
                let my_vals = rank_vals[r].clone();
                hs.push(scope.spawn(move || {
                    // Async all_reduce Sum
                    let t_sum = Tensor::from_f32(&my_vals, &[2, 2], Device::Cpu)?;
                    let work = all_reduce(&pg, &t_sum, DistReduceOp::Sum, true)?;
                    work.wait()?;
                    assert!(work.is_completed());

                    // Broadcast from rank 1
                    let t_bc = Tensor::from_f32(&my_vals, &[2, 2], Device::Cpu)?;
                    broadcast(&pg, &t_bc, 1, false)?.wait()?;

                    // all_gather + all_gather_into_tensor
                    let mut ag_list = Vec::with_capacity(ws);
                    for _ in 0..ws {
                        ag_list.push(Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?);
                    }
                    let ag_in = Tensor::from_f32(&my_vals, &[2, 2], Device::Cpu)?;
                    all_gather(&pg, &ag_list, &ag_in, false)?.wait()?;
                    let ag_flat = Tensor::zeros(&[2 * ws, 2], DType::F32, Device::Cpu)?;
                    all_gather_into_tensor(&pg, &ag_flat, &ag_in, false)?.wait()?;

                    // reduce_scatter_tensor
                    let mut rs_in_vals = Vec::with_capacity(ws * 4);
                    for chunk in 0..ws {
                        for &v in &my_vals {
                            rs_in_vals.push(v + chunk as f32);
                        }
                    }
                    let rs_in = Tensor::from_f32(&rs_in_vals, &[2 * ws, 2], Device::Cpu)?;
                    let rs_out = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?;
                    reduce_scatter_tensor(&pg, &rs_out, &rs_in, DistReduceOp::Avg, false)?
                        .wait()?;

                    // Point-to-point send/recv (rank 0 -> rank 1)
                    let p2p_t = if r == 0 {
                        let s = Tensor::from_f32(&[42.0, -7.5], &[2], Device::Cpu)?;
                        send(&pg, &s, 1)?;
                        s
                    } else if r == 1 {
                        let dst = Tensor::zeros(&[2], DType::F32, Device::Cpu)?;
                        recv(&pg, &dst, 0)?;
                        dst
                    } else {
                        Tensor::from_f32(&[42.0, -7.5], &[2], Device::Cpu)?
                    };

                    barrier(&pg)?;
                    Ok((
                        t_sum.to_f32_vec()?,
                        t_bc.to_f32_vec()?,
                        ag_flat.to_f32_vec()?,
                        rs_out.to_f32_vec()?,
                        p2p_t.to_f32_vec()?,
                    ))
                }));
            }
            hs.into_iter()
                .map(|h| h.join().expect("thread panic"))
                .collect()
        });

        let mut exp_sum = vec![0.0f32; 4];
        let mut exp_ag = Vec::with_capacity(ws * 4);
        for rv in &rank_vals {
            for (acc, &v) in exp_sum.iter_mut().zip(rv) {
                *acc += v;
            }
            exp_ag.extend_from_slice(rv);
        }
        for (r, res) in outputs.into_iter().enumerate() {
            let (got_sum, got_bc, got_ag, got_rs, got_p2p) = res?;
            assert_close_f32("dist all_reduce sum", &got_sum, &exp_sum, 1e-5);
            assert_close_f32("dist broadcast", &got_bc, &rank_vals[1], 1e-6);
            assert_close_f32("dist all_gather", &got_ag, &exp_ag, 1e-6);
            let exp_rs: Vec<f32> = exp_sum
                .iter()
                .map(|&s| (s + (ws * r) as f32) / ws as f32)
                .collect();
            assert_close_f32("dist reduce_scatter avg", &got_rs, &exp_rs, 1e-5);
            assert_close_f32("dist send/recv", &got_p2p, &[42.0, -7.5], 1e-6);
        }
    }

    // 2. DDP 2-rank step matches single-rank global batch training
    let w1_init = det_f32(&[6, 4], 490.0, 0.5, Device::Cpu);
    let b1_init = det_f32(&[6], 491.0, 0.2, Device::Cpu);
    let w2_init = det_f32(&[5, 6], 492.0, 0.5, Device::Cpu);
    let x0 = det_f32(&[2, 4], 493.0, 0.8, Device::Cpu);
    let x1 = det_f32(&[2, 4], 494.0, 0.8, Device::Cpu);
    let t0 = Tensor::from_i32(&[1, 3], &[2], Device::Cpu)?;
    let t1 = Tensor::from_i32(&[0, 4], &[2], Device::Cpu)?;
    let opt_cfg = AdamWConfig {
        lr: 0.05,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };

    let ref_mlp = TwoLayerMlp::new(
        w1_init.clone_tensor()?.with_requires_grad(true),
        b1_init.clone_tensor()?.with_requires_grad(true),
        w2_init.clone_tensor()?.with_requires_grad(true),
    )?;
    let global_x = Tensor::cat(&[&x0, &x1], 0)?;
    let global_t = Tensor::cat(&[&t0, &t1], 0)?;
    ref_mlp
        .forward(&global_x)?
        .cross_entropy(&global_t)?
        .backward()?;
    let mut ref_opt = AdamW::new(ref_mlp.parameters(), opt_cfg);
    ref_opt.step()?;

    let ddp_groups = ProcessGroup::init_inproc(2)?;
    let rank_batches = [(x0, t0), (x1, t1)];
    type DdpParamsOut = (Vec<f32>, Vec<f32>, Vec<f32>);
    let ddp_out: Vec<FireResult<DdpParamsOut>> = std::thread::scope(|scope| {
        let mut hs = Vec::new();
        for (pg, (xr, tr)) in ddp_groups.into_iter().zip(rank_batches) {
            let w1_r = w1_init.clone_tensor().unwrap().with_requires_grad(true);
            let b1_r = b1_init.clone_tensor().unwrap().with_requires_grad(true);
            let w2_r = w2_init.clone_tensor().unwrap().with_requires_grad(true);
            hs.push(scope.spawn(move || {
                let ddp = DistributedDataParallel::new(TwoLayerMlp::new(w1_r, b1_r, w2_r)?, pg)?;
                ddp.forward(&xr)?.cross_entropy(&tr)?.backward()?;
                ddp.sync_gradients()?;
                let mut opt = AdamW::new(ddp.parameters(), opt_cfg);
                opt.step()?;
                Ok((
                    ddp.module().fc1.weight().to_f32_vec()?,
                    ddp.module().fc1.bias().unwrap().to_f32_vec()?,
                    ddp.module().fc2.weight().to_f32_vec()?,
                ))
            }));
        }
        hs.into_iter()
            .map(|h| h.join().expect("ddp panic"))
            .collect()
    });
    for res in ddp_out {
        let (gw1, gb1, gw2) = res?;
        assert_close_f32("ddp w1", &gw1, &ref_mlp.fc1.weight().to_f32_vec()?, 1e-5);
        assert_close_f32(
            "ddp b1",
            &gb1,
            &ref_mlp.fc1.bias().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close_f32("ddp w2", &gw2, &ref_mlp.fc2.weight().to_f32_vec()?, 1e-5);
    }

    // 3. ZeRO-2 DistributedMuonAdamW matches single-rank Muon + AdamW and shards optimizer state memory
    let m0 = det_f32(&[4, 6], 500.0, 0.7, Device::Cpu);
    let m1 = det_f32(&[6, 4], 501.0, 0.7, Device::Cpu);
    let a0 = det_f32(&[4], 506.0, 0.8, Device::Cpu);
    let a1 = det_f32(&[6], 507.0, 0.8, Device::Cpu);
    let mg = [
        [
            det_f32(&[4, 6], 502.0, 0.3, Device::Cpu),
            det_f32(&[6, 4], 503.0, 0.3, Device::Cpu),
        ],
        [
            det_f32(&[4, 6], 504.0, 0.3, Device::Cpu),
            det_f32(&[6, 4], 505.0, 0.3, Device::Cpu),
        ],
    ];
    let ag = [
        [
            det_f32(&[4], 508.0, 0.2, Device::Cpu),
            det_f32(&[6], 509.0, 0.2, Device::Cpu),
        ],
        [
            det_f32(&[4], 510.0, 0.2, Device::Cpu),
            det_f32(&[6], 511.0, 0.2, Device::Cpu),
        ],
    ];
    let muon_cfg = MuonConfig {
        lr: 0.02,
        weight_decay: 0.01,
        momentum: 0.95,
        nesterov: true,
        eps: 1e-7,
        ns_steps: 5,
        adjust_lr_fn: AdjustLrFn::Original,
        ..MuonConfig::default()
    };
    let adam_cfg = AdamWConfig {
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };

    let ref_m = vec![
        m0.clone_tensor()?.with_requires_grad(true),
        m1.clone_tensor()?.with_requires_grad(true),
    ];
    let ref_a = vec![
        a0.clone_tensor()?.with_requires_grad(true),
        a1.clone_tensor()?.with_requires_grad(true),
    ];
    let mut ref_muon = Muon::new(ref_m.clone(), muon_cfg)?;
    let mut ref_adam = AdamW::new(ref_a.clone(), adam_cfg);
    let half = Tensor::full(&[1], 0.5, Device::Cpu)?;
    for _ in 0..3 {
        for i in 0..2 {
            ref_m[i].set_grad(Some(mg[0][i].add(&mg[1][i])?.mul(&half)?));
            ref_a[i].set_grad(Some(ag[0][i].add(&ag[1][i])?.mul(&half)?));
        }
        ref_muon.step()?;
        ref_adam.step()?;
    }
    let single_rank_state_bytes = ref_muon.state_bytes() + ref_adam.state_bytes();

    let z_groups = ProcessGroup::init_inproc(2)?;
    type Zero2Out = (Vec<Vec<f32>>, Vec<Vec<f32>>, usize);
    let z_out: Vec<FireResult<Zero2Out>> = std::thread::scope(|scope| {
        let mut hs = Vec::new();
        for (r, pg) in z_groups.into_iter().enumerate() {
            let mp = vec![
                m0.clone_tensor().unwrap().with_requires_grad(true),
                m1.clone_tensor().unwrap().with_requires_grad(true),
            ];
            let ap = vec![
                a0.clone_tensor().unwrap().with_requires_grad(true),
                a1.clone_tensor().unwrap().with_requires_grad(true),
            ];
            let mgs = [
                mg[r][0].clone_tensor().unwrap(),
                mg[r][1].clone_tensor().unwrap(),
            ];
            let ags = [
                ag[r][0].clone_tensor().unwrap(),
                ag[r][1].clone_tensor().unwrap(),
            ];
            hs.push(scope.spawn(move || {
                let mut opt =
                    DistributedMuonAdamW::new(pg, mp.clone(), ap.clone(), muon_cfg, adam_cfg)?;
                for _ in 0..3 {
                    for i in 0..2 {
                        mp[i].set_grad(Some(mgs[i].clone_tensor()?));
                        ap[i].set_grad(Some(ags[i].clone_tensor()?));
                    }
                    opt.step()?;
                }
                Ok((
                    vec![mp[0].to_f32_vec()?, mp[1].to_f32_vec()?],
                    vec![ap[0].to_f32_vec()?, ap[1].to_f32_vec()?],
                    opt.state_bytes(),
                ))
            }));
        }
        hs.into_iter()
            .map(|h| h.join().expect("zero2 panic"))
            .collect()
    });
    for res in z_out {
        let (got_m, got_a, rank_bytes) = res?;
        assert!(
            rank_bytes < single_rank_state_bytes,
            "ZeRO-2 rank state bytes ({rank_bytes}) must be < single-rank ({single_rank_state_bytes})"
        );
        assert_close_f32("zero2 muon[0]", &got_m[0], &ref_m[0].to_f32_vec()?, 1e-4);
        assert_close_f32("zero2 muon[1]", &got_m[1], &ref_m[1].to_f32_vec()?, 1e-4);
        assert_close_f32("zero2 adam[0]", &got_a[0], &ref_a[0].to_f32_vec()?, 1e-4);
        assert_close_f32("zero2 adam[1]", &got_a[1], &ref_a[1].to_f32_vec()?, 1e-4);
    }
    Ok(())
}

/// Verifies graceful `BackendUnavailable` on unavailable `Device::Cuda(0)` / `Device::Rocm(0)`
/// and safe ROCm/CUDA discovery queries.
#[test]
fn hp_cuda_rocm_graceful_backend_unavailable_and_queries() -> FireResult<()> {
    let rocm_avail = rocm_is_available();
    let rocm_cnt = rocm_device_count();
    let rocm_name0 = rocm_device_name(0);
    assert!(!rocm_name0.is_empty());
    if !rocm_avail {
        assert_eq!(rocm_cnt, 0);
        assert!(matches!(
            require_rocm_device(0),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            Tensor::zeros(&[2, 2], DType::F32, Device::Rocm(0)),
            Err(FireError::BackendUnavailable(_))
        ));
    } else {
        assert!(rocm_cnt > 0);
    }

    let cuda_avail = cuda_is_available();
    let cuda_cnt = cuda_device_count();
    if !cuda_avail {
        assert_eq!(cuda_cnt, 0);
        assert!(matches!(
            Tensor::zeros(&[2, 2], DType::F32, Device::Cuda(0)),
            Err(FireError::BackendUnavailable(_))
        ));
    } else {
        assert!(cuda_cnt > 0);
    }
    Ok(())
}
