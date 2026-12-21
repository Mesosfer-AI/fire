use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use super::observers::tensor_min_max_f64;
use super::*;
use crate::linear::Linear;
use crate::module::Module;

fn deterministic_weight(shape: &[usize], device: Device) -> FireResult<Tensor> {
    let numel: usize = shape.iter().product();
    let vals: Vec<f32> = (0..numel)
        .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
        .collect();
    Tensor::from_f32(&vals, shape, device)
}

fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual {a} != expected {e} (diff={}, tol={tol})",
            (a - e).abs()
        );
    }
}

#[test]
fn int4_linear_symmetric_and_asymmetric_matches_pytorch_baseline() -> FireResult<()> {
    // Case `adv_quant_int4_sym_cpu` from `.migration/advanced_research/baseline.jsonl`
    let x = Tensor::deterministic_sin(&[2, 8], 30.0, 0.8, Device::Cpu)?.with_requires_grad(true);
    let w = Tensor::deterministic_sin(&[6, 8], 31.0, 0.9, Device::Cpu)?;
    let b = Tensor::deterministic_sin(&[6], 32.0, 0.2, Device::Cpu)?;
    let lin = Linear::from_tensors(w, Some(b))?;
    let q4 = Int4Linear::quantize_from_linear(&lin, 4, true)?;

    assert_eq!(q4.weight_bytes(), 72);
    assert_eq!(q4.named_buffers().len(), 2);
    assert_eq!(q4.named_parameters().len(), 1);

    let out = q4.forward(&x)?;
    assert_eq!(out.dims(), &[2, 6]);
    let lw = deterministic_weight(out.dims(), Device::Cpu)?;
    out.mul(&lw)?.sum_dims(&[], false)?.backward()?;

    assert_close(
        "int4_sym.out",
        &out.to_f32_vec()?,
        &[
            1.188, -2.003, 2.147, -2.56, 2.804, -2.809, -1.065, 1.263, -1.91, 2.202, -2.411, 2.887,
        ],
        2e-3,
    );
    assert_close(
        "int4_sym.grad_x",
        &x.grad().expect("grad_x").to_f32_vec()?,
        &[
            0.114, 0.418, 0.514, 0.624, 0.66, 0.625, 0.428, 0.159, -0.317, -0.543, -0.63, -0.531,
            -0.53, -0.325, -0.224, 0.016,
        ],
        2e-3,
    );

    // Case `adv_quant_int4_asym_cpu`
    let xa = Tensor::deterministic_sin(&[2, 8], 33.0, 0.8, Device::Cpu)?.with_requires_grad(true);
    let wa = Tensor::deterministic_sin(&[4, 8], 34.0, 1.1, Device::Cpu)?;
    let q4a = Int4Linear::quantize_from_tensors(&wa, None, 4, false)?;
    assert_eq!(q4a.weight_bytes(), 56);
    assert_eq!(q4a.named_buffers().len(), 3);
    let out_a = q4a.forward(&xa)?;
    let lw_a = deterministic_weight(out_a.dims(), Device::Cpu)?;
    out_a.mul(&lw_a)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        "int4_asym.out",
        &out_a.to_f32_vec()?,
        &[0.624, -1.058, 1.7, -2.355, -0.438, 0.888, -1.5, 2.113],
        2e-3,
    );
    assert_close(
        "int4_asym.grad_x",
        &xa.grad().expect("grad_x").to_f32_vec()?,
        &[
            -0.271, -0.271, -0.271, -0.271, -0.539, -0.319, -0.078, 0.184, -0.173, -0.173, -0.173,
            -0.173, -0.271, -0.26, -0.262, -0.276,
        ],
        2e-3,
    );

    // Dequantized weight projection matches fused forward.
    let w_deq = q4a.dequantize_weight(DType::F32)?;
    let ref_out = xa.detach().matmul(&w_deq.t()?)?;
    assert_close(
        "int4_asym.deq_vs_fwd",
        &out_a.to_f32_vec()?,
        &ref_out.to_f32_vec()?,
        1e-5,
    );

    // Validation & Meta dry-run.
    let bad_w = Tensor::zeros(&[4, 6], DType::F32, Device::Cpu)?;
    assert!(matches!(
        Int4Linear::quantize_from_tensors(&bad_w, None, 4, true),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Int4Linear::quantize_from_tensors(&bad_w, None, 0, true),
        Err(FireError::InvalidArgument(_))
    ));

    let meta_w = Tensor::zeros(&[6, 8], DType::F32, Device::Meta)?;
    let meta_q4 = Int4Linear::quantize_from_tensors(&meta_w, None, 4, false)?;
    let meta_x = Tensor::zeros(&[2, 3, 8], DType::F32, Device::Meta)?;
    let meta_y = meta_q4.forward(&meta_x)?;
    assert_eq!(meta_y.dims(), &[2, 3, 6]);
    assert_eq!(meta_y.device(), Device::Meta);
    Ok(())
}

#[test]
fn nf4_linear_single_and_double_quant_matches_pytorch_baseline() -> FireResult<()> {
    // Case `adv_quant_nf4_single_cpu`
    let x = Tensor::deterministic_sin(&[2, 8], 38.0, 0.8, Device::Cpu)?.with_requires_grad(true);
    let w = Tensor::deterministic_sin(&[6, 8], 39.0, 0.9, Device::Cpu)?;
    let b = Tensor::deterministic_sin(&[6], 40.0, 0.2, Device::Cpu)?;
    let nf4_s = Nf4Linear::quantize_from_tensors(&w, Some(&b), 4, false, 4)?;
    assert_eq!(nf4_s.weight_bytes(), 72);
    assert_eq!(nf4_s.named_buffers().len(), 2);

    let out_s = nf4_s.forward(&x)?;
    let lw_s = deterministic_weight(out_s.dims(), Device::Cpu)?;
    out_s.mul(&lw_s)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        "nf4_single.out",
        &out_s.to_f32_vec()?,
        &[
            1.482, -1.738, 2.346, -2.407, 2.764, -3.026, -0.564, 1.593, -1.64, 2.219, -2.451, 2.706,
        ],
        2e-3,
    );
    assert_close(
        "nf4_single.grad_x",
        &x.grad().expect("grad_x").to_f32_vec()?,
        &[
            0.049, -0.111, -0.464, -0.566, -0.724, -0.595, -0.56, -0.493, 0.096, 0.236, 0.418,
            0.585, 0.641, 0.408, 0.243, 0.25,
        ],
        2e-3,
    );

    // Case `adv_quant_nf4_double_cpu`
    let xd = Tensor::deterministic_sin(&[2, 8], 41.0, 0.8, Device::Cpu)?.with_requires_grad(true);
    let wd = Tensor::deterministic_sin(&[6, 8], 42.0, 0.9, Device::Cpu)?;
    let nf4_d = Nf4Linear::quantize_from_tensors(&wd, None, 4, true, 4)?;
    assert_eq!(nf4_d.weight_bytes(), 48);
    assert_eq!(nf4_d.named_buffers().len(), 3);

    let out_d = nf4_d.forward(&xd)?;
    let lw_d = deterministic_weight(out_d.dims(), Device::Cpu)?;
    out_d.mul(&lw_d)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        "nf4_double.out",
        &out_d.to_f32_vec()?,
        &[
            1.436, -1.802, 2.119, -2.566, 2.656, -3.012, -0.912, 1.329, -1.691, 2.218, -2.377,
            2.812,
        ],
        2e-3,
    );
    assert_close(
        "nf4_double.grad_x",
        &xd.grad().expect("grad_x").to_f32_vec()?,
        &[
            0.073, 0.422, 0.532, 0.649, 0.706, 0.671, 0.664, 0.314, -0.218, -0.616, -0.646, -0.627,
            -0.578, -0.376, -0.268, -0.108,
        ],
        2e-3,
    );

    // Zero block maps cleanly to codebook index 7 (0.0).
    let zw = Tensor::zeros(&[2, 4], DType::F32, Device::Cpu)?;
    let nf4_z = Nf4Linear::quantize_from_tensors(&zw, None, 4, true, 2)?;
    assert_close(
        "nf4_zero.deq",
        &nf4_z.dequantize_weight(DType::F32)?.to_f32_vec()?,
        &[0.0; 8],
        1e-6,
    );

    // Invalid block size & Meta dry-run.
    let bad_w = Tensor::zeros(&[3, 5], DType::F32, Device::Cpu)?;
    assert!(matches!(
        Nf4Linear::quantize_from_tensors(&bad_w, None, 4, false, 4),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Nf4Linear::quantize_from_tensors(&zw, None, 4, true, 0),
        Err(FireError::InvalidArgument(_))
    ));
    let meta_w = Tensor::zeros(&[6, 8], DType::F32, Device::Meta)?;
    let meta_nf4 = Nf4Linear::quantize_from_tensors(&meta_w, None, 4, true, 4)?;
    let meta_x = Tensor::zeros(&[2, 8], DType::F32, Device::Meta)?;
    assert_eq!(meta_nf4.forward(&meta_x)?.dims(), &[2, 6]);
    Ok(())
}

#[test]
fn observers_minmax_ema_per_channel_and_histogram() -> FireResult<()> {
    // Case `adv_ptq_minmax_observer` from `.migration/advanced_research/baseline.jsonl`
    let x = Tensor::deterministic_sin(&[3, 4], 67.0, 1.8, Device::Cpu)?;
    let mut obs = MinMaxObserver::new(0, 255, false, 1e-7)?;
    obs.observe(&x)?;
    let (scale, zp) = obs.calculate_qparams()?;
    assert!((scale - 0.014).abs() < 1e-3, "scale={scale}");
    assert_eq!(zp, 128);
    let fq = x.fake_quantize_per_tensor_affine(scale, zp, 0, 255)?;
    assert_close(
        "minmax_ptq.values",
        &fq.to_f32_vec()?,
        &[
            1.137, 1.558, 1.782, 1.754, 1.502, 1.024, 0.421, -0.239, -0.87, -1.375, -1.698, -1.796,
        ],
        2e-3,
    );
    obs.reset();
    assert!(!obs.has_observed());

    // MovingAverageMinMaxObserver exact EMA
    let mut ema = MovingAverageMinMaxObserver::new(-128, 127, true, 1e-7, 0.1)?;
    let b1 = Tensor::from_f32(&[-2.0, 4.0], &[2], Device::Cpu)?;
    let b2 = Tensor::from_f32(&[-12.0, 14.0], &[2], Device::Cpu)?;
    ema.observe(&b1)?;
    assert!((ema.min_val() - (-2.0)).abs() < 1e-12);
    assert!((ema.max_val() - 4.0).abs() < 1e-12);
    ema.observe(&b2)?;
    assert!((ema.min_val() - (-3.0)).abs() < 1e-12);
    assert!((ema.max_val() - 5.0).abs() < 1e-12);
    let (s_ema, z_ema) = ema.calculate_qparams()?;
    assert_eq!(z_ema, 0);
    assert!((s_ema - 5.0 / 127.0).abs() < 1e-12);

    // PerChannelMinMaxObserver
    let mut pc = PerChannelMinMaxObserver::new(1, -8, 7, true, 1e-7)?;
    let x3 = Tensor::deterministic_sin(&[2, 3, 4], 65.0, 2.2, Device::Cpu)?;
    pc.observe(&x3)?;
    let (pc_s, pc_z) = pc.calculate_qparams()?;
    assert_eq!(pc_s.dims(), &[3]);
    assert_eq!(pc_z.dims(), &[3]);
    assert_eq!(pc_z.to_i32_vec()?, vec![0, 0, 0]);
    let y3 = x3.fake_quantize_per_channel_affine(&pc_s, &pc_z, 1, -8, 7)?;
    assert_eq!(y3.dims(), &[2, 3, 4]);

    // HistogramObserver beats MinMaxObserver L2 MSE on an outlier-skewed distribution.
    let mut vals = Vec::with_capacity(500);
    for i in 0..499 {
        vals.push(-1.0 + 2.0 * (i as f32) / 498.0);
    }
    vals.push(8.0); // single extreme outlier
    let x_out = Tensor::from_f32(&vals, &[500], Device::Cpu)?;
    let mut mm = MinMaxObserver::new(-8, 7, false, 1e-7)?;
    mm.observe(&x_out)?;
    let (mm_s, mm_z) = mm.calculate_qparams()?;
    let mm_fq = x_out.fake_quantize_per_tensor_affine(mm_s, mm_z, -8, 7)?;
    let mm_mse = x_out
        .sub(&mm_fq)?
        .square()?
        .mean_dims(&[], false)?
        .item_f32()?;

    let mut hist = HistogramObserver::new(256, -8, 7, false, 1e-7)?;
    // Feed in two batches to exercise range-expanding re-binning too.
    hist.observe(&Tensor::from_f32(&vals[..250], &[250], Device::Cpu)?)?;
    hist.observe(&Tensor::from_f32(&vals[250..], &[250], Device::Cpu)?)?;
    let total_mass: f64 = hist.histogram().iter().sum();
    assert!((total_mass - 500.0).abs() < 1e-6);
    let (h_s, h_z) = hist.calculate_qparams()?;
    let h_fq = x_out.fake_quantize_per_tensor_affine(h_s, h_z, -8, 7)?;
    let h_mse = x_out
        .sub(&h_fq)?
        .square()?
        .mean_dims(&[], false)?
        .item_f32()?;
    assert!(
        h_mse < mm_mse,
        "HistogramObserver MSE ({h_mse}) should beat MinMaxObserver MSE ({mm_mse})"
    );
    Ok(())
}

#[test]
fn fake_quantize_module_and_dynamic_quantized_linear() -> FireResult<()> {
    // FakeQuantize per-tensor with explicit qparams matches `adv_fq_per_tensor_cpu`
    let x = Tensor::from_f32(
        &[-3.2, -0.73, -0.11, 0.0, 0.24, 0.89, 2.5, 4.1],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let mut fq = FakeQuantize::new_per_tensor(QScheme::PerTensorAffine, -8, 7, 1e-7)?;
    fq.disable_observer();
    fq.set_qparams_per_tensor(0.25, 0)?;

    let out = Module::forward(&fq, &x)?;
    let lw = deterministic_weight(out.dims(), Device::Cpu)?;
    out.mul(&lw)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        "fq.out",
        &out.to_f32_vec()?,
        &[-2.0, -0.75, 0.0, 0.0, 0.25, 1.0, 1.75, 1.75],
        1e-5,
    );
    assert_close(
        "fq.grad_x",
        &x.grad().expect("grad_x").to_f32_vec()?,
        &[0.0, -0.213, 0.155, 0.502, 0.78, 0.954, 0.0, 0.0],
        2e-3,
    );

    // Disabling fake_quant returns input unchanged.
    fq.disable_fake_quant();
    let passthrough = fq.forward(&x.detach())?;
    assert_close(
        "fq.disabled",
        &passthrough.to_f32_vec()?,
        &x.to_f32_vec()?,
        1e-6,
    );

    // DynamicQuantizedLinear approximates FP Linear closely on 2D and 3D inputs.
    let w = Tensor::deterministic_sin(&[6, 8], 101.0, 0.7, Device::Cpu)?;
    let b = Tensor::deterministic_sin(&[6], 102.0, 0.2, Device::Cpu)?;
    let lin = Linear::from_tensors(w, Some(b))?;
    let dql = DynamicQuantizedLinear::from_linear(&lin)?;
    let x3d = Tensor::deterministic_sin(&[2, 3, 8], 103.0, 0.9, Device::Cpu)?;
    let y_fp = lin.forward(&x3d)?;
    let y_dq = Module::forward(&dql, &x3d)?;
    assert_eq!(y_dq.dims(), &[2, 3, 6]);
    assert_close("dql_vs_fp", &y_dq.to_f32_vec()?, &y_fp.to_f32_vec()?, 0.08);
    assert_eq!(dql.weight_bytes(), 6 * 8 + 6 * 4);

    // Meta dry-run for DynamicQuantizedLinear
    let meta_lin = Linear::new(8, 6, true, 1, Device::Meta)?;
    let meta_dql = DynamicQuantizedLinear::from_linear(&meta_lin)?;
    let meta_x = Tensor::zeros(&[2, 8], DType::F32, Device::Meta)?;
    assert_eq!(meta_dql.forward(&meta_x)?.dims(), &[2, 6]);
    Ok(())
}

#[test]
fn fake_quantize_state_dict_roundtrip_and_observer_nan_propagation() -> FireResult<()> {
    // 1. Per-tensor `state_dict()` -> `load_state_dict(..., true)` roundtrip changes `forward()` output.
    let x = Tensor::from_f32(&[-1.6, -0.4, 0.35, 1.45], &[2, 2], Device::Cpu)?;
    let mut fq_src = FakeQuantize::new_per_tensor(QScheme::PerTensorAffine, 0, 255, 1e-7)?;
    fq_src.disable_observer();
    fq_src.set_qparams_per_tensor(0.25, 10)?;
    let expected_pt = fq_src.forward(&x)?;
    let sd_pt = fq_src.state_dict();

    let mut fq_dst = FakeQuantize::new_per_tensor(QScheme::PerTensorAffine, 0, 255, 1e-7)?;
    fq_dst.disable_observer();
    let before_pt = fq_dst.forward(&x)?;
    let report_pt = fq_dst.load_state_dict(&sd_pt, true)?;
    assert!(report_pt.missing_keys.is_empty() && report_pt.unexpected_keys.is_empty());
    let after_pt = fq_dst.forward(&x)?;
    assert_close(
        "fq_pt.roundtrip",
        &after_pt.to_f32_vec()?,
        &expected_pt.to_f32_vec()?,
        1e-6,
    );
    assert!(
        before_pt
            .to_f32_vec()?
            .iter()
            .zip(after_pt.to_f32_vec()?.iter())
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "load_state_dict must update per-tensor FakeQuantize forward output"
    );

    // Also verify direct in-place mutation of `named_buffers()` updates `forward()` (as Sequential does).
    let bufs = fq_dst.named_buffers();
    let new_s = Tensor::from_f32(&[0.5], &[1], Device::Cpu)?;
    let new_z = Tensor::from_i32(&[4], &[1], Device::Cpu)?;
    no_grad(|| -> FireResult<()> {
        bufs[0].1.copy_(&new_s)?;
        bufs[1].1.copy_(&new_z)?;
        Ok(())
    })?;
    let (s_mut, z_mut) = fq_dst.qparams_per_tensor();
    assert!((s_mut - 0.5).abs() < 1e-6);
    assert_eq!(z_mut, 4);
    let direct_mut_out = fq_dst.forward(&x)?;
    let direct_ref_out = x.fake_quantize_per_tensor_affine(0.5, 4, 0, 255)?;
    assert_close(
        "fq_pt.direct_buf_mut",
        &direct_mut_out.to_f32_vec()?,
        &direct_ref_out.to_f32_vec()?,
        1e-6,
    );

    // 2. Per-channel `state_dict()` -> `load_state_dict(..., true)` roundtrip on fresh uncalibrated module.
    let x_pc = Tensor::from_f32(
        &[
            -1.2, 0.3, 0.8, 1.5, -0.4, 0.2, 0.5, 0.9, -2.5, -0.7, 1.1, 2.3,
        ],
        &[1, 3, 4],
        Device::Cpu,
    )?;
    let mut pc_src = FakeQuantize::new_per_channel(QScheme::PerChannelAffine, 1, -8, 7, 1e-7)?;
    let expected_pc = pc_src.forward(&x_pc)?;
    pc_src.disable_observer();
    let sd_pc = pc_src.state_dict();

    let mut pc_dst = FakeQuantize::new_per_channel(QScheme::PerChannelAffine, 1, -8, 7, 1e-7)?;
    pc_dst.disable_observer();
    assert!(pc_dst.forward(&x_pc).is_err());
    let report_pc = pc_dst.load_state_dict(&sd_pc, true)?;
    assert!(report_pc.missing_keys.is_empty() && report_pc.unexpected_keys.is_empty());
    // Mutating source module after load_state_dict must NOT alias or corrupt destination buffers.
    pc_src.set_qparams_per_channel(
        Tensor::from_f32(&[2.0, 2.0, 2.0], &[3], Device::Cpu)?,
        Tensor::from_i32(&[0, 0, 0], &[3], Device::Cpu)?,
    )?;
    let after_pc = pc_dst.forward(&x_pc)?;
    assert_close(
        "fq_pc.roundtrip",
        &after_pc.to_f32_vec()?,
        &expected_pc.to_f32_vec()?,
        1e-6,
    );

    // Reloading modified per-channel state_dict changes `forward()` output.
    let mut pc_alt = FakeQuantize::new_per_channel(QScheme::PerChannelAffine, 1, -8, 7, 1e-7)?;
    pc_alt.disable_observer();
    pc_alt.set_qparams_per_channel(
        Tensor::from_f32(&[0.5, 0.25, 1.0], &[3], Device::Cpu)?,
        Tensor::from_i32(&[1, -2, 0], &[3], Device::Cpu)?,
    )?;
    let alt_expected = pc_alt.forward(&x_pc)?;
    pc_dst.load_state_dict(&pc_alt.state_dict(), true)?;
    let alt_loaded = pc_dst.forward(&x_pc)?;
    assert_close(
        "fq_pc.reload_alt",
        &alt_loaded.to_f32_vec()?,
        &alt_expected.to_f32_vec()?,
        1e-6,
    );
    assert!(
        after_pc
            .to_f32_vec()?
            .iter()
            .zip(alt_loaded.to_f32_vec()?.iter())
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "reloading different per-channel qparams must change forward output"
    );

    // 3. `to_device_dtype` casts scale_buf float dtype while preserving I32 zero_point_buf.
    pc_dst.to_device_dtype(None, Some(DType::F64))?;
    let bufs_after_cast = pc_dst.named_buffers();
    assert_eq!(bufs_after_cast[0].1.dtype(), DType::F64);
    assert_eq!(bufs_after_cast[1].1.dtype(), DType::I32);

    // 4. NaN propagation in `tensor_min_max_f64` and MinMax / MovingAverage / PerChannel observers.
    let x_nan = Tensor::from_f32(&[-1.0, f32::NAN, 2.0], &[3], Device::Cpu)?;
    let mm_pair = tensor_min_max_f64("test", &x_nan)?.expect("non-empty");
    assert!(mm_pair.0.is_nan() && mm_pair.1.is_nan());

    let mut mm_obs = MinMaxObserver::new(0, 255, false, 1e-7)?;
    mm_obs.observe(&Tensor::from_f32(&[-1.0, 2.0], &[2], Device::Cpu)?)?;
    mm_obs.observe(&x_nan)?;
    assert!(mm_obs.min_val().is_nan() && mm_obs.max_val().is_nan());

    let mut ema_obs = MovingAverageMinMaxObserver::new(0, 255, false, 1e-7, 0.1)?;
    ema_obs.observe(&x_nan)?;
    assert!(ema_obs.min_val().is_nan() && ema_obs.max_val().is_nan());
    ema_obs.observe(&Tensor::from_f32(&[-1.0, 2.0], &[2], Device::Cpu)?)?;
    assert!(ema_obs.min_val().is_nan() && ema_obs.max_val().is_nan());

    let mut pc_obs = PerChannelMinMaxObserver::new(0, -128, 127, true, 1e-7)?;
    let pc_nan = Tensor::from_f32(&[1.0, 2.0, 3.0, f32::NAN], &[2, 2], Device::Cpu)?;
    pc_obs.observe(&pc_nan)?;
    assert!(pc_obs.min_vals()[0].is_finite() && pc_obs.max_vals()[0].is_finite());
    assert!(pc_obs.min_vals()[1].is_nan() && pc_obs.max_vals()[1].is_nan());
    Ok(())
}
