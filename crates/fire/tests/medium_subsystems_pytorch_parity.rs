#![forbid(unsafe_code)]
//! Comprehensive Wave 8 Medium-Priority Subsystems (Groups 7-14) Rust integration,
//! numerical gradcheck, compiler AOT, distributions, Complex/FFT Wirtinger autograd,
//! sparse/nested varlen SDPA, profiler/export/ONNX, and iGPU zero-fallback gate tests.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use fire::backend::{
    execution_stats, igpu_is_available, reset_execution_stats, synchronize, BinaryOp, UnaryOp,
};
use fire::compile::{compile_training_graph, CompiledGraph, GraphBuilder, IrPadMode, SymDim};
use fire::distributions::{
    gumbel_softmax, gumbel_softmax_with_noise, kl_divergence, AnyDistribution, Bernoulli, Beta,
    Categorical, Dirichlet, Distribution, Exponential, Gamma, Gumbel, Laplace, MultivariateNormal,
    Normal, Uniform,
};
use fire::export::{
    export_onnx_bytes, inspect_onnx_bytes, record_function, record_function_with_shapes,
    DimConstraint, ExportedProgram, ProfileSession, ProfilerConfig, TensorSpec, DEFAULT_ONNX_OPSET,
    ONNX_IR_VERSION,
};
use fire::nn::{
    spectral_norm, weight_norm, AdaptiveAvgPool2d, AdaptiveMaxPool2d, BCELoss, BCEWithLogitsLoss,
    BatchNorm1d, BatchNorm2d, CTCLoss, CircularPad1d, Conv2d, Conv3d, ConvTranspose1d,
    ConvTranspose2d, ConvTranspose3d, CosineEmbeddingLoss, EmbeddingBag, EmbeddingBagMode, Fold,
    GRUCell, Hardsigmoid, Hardswish, Hardtanh, HuberLoss, InstanceNorm1d, InstanceNorm2d,
    KLDivLoss, L1Loss, LSTMCell, LeakyReLU, Linear, LogSigmoid, MSELoss, Mish, Module,
    MultiheadAttention, NLLLoss, PReLU, PixelShuffle, PixelUnshuffle, RNNCell, RNNNonlinearity,
    Reduction, ReflectionPad2d, ReplicationPad2d, SmoothL1Loss, Softplus, Softsign, Transformer,
    TransformerActivation, TransformerDecoder, TransformerDecoderLayer, TransformerEncoder,
    TransformerEncoderLayer, Unfold, Upsample, UpsampleMode, CELU, ELU, GLU, GRU, LSTM, RNN, SELU,
};
use fire::optim::{
    clip_grad_value_, Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig,
    Adam, AdamConfig, AnnealStrategy, AveragedModel, ExponentialLR, LambdaLR, LbfgsConfig,
    LineSearchFn, MultiStepLR, NAdam, NAdamConfig, OneCycleConfig, OneCycleLR, PlateauConfig,
    PlateauMode, PolynomialLR, RAdam, RAdamConfig, RMSprop, RMSpropConfig, ReduceLROnPlateau,
    ThresholdMode, LBFGS,
};
use fire::prelude::*;
use fire::sparse::{
    nested_scaled_dot_product_attention, nested_tensor, sparse_addmm, sparse_mm_coo, sparse_mm_csr,
    varlen_sdpa_seqs, varlen_sdpa_seqs_with_layout, SparseCooTensor, SparseCsrTensor,
    VarlenAttentionLayout,
};
use fire::tensor::ops::activations::{
    celu, elu, glu, hardsigmoid, hardswish, hardtanh, leaky_relu, logsigmoid, mish, pad_with_mode,
    prelu, selu, softplus, softsign, PadMode,
};
use fire::tensor::ops::complex_fft::{
    angle, bartlett_window, blackman_window, complex, complex_abs, complex_add, complex_div,
    complex_mul, complex_sub, conj, fft, fft2, fftfreq, fftn, fftshift, hamming_window,
    hann_window, hfft, ifft, ifft2, ifftn, ifftshift, ihfft, imag, irfft, irfft2, irfftn, istft,
    polar, real, rfft, rfft2, rfftfreq, rfftn, stft, view_as_complex, view_as_real, FftNorm,
    StftPadMode,
};
use fire::tensor::ops::linalg_full::{
    cholesky, cond, cross, det, eigh, eigvalsh, inv, kron, lstsq, lu, lu_factor, lu_solve,
    matrix_norm, pinv, qr, slogdet, solve, solve_triangular, svd, svdvals, MatrixNormOrd, QrMode,
};
use fire::tensor::ops::losses_ext::{
    binary_cross_entropy, binary_cross_entropy_with_logits, cosine_embedding_loss, ctc_loss,
    huber_loss, kl_div, l1_loss, mse_loss, nll_loss, smooth_l1_loss, LossReduction,
};
use fire::tensor::ops::spatial_ext::{
    adaptive_avg_pool2d, adaptive_max_pool2d, batch_norm1d, conv3d, conv_transpose2d,
    embedding_bag, fold_col2im, instance_norm, interpolate, pixel_shuffle, unfold_im2col,
    Conv3dParams, ConvTranspose2dParams, EmbeddingBagMode as TensorEbMode, InterpolateMode,
};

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

fn eye_f64(n: usize) -> FireResult<Tensor> {
    let mut vals = vec![0.0_f64; n * n];
    for i in 0..n {
        vals[i * n + i] = 1.0;
    }
    Tensor::from_f64(&vals, &[n, n], Device::Cpu)
}

fn scale_t(t: &Tensor, factor: f64) -> FireResult<Tensor> {
    let s = Tensor::full_with_dtype(&[], factor, t.dtype(), t.device())?;
    t.mul(&s)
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
        out.mul(&w)?.sum_dims(&[], false)?.backward()
    }
}

fn make_spd_f64(n: usize, seed: f64) -> FireResult<Tensor> {
    let a = det_f64(&[n, n], seed, 0.6);
    let at = a.transpose(0, 1)?;
    let ata = a.matmul(&at)?;
    let eye = scale_t(&eye_f64(n)?, 2.5)?;
    ata.add(&eye)
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "fire_med_test_{tag}_{}_{nanos}",
        std::process::id()
    ))
}

// ============================================================================
// 1. iGPU Zero-Fallback Gate (Wave 8)
// ============================================================================

/// Gate test verifying ALL Wave 8 iGPU-native ops execute natively on `Device::Igpu`
/// with strictly `stats.igpu_ops > 0 && stats.cpu_fallback_ops == 0`.
#[test]
fn med_igpu_zero_fallback_gate() -> FireResult<()> {
    if !igpu_is_available() {
        return Ok(());
    }
    let dev = Device::Igpu;

    // Pre-allocate all GPU inputs BEFORE resetting execution counters.
    let x_act = det_f32(&[3, 8], 801.0, 1.4, dev).with_requires_grad(true);
    let x_pad = det_f32(&[2, 3, 5, 6], 802.0, 0.9, dev).with_requires_grad(true);

    let loss_in = det_f32(&[4, 6], 803.0, 1.2, dev).with_requires_grad(true);
    let loss_tgt = det_f32(&[4, 6], 804.0, 1.0, dev);
    let bce_tgt = Tensor::from_f32(
        &[
            0.0, 1.0, 0.25, 0.75, 1.0, 0.0, 0.5, 0.5, 1.0, 0.0, 0.3, 0.7, 0.0, 1.0, 0.8, 0.2, 0.4,
            0.6, 1.0, 0.0, 0.1, 0.9, 0.5, 0.5,
        ],
        &[4, 6],
        dev,
    )?;

    let x_c3d = det_f32(&[1, 2, 4, 4, 4], 810.0, 0.8, dev).with_requires_grad(true);
    let w_c3d = det_f32(&[3, 2, 2, 2, 2], 811.0, 0.5, dev).with_requires_grad(true);
    let b_c3d = det_f32(&[3], 812.0, 0.2, dev).with_requires_grad(true);

    let x_ct2d = det_f32(&[1, 2, 4, 4], 813.0, 0.8, dev).with_requires_grad(true);
    let w_ct2d = det_f32(&[2, 3, 3, 3], 814.0, 0.5, dev).with_requires_grad(true);
    let b_ct2d = det_f32(&[3], 815.0, 0.2, dev).with_requires_grad(true);

    let x_sp = det_f32(&[2, 4, 6, 6], 816.0, 0.9, dev).with_requires_grad(true);
    let x_bn1d = det_f32(&[3, 4, 5], 817.0, 1.0, dev).with_requires_grad(true);
    let bn_w = Tensor::ones(&[4], DType::F32, dev)?.with_requires_grad(true);
    let bn_b = Tensor::zeros(&[4], DType::F32, dev)?.with_requires_grad(true);
    let bn_rm = Tensor::zeros(&[4], DType::F32, dev)?;
    let bn_rv = Tensor::ones(&[4], DType::F32, dev)?;
    let in_w = Tensor::ones(&[4], DType::F32, dev)?.with_requires_grad(true);
    let in_b = Tensor::zeros(&[4], DType::F32, dev)?.with_requires_grad(true);

    // Pre-allocate optimizer parameters & gradients on iGPU.
    let p_adam = det_f32(&[4, 4], 820.0, 1.0, dev).with_requires_grad(true);
    let p_rms = det_f32(&[4, 4], 821.0, 1.0, dev).with_requires_grad(true);
    let p_radam = det_f32(&[4, 4], 822.0, 1.0, dev).with_requires_grad(true);
    let g_opt = det_f32(&[4, 4], 823.0, 0.3, dev);
    p_adam.set_grad(Some(g_opt.clone()));
    p_rms.set_grad(Some(g_opt.clone()));
    p_radam.set_grad(Some(g_opt));
    let mut opt_adam = Adam::new(vec![p_adam], AdamConfig::default())?;
    let mut opt_rms = RMSprop::new(vec![p_rms], RMSpropConfig::default())?;
    let mut opt_radam = RAdam::new(vec![p_radam], RAdamConfig::default())?;

    // Pre-allocate Complex64 & real FFT/STFT tensors on iGPU.
    let c64_data: Vec<(f32, f32)> = (0..16)
        .map(|i| (((i + 1) as f32 * 0.31).sin(), ((i + 1) as f32 * 0.47).cos()))
        .collect();
    let z_fft = Tensor::from_c64(&c64_data, &[2, 8], dev)?;
    let x_rfft = det_f32(&[2, 8], 830.0, 1.0, dev);
    let x_stft = det_f32(&[16], 831.0, 1.0, dev);
    let win_stft = hann_window(8, true, DType::F32, dev)?;

    // Pre-allocate SparseCsrTensor on iGPU (validation runs during construction).
    let crow = Tensor::from_i32(&[0, 2, 3, 5], &[4], dev)?;
    let col = Tensor::from_i32(&[0, 2, 1, 0, 3], &[5], dev)?;
    let sp_vals = Tensor::from_f32(&[1.0, -0.5, 2.0, 0.75, -1.25], &[5], dev)?;
    let csr = SparseCsrTensor::new(crow, col, sp_vals, Shape::new(&[3, 4]))?;
    let dense_b = det_f32(&[4, 3], 840.0, 1.0, dev);

    synchronize(dev)?;
    reset_execution_stats();

    // Activations (fwd + bwd)
    let y_lrelu = leaky_relu(&x_act, 0.1)?;
    let y_elu = elu(&x_act, 1.0)?;
    let y_selu = selu(&x_act)?;
    let y_mish = mish(&x_act)?;
    let y_hswish = hardswish(&x_act)?;
    let y_hsig = hardsigmoid(&x_act)?;
    let y_sp_act = softplus(&x_act, 1.0, 20.0)?;
    y_lrelu
        .add(&y_elu)?
        .add(&y_selu)?
        .add(&y_mish)?
        .add(&y_hswish)?
        .add(&y_hsig)?
        .add(&y_sp_act)?
        .sum_dims(&[], false)?
        .backward()?;

    // Non-constant padding (Reflect, Replicate, Circular; fwd + bwd)
    let p_ref = pad_with_mode(&x_pad, &[1, 2, 1, 1], PadMode::Reflect, 0.0)?;
    let p_rep = pad_with_mode(&x_pad, &[1, 2, 1, 1], PadMode::Replicate, 0.0)?;
    let p_cir = pad_with_mode(&x_pad, &[1, 2, 1, 1], PadMode::Circular, 0.0)?;
    p_ref
        .add(&p_rep)?
        .add(&p_cir)?
        .sum_dims(&[], false)?
        .backward()?;

    // Losses (fwd + bwd)
    let l_mse = mse_loss(&loss_in, &loss_tgt, LossReduction::Mean)?;
    let l_sl1 = smooth_l1_loss(&loss_in, &loss_tgt, 0.5, LossReduction::Mean)?;
    let l_hub = huber_loss(&loss_in, &loss_tgt, 1.0, LossReduction::Mean)?;
    let l_bce =
        binary_cross_entropy_with_logits(&loss_in, &bce_tgt, None, None, LossReduction::Mean)?;
    l_mse.add(&l_sl1)?.add(&l_hub)?.add(&l_bce)?.backward()?;

    // Spatial ops (fwd + bwd)
    let y_c3d = conv3d(
        &x_c3d,
        &w_c3d,
        Some(&b_c3d),
        Conv3dParams {
            stride: [1, 1, 1],
            padding: [0, 0, 0],
            dilation: [1, 1, 1],
            groups: 1,
        },
    )?;
    y_c3d.sum_dims(&[], false)?.backward()?;

    let y_ct2d = conv_transpose2d(
        &x_ct2d,
        &w_ct2d,
        Some(&b_ct2d),
        ConvTranspose2dParams {
            stride: [1, 1],
            padding: [0, 0],
            output_padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        },
    )?;
    y_ct2d.sum_dims(&[], false)?.backward()?;

    let y_aavg = adaptive_avg_pool2d(&x_sp, [3, 3])?;
    let y_interp = interpolate(
        &x_sp,
        Some(&[8, 8]),
        None,
        InterpolateMode::Bilinear,
        Some(false),
    )?;
    let y_unf = unfold_im2col(&x_sp, [3, 3], [1, 1], [1, 1], [1, 1])?;
    let y_fld = fold_col2im(&y_unf, [6, 6], [3, 3], [1, 1], [1, 1], [1, 1])?;
    let y_ps = pixel_shuffle(&x_sp, 2)?;
    let y_bn1d = batch_norm1d(
        &x_bn1d,
        Some(&bn_rm),
        Some(&bn_rv),
        Some(&bn_w),
        Some(&bn_b),
        true,
        0.1,
        1e-5,
    )?;
    let y_in = instance_norm(&x_sp, None, None, Some(&in_w), Some(&in_b), true, 0.1, 1e-5)?;
    y_aavg.sum_dims(&[], false)?.backward()?;
    y_interp.sum_dims(&[], false)?.backward()?;
    y_fld.sum_dims(&[], false)?.backward()?;
    y_ps.sum_dims(&[], false)?.backward()?;
    y_bn1d.sum_dims(&[], false)?.backward()?;
    y_in.sum_dims(&[], false)?.backward()?;

    // Optimizers on iGPU
    opt_adam.step()?;
    opt_rms.step()?;
    opt_radam.step()?;

    // Complex64 FFT / IFFT / RFFT / IRFFT / STFT on iGPU
    let y_fft = fft(&z_fft, None, -1, FftNorm::Backward)?;
    let y_ifft = ifft(&y_fft, None, -1, FftNorm::Backward)?;
    let y_rfft = rfft(&x_rfft, None, -1, FftNorm::Backward)?;
    let y_irfft = irfft(&y_rfft, Some(8), -1, FftNorm::Backward)?;
    let y_stft = stft(
        &x_stft,
        8,
        Some(4),
        Some(8),
        Some(&win_stft),
        true,
        StftPadMode::Reflect,
        false,
        None,
        true,
    )?;

    // Sparse CSR SpMM forward on iGPU
    let y_spmm = sparse_mm_csr(&csr, &dense_b)?;

    synchronize(dev)?;
    let stats = execution_stats();
    println!("med_igpu_zero_fallback_gate stats: {stats:?}");
    assert!(
        stats.igpu_ops > 0,
        "Expected Wave 8 iGPU ops > 0, got {stats:?}"
    );
    assert_eq!(
        stats.cpu_fallback_ops, 0,
        "Wave 8 iGPU zero-fallback gate failed: stats={stats:?}"
    );

    // Spot-check iGPU numerical parity against CPU reference.
    let ifft_gpu = y_ifft.to_c64_vec()?;
    for (i, (&(gr, gi), &(er, ei))) in ifft_gpu.iter().zip(c64_data.iter()).enumerate() {
        assert!(
            (gr - er).abs() < 1e-4 && (gi - ei).abs() < 1e-4,
            "iGPU IFFT mismatch at {i}"
        );
    }
    let irfft_gpu = y_irfft.to_f32_vec()?;
    let x_rfft_cpu = x_rfft.to_device(Device::Cpu)?.to_f32_vec()?;
    assert_close_f32("igpu_irfft_roundtrip", &irfft_gpu, &x_rfft_cpu, 1e-4);
    assert_eq!(y_stft.dims(), &[5, 5]);
    assert_eq!(y_spmm.dims(), &[3, 3]);
    let csr_cpu = SparseCsrTensor::new(
        Tensor::from_i32(&[0, 2, 3, 5], &[4], Device::Cpu)?,
        Tensor::from_i32(&[0, 2, 1, 0, 3], &[5], Device::Cpu)?,
        Tensor::from_f32(&[1.0, -0.5, 2.0, 0.75, -1.25], &[5], Device::Cpu)?,
        Shape::new(&[3, 4]),
    )?;
    let b_cpu = dense_b.to_device(Device::Cpu)?;
    let spmm_cpu = sparse_mm_csr(&csr_cpu, &b_cpu)?.to_f32_vec()?;
    let spmm_gpu = y_spmm.to_device(Device::Cpu)?.to_f32_vec()?;
    assert_close_f32("igpu_csr_spmm", &spmm_gpu, &spmm_cpu, 1e-4);

    Ok(())
}

// ============================================================================
// 2. Group 7: Losses + F64 Gradcheck
// ============================================================================

#[test]
fn med_losses_and_f64_gradcheck() -> FireResult<()> {
    let dev = Device::Cpu;
    let x = det_f32(&[3, 5], 11.0, 1.2, dev).with_requires_grad(true);
    let tgt = det_f32(&[3, 5], 12.0, 1.0, dev);

    // Module parity with functional API
    let l_mse = MSELoss::new(Reduction::Mean).forward(&x, &tgt)?;
    let f_mse = mse_loss(&x, &tgt, LossReduction::Mean)?;
    assert_close_f32(
        "mse_mod_vs_fn",
        &l_mse.to_f32_vec()?,
        &f_mse.to_f32_vec()?,
        1e-6,
    );

    let l_l1 = L1Loss::new(Reduction::Sum).forward(&x, &tgt)?;
    let f_l1 = l1_loss(&x, &tgt, LossReduction::Sum)?;
    assert_close_f32(
        "l1_mod_vs_fn",
        &l_l1.to_f32_vec()?,
        &f_l1.to_f32_vec()?,
        1e-6,
    );

    // SmoothL1 beta=0 reduces to L1
    let sl1_zero = SmoothL1Loss::new(0.0, Reduction::Mean)?.forward(&x, &tgt)?;
    let l1_mean = l1_loss(&x, &tgt, LossReduction::Mean)?;
    assert_close_f32(
        "smooth_l1_beta0_eq_l1",
        &sl1_zero.to_f32_vec()?,
        &l1_mean.to_f32_vec()?,
        1e-5,
    );
    assert!(SmoothL1Loss::new(-0.5, Reduction::Mean).is_err());

    let l_hub = HuberLoss::new(0.75, Reduction::Mean)?.forward(&x, &tgt)?;
    let f_hub = huber_loss(&x, &tgt, 0.75, LossReduction::Mean)?;
    assert_close_f32(
        "huber_mod_vs_fn",
        &l_hub.to_f32_vec()?,
        &f_hub.to_f32_vec()?,
        1e-6,
    );

    // BCEWithLogits with weight + pos_weight & BCELoss on probabilities
    let bce_tgt = Tensor::from_f32(
        &[
            0.0, 1.0, 0.4, 0.8, 1.0, 0.2, 0.9, 0.1, 0.5, 0.0, 1.0, 0.3, 0.7, 0.6, 0.2,
        ],
        &[3, 5],
        dev,
    )?;
    let w = Tensor::from_f32(&[1.0, 2.0, 0.5, 1.5, 1.0], &[5], dev)?;
    let pw = Tensor::from_f32(&[1.5, 0.8, 2.0, 1.0, 1.2], &[5], dev)?;
    let bce_wl = BCEWithLogitsLoss::new(Some(w.clone()), Some(pw), Reduction::Mean)?
        .forward(&x, &bce_tgt)?;
    assert!(bce_wl.item_f32()?.is_finite());

    let probs = x.sigmoid()?;
    let bce_p = BCELoss::new(Some(w), Reduction::Mean)?.forward(&probs, &bce_tgt)?;
    assert!(bce_p.item_f32()?.is_finite());

    // NLLLoss with class weights & ignore_index
    let log_probs = det_f32(&[4, 5], 13.0, 1.0, dev)
        .log_softmax(-1)?
        .with_requires_grad(true);
    let nll_tgt = Tensor::from_i32(&[0, 2, -100, 4], &[4], dev)?;
    let cls_w = Tensor::from_f32(&[1.0, 1.5, 0.8, 1.2, 2.0], &[5], dev)?;
    let nll = NLLLoss::new(Some(cls_w), -100, Reduction::Mean)?.forward(&log_probs, &nll_tgt)?;
    nll.backward()?;
    let g_lp = log_probs.grad().expect("nll grad").to_f32_vec()?;
    // Row 2 has ignore_index=-100 => zero gradient
    assert_close_f32("nll_ignore_row", &g_lp[10..15], &[0.0; 5], 1e-6);

    // KLDivLoss (BatchMean & log_target=true)
    let lp_q = det_f32(&[3, 4], 14.0, 1.0, dev).log_softmax(-1)?;
    let p_target = det_f32(&[3, 4], 15.0, 1.0, dev).softmax(-1)?;
    let kl_bm = KLDivLoss::new(Reduction::BatchMean, false).forward(&lp_q, &p_target)?;
    let kl_lt = KLDivLoss::new(Reduction::Mean, true).forward(&lp_q, &p_target.log()?)?;
    assert!(kl_bm.item_f32()? >= -1e-5);
    assert!(kl_lt.item_f32()? >= -1e-5);

    // CosineEmbeddingLoss
    let c1 = det_f32(&[4, 6], 16.0, 1.0, dev).with_requires_grad(true);
    let c2 = det_f32(&[4, 6], 17.0, 1.0, dev).with_requires_grad(true);
    let cy = Tensor::from_f32(&[1.0, -1.0, 1.0, -1.0], &[4], dev)?;
    let cos_l = CosineEmbeddingLoss::new(0.25, Reduction::Mean)?.forward(&c1, &c2, &cy)?;
    cos_l.backward()?;
    assert!(c1.grad().is_some() && c2.grad().is_some());

    // CTCLoss
    let ctc_in = det_f32(&[6, 2, 4], 18.0, 1.0, dev)
        .log_softmax(-1)?
        .detach()
        .with_requires_grad(true);
    let ctc_tgts = Tensor::from_i32(&[1, 2, 3, 1], &[4], dev)?;
    let ctc_out =
        CTCLoss::new(0, Reduction::Mean, true).forward(&ctc_in, &ctc_tgts, &[6, 5], &[2, 2])?;
    let ctc_fn = ctc_loss(
        &ctc_in,
        &ctc_tgts,
        &[6, 5],
        &[2, 2],
        0,
        LossReduction::Mean,
        true,
    )?;
    assert_close_f32(
        "ctc_mod_vs_fn",
        &ctc_out.to_f32_vec()?,
        &ctc_fn.to_f32_vec()?,
        1e-6,
    );
    ctc_out.backward()?;
    assert!(ctc_in.grad().is_some());

    // F64 gradchecks
    let x64 = det_f64(&[2, 3], 21.0, 0.9).with_requires_grad(true);
    let t64 = det_f64(&[2, 3], 22.0, 0.8);
    let bce_t64 = Tensor::from_f64(&[0.1, 0.9, 0.4, 0.7, 0.2, 0.8], &[2, 3], dev)?;
    let p64 =
        Tensor::from_f64(&[0.2, 0.7, 0.5, 0.8, 0.3, 0.6], &[2, 3], dev)?.with_requires_grad(true);
    let kl_t64 = Tensor::from_f64(&[0.2, 0.3, 0.5, 0.1, 0.6, 0.3], &[2, 3], dev)?;
    let c1_64 = det_f64(&[3, 4], 23.0, 0.9).with_requires_grad(true);
    let c2_64 = det_f64(&[3, 4], 24.0, 0.9).with_requires_grad(true);
    let cy_64 = Tensor::from_f64(&[1.0, -1.0, 1.0], &[3], dev)?;

    gradcheck(
        |ins| mse_loss(&ins[0], &t64, LossReduction::Mean),
        &[&x64],
        gc_cfg(),
    )?;
    gradcheck(
        |ins| smooth_l1_loss(&ins[0], &t64, 0.5, LossReduction::Mean),
        &[&x64],
        gc_cfg(),
    )?;
    gradcheck(
        |ins| huber_loss(&ins[0], &t64, 0.7, LossReduction::Mean),
        &[&x64],
        gc_cfg(),
    )?;
    gradcheck(
        |ins| binary_cross_entropy_with_logits(&ins[0], &bce_t64, None, None, LossReduction::Mean),
        &[&x64],
        gc_cfg(),
    )?;
    gradcheck(
        |ins| binary_cross_entropy(&ins[0], &bce_t64, None, LossReduction::Mean),
        &[&p64],
        gc_cfg(),
    )?;
    gradcheck(
        |ins| kl_div(&ins[0], &kl_t64, LossReduction::BatchMean, false),
        &[&x64],
        gc_cfg(),
    )?;
    gradcheck(
        |ins| cosine_embedding_loss(&ins[0], &ins[1], &cy_64, 0.1, LossReduction::Mean),
        &[&c1_64, &c2_64],
        gc_cfg(),
    )?;
    // Also verify nll_loss functional directly
    let lp_nll = det_f32(&[3, 4], 25.0, 0.7, dev).log_softmax(-1)?;
    let tgt_nll = Tensor::from_i32(&[1, 3, 0], &[3], dev)?;
    assert!(
        nll_loss(&lp_nll, &tgt_nll, None, -100, LossReduction::Mean)?
            .item_f32()?
            .is_finite()
    );

    Ok(())
}

// ============================================================================
// 3. Group 7: Activations & Non-Constant Padding + F64 Gradcheck
// ============================================================================

#[test]
fn med_activations_non_constant_padding_and_gradcheck() -> FireResult<()> {
    let dev = Device::Cpu;
    let x = det_f32(&[2, 4, 4], 31.0, 1.5, dev).with_requires_grad(true);

    // Module vs functional parity for all 13 activations
    assert_close_f32(
        "leaky_relu",
        &LeakyReLU::new(0.2)?.forward(&x)?.to_f32_vec()?,
        &leaky_relu(&x, 0.2)?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "elu",
        &ELU::new(1.2)?.forward(&x)?.to_f32_vec()?,
        &elu(&x, 1.2)?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "selu",
        &SELU::new().forward(&x)?.to_f32_vec()?,
        &selu(&x)?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "celu",
        &CELU::new(0.8)?.forward(&x)?.to_f32_vec()?,
        &celu(&x, 0.8)?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "mish",
        &Mish::new().forward(&x)?.to_f32_vec()?,
        &mish(&x)?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "hardswish",
        &Hardswish::new().forward(&x)?.to_f32_vec()?,
        &hardswish(&x)?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "hardsigmoid",
        &Hardsigmoid::new().forward(&x)?.to_f32_vec()?,
        &hardsigmoid(&x)?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "hardtanh",
        &Hardtanh::new(-0.8, 0.9)?.forward(&x)?.to_f32_vec()?,
        &hardtanh(&x, -0.8, 0.9)?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "softplus",
        &Softplus::new(1.5, 20.0)?.forward(&x)?.to_f32_vec()?,
        &softplus(&x, 1.5, 20.0)?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "softsign",
        &Softsign::new().forward(&x)?.to_f32_vec()?,
        &softsign(&x)?.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "logsigmoid",
        &LogSigmoid::new().forward(&x)?.to_f32_vec()?,
        &logsigmoid(&x)?.to_f32_vec()?,
        1e-6,
    );

    let prelu_mod = PReLU::new(4, 0.25, dev)?;
    let y_prelu = prelu_mod.forward(&x)?;
    weighted_backward(&y_prelu)?;
    assert!(prelu_mod.weight.grad().is_some());

    let y_glu = GLU::new(-1).forward(&x)?;
    assert_eq!(y_glu.dims(), &[2, 4, 2]);
    let odd_x = det_f32(&[2, 3], 32.0, 1.0, dev);
    assert!(glu(&odd_x, -1).is_err());

    // Non-constant padding modules + negative out-of-bounds reflect pad test
    let x4 = det_f32(&[1, 2, 4, 4], 33.0, 1.0, dev);
    let rpad = ReflectionPad2d::new([1, 2, 1, 1]).forward(&x4)?;
    let rpad_fn = pad_with_mode(&x4, &[1, 2, 1, 1], PadMode::Reflect, 0.0)?;
    assert_close_f32(
        "reflect_pad2d",
        &rpad.to_f32_vec()?,
        &rpad_fn.to_f32_vec()?,
        1e-6,
    );
    assert!(pad_with_mode(&x4, &[4, 0, 0, 0], PadMode::Reflect, 0.0).is_err());

    let reppad = ReplicationPad2d::uniform(1).forward(&x4)?;
    assert_eq!(reppad.dims(), &[1, 2, 6, 6]);
    let cpad = CircularPad1d::new([2, 1]).forward(&x)?;
    assert_eq!(cpad.dims(), &[2, 4, 7]);

    // F64 gradchecks for smooth activations + all 3 non-constant pad modes
    let a64 = Tensor::from_f64(&[-1.2, -0.4, 0.3, 0.9, -0.7, 1.4, -0.2, 0.6], &[2, 4], dev)?
        .with_requires_grad(true);
    let pw64 = Tensor::from_f64(&[0.2, -0.1, 0.3, 0.15], &[4], dev)?.with_requires_grad(true);
    gradcheck(|ins| elu(&ins[0], 1.1), &[&a64], gc_cfg())?;
    gradcheck(|ins| selu(&ins[0]), &[&a64], gc_cfg())?;
    gradcheck(|ins| celu(&ins[0], 0.9), &[&a64], gc_cfg())?;
    gradcheck(|ins| mish(&ins[0]), &[&a64], gc_cfg())?;
    gradcheck(|ins| softplus(&ins[0], 1.3, 20.0), &[&a64], gc_cfg())?;
    gradcheck(|ins| softsign(&ins[0]), &[&a64], gc_cfg())?;
    gradcheck(|ins| logsigmoid(&ins[0]), &[&a64], gc_cfg())?;
    gradcheck(|ins| prelu(&ins[0], &ins[1]), &[&a64, &pw64], gc_cfg())?;
    gradcheck(|ins| glu(&ins[0], -1), &[&a64], gc_cfg())?;

    let p64 = det_f64(&[1, 2, 4, 4], 34.0, 0.8).with_requires_grad(true);
    for mode in [PadMode::Reflect, PadMode::Replicate, PadMode::Circular] {
        gradcheck(
            |ins| pad_with_mode(&ins[0], &[1, 2, 1, 1], mode, 0.0),
            &[&p64],
            gc_cfg(),
        )?;
    }

    Ok(())
}

// ============================================================================
// 4. Group 8: Spatial Vision Layers + F64 Gradcheck
// ============================================================================

#[test]
fn med_spatial_vision_layers_and_gradcheck() -> FireResult<()> {
    let dev = Device::Cpu;

    // Conv3d + ConvTranspose1d/2d/3d
    let c3 = Conv3d::new(
        2,
        3,
        [2, 2, 2],
        [1, 1, 1],
        [0, 0, 0],
        [1, 1, 1],
        1,
        true,
        41,
        dev,
    )?;
    let x3 = det_f32(&[1, 2, 4, 4, 4], 42.0, 0.8, dev).with_requires_grad(true);
    let y3 = c3.forward(&x3)?;
    assert_eq!(y3.dims(), &[1, 3, 3, 3, 3]);
    weighted_backward(&y3)?;
    assert!(x3.grad().is_some() && c3.weight.grad().is_some());

    let ct1 = ConvTranspose1d::new(2, 3, 3, 2, 1, 1, 1, true, 1, 43, dev)?;
    let x1 = det_f32(&[1, 2, 5], 44.0, 0.8, dev).with_requires_grad(true);
    let y1 = ct1.forward(&x1)?;
    assert_eq!(y1.dims(), &[1, 3, 10]);
    weighted_backward(&y1)?;
    assert!(x1.grad().is_some());

    let ct2 = ConvTranspose2d::new(
        2,
        3,
        [3, 3],
        [2, 2],
        [1, 1],
        [1, 1],
        1,
        true,
        [1, 1],
        45,
        dev,
    )?;
    let x2 = det_f32(&[1, 2, 4, 4], 46.0, 0.8, dev).with_requires_grad(true);
    let y2 = ct2.forward(&x2)?;
    assert_eq!(y2.dims(), &[1, 3, 8, 8]);
    weighted_backward(&y2)?;
    assert!(x2.grad().is_some());

    let ct3 = ConvTranspose3d::new(
        2,
        2,
        [2, 2, 2],
        [1, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
        1,
        true,
        [1, 1, 1],
        47,
        dev,
    )?;
    let y3t = ct3.forward(&x3.detach().with_requires_grad(true))?;
    assert_eq!(y3t.dims(), &[1, 2, 5, 5, 5]);

    // AdaptiveAvgPool2d & AdaptiveMaxPool2d
    let xp = det_f32(&[2, 3, 7, 5], 48.0, 1.0, dev).with_requires_grad(true);
    let ya = AdaptiveAvgPool2d::new([3, 2])?.forward(&xp)?;
    assert_eq!(ya.dims(), &[2, 3, 3, 2]);
    let (ym, ym_idx) = adaptive_max_pool2d(&xp, [3, 2])?;
    assert_eq!(ym.dims(), &[2, 3, 3, 2]);
    assert_eq!(ym_idx.dims(), &[2, 3, 3, 2]);
    let ym_mod = AdaptiveMaxPool2d::new([3, 2])?.forward(&xp)?;
    assert_close_f32(
        "adaptive_max_mod_vs_fn",
        &ym_mod.to_f32_vec()?,
        &ym.to_f32_vec()?,
        1e-6,
    );

    // Upsample & interpolate across all 5 modes
    let x_1d = det_f32(&[1, 2, 5], 49.0, 1.0, dev);
    let x_2d = det_f32(&[1, 2, 4, 4], 50.0, 1.0, dev);
    let x_3d = det_f32(&[1, 2, 3, 3, 3], 51.0, 1.0, dev);
    assert_eq!(
        Upsample::new(Some(vec![8]), None, UpsampleMode::Linear, Some(false))?
            .forward(&x_1d)?
            .dims(),
        &[1, 2, 8]
    );
    assert_eq!(
        Upsample::new(None, Some(vec![2.0, 2.0]), UpsampleMode::Nearest, None)?
            .forward(&x_2d)?
            .dims(),
        &[1, 2, 8, 8]
    );
    assert_eq!(
        Upsample::new(Some(vec![6, 7]), None, UpsampleMode::Bilinear, Some(true))?
            .forward(&x_2d)?
            .dims(),
        &[1, 2, 6, 7]
    );
    assert_eq!(
        Upsample::new(Some(vec![6, 6]), None, UpsampleMode::Bicubic, Some(false))?
            .forward(&x_2d)?
            .dims(),
        &[1, 2, 6, 6]
    );
    assert_eq!(
        Upsample::new(
            Some(vec![5, 5, 5]),
            None,
            UpsampleMode::Trilinear,
            Some(false)
        )?
        .forward(&x_3d)?
        .dims(),
        &[1, 2, 5, 5, 5]
    );

    // Unfold / Fold exact adjoint identity: <unfold(x), y> == <x, fold(y)>
    let unf = Unfold::new([3, 3], [1, 1], [1, 1], [1, 1])?;
    let fld = Fold::new([4, 4], [3, 3], [1, 1], [1, 1], [1, 1])?;
    let ux = unf.forward(&x_2d)?;
    let y_col = det_f32(ux.dims(), 52.0, 0.9, dev);
    let fy = fld.forward(&y_col)?;
    let lhs = ux.mul(&y_col)?.sum_dims(&[], false)?.item_f32()?;
    let rhs = x_2d.mul(&fy)?.sum_dims(&[], false)?.item_f32()?;
    assert!(
        (lhs - rhs).abs() < 1e-4,
        "Unfold/Fold adjoint mismatch: {lhs} vs {rhs}"
    );

    // PixelShuffle / PixelUnshuffle invertibility + invalid channels error
    let ps_in = det_f32(&[2, 8, 3, 4], 53.0, 1.0, dev);
    let ps = PixelShuffle::new(2)?;
    let pu = PixelUnshuffle::new(2)?;
    let ps_out = ps.forward(&ps_in)?;
    assert_eq!(ps_out.dims(), &[2, 2, 6, 8]);
    let ps_rt = pu.forward(&ps_out)?;
    assert_close_f32(
        "pixel_shuffle_roundtrip",
        &ps_rt.to_f32_vec()?,
        &ps_in.to_f32_vec()?,
        1e-6,
    );
    assert!(ps.forward(&det_f32(&[1, 5, 2, 2], 54.0, 1.0, dev)).is_err());

    // BatchNorm1d (2D & 3D, train -> eval running stats) and InstanceNorm1d/2d
    let mut bn1 = BatchNorm1d::new(4, 1e-5, 0.1, true, true, dev)?;
    let bn_x3 = det_f32(&[3, 4, 5], 55.0, 1.0, dev).with_requires_grad(true);
    let bn_y3 = bn1.forward(&bn_x3)?;
    assert_eq!(bn_y3.dims(), &[3, 4, 5]);
    bn1.eval();
    let bn_x2 = det_f32(&[3, 4], 56.0, 1.0, dev);
    assert_eq!(bn1.forward(&bn_x2)?.dims(), &[3, 4]);

    let in1 = InstanceNorm1d::new(4, 1e-5, 0.1, true, false, dev)?;
    assert_eq!(in1.forward(&bn_x3)?.dims(), &[3, 4, 5]);
    let in2 = InstanceNorm2d::new(4, 1e-5, 0.1, true, false, dev)?;
    let in2_x = det_f32(&[2, 4, 5, 5], 57.0, 1.0, dev).with_requires_grad(true);
    let in2_y = in2.forward(&in2_x)?;
    weighted_backward(&in2_y)?;
    assert!(in2_x.grad().is_some());

    // EmbeddingBag (Sum, Mean, Max + per_sample_weights)
    let eb_w = det_f32(&[8, 4], 58.0, 0.7, dev).with_requires_grad(true);
    let eb_idx = Tensor::from_i32(&[0, 3, 1, 5, 2, 7], &[6], dev)?;
    let eb_off = Tensor::from_i32(&[0, 2, 5], &[3], dev)?;
    let eb_psw = Tensor::from_f32(&[0.5, 1.5, 1.0, 0.25, 0.75, 2.0], &[6], dev)?;
    let eb_sum = EmbeddingBag::from_weight(eb_w.clone(), EmbeddingBagMode::Sum, None)?;
    let eb_y = eb_sum.forward_bags(&eb_idx, Some(&eb_off), Some(&eb_psw))?;
    assert_eq!(eb_y.dims(), &[3, 4]);
    weighted_backward(&eb_y)?;
    assert!(eb_w.grad().is_some());
    for mode in [TensorEbMode::Mean, TensorEbMode::Max] {
        let out_m = embedding_bag(&eb_w.detach(), &eb_idx, Some(&eb_off), mode, None, None)?;
        assert_eq!(out_m.dims(), &[3, 4]);
    }

    // F64 gradchecks on conv3d, conv_transpose2d, bilinear interpolate
    let gx3 = det_f64(&[1, 1, 3, 3, 3], 60.0, 0.7).with_requires_grad(true);
    let gw3 = det_f64(&[2, 1, 2, 2, 2], 61.0, 0.5).with_requires_grad(true);
    gradcheck(
        |ins| {
            conv3d(
                &ins[0],
                &ins[1],
                None,
                Conv3dParams {
                    stride: [1, 1, 1],
                    padding: [0, 0, 0],
                    dilation: [1, 1, 1],
                    groups: 1,
                },
            )
        },
        &[&gx3, &gw3],
        gc_cfg(),
    )?;
    let gx2 = det_f64(&[1, 1, 3, 3], 62.0, 0.7).with_requires_grad(true);
    let gw2 = det_f64(&[1, 2, 2, 2], 63.0, 0.5).with_requires_grad(true);
    gradcheck(
        |ins| {
            conv_transpose2d(
                &ins[0],
                &ins[1],
                None,
                ConvTranspose2dParams {
                    stride: [1, 1],
                    padding: [0, 0],
                    output_padding: [0, 0],
                    dilation: [1, 1],
                    groups: 1,
                },
            )
        },
        &[&gx2, &gw2],
        gc_cfg(),
    )?;
    gradcheck(
        |ins| {
            interpolate(
                &ins[0],
                Some(&[5, 4]),
                None,
                InterpolateMode::Bilinear,
                Some(false),
            )
        },
        &[&gx2],
        gc_cfg(),
    )?;

    Ok(())
}

// ============================================================================
// 5. Group 9: RNN / LSTM / GRU, MultiheadAttention, Transformer, Weight/SpectralNorm
// ============================================================================

#[test]
fn med_rnn_transformer_and_parametrizations() -> FireResult<()> {
    let dev = Device::Cpu;

    // Cells
    let step_x = det_f32(&[2, 4], 70.0, 0.7, dev);
    assert_eq!(
        RNNCell::new(4, 5, true, RNNNonlinearity::Tanh, 1, dev)?
            .forward_step(&step_x, None)?
            .dims(),
        &[2, 5]
    );
    let (lh, lc) = LSTMCell::new(4, 5, true, 2, dev)?.forward_step(&step_x, None)?;
    assert_eq!(lh.dims(), &[2, 5]);
    assert_eq!(lc.dims(), &[2, 5]);
    assert_eq!(
        GRUCell::new(4, 5, true, 3, dev)?
            .forward_step(&step_x, None)?
            .dims(),
        &[2, 5]
    );

    // Multi-layer bidirectional RNN / LSTM / GRU with backward
    let seq_x = det_f32(&[2, 4, 3], 71.0, 0.6, dev).with_requires_grad(true);
    let rnn = RNN::new(
        3,
        5,
        2,
        RNNNonlinearity::Relu,
        true,
        true,
        0.0,
        true,
        11,
        dev,
    )?;
    let (rnn_out, rnn_hn) = rnn.forward_seq(&seq_x, None)?;
    assert_eq!(rnn_out.dims(), &[2, 4, 10]);
    assert_eq!(rnn_hn.dims(), &[4, 2, 5]);
    weighted_backward(&rnn_out)?;
    assert!(seq_x.grad().is_some());

    let lstm_x = det_f32(&[2, 4, 3], 72.0, 0.6, dev).with_requires_grad(true);
    let lstm = LSTM::new(3, 5, 2, true, true, 0.0, true, 12, dev)?;
    let (lstm_out, (lstm_hn, lstm_cn)) = lstm.forward_seq(&lstm_x, None)?;
    assert_eq!(lstm_out.dims(), &[2, 4, 10]);
    assert_eq!(lstm_hn.dims(), &[4, 2, 5]);
    assert_eq!(lstm_cn.dims(), &[4, 2, 5]);
    weighted_backward(&lstm_out)?;
    assert!(lstm_x.grad().is_some());

    let gru_x = det_f32(&[2, 4, 3], 73.0, 0.6, dev).with_requires_grad(true);
    let gru = GRU::new(3, 5, 1, true, true, 0.0, true, 13, dev)?;
    let (gru_out, gru_hn) = gru.forward_seq(&gru_x, None)?;
    assert_eq!(gru_out.dims(), &[2, 4, 10]);
    assert_eq!(gru_hn.dims(), &[2, 2, 5]);
    weighted_backward(&gru_out)?;
    assert!(gru_x.grad().is_some());

    // MultiheadAttention (causal & non-causal)
    let mha = MultiheadAttention::new(8, 2, 0.0, true, true, 14, dev)?;
    let qkv = det_f32(&[2, 5, 8], 74.0, 0.6, dev).with_requires_grad(true);
    let mask = Transformer::generate_square_subsequent_mask(5, DType::F32, dev)?;
    let (attn_out, attn_w) = mha.forward_qkv(&qkv, &qkv, &qkv, None, Some(&mask), true, true)?;
    assert_eq!(attn_out.dims(), &[2, 5, 8]);
    let w_avg = attn_w.expect("attn weights");
    assert_eq!(w_avg.dims(), &[2, 5, 5]);
    let row_sums = w_avg.sum_dims(&[-1], false)?.to_f32_vec()?;
    assert_close_f32("mha_attn_row_sums", &row_sums, &[1.0; 10], 1e-4);
    weighted_backward(&attn_out)?;
    assert!(qkv.grad().is_some());

    // TransformerEncoderLayer, TransformerEncoder, TransformerDecoderLayer, TransformerDecoder, Transformer
    let enc_layer = TransformerEncoderLayer::new(
        8,
        2,
        16,
        0.0,
        TransformerActivation::Gelu,
        1e-5,
        true,
        true,
        15,
        dev,
    )?;
    let enc = TransformerEncoder::new(vec![enc_layer], Some(LayerNorm::new(8, 1e-5, dev)?));
    let dec_layer = TransformerDecoderLayer::new(
        8,
        2,
        16,
        0.0,
        TransformerActivation::Relu,
        1e-5,
        true,
        false,
        16,
        dev,
    )?;
    let dec = TransformerDecoder::new(vec![dec_layer], Some(LayerNorm::new(8, 1e-5, dev)?));
    let transformer = Transformer::from_parts(enc, dec, 8, 2, true)?;
    let src = det_f32(&[2, 4, 8], 75.0, 0.5, dev).with_requires_grad(true);
    let tgt = det_f32(&[2, 3, 8], 76.0, 0.5, dev).with_requires_grad(true);
    let tgt_mask = Transformer::generate_square_subsequent_mask(3, DType::F32, dev)?;
    let tf_out = transformer.forward_src_tgt(
        &src,
        &tgt,
        None,
        Some(&tgt_mask),
        None,
        None,
        None,
        None,
        false,
        true,
        false,
    )?;
    assert_eq!(tf_out.dims(), &[2, 3, 8]);
    weighted_backward(&tf_out)?;
    assert!(src.grad().is_some() && tgt.grad().is_some());

    // WeightNormLinear & remove_weight_norm parity
    let lin = Linear::new(6, 4, true, 17, dev)?;
    let wn = weight_norm(&lin, 0)?;
    let x_lin = det_f32(&[3, 6], 77.0, 0.8, dev).with_requires_grad(true);
    let y_wn = wn.forward(&x_lin)?;
    let lin_removed = wn.remove_weight_norm()?;
    let y_rem = lin_removed.forward(&x_lin)?;
    assert_close_f32(
        "weight_norm_remove",
        &y_wn.to_f32_vec()?,
        &y_rem.to_f32_vec()?,
        1e-5,
    );
    weighted_backward(&y_wn)?;
    assert!(wn.weight_g.grad().is_some() && wn.weight_v.grad().is_some());

    // SpectralNormLinear: sigma matches largest singular value
    let sn = spectral_norm(&lin, 15, 1e-12)?;
    let y_sn = sn.forward(&x_lin.detach().with_requires_grad(true))?;
    let sigma = sn.sigma()?.item_f32()?;
    let sv = svdvals(lin.weight())?.to_f32_vec()?;
    assert!(
        (sigma - sv[0]).abs() < 1e-3,
        "spectral norm sigma={sigma} vs sv[0]={}",
        sv[0]
    );
    weighted_backward(&y_sn)?;
    assert!(sn.weight_orig.grad().is_some());

    Ok(())
}

// ============================================================================
// 6. Group 10: Optimizers, LBFGS, EMA/SWA, Schedulers, Gradient Value Clip
// ============================================================================

#[test]
fn med_optimizers_schedulers_and_grad_clip() -> FireResult<()> {
    let dev = Device::Cpu;
    let init_w = det_f32(&[3, 4], 90.0, 1.0, dev);
    let g1 = det_f32(&[3, 4], 91.0, 0.5, dev);

    {
        let p = init_w.detach().clone_tensor()?.with_requires_grad(true);
        let mut opt = Adam::new(
            vec![p.clone()],
            AdamConfig {
                lr: 0.05,
                amsgrad: true,
                ..AdamConfig::default()
            },
        )?;
        let before = p.mul(&p)?.sum_dims(&[], false)?.item_f32()?;
        for _ in 0..3 {
            p.zero_grad();
            scale_t(&p.mul(&p)?.sum_dims(&[], false)?, 0.5)?.backward()?;
            opt.step()?;
        }
        let sd = opt.state_dict();
        opt.load_state_dict(&sd)?;
        assert!(p.mul(&p)?.sum_dims(&[], false)?.item_f32()? < before);
    }

    {
        let p = init_w.detach().clone_tensor()?.with_requires_grad(true);
        let mut opt = RMSprop::new(
            vec![p.clone()],
            RMSpropConfig {
                lr: 0.05,
                centered: true,
                momentum: 0.2,
                ..RMSpropConfig::default()
            },
        )?;
        let before = p.mul(&p)?.sum_dims(&[], false)?.item_f32()?;
        for _ in 0..3 {
            p.zero_grad();
            scale_t(&p.mul(&p)?.sum_dims(&[], false)?, 0.5)?.backward()?;
            opt.step()?;
        }
        assert!(p.mul(&p)?.sum_dims(&[], false)?.item_f32()? < before);
    }

    {
        let p = init_w.detach().clone_tensor()?.with_requires_grad(true);
        let mut opt = Adagrad::new(
            vec![p.clone()],
            AdagradConfig {
                lr: 0.1,
                lr_decay: 0.01,
                ..AdagradConfig::default()
            },
        )?;
        let before = p.mul(&p)?.sum_dims(&[], false)?.item_f32()?;
        for _ in 0..3 {
            p.zero_grad();
            scale_t(&p.mul(&p)?.sum_dims(&[], false)?, 0.5)?.backward()?;
            opt.step()?;
        }
        assert!(p.mul(&p)?.sum_dims(&[], false)?.item_f32()? < before);
    }

    {
        let p = init_w.detach().clone_tensor()?.with_requires_grad(true);
        let mut opt = Adadelta::new(vec![p.clone()], AdadeltaConfig::default())?;
        let before = p.mul(&p)?.sum_dims(&[], false)?.item_f32()?;
        for _ in 0..3 {
            p.zero_grad();
            scale_t(&p.mul(&p)?.sum_dims(&[], false)?, 0.5)?.backward()?;
            opt.step()?;
        }
        assert!(p.mul(&p)?.sum_dims(&[], false)?.item_f32()? < before);
    }

    {
        let p = init_w.detach().clone_tensor()?.with_requires_grad(true);
        let mut opt = NAdam::new(
            vec![p.clone()],
            NAdamConfig {
                lr: 0.05,
                ..NAdamConfig::default()
            },
        )?;
        let before = p.mul(&p)?.sum_dims(&[], false)?.item_f32()?;
        for _ in 0..3 {
            p.zero_grad();
            scale_t(&p.mul(&p)?.sum_dims(&[], false)?, 0.5)?.backward()?;
            opt.step()?;
        }
        assert!(p.mul(&p)?.sum_dims(&[], false)?.item_f32()? < before);
    }

    {
        let p = init_w.detach().clone_tensor()?.with_requires_grad(true);
        let mut opt = RAdam::new(
            vec![p.clone()],
            RAdamConfig {
                lr: 0.05,
                ..RAdamConfig::default()
            },
        )?;
        let before = p.mul(&p)?.sum_dims(&[], false)?.item_f32()?;
        for _ in 0..6 {
            p.zero_grad();
            scale_t(&p.mul(&p)?.sum_dims(&[], false)?, 0.5)?.backward()?;
            opt.step()?;
        }
        assert!(p.mul(&p)?.sum_dims(&[], false)?.item_f32()? < before);
    }

    {
        let p2d = init_w.detach().clone_tensor()?.with_requires_grad(true);
        let p1d = det_f32(&[5], 92.0, 1.0, dev).with_requires_grad(true);
        let mut opt = Adafactor::new(
            vec![p2d.clone(), p1d.clone()],
            AdafactorConfig {
                lr: 0.05,
                ..AdafactorConfig::default()
            },
        )?;
        let before = p2d.mul(&p2d)?.sum_dims(&[], false)?.item_f32()?;
        for _ in 0..3 {
            p2d.zero_grad();
            p1d.zero_grad();
            let loss = scale_t(
                &p2d.mul(&p2d)?
                    .sum_dims(&[], false)?
                    .add(&p1d.mul(&p1d)?.sum_dims(&[], false)?)?,
                0.5,
            )?;
            loss.backward()?;
            opt.step()?;
        }
        assert!(p2d.mul(&p2d)?.sum_dims(&[], false)?.item_f32()? < before);
    }

    // LBFGS with Strong Wolfe line search on an ill-conditioned quadratic
    {
        let x = Tensor::from_f32(&[3.0, -2.5, 1.5, -4.0], &[4], dev)?.with_requires_grad(true);
        let target = Tensor::from_f32(&[1.0, -1.0, 0.5, 2.0], &[4], dev)?;
        let scale = Tensor::from_f32(&[1.0, 4.0, 9.0, 2.0], &[4], dev)?;
        let mut lbfgs = LBFGS::new(
            vec![x.clone()],
            LbfgsConfig {
                lr: 1.0,
                max_iter: 12,
                line_search_fn: Some(LineSearchFn::StrongWolfe),
                ..LbfgsConfig::default()
            },
        )?;
        let orig_loss = lbfgs.step(|| {
            x.zero_grad();
            let diff = x.sub(&target)?;
            let loss = diff.mul(&diff)?.mul(&scale)?.sum_dims(&[], false)?;
            loss.backward()?;
            loss.item_f32()
        })?;
        let final_diff = x.sub(&target)?;
        let final_loss = final_diff
            .mul(&final_diff)?
            .mul(&scale)?
            .sum_dims(&[], false)?
            .item_f32()?;
        assert!(
            final_loss < 1e-4 && final_loss < orig_loss,
            "LBFGS did not converge: orig={orig_loss}, final={final_loss}"
        );
        let sd = lbfgs.state_dict();
        lbfgs.load_state_dict(&sd)?;
    }

    // AveragedModel (EMA & SWA)
    {
        let p = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], dev)?;
        let mut ema = AveragedModel::ema(std::slice::from_ref(&p), 0.8)?;
        let p2 = Tensor::from_f32(&[3.0, 4.0, 5.0], &[3], dev)?;
        ema.update_parameters(std::slice::from_ref(&p2))?;
        assert_eq!(ema.n_averaged(), 1);
        let mut swa = AveragedModel::swa(std::slice::from_ref(&p))?;
        swa.update_parameters(&[p])?;
        swa.update_parameters(&[p2])?;
        assert_close_f32(
            "swa_mean",
            &swa.averaged_parameters()[0].to_f32_vec()?,
            &[2.0, 3.0, 4.0],
            1e-5,
        );
        let dst = Tensor::zeros(&[3], DType::F32, dev)?;
        swa.copy_to(std::slice::from_ref(&dst))?;
        assert_close_f32("swa_copy_to", &dst.to_f32_vec()?, &[2.0, 3.0, 4.0], 1e-5);
        let sd = swa.state_dict();
        swa.load_state_dict(&sd)?;
    }

    // LR Schedulers (all 6 Wave 8 schedulers)
    let mut oc = OneCycleLR::new(OneCycleConfig {
        max_lr: 0.1,
        total_steps: 10,
        pct_start: 0.3,
        anneal_strategy: AnnealStrategy::Cos,
        div_factor: 25.0,
        final_div_factor: 1000.0,
        three_phase: false,
    })?;
    let oc_lrs: Vec<f64> = (0..10).map(|_| oc.step()).collect();
    assert!(oc_lrs[2] > oc_lrs[0] && oc_lrs[9] < oc_lrs[2]);

    let mut plat = ReduceLROnPlateau::new(
        0.1,
        PlateauConfig {
            mode: PlateauMode::Min,
            factor: 0.5,
            patience: 1,
            threshold: 1e-4,
            threshold_mode: ThresholdMode::Rel,
            cooldown: 0,
            min_lr: 1e-5,
            eps: 1e-8,
        },
    )?;
    assert!((plat.step(1.0) - 0.1).abs() < 1e-9);
    assert!((plat.step(1.0) - 0.1).abs() < 1e-9);
    assert!((plat.step(1.0) - 0.05).abs() < 1e-9);

    let mut exp_s = ExponentialLR::new(0.1, 0.9);
    assert!((exp_s.lr_at(2) - 0.081).abs() < 1e-9);
    let _ = exp_s.step();

    let mut poly_s = PolynomialLR::new(0.1, 4, 2.0);
    assert!((poly_s.lr_at(2) - 0.025).abs() < 1e-9);
    let _ = poly_s.step();

    let mut ms_s = MultiStepLR::new(0.1, vec![2, 4], 0.5);
    assert!((ms_s.lr_at(1) - 0.1).abs() < 1e-9);
    assert!((ms_s.lr_at(2) - 0.05).abs() < 1e-9);
    assert!((ms_s.lr_at(4) - 0.025).abs() < 1e-9);
    let _ = ms_s.step();

    let mut lam_s = LambdaLR::new(0.2, |step| 1.0 / (1.0 + step as f64));
    assert!((lam_s.lr_at(3) - 0.05).abs() < 1e-9);
    let _ = lam_s.step();

    // clip_grad_value_
    let cp = init_w.detach().clone_tensor()?.with_requires_grad(true);
    cp.set_grad(Some(scale_t(&g1, 10.0)?));
    clip_grad_value_(std::slice::from_ref(&cp), 0.25)?;
    let clipped = cp.grad().expect("clipped grad").to_f32_vec()?;
    assert!(clipped.iter().all(|&v| (-0.25..=0.25).contains(&v)));

    Ok(())
}

// ============================================================================
// 7. Group 11: Full Linear Algebra + F64 Gradcheck
// ============================================================================

#[test]
fn med_linalg_full_and_f64_gradcheck() -> FireResult<()> {
    let dev = Device::Cpu;
    let a = det_f64(&[4, 4], 101.0, 0.7).add(&scale_t(&eye_f64(4)?, 2.0)?)?;
    let b = det_f64(&[4, 2], 102.0, 0.8);
    let spd = make_spd_f64(4, 103.0)?;

    // QR
    let (q, r) = qr(&a, QrMode::Reduced)?;
    assert_close_f64(
        "qr_recon",
        &q.matmul(&r)?.to_f64_vec()?,
        &a.to_f64_vec()?,
        1e-10,
    );
    let (qc, rc) = qr(&det_f64(&[4, 2], 104.0, 0.8), QrMode::Complete)?;
    assert_eq!(qc.dims(), &[4, 4]);
    assert_eq!(rc.dims(), &[4, 2]);

    // SVD & svdvals (full column rank 4x3 matrix)
    let rect = Tensor::from_f64(
        &[
            1.2, -0.4, 0.7, -0.5, 1.8, 0.3, 0.6, -0.9, 1.5, 0.8, 0.4, -1.1,
        ],
        &[4, 3],
        dev,
    )?;
    let (u, s, vh) = svd(&rect, false)?;
    let sv_only = svdvals(&rect)?;
    assert_close_f64(
        "svdvals_eq_svd_s",
        &sv_only.to_f64_vec()?,
        &s.to_f64_vec()?,
        1e-10,
    );
    let recon = u.mul(&s.unsqueeze(0)?)?.matmul(&vh)?;
    assert_close_f64(
        "svd_recon",
        &recon.to_f64_vec()?,
        &rect.to_f64_vec()?,
        1e-10,
    );

    // Cholesky (lower & upper) + non-SPD error
    let l = cholesky(&spd, false)?;
    let u_chol = cholesky(&spd, true)?;
    assert_close_f64(
        "chol_lower",
        &l.matmul(&l.transpose(0, 1)?)?.to_f64_vec()?,
        &spd.to_f64_vec()?,
        1e-10,
    );
    assert_close_f64(
        "chol_upper",
        &u_chol.transpose(0, 1)?.matmul(&u_chol)?.to_f64_vec()?,
        &spd.to_f64_vec()?,
        1e-10,
    );
    let non_spd = Tensor::from_f64(&[1.0, 2.0, 2.0, 1.0], &[2, 2], dev)?;
    assert!(cholesky(&non_spd, false).is_err());

    // LU, lu_factor + lu_solve, solve, solve_triangular
    let (p_lu, l_lu, u_lu) = lu(&a)?;
    assert_close_f64(
        "lu_recon",
        &p_lu.matmul(&l_lu)?.matmul(&u_lu)?.to_f64_vec()?,
        &a.to_f64_vec()?,
        1e-10,
    );
    let (lu_mat, piv) = lu_factor(&a)?;
    let x_lu = lu_solve(&lu_mat, &piv, &b, true, false)?;
    let x_sol = solve(&a, &b)?;
    assert_close_f64(
        "lu_solve_eq_solve",
        &x_lu.to_f64_vec()?,
        &x_sol.to_f64_vec()?,
        1e-10,
    );
    assert_close_f64(
        "solve_ax_eq_b",
        &a.matmul(&x_sol)?.to_f64_vec()?,
        &b.to_f64_vec()?,
        1e-10,
    );
    let x_tri = solve_triangular(&l, &b, false, true, false)?;
    assert_close_f64(
        "solve_tri",
        &l.matmul(&x_tri)?.to_f64_vec()?,
        &b.to_f64_vec()?,
        1e-10,
    );

    // inv & pinv
    let a_inv = inv(&a)?;
    assert_close_f64(
        "a_mul_inv",
        &a.matmul(&a_inv)?.to_f64_vec()?,
        &eye_f64(4)?.to_f64_vec()?,
        1e-10,
    );
    let rect_pinv = pinv(&rect, None, None, None)?;
    assert_close_f64(
        "pinv_identity",
        &rect.matmul(&rect_pinv)?.matmul(&rect)?.to_f64_vec()?,
        &rect.to_f64_vec()?,
        1e-9,
    );

    // eigh & eigvalsh
    let (evals, evecs) = eigh(&spd, 'L')?;
    let evals_only = eigvalsh(&spd, 'L')?;
    assert_close_f64(
        "eigvalsh_eq_eigh",
        &evals_only.to_f64_vec()?,
        &evals.to_f64_vec()?,
        1e-10,
    );
    let eigh_recon = evecs
        .mul(&evals.unsqueeze(0)?)?
        .matmul(&evecs.transpose(0, 1)?)?;
    assert_close_f64(
        "eigh_recon",
        &eigh_recon.to_f64_vec()?,
        &spd.to_f64_vec()?,
        1e-10,
    );

    // det & slogdet
    let d_val = det(&a)?.to_f64_vec()?[0];
    let (sign, logabsdet) = slogdet(&a)?;
    let s_det = sign.to_f64_vec()?[0] * logabsdet.to_f64_vec()?[0].exp();
    assert!((d_val - s_det).abs() < 1e-10);

    // matrix_norm & cond & lstsq
    let n_fro = matrix_norm(&a, MatrixNormOrd::Fro, (-2, -1), false)?.to_f64_vec()?[0];
    let n_nuc = matrix_norm(&a, MatrixNormOrd::Nuc, (-2, -1), false)?.to_f64_vec()?[0];
    let c_val = cond(&a, None)?.to_f64_vec()?[0];
    assert!(n_fro > 0.0 && n_nuc >= n_fro && c_val >= 1.0);

    let b_over = det_f64(&[4, 2], 106.0, 0.9);
    let ls = lstsq(&rect, &b_over, None)?;
    assert_eq!(ls.solution.dims(), &[3, 2]);
    let resid = rect
        .transpose(0, 1)?
        .matmul(&rect.matmul(&ls.solution)?.sub(&b_over)?)?;
    assert_close_f64("lstsq_normal_eq", &resid.to_f64_vec()?, &[0.0; 6], 1e-9);

    // kron & cross
    let k1 = det_f64(&[2, 2], 107.0, 0.8);
    let k2 = det_f64(&[2, 3], 108.0, 0.8);
    assert_eq!(kron(&k1, &k2)?.dims(), &[4, 6]);
    let cr1 = det_f64(&[2, 3], 109.0, 0.9);
    let cr2 = det_f64(&[2, 3], 110.0, 0.9);
    let cr = cross(&cr1, &cr2, -1)?;
    let dot1 = cr.mul(&cr1)?.sum_dims(&[-1], false)?.to_f64_vec()?;
    assert_close_f64("cross_orthogonal", &dot1, &[0.0, 0.0], 1e-10);

    // F64 gradchecks across core differentiable linalg ops
    let a3 = Tensor::from_f64(
        &[2.8, 0.3, -0.5, -0.4, 2.3, 0.6, 0.2, -0.7, 2.6],
        &[3, 3],
        dev,
    )?
    .with_requires_grad(true);
    let b3 = det_f64(&[3, 2], 112.0, 0.6).with_requires_grad(true);
    let spd3 = Tensor::from_f64(
        &[3.2, 0.5, -0.3, 0.5, 2.7, 0.4, -0.3, 0.4, 3.5],
        &[3, 3],
        dev,
    )?
    .with_requires_grad(true);
    let k1_g = k1.with_requires_grad(true);
    let k2_g = k2.with_requires_grad(true);
    let cr1_g = cr1.with_requires_grad(true);
    let cr2_g = cr2.with_requires_grad(true);
    gradcheck(|ins| inv(&ins[0]), &[&a3], gc_cfg())?;
    gradcheck(|ins| solve(&ins[0], &ins[1]), &[&a3, &b3], gc_cfg())?;
    gradcheck(
        |ins| {
            let sym = scale_t(&ins[0].add(&ins[0].transpose(0, 1)?)?, 0.5)?;
            cholesky(&sym, false)
        },
        &[&spd3],
        gc_cfg(),
    )?;
    gradcheck(|ins| det(&ins[0]), &[&a3], gc_cfg())?;
    gradcheck(|ins| Ok(slogdet(&ins[0])?.1), &[&a3], gc_cfg())?;
    gradcheck(
        |ins| {
            let (q, r) = qr(&ins[0], QrMode::Reduced)?;
            q.add(&r)
        },
        &[&a3],
        gc_cfg(),
    )?;
    gradcheck(|ins| svdvals(&ins[0]), &[&a3], gc_cfg())?;
    gradcheck(
        |ins| {
            let sym = scale_t(&ins[0].add(&ins[0].transpose(0, 1)?)?, 0.5)?;
            eigvalsh(&sym, 'L')
        },
        &[&spd3],
        gc_cfg(),
    )?;
    gradcheck(|ins| kron(&ins[0], &ins[1]), &[&k1_g, &k2_g], gc_cfg())?;
    gradcheck(
        |ins| cross(&ins[0], &ins[1], -1),
        &[&cr1_g, &cr2_g],
        gc_cfg(),
    )?;

    Ok(())
}

// ============================================================================
// 8. Group 12: Expanded fire-compile + Joint AOT Autograd + Symbolic Shapes
// ============================================================================

#[test]
fn med_compile_aot_cnn_control_flow_and_symbolic() -> FireResult<()> {
    let dev = Device::Cpu;

    // 8a. CNN training graph: Conv2d -> BatchNorm2d -> LeakyReLU -> MaxPool2d -> Clamp -> MseLoss
    let x = det_f32(&[2, 2, 6, 6], 120.0, 0.8, dev);
    let cw = det_f32(&[3, 2, 3, 3], 121.0, 0.4, dev);
    let cb = det_f32(&[3], 122.0, 0.1, dev);
    let mut bn_ref = BatchNorm2d::new(3, 1e-5, 0.1, dev)?;
    bn_ref.eval();
    let bw = bn_ref.weight.detach();
    let bb = bn_ref.bias.detach();
    let bm = bn_ref.running_mean.detach();
    let bv = bn_ref.running_var.detach();
    let tgt = det_f32(&[2, 3, 3, 3], 123.0, 0.5, dev);

    let mut gb = GraphBuilder::new();
    let vx = gb.input(x.shape().clone(), x.dtype());
    let vcw = gb.input(cw.shape().clone(), cw.dtype());
    let vcb = gb.input(cb.shape().clone(), cb.dtype());
    let vbw = gb.input(bw.shape().clone(), bw.dtype());
    let vbb = gb.input(bb.shape().clone(), bb.dtype());
    let vbm = gb.input(bm.shape().clone(), bm.dtype());
    let vbv = gb.input(bv.shape().clone(), bv.dtype());
    let vtgt = gb.input(tgt.shape().clone(), tgt.dtype());
    let h1 = gb.conv2d(vx, vcw, Some(vcb), [1, 1], [1, 1], [1, 1], 1)?;
    let h2 = gb.batch_norm2d(
        h1,
        Some(vbw),
        Some(vbb),
        Some(vbm),
        Some(vbv),
        false,
        0.1,
        1e-5,
    )?;
    let h3 = gb.leaky_relu(h2, 0.1)?;
    let h4 = gb.max_pool2d(h3, [2, 2], [2, 2], [0, 0])?;
    let h5 = gb.clamp(h4, Some(-2.0), Some(2.0))?;
    let vloss = gb.mse_loss(h5, vtgt)?;
    let ir = gb.finish(vloss)?;

    let compiled_train = compile_training_graph(ir, vec![0, 1, 2])?;
    let (aot_loss, aot_grads, _) =
        compiled_train.run_step(&[&x, &cw, &cb, &bw, &bb, &bm, &bv, &tgt])?;

    // Eager reference
    let ex = x.detach().clone_tensor()?.with_requires_grad(true);
    let ecw = cw.detach().clone_tensor()?.with_requires_grad(true);
    let ecb = cb.detach().clone_tensor()?.with_requires_grad(true);
    let eh1 = ex.conv2d(&ecw, Some(&ecb), [1, 1], [1, 1], [1, 1], 1)?;
    let eh2 = bn_ref.forward(&eh1)?;
    let eh3 = leaky_relu(&eh2, 0.1)?;
    let (eh4, _) = eh3.max_pool2d([2, 2], [2, 2], [0, 0])?;
    let eh5 = eh4.clamp(Some(-2.0), Some(2.0))?;
    let eager_loss = mse_loss(&eh5, &tgt, LossReduction::Mean)?;
    eager_loss.backward()?;

    assert!((aot_loss.item_f32()? - eager_loss.item_f32()?).abs() < 1e-5);
    assert_close_f32(
        "aot_cnn_grad_x",
        &aot_grads[0].as_ref().expect("gx").to_f32_vec()?,
        &ex.grad().expect("egx").to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "aot_cnn_grad_w",
        &aot_grads[1].as_ref().expect("gw").to_f32_vec()?,
        &ecw.grad().expect("egw").to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "aot_cnn_grad_b",
        &aot_grads[2].as_ref().expect("gb").to_f32_vec()?,
        &ecb.grad().expect("egb").to_f32_vec()?,
        1e-4,
    );

    // 8b. Control-flow & indexing graph: Pad(Reflect) -> Where -> IndexSelect -> Softplus
    let cx = det_f32(&[2, 4], 124.0, 1.0, dev);
    let cother = det_f32(&[2, 6], 125.0, 0.8, dev);
    let ccond = Tensor::from_bool(
        &[
            true, false, true, true, false, true, false, true, false, true, true, false,
        ],
        &[2, 6],
        dev,
    )?;
    let cidx = Tensor::from_i32(&[5, 2, 0, 3], &[4], dev)?;

    let mut gb_cf = GraphBuilder::new();
    let b_x = gb_cf.input(cx.shape().clone(), cx.dtype());
    let b_cond = gb_cf.input(ccond.shape().clone(), ccond.dtype());
    let b_other = gb_cf.input(cother.shape().clone(), cother.dtype());
    let b_idx = gb_cf.input(cidx.shape().clone(), cidx.dtype());
    let bp = gb_cf.pad(b_x, vec![1, 1], IrPadMode::Reflect, 0.0)?;
    let bw_n = gb_cf.where_cond(b_cond, bp, b_other)?;
    let bg = gb_cf.index_select(bw_n, 1, b_idx)?;
    let bout = gb_cf.softplus(bg, 1.0, 20.0)?;
    let cf_compiled = CompiledGraph::compile(gb_cf.finish(bout)?, dev)?;
    let cf_out = cf_compiled.run(&[&cx, &ccond, &cother, &cidx])?;

    let eager_cf = softplus(
        &Tensor::where_cond(
            &ccond,
            &pad_with_mode(&cx, &[1, 1], PadMode::Reflect, 0.0)?,
            &cother,
        )?
        .index_select(1, &cidx)?,
        1.0,
        20.0,
    )?;
    assert_close_f32(
        "compile_where_gather_pad",
        &cf_out.to_f32_vec()?,
        &eager_cf.to_f32_vec()?,
        1e-5,
    );

    // 8c. Symbolic dynamic batch compilation (single compiled graph reused across B=1, 3, 5)
    let w_sym = det_f32(&[4, 3], 126.0, 0.5, dev);
    let mut gb_sym = GraphBuilder::new();
    let vsx = gb_sym.input_sym(
        &[SymDim::Symbolic("B".into()), SymDim::Static(4)],
        Shape::new(&[2, 4]),
        DType::F32,
        dev,
    )?;
    let vsw = gb_sym.input(w_sym.shape().clone(), DType::F32);
    let vmm = gb_sym.matmul(vsx, vsw)?;
    let vact = gb_sym.unary(UnaryOp::Relu, vmm);
    let sym_compiled = CompiledGraph::compile(gb_sym.finish(vact)?, dev)?;
    for batch in [1usize, 3, 5] {
        let bx = det_f32(&[batch, 4], 127.0 + batch as f64, 1.0, dev);
        let y_sym = sym_compiled.run_dynamic(&[&bx, &w_sym])?.remove(0);
        let y_ref = bx.matmul(&w_sym)?.relu()?;
        assert_eq!(y_sym.dims(), &[batch, 3]);
        assert_close_f32(
            "symbolic_batch",
            &y_sym.to_f32_vec()?,
            &y_ref.to_f32_vec()?,
            1e-5,
        );
    }

    Ok(())
}

// ============================================================================
// 9. Group 12: Distributions, Analytical KL & Reparameterized rsample Autograd
// ============================================================================

#[test]
fn med_distributions_kl_and_rsample_autograd() -> FireResult<()> {
    let dev = Device::Cpu;
    let mut rng = Generator::new(42);

    // Normal: log_prob, cdf/icdf roundtrip, rsample autograd, KL
    let loc = Tensor::from_f32(&[0.5, -1.0], &[2], dev)?.with_requires_grad(true);
    let scale = Tensor::from_f32(&[1.2, 0.8], &[2], dev)?.with_requires_grad(true);
    let n1 = Normal::new(loc.clone(), scale.clone())?;
    let rs_n = n1.rsample(&[3], &mut rng)?;
    assert_eq!(rs_n.dims(), &[3, 2]);
    weighted_backward(&rs_n)?;
    assert!(loc.grad().is_some() && scale.grad().is_some());
    let cdf_v = n1.cdf(&Tensor::from_f32(&[0.5, -0.2], &[2], dev)?)?;
    let icdf_v = n1.icdf(&cdf_v)?;
    assert_close_f32("normal_icdf_cdf", &icdf_v.to_f32_vec()?, &[0.5, -0.2], 1e-4);

    // Negative scale must error
    assert!(Normal::new(
        Tensor::from_f32(&[0.0], &[1], dev)?,
        Tensor::from_f32(&[-1.0], &[1], dev)?
    )
    .is_err());

    // Uniform, Exponential, Laplace, Gumbel, Gamma, Beta rsample autograd + KL
    let u = Uniform::new(
        Tensor::from_f32(&[-1.0, 0.0], &[2], dev)?.with_requires_grad(true),
        Tensor::from_f32(&[2.0, 3.0], &[2], dev)?.with_requires_grad(true),
    )?;
    assert_eq!(u.rsample(&[2], &mut rng)?.dims(), &[2, 2]);
    assert!(u.entropy()?.to_f32_vec()?.iter().all(|v| v.is_finite()));

    let e_rate = Tensor::from_f32(&[1.5, 2.0], &[2], dev)?.with_requires_grad(true);
    let exp_d = Exponential::new(e_rate.clone())?;
    weighted_backward(&exp_d.rsample(&[2], &mut rng)?)?;
    assert!(e_rate.grad().is_some());

    let lap_loc = Tensor::from_f32(&[0.2, -0.5], &[2], dev)?.with_requires_grad(true);
    let lap_sc = Tensor::from_f32(&[0.7, 1.1], &[2], dev)?.with_requires_grad(true);
    let lap = Laplace::new(lap_loc.clone(), lap_sc.clone())?;
    weighted_backward(&lap.rsample(&[2], &mut rng)?)?;
    assert!(lap_loc.grad().is_some() && lap_sc.grad().is_some());

    let gum_loc = Tensor::from_f32(&[0.0, 1.0], &[2], dev)?.with_requires_grad(true);
    let gum_sc = Tensor::from_f32(&[1.0, 0.5], &[2], dev)?.with_requires_grad(true);
    let gum = Gumbel::new(gum_loc.clone(), gum_sc.clone())?;
    weighted_backward(&gum.rsample(&[2], &mut rng)?)?;
    assert!(gum_loc.grad().is_some() && gum_sc.grad().is_some());

    let g_conc = Tensor::from_f32(&[2.5, 4.0], &[2], dev)?.with_requires_grad(true);
    let g_rate = Tensor::from_f32(&[1.0, 1.5], &[2], dev)?.with_requires_grad(true);
    let gam = Gamma::new(g_conc.clone(), g_rate.clone())?;
    let gam_s = gam.sample(&[2], &mut rng)?;
    assert_eq!(gam_s.dims(), &[2, 2]);
    weighted_backward(&gam.log_prob(&Tensor::from_f32(&[1.2, 2.3], &[2], dev)?)?)?;
    assert!(g_conc.grad().is_some() && g_rate.grad().is_some());

    let b_c1 = Tensor::from_f32(&[2.0, 3.0], &[2], dev)?.with_requires_grad(true);
    let b_c0 = Tensor::from_f32(&[3.0, 2.0], &[2], dev)?.with_requires_grad(true);
    let beta = Beta::new(b_c1.clone(), b_c0.clone())?;
    let beta_s = beta.sample(&[2], &mut rng)?;
    assert_eq!(beta_s.dims(), &[2, 2]);
    weighted_backward(&beta.log_prob(&Tensor::from_f32(&[0.35, 0.65], &[2], dev)?)?)?;
    assert!(b_c1.grad().is_some() && b_c0.grad().is_some());

    // Categorical, Bernoulli, Dirichlet, MultivariateNormal
    let cat = Categorical::from_logits(Tensor::from_f32(&[0.5, -0.3, 1.2, 0.1], &[4], dev)?)?;
    assert_eq!(cat.sample(&[5], &mut rng)?.dims(), &[5]);
    assert!(cat
        .log_prob(&Tensor::from_i32(&[0, 2], &[2], dev)?)?
        .to_f32_vec()?
        .iter()
        .all(|v| v.is_finite()));

    let bern = Bernoulli::from_logits(Tensor::from_f32(&[0.4, -0.8, 1.1], &[3], dev)?)?;
    assert_eq!(bern.sample(&[2], &mut rng)?.dims(), &[2, 3]);

    let d_conc = Tensor::from_f32(&[1.5, 2.5, 3.0], &[3], dev)?.with_requires_grad(true);
    let dir = Dirichlet::new(d_conc.clone())?;
    let s_dir = dir.sample(&[2], &mut rng)?;
    assert_close_f32(
        "dirichlet_simplex",
        &s_dir.sum_dims(&[-1], false)?.to_f32_vec()?,
        &[1.0, 1.0],
        1e-4,
    );
    weighted_backward(&dir.log_prob(&Tensor::from_f32(&[0.2, 0.3, 0.5], &[3], dev)?)?)?;
    assert!(d_conc.grad().is_some());

    let mvn_loc = Tensor::from_f32(&[0.2, -0.3, 0.5], &[3], dev)?.with_requires_grad(true);
    let mvn_tril = Tensor::from_f32(
        &[1.2, 0.0, 0.0, 0.3, 0.9, 0.0, -0.2, 0.4, 1.1],
        &[3, 3],
        dev,
    )?
    .with_requires_grad(true);
    let mvn = MultivariateNormal::from_scale_tril(mvn_loc.clone(), mvn_tril.clone())?;
    let rs_mvn = mvn.rsample(&[2], &mut rng)?;
    assert_eq!(rs_mvn.dims(), &[2, 3]);
    weighted_backward(&rs_mvn)?;
    assert!(mvn_loc.grad().is_some() && mvn_tril.grad().is_some());

    // Gumbel-Softmax (soft & hard straight-through)
    let gs_logits = det_f32(&[2, 4], 130.0, 1.0, dev).with_requires_grad(true);
    let gs_soft = gumbel_softmax(&gs_logits, 0.5, false, -1, &mut rng)?;
    assert_close_f32(
        "gumbel_soft_sum",
        &gs_soft.sum_dims(&[-1], false)?.to_f32_vec()?,
        &[1.0, 1.0],
        1e-5,
    );
    let noise = det_f32(&[2, 4], 131.0, 0.5, dev);
    let gs_hard = gumbel_softmax_with_noise(&gs_logits, &noise, 0.7, true, -1)?;
    assert_close_f32(
        "gumbel_hard_sum",
        &gs_hard.sum_dims(&[-1], false)?.to_f32_vec()?,
        &[1.0, 1.0],
        1e-5,
    );
    weighted_backward(&gs_hard)?;
    assert!(gs_logits.grad().is_some());

    // Analytical KL: KL(p || p) == 0 and KL(p || q) > 0
    let n_same = kl_divergence(
        &AnyDistribution::Normal(n1.clone()),
        &AnyDistribution::Normal(n1),
    )?;
    assert_close_f32(
        "kl_normal_self_zero",
        &n_same.to_f32_vec()?,
        &[0.0, 0.0],
        1e-5,
    );
    let n2 = Normal::new(
        Tensor::from_f32(&[-0.5, 0.5], &[2], dev)?,
        Tensor::from_f32(&[1.5, 1.2], &[2], dev)?,
    )?;
    let n_diff = kl_divergence(
        &AnyDistribution::Normal(Normal::new(loc.detach(), scale.detach())?),
        &AnyDistribution::Normal(n2),
    )?;
    assert!(n_diff.to_f32_vec()?.iter().all(|&v| v > 0.0));
    let kl_dir_self = kl_divergence(
        &AnyDistribution::Dirichlet(dir.clone()),
        &AnyDistribution::Dirichlet(dir),
    )?;
    assert!(kl_dir_self.item_f32()?.abs() < 1e-5);
    let kl_mvn_self = kl_divergence(
        &AnyDistribution::MultivariateNormal(mvn.clone()),
        &AnyDistribution::MultivariateNormal(mvn),
    )?;
    assert!(kl_mvn_self.item_f32()?.abs() < 1e-5);

    Ok(())
}

// ============================================================================
// 10. Group 13: Complex64/128, Full FFT Suite, Wirtinger Autograd & Fan-Out
// ============================================================================

#[test]
fn med_complex_fft_wirtinger_and_fanout() -> FireResult<()> {
    let dev = Device::Cpu;

    // Complex64 & Complex128 construction, views, arithmetic
    let a_re = det_f32(&[2, 4], 140.0, 1.0, dev);
    let a_im = det_f32(&[2, 4], 141.0, 1.0, dev);
    let b_re = det_f32(&[2, 4], 142.0, 1.0, dev);
    let b_im = det_f32(&[2, 4], 143.0, 1.0, dev);
    let za = complex(&a_re, &a_im)?;
    let zb = complex(&b_re, &b_im)?;
    assert_eq!(za.dtype(), DType::Complex64);
    let rt_za = view_as_complex(&view_as_real(&za)?)?;
    assert_close_f32(
        "complex_view_rt_re",
        &real(&rt_za)?.to_f32_vec()?,
        &a_re.to_f32_vec()?,
        1e-6,
    );
    assert_close_f32(
        "complex_view_rt_im",
        &imag(&rt_za)?.to_f32_vec()?,
        &a_im.to_f32_vec()?,
        1e-6,
    );

    let zp = polar(&complex_abs(&za)?, &angle(&za)?)?;
    assert_close_f32(
        "polar_rt_re",
        &real(&zp)?.to_f32_vec()?,
        &a_re.to_f32_vec()?,
        1e-5,
    );
    assert_close_f32(
        "polar_rt_im",
        &imag(&zp)?.to_f32_vec()?,
        &a_im.to_f32_vec()?,
        1e-5,
    );

    let z_sum = complex_add(&za, &zb)?;
    let z_diff = complex_sub(&z_sum, &zb)?;
    assert_close_f32(
        "complex_add_sub",
        &real(&z_diff)?.to_f32_vec()?,
        &a_re.to_f32_vec()?,
        1e-5,
    );
    let z_prod = complex_mul(&za, &zb)?;
    let z_quot = complex_div(&z_prod, &zb)?;
    assert_close_f32(
        "complex_mul_div",
        &real(&z_quot)?.to_f32_vec()?,
        &a_re.to_f32_vec()?,
        1e-4,
    );
    assert_close_f32(
        "conj_im",
        &imag(&conj(&za)?)?.to_f32_vec()?,
        &a_im.neg()?.to_f32_vec()?,
        1e-6,
    );

    // Complex128 check
    let z128 = Tensor::from_c128(
        &[(1.0, 2.0), (-3.0, 0.5), (0.25, -1.5), (2.0, -0.75)],
        &[4],
        dev,
    )?;
    assert_eq!(z128.dtype(), DType::Complex128);
    let z128_rt = ifft(
        &fft(&z128, None, -1, FftNorm::Ortho)?,
        None,
        -1,
        FftNorm::Ortho,
    )?;
    for (&(ar, ai), &(er, ei)) in z128_rt
        .to_c128_vec()?
        .iter()
        .zip(z128.to_c128_vec()?.iter())
    {
        assert!((ar - er).abs() < 1e-12 && (ai - ei).abs() < 1e-12);
    }

    // FFT / IFFT / RFFT / IRFFT / FFT2 / RFFT2 / IRFFT2 / FFTN / HFFT / IHFFT
    for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
        let rt = ifft(&fft(&za, None, -1, norm)?, None, -1, norm)?;
        assert_close_f32(
            "fft_ifft_rt",
            &real(&rt)?.to_f32_vec()?,
            &a_re.to_f32_vec()?,
            1e-4,
        );
    }
    let rx = det_f32(&[2, 7], 144.0, 1.0, dev);
    let rx_rt = irfft(
        &rfft(&rx, None, -1, FftNorm::Backward)?,
        Some(7),
        -1,
        FftNorm::Backward,
    )?;
    assert_close_f32(
        "rfft_irfft_odd",
        &rx_rt.to_f32_vec()?,
        &rx.to_f32_vec()?,
        1e-4,
    );

    let r2 = det_f32(&[4, 5], 145.0, 1.0, dev);
    let r2_rt = irfft2(
        &rfft2(&r2, None, Some([-2, -1]), FftNorm::Backward)?,
        Some([4, 5]),
        Some([-2, -1]),
        FftNorm::Backward,
    )?;
    assert_close_f32(
        "rfft2_irfft2",
        &r2_rt.to_f32_vec()?,
        &r2.to_f32_vec()?,
        1e-4,
    );
    let c2 = complex(&r2, &det_f32(&[4, 5], 146.0, 1.0, dev))?;
    let c2_rt = ifft2(
        &fft2(&c2, None, Some([-2, -1]), FftNorm::Backward)?,
        None,
        Some([-2, -1]),
        FftNorm::Backward,
    )?;
    assert_close_f32(
        "fft2_ifft2",
        &real(&c2_rt)?.to_f32_vec()?,
        &r2.to_f32_vec()?,
        1e-4,
    );

    let c3 = complex(
        &det_f32(&[2, 3, 4], 147.0, 1.0, dev),
        &det_f32(&[2, 3, 4], 148.0, 1.0, dev),
    )?;
    let c3_rt = ifftn(
        &fftn(&c3, None, None, FftNorm::Ortho)?,
        None,
        None,
        FftNorm::Ortho,
    )?;
    assert_close_f32(
        "fftn_ifftn",
        &real(&c3_rt)?.to_f32_vec()?,
        &real(&c3)?.to_f32_vec()?,
        1e-4,
    );
    let r3 = det_f32(&[2, 3, 4], 149.0, 1.0, dev);
    let r3_rt = irfftn(
        &rfftn(&r3, None, None, FftNorm::Backward)?,
        Some(&[2, 3, 4]),
        None,
        FftNorm::Backward,
    )?;
    assert_close_f32(
        "rfftn_irfftn",
        &r3_rt.to_f32_vec()?,
        &r3.to_f32_vec()?,
        1e-4,
    );

    let h_rt = hfft(
        &ihfft(&rx, None, -1, FftNorm::Backward)?,
        Some(7),
        -1,
        FftNorm::Backward,
    )?;
    assert_close_f32("ihfft_hfft", &h_rt.to_f32_vec()?, &rx.to_f32_vec()?, 1e-4);

    // fftshift / ifftshift / fftfreq / rfftfreq / windows
    let sh = ifftshift(&fftshift(&rx, None)?, None)?;
    assert_close_f32("fftshift_rt", &sh.to_f32_vec()?, &rx.to_f32_vec()?, 1e-6);
    assert_eq!(fftfreq(8, 0.5, DType::F32, dev)?.dims(), &[8]);
    assert_eq!(rfftfreq(8, 0.5, DType::F32, dev)?.dims(), &[5]);
    assert_eq!(hann_window(8, true, DType::F32, dev)?.dims(), &[8]);
    assert_eq!(
        hamming_window(8, true, 0.54, 0.46, DType::F32, dev)?.dims(),
        &[8]
    );
    assert_eq!(blackman_window(8, true, DType::F32, dev)?.dims(), &[8]);
    assert_eq!(bartlett_window(8, true, DType::F32, dev)?.dims(), &[8]);

    // STFT -> ISTFT perfect reconstruction
    let sig = det_f32(&[32], 150.0, 1.0, dev).with_requires_grad(true);
    let win = hann_window(8, true, DType::F32, dev)?;
    let spec = stft(
        &sig,
        8,
        Some(4),
        Some(8),
        Some(&win),
        true,
        StftPadMode::Reflect,
        false,
        None,
        true,
    )?;
    let recon_sig = istft(
        &spec,
        8,
        Some(4),
        Some(8),
        Some(&win),
        true,
        false,
        None,
        Some(32),
    )?;
    assert_close_f32(
        "stft_istft_recon",
        &recon_sig.to_f32_vec()?,
        &sig.to_f32_vec()?,
        1e-4,
    );

    // Wirtinger autograd finite-difference check on FFT
    let z_leaf = Tensor::from_c128(
        &[(0.5, -0.2), (1.1, 0.7), (-0.4, 0.9), (0.3, -0.8)],
        &[4],
        dev,
    )?
    .with_requires_grad(true);
    let z_fft = fft(&z_leaf, None, -1, FftNorm::Backward)?;
    let w_re = Tensor::from_f64(&[0.3, -0.7, 1.2, 0.5], &[4], dev)?;
    let w_im = Tensor::from_f64(&[-0.4, 0.8, -0.2, 0.9], &[4], dev)?;
    let loss_fft = real(&z_fft)?
        .mul(&w_re)?
        .add(&imag(&z_fft)?.mul(&w_im)?)?
        .sum_dims(&[], false)?;
    loss_fft.backward()?;
    let g_fft = z_leaf.grad().expect("fft wirtinger grad").to_c128_vec()?;
    let eps = 1e-6_f64;
    let base_vals = z_leaf.to_c128_vec()?;
    for idx in 0..4 {
        let mut p_re = base_vals.clone();
        let mut m_re = base_vals.clone();
        p_re[idx].0 += eps;
        m_re[idx].0 -= eps;
        let f_pr = {
            let f = fft(
                &Tensor::from_c128(&p_re, &[4], dev)?,
                None,
                -1,
                FftNorm::Backward,
            )?;
            real(&f)?
                .mul(&w_re)?
                .add(&imag(&f)?.mul(&w_im)?)?
                .sum_dims(&[], false)?
                .to_f64_vec()?[0]
        };
        let f_mr = {
            let f = fft(
                &Tensor::from_c128(&m_re, &[4], dev)?,
                None,
                -1,
                FftNorm::Backward,
            )?;
            real(&f)?
                .mul(&w_re)?
                .add(&imag(&f)?.mul(&w_im)?)?
                .sum_dims(&[], false)?
                .to_f64_vec()?[0]
        };
        let num_re = (f_pr - f_mr) / (2.0 * eps);
        assert!(
            (g_fft[idx].0 - num_re).abs() < 1e-5,
            "FFT Wirtinger grad.re[{idx}] mismatch: analytic={} numeric={num_re}",
            g_fft[idx].0
        );
    }

    // Fan-out leaf accumulation on complex tensor: y = z.add(&z) => d(Re(sum(y)))/dz = (2, 0)
    let z_fan = Tensor::from_c64(&[(1.0, -2.0), (0.5, 3.0)], &[2], dev)?.with_requires_grad(true);
    let y_fan = z_fan.add(&z_fan)?;
    let loss_fan = real(&y_fan)?.sum_dims(&[], false)?;
    loss_fan.backward()?;
    let g_fan = z_fan.grad().expect("complex fanout grad").to_c64_vec()?;
    for (i, &(gr, gi)) in g_fan.iter().enumerate() {
        assert!(
            (gr - 2.0).abs() < 1e-5 && gi.abs() < 1e-5,
            "fanout grad[{i}] = ({gr}, {gi})"
        );
    }

    Ok(())
}

// ============================================================================
// 11. Group 14: Sparse COO/CSR SpMM + NestedTensor & Varlen SDPA
// ============================================================================

#[test]
fn med_sparse_nested_and_varlen_sdpa() -> FireResult<()> {
    let dev = Device::Cpu;

    // Sparse COO coalesce (duplicates summed & sorted) + to_dense + sparse_mm_coo
    let idx = Tensor::from_i32(&[1, 0, 1, 2, 2, 1, 2, 0], &[2, 4], dev)?;
    let vals = Tensor::from_f32(&[1.5, -2.0, 0.5, 3.0], &[4], dev)?.with_requires_grad(true);
    let coo = SparseCooTensor::new(idx, vals, Shape::new(&[3, 3]))?.coalesce()?;
    assert_eq!(coo.nnz(), 3);
    let dense = coo.to_dense()?;
    assert_close_f32(
        "coo_dense",
        &dense.to_f32_vec()?,
        &[0.0, -2.0, 0.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0],
        1e-6,
    );
    let mat_b = det_f32(&[3, 2], 160.0, 1.0, dev).with_requires_grad(true);
    let y_coo = sparse_mm_coo(&coo, &mat_b)?;
    let y_ref = dense.matmul(&mat_b)?;
    assert_close_f32("coo_spmm", &y_coo.to_f32_vec()?, &y_ref.to_f32_vec()?, 1e-5);

    // Sparse CSR SpMM + sparse_addmm + differentiable gradient parity vs dense matmul
    let crow = Tensor::from_i32(&[0, 2, 3, 5], &[4], dev)?;
    let col = Tensor::from_i32(&[0, 2, 1, 0, 3], &[5], dev)?;
    let csr_vals =
        Tensor::from_f32(&[1.0, -0.5, 2.0, 0.75, -1.25], &[5], dev)?.with_requires_grad(true);
    let csr = SparseCsrTensor::new(crow, col, csr_vals.clone(), Shape::new(&[3, 4]))?;
    let b_csr = det_f32(&[4, 3], 161.0, 1.0, dev).with_requires_grad(true);
    let spmm_out = sparse_mm_csr(&csr, &b_csr)?;
    let dense_csr = csr.to_dense()?;
    let b_ref = b_csr.detach().clone_tensor()?.with_requires_grad(true);
    let ref_out = dense_csr.matmul(&b_ref)?;
    assert_close_f32(
        "csr_spmm_fwd",
        &spmm_out.to_f32_vec()?,
        &ref_out.to_f32_vec()?,
        1e-5,
    );
    weighted_backward(&spmm_out)?;
    weighted_backward(&ref_out)?;
    assert_close_f32(
        "csr_spmm_grad_b",
        &b_csr.grad().expect("gb").to_f32_vec()?,
        &b_ref.grad().expect("gb_ref").to_f32_vec()?,
        1e-4,
    );
    assert!(csr_vals.grad().is_some());

    // sparse_addmm: beta * input + alpha * (csr @ B)
    let bias_m = det_f32(&[3, 3], 162.0, 0.5, dev);
    let addmm_out = sparse_addmm(&bias_m, &csr, &b_csr.detach(), 0.5, 1.5)?;
    let addmm_ref = scale_t(&bias_m, 0.5)?.add(&scale_t(&ref_out.detach(), 1.5)?)?;
    assert_close_f32(
        "sparse_addmm",
        &addmm_out.to_f32_vec()?,
        &addmm_ref.to_f32_vec()?,
        1e-5,
    );

    // NestedTensor + to_padded_tensor + varlen SDPA (both layouts)
    let s0 = det_f32(&[2, 3], 163.0, 1.0, dev);
    let s1 = det_f32(&[4, 3], 164.0, 1.0, dev);
    let nt = nested_tensor(&[s0, s1])?;
    assert_eq!(nt.lengths(), &[2, 4]);
    let padded = nt.to_padded_tensor(-1.0, None)?;
    assert_eq!(padded.dims(), &[2, 4, 3]);

    // Varlen SDPA (HeadSeqDim [H, T_i, D] & SeqHeadDim [T_i, H, D])
    let q_seqs = vec![
        det_f32(&[2, 3, 4], 165.0, 0.5, dev).with_requires_grad(true),
        det_f32(&[2, 5, 4], 166.0, 0.5, dev).with_requires_grad(true),
    ];
    let k_seqs = vec![
        det_f32(&[2, 3, 4], 167.0, 0.5, dev),
        det_f32(&[2, 5, 4], 168.0, 0.5, dev),
    ];
    let v_seqs = vec![
        det_f32(&[2, 3, 4], 169.0, 0.5, dev),
        det_f32(&[2, 5, 4], 170.0, 0.5, dev),
    ];
    let v_outs = varlen_sdpa_seqs_with_layout(
        &q_seqs,
        &k_seqs,
        &v_seqs,
        true,
        None,
        false,
        VarlenAttentionLayout::HeadSeqDim,
    )?;
    for i in 0..2 {
        let ref_sdpa = q_seqs[i]
            .unsqueeze(0)?
            .sdpa(&k_seqs[i].unsqueeze(0)?, &v_seqs[i].unsqueeze(0)?, true)?
            .squeeze_dim(0)?;
        assert_close_f32(
            "varlen_sdpa",
            &v_outs[i].to_f32_vec()?,
            &ref_sdpa.to_f32_vec()?,
            1e-5,
        );
    }
    let loss_v = v_outs[0]
        .sum_dims(&[], false)?
        .add(&v_outs[1].sum_dims(&[], false)?)?;
    loss_v.backward()?;
    assert!(q_seqs[0].grad().is_some() && q_seqs[1].grad().is_some());

    // NestedTensor SDPA helper (`[T_i, H, D]`)
    let nq = nested_tensor(&[
        det_f32(&[3, 2, 4], 171.0, 0.5, dev),
        det_f32(&[4, 2, 4], 172.0, 0.5, dev),
    ])?;
    let nk = nested_tensor(&[
        det_f32(&[3, 2, 4], 173.0, 0.5, dev),
        det_f32(&[4, 2, 4], 174.0, 0.5, dev),
    ])?;
    let nv = nested_tensor(&[
        det_f32(&[3, 2, 4], 175.0, 0.5, dev),
        det_f32(&[4, 2, 4], 176.0, 0.5, dev),
    ])?;
    let n_sdpa = nested_scaled_dot_product_attention(&nq, &nk, &nv, false, None, false)?;
    assert_eq!(n_sdpa.lengths(), &[3, 4]);
    let seq_outs = varlen_sdpa_seqs(
        &nq.unbind()?,
        &nk.unbind()?,
        &nv.unbind()?,
        false,
        None,
        false,
    )?;
    assert_eq!(seq_outs.len(), 2);

    Ok(())
}

// ============================================================================
// 12. Group 14: Profiler, ExportedProgram Bundle Roundtrip & ONNX (MLP + CNN)
// ============================================================================

#[test]
fn med_profiler_export_and_onnx_mlp_cnn() -> FireResult<()> {
    let dev = Device::Cpu;

    // 12a. Profiler + Chrome Trace JSON
    let mut prof = ProfileSession::start(
        ProfilerConfig::new()
            .with_record_shapes(true)
            .with_profile_memory(true)
            .with_stack(true),
    )?;
    let _out = {
        let _outer = record_function("outer_step");
        let _inner = record_function_with_shapes("inner_matmul", vec![vec![2, 4], vec![4, 3]]);
        det_f32(&[2, 4], 180.0, 1.0, dev).matmul(&det_f32(&[4, 3], 181.0, 1.0, dev))?
    };
    prof.stop();
    assert!(!prof.events().is_empty());
    assert!(!prof.key_averages().is_empty());
    assert!(prof.format_table().contains("outer_step"));
    let trace_json = prof.export_chrome_trace_json()?;
    let parsed: serde_json::Value =
        serde_json::from_str(&trace_json).expect("valid chrome trace json");
    let events = parsed
        .get("traceEvents")
        .and_then(|v| v.as_array())
        .expect("traceEvents array");
    assert!(events
        .iter()
        .any(|e| e.get("name").and_then(|n| n.as_str()) == Some("outer_step")));

    // 12b. ExportedProgram MLP + dynamic batch constraint + bundle save/load + ONNX
    let x_ex = det_f32(&[2, 4], 182.0, 1.0, dev);
    let x_dyn = det_f32(&[5, 4], 183.0, 1.0, dev);
    let x_oob = det_f32(&[9, 4], 184.0, 1.0, dev);
    let w1 = det_f32(&[6, 4], 185.0, 0.4, dev);
    let b1 = det_f32(&[6], 186.0, 0.1, dev);
    let w2 = det_f32(&[3, 6], 187.0, 0.4, dev);
    let b2 = det_f32(&[3], 188.0, 0.1, dev);

    let mut gb = GraphBuilder::new();
    let vx = gb.input(x_ex.shape().clone(), DType::F32);
    let vw1 = gb.input(w1.shape().clone(), DType::F32);
    let vb1 = gb.input(b1.shape().clone(), DType::F32);
    let vw2 = gb.input(w2.shape().clone(), DType::F32);
    let vb2 = gb.input(b2.shape().clone(), DType::F32);
    let vw1_t = gb.transpose(vw1, 0, 1)?;
    let mm1 = gb.matmul(vx, vw1_t)?;
    let h1 = gb.binary(BinaryOp::Add, mm1, vb1)?;
    let hr = gb.unary(UnaryOp::Relu, h1);
    let vw2_t = gb.transpose(vw2, 0, 1)?;
    let mm2 = gb.matmul(hr, vw2_t)?;
    let out_id = gb.binary(BinaryOp::Add, mm2, vb2)?;
    let mlp_ir = gb.finish(out_id)?;

    let prog = ExportedProgram::export_program(
        mlp_ir,
        vec![
            ("w1".into(), w1),
            ("b1".into(), b1),
            ("w2".into(), w2),
            ("b2".into(), b2),
        ],
        vec![TensorSpec {
            name: "x".into(),
            shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(4)],
            dtype: DType::F32,
        }],
        vec![DimConstraint {
            input_index: 0,
            dim: 0,
            name: "B".into(),
            min: 1,
            max: 8,
        }],
    )?;

    let y_dyn = prog.run(std::slice::from_ref(&x_dyn))?.remove(0);
    assert_eq!(y_dyn.dims(), &[5, 3]);
    assert!(prog.run(&[x_oob]).is_err());

    // Bundle save/load roundtrip
    let tmp_dir = unique_temp_dir("export_bundle");
    prog.save_bundle(&tmp_dir)?;
    let loaded = ExportedProgram::load_bundle(&tmp_dir)?;
    let y_loaded = loaded.run(&[x_dyn])?.remove(0);
    assert_close_f32(
        "export_bundle_rt",
        &y_loaded.to_f32_vec()?,
        &y_dyn.to_f32_vec()?,
        1e-6,
    );
    let _ = fs::remove_dir_all(&tmp_dir);

    // MLP ONNX export & inspect
    let mlp_onnx = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET)?;
    let mlp_sum = inspect_onnx_bytes(&mlp_onnx)?;
    assert_eq!(mlp_sum.ir_version, ONNX_IR_VERSION);
    assert_eq!(mlp_sum.opset_version, DEFAULT_ONNX_OPSET);
    assert_eq!(mlp_sum.num_initializers, 4);
    assert!(mlp_sum
        .op_types
        .iter()
        .any(|op| op == "MatMul" || op == "Gemm"));
    assert!(mlp_sum.op_types.iter().any(|op| op == "Relu"));

    // 12c. Expanded CNN ONNX graph: Conv2d -> BatchNorm2d -> LeakyReLU -> MaxPool2d
    let cx = det_f32(&[2, 2, 6, 6], 190.0, 0.8, dev);
    let cx_dyn = det_f32(&[3, 2, 6, 6], 191.0, 0.8, dev);
    let conv_mod = Conv2d::new(2, 3, [3, 3], [1, 1], [1, 1], [1, 1], 1, true, 192, dev)?;
    let mut bn_mod = BatchNorm2d::new(3, 1e-5, 0.1, dev)?;
    bn_mod.eval();
    let cw = conv_mod.weight.detach();
    let cb = conv_mod.bias.as_ref().expect("conv bias").detach();
    let bw = bn_mod.weight.detach();
    let bb = bn_mod.bias.detach();
    let bm = bn_mod.running_mean.detach();
    let bv = bn_mod.running_var.detach();

    let mut gb_cnn = GraphBuilder::new();
    let ix = gb_cnn.input(cx.shape().clone(), DType::F32);
    let icw = gb_cnn.input(cw.shape().clone(), DType::F32);
    let icb = gb_cnn.input(cb.shape().clone(), DType::F32);
    let ibw = gb_cnn.input(bw.shape().clone(), DType::F32);
    let ibb = gb_cnn.input(bb.shape().clone(), DType::F32);
    let ibm = gb_cnn.input(bm.shape().clone(), DType::F32);
    let ibv = gb_cnn.input(bv.shape().clone(), DType::F32);
    let c1 = gb_cnn.conv2d(ix, icw, Some(icb), [1, 1], [1, 1], [1, 1], 1)?;
    let c2 = gb_cnn.batch_norm2d(
        c1,
        Some(ibw),
        Some(ibb),
        Some(ibm),
        Some(ibv),
        false,
        0.1,
        1e-5,
    )?;
    let c3 = gb_cnn.leaky_relu(c2, 0.1)?;
    let c4 = gb_cnn.max_pool2d(c3, [2, 2], [2, 2], [0, 0])?;
    let cnn_ir = gb_cnn.finish(c4)?;

    let cnn_prog = ExportedProgram::export_program(
        cnn_ir,
        vec![
            ("conv.w".into(), cw),
            ("conv.b".into(), cb),
            ("bn.w".into(), bw),
            ("bn.b".into(), bb),
            ("bn.mean".into(), bm),
            ("bn.var".into(), bv),
        ],
        vec![TensorSpec {
            name: "image".into(),
            shape: vec![
                SymDim::Symbolic("N".into()),
                SymDim::Static(2),
                SymDim::Static(6),
                SymDim::Static(6),
            ],
            dtype: DType::F32,
        }],
        vec![DimConstraint {
            input_index: 0,
            dim: 0,
            name: "N".into(),
            min: 1,
            max: 16,
        }],
    )?;

    let y_cnn_prog = cnn_prog.run(std::slice::from_ref(&cx_dyn))?.remove(0);
    let (y_cnn_eager, _) = leaky_relu(&bn_mod.forward(&conv_mod.forward(&cx_dyn)?)?, 0.1)?
        .max_pool2d([2, 2], [2, 2], [0, 0])?;
    assert_close_f32(
        "cnn_export_vs_eager",
        &y_cnn_prog.to_f32_vec()?,
        &y_cnn_eager.to_f32_vec()?,
        1e-5,
    );

    let cnn_onnx = export_onnx_bytes(&cnn_prog, DEFAULT_ONNX_OPSET)?;
    let cnn_sum = inspect_onnx_bytes(&cnn_onnx)?;
    assert_eq!(cnn_sum.ir_version, ONNX_IR_VERSION);
    assert_eq!(cnn_sum.opset_version, DEFAULT_ONNX_OPSET);
    assert_eq!(cnn_sum.num_initializers, 6);
    assert!(
        cnn_sum.op_types.iter().any(|op| op == "Conv"),
        "missing Conv: {:?}",
        cnn_sum.op_types
    );
    assert!(
        cnn_sum.op_types.iter().any(|op| op == "BatchNormalization"),
        "missing BatchNormalization: {:?}",
        cnn_sum.op_types
    );
    assert!(
        cnn_sum.op_types.iter().any(|op| op == "LeakyRelu"),
        "missing LeakyRelu: {:?}",
        cnn_sum.op_types
    );
    assert!(
        cnn_sum.op_types.iter().any(|op| op == "MaxPool"),
        "missing MaxPool: {:?}",
        cnn_sum.op_types
    );

    Ok(())
}
