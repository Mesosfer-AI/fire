#![forbid(unsafe_code)]
//! Wave 13 (`longtail_async_moe`, Groups 31–34) comprehensive end-to-end Rust CPU and live
//! OpenCL iGPU PyTorch 2.14.1 parity integration test suite.
//!
//! Covers:
//! - **Group 31:** All 17 `DType`s (`I16`/`U16`/`U32`/`U64`), `is_signed`, `iinfo`,
//!   `DType::promote(I8, U8) == I16`, full 17×17 `.to_dtype()` roundtrips (incl. 64-bit `U64`
//!   precision), `.short()`, `I16` arithmetic/unary/compare/reduce/bitwise/scan/sort/indexing,
//!   and Safetensors `"I16"`/`"U16"`/`"U32"`/`"U64"` roundtrip.
//! - **Group 32:** `kron`, `ger`, `msort`, `renorm`/`renorm_`, `hardshrink`, `matrix_sqrth`
//!   (PSD with negative eigenvalue clamped to 0, `Complex64`/`Complex128` Hermitian, plus
//!   `gradcheck` & `gradgradcheck`), `retain_grad()`/`retains_grad()` (incl. cycle-free drop
//!   under `backward(create_graph=true)`), `register_post_accumulate_grad_hook`, `Tensor::unfold`,
//!   `unflatten`, `sum_to_size`, `split_with_sizes`, `narrow_copy`, `expand_copy`, `is_same_size`,
//!   `isreal`, all 6 view mutators (`squeeze_`..`swapdims_`), and all extended value `*_` mutators.
//! - **Group 33:** `DistributedSampler`, `WeightedRandomSampler`, `fire_distributed` `InProc` &
//!   `Tcp` multi-thread collectives (`all_to_all`, `all_to_all_single` incl. 0-row split, `gather`,
//!   `scatter`, `new_group` isolated subgroup `all_reduce`, deadlock-free `batch_isend_irecv`
//!   bidirectional & ring exchange), `grouped_mm` & `scaled_grouped_mm` (all 4 modes, `gradcheck`,
//!   and `gradgradcheck`), `LinearCrossEntropyLoss`, `max_pool2d_ext`, `AdaptiveLogSoftmaxWithLoss`,
//!   `FeatureAlphaDropout`, and `Embedding::with_max_norm`.
//! - **Group 34 + Live OpenCL iGPU Zero-Fallback Gate (`cpu_fallback_ops == 0`):**
//!   `pin_memory()` / `is_pinned()` / `to_device_async(..., true)` roundtrip and live OpenCL iGPU
//!   native parity gate (`wave13_igpu_zero_fallback_gate`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use fire::backend::{
    execution_stats, igpu_is_available, run_sort_igpu, CrossEntropyOpts, ReductionMode,
    StorageBuffer, TensorView,
};
use fire::data::{DistributedSampler, Sampler, WeightedRandomSampler};
use fire::distributed::{
    all_reduce, all_to_all, all_to_all_single, batch_isend_irecv, gather, new_group, scatter,
    DistBackend, DistReduceOp, P2POp, ProcessGroup,
};
use fire::nn::{
    feature_alpha_dropout_with_gen, load_safetensors, save_safetensors, AdaptiveLogSoftmaxWithLoss,
    Embedding, FeatureAlphaDropout, Hardshrink, LinearCrossEntropyLoss,
};
use fire::tensor::ops::comp_scan_bitwise::{
    bitwise_and, bitwise_left_shift, bitwise_not, bitwise_or, bitwise_right_shift, bitwise_xor,
};
use fire::tensor::ops::complex_fft::{complex, imag, real};
use fire::tensor::ops::linalg_full::kron;

fn adjoint(x: &Tensor) -> FireResult<Tensor> {
    x.conj()?.transpose(-2, -1)
}
use fire::tensor::{
    ger, gradcheck, gradgradcheck, grouped_mm, hardshrink, matrix_sqrth, msort, renorm,
    scaled_grouped_mm, GradcheckConfig, GradgradcheckConfig, Tensor,
};
use fire::types::{iinfo, DType, Device, FireError, FireResult, Generator, IInfo, Shape, Strides};

/// Serializes live iGPU telemetry assertions inside this test binary so parallel test threads
/// never perturb `cpu_fallback_ops` or `igpu_ops` deltas.
static TELEMETRY_LOCK: Mutex<()> = Mutex::new(());

fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        got.len(),
        expected.len()
    );
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            g.is_finite() && (g - e).abs() <= tol,
            "{label}[{i}]: got {g}, expected {e}, diff={} (tol={tol})",
            (g - e).abs()
        );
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
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            g.is_finite() && (g - e).abs() <= tol,
            "{label}[{i}]: got {g:.12}, expected {e:.12}, diff={:.12e} (tol={tol:.3e})",
            (g - e).abs()
        );
    }
}

fn deterministic_weights_f32(dims: &[usize], device: Device) -> FireResult<Tensor> {
    let numel: usize = dims.iter().copied().product();
    let vals: Vec<f32> = (0..numel)
        .map(|i| (((i + 1) as f64) * 0.37 + 91.0 * 1.13).sin() as f32)
        .collect();
    Tensor::from_f32(&vals, dims, device)
}

fn weighted_loss_f32(out: &Tensor) -> FireResult<Tensor> {
    if out.rank() == 0 {
        return Ok(out.clone());
    }
    let w = deterministic_weights_f32(out.dims(), out.device())?;
    out.mul(&w)?.sum_dims(&[], false)
}

fn make_tensor_for_dtype(dtype: DType, device: Device) -> FireResult<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_f32(&[0.0, 1.0, 5.0], &[3], device),
        DType::F64 => Tensor::from_f64(&[0.0, 1.0, 5.0], &[3], device),
        DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => {
            Tensor::from_f32(&[0.0, 1.0, 5.0], &[3], device)?.to_dtype(dtype)
        }
        DType::I8 => Tensor::from_i8(&[0, 1, 5], &[3], device),
        DType::U8 => Tensor::from_bytes(&[0u8, 1, 5], &[3], DType::U8, device),
        DType::I16 => Tensor::from_i16(&[0, 1, 5], &[3], device),
        DType::U16 => Tensor::from_u16(&[0, 1, 5], &[3], device),
        DType::I32 => Tensor::from_i32(&[0, 1, 5], &[3], device),
        DType::U32 => Tensor::from_u32(&[0, 1, 5], &[3], device),
        DType::I64 => Tensor::from_i64(&[0, 1, 5], &[3], device),
        DType::U64 => Tensor::from_u64(&[0, 1, 5], &[3], device),
        DType::Bool => Tensor::from_bool(&[false, true, true], &[3], device),
        DType::Complex64 => complex(
            &Tensor::from_f32(&[0.0, 1.0, 5.0], &[3], device)?,
            &Tensor::from_f32(&[0.0, 0.0, 0.0], &[3], device)?,
        ),
        DType::Complex128 => complex(
            &Tensor::from_f64(&[0.0, 1.0, 5.0], &[3], device)?,
            &Tensor::from_f64(&[0.0, 0.0, 0.0], &[3], device)?,
        ),
    }
}

fn read_real_as_f64(t: &Tensor) -> FireResult<Vec<f64>> {
    if t.dtype().is_complex() {
        real(t)?.to_f64_vec()
    } else if t.dtype() == DType::Bool {
        Ok(t.to_bool_vec()?
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect())
    } else if t.dtype() == DType::U64 {
        Ok(t.to_u64_vec()?.into_iter().map(|v| v as f64).collect())
    } else if t.dtype().is_integer() {
        Ok(t.to_dtype(DType::I64)?
            .to_i64_vec()?
            .into_iter()
            .map(|v| v as f64)
            .collect())
    } else {
        t.to_f64_vec()
    }
}

fn read_c64_bytes(bytes: &[u8]) -> Vec<(f32, f32)> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| {
            (
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
            )
        })
        .collect()
}

// ============================================================================
// Group 31: 17 DTypes, `iinfo`, Promotion, 17×17 Casts, `I16` Ops, Safetensors
// ============================================================================

#[test]
fn group31_seventeen_dtypes_iinfo_promotion_casts_i16_ops_and_safetensors() -> FireResult<()> {
    // 1. All 17 DTypes metadata & discriminants
    assert_eq!(DType::ALL.len(), 17);
    assert!(DType::ALL.contains(&DType::I16));
    assert!(DType::ALL.contains(&DType::U16));
    assert!(DType::ALL.contains(&DType::U32));
    assert!(DType::ALL.contains(&DType::U64));
    for (idx, &dt) in DType::ALL.iter().enumerate() {
        assert_eq!(dt.to_u8() as usize, idx);
        assert_eq!(DType::from_u8(dt.to_u8()), Some(dt));
    }
    assert_eq!(DType::I16.byte_size(), 2);
    assert_eq!(DType::U16.byte_size(), 2);
    assert_eq!(DType::U32.byte_size(), 4);
    assert_eq!(DType::U64.byte_size(), 8);

    // is_signed
    assert!(DType::I16.is_signed());
    assert!(DType::I8.is_signed());
    assert!(DType::I32.is_signed());
    assert!(DType::I64.is_signed());
    assert!(DType::F32.is_signed());
    assert!(DType::Complex64.is_signed());
    assert!(!DType::U8.is_signed());
    assert!(!DType::U16.is_signed());
    assert!(!DType::U32.is_signed());
    assert!(!DType::U64.is_signed());
    assert!(!DType::Bool.is_signed());

    // 2. iinfo exact limits (especially U64::MAX == 18446744073709551615)
    assert_eq!(
        iinfo(DType::I16)?,
        IInfo {
            bits: 16,
            min: i16::MIN as i128,
            max: i16::MAX as i128,
        }
    );
    assert_eq!(
        iinfo(DType::U16)?,
        IInfo {
            bits: 16,
            min: 0,
            max: u16::MAX as i128,
        }
    );
    assert_eq!(
        iinfo(DType::U32)?,
        IInfo {
            bits: 32,
            min: 0,
            max: u32::MAX as i128,
        }
    );
    let u64_info = iinfo(DType::U64)?;
    assert_eq!(u64_info.bits, 64);
    assert_eq!(u64_info.min, 0);
    assert_eq!(u64_info.max, 18_446_744_073_709_551_615_i128);

    // 3. Promotion matrix
    assert_eq!(DType::promote(DType::I8, DType::U8), DType::I16);
    assert_eq!(DType::promote(DType::U8, DType::I8), DType::I16);
    assert_eq!(DType::promote(DType::I16, DType::U16), DType::I32);
    assert_eq!(DType::promote(DType::I32, DType::U32), DType::I64);
    assert_eq!(DType::promote(DType::U64, DType::U32), DType::U64);
    assert_eq!(DType::promote(DType::U64, DType::I32), DType::I64);

    // 4. Full 17×17 `.to_dtype()` roundtrip matrix
    for &src_dt in &DType::ALL {
        let src = make_tensor_for_dtype(src_dt, Device::Cpu)?;
        for &dst_dt in &DType::ALL {
            let cast = src.to_dtype(dst_dt)?;
            assert_eq!(cast.dtype(), dst_dt);
            assert_eq!(cast.dims(), &[3]);
            let got = read_real_as_f64(&cast)?;
            let expected = if src_dt == DType::Bool || dst_dt == DType::Bool {
                [0.0, 1.0, 1.0]
            } else {
                [0.0, 1.0, 5.0]
            };
            assert_close_f64(&format!("cast {src_dt}->{dst_dt}"), &got, &expected, 1e-6);
        }
    }

    // Exact 64-bit U64 precision preservation across integer casts
    let high_u64 = (1u64 << 63) + 987_654_321u64;
    let t_u64 = Tensor::from_u64(&[0, high_u64, u64::MAX], &[3], Device::Cpu)?;
    assert_eq!(t_u64.to_u64_vec()?, vec![0, high_u64, u64::MAX]);
    let roundtrip_u64 = t_u64.to_dtype(DType::I64)?.to_dtype(DType::U64)?;
    assert_eq!(roundtrip_u64.to_u64_vec()?, vec![0, high_u64, u64::MAX]);
    assert_eq!(
        t_u64.to_dtype(DType::Bool)?.to_bool_vec()?,
        vec![false, true, true]
    );

    // 5. `.short()`
    let sh = Tensor::from_f32(&[-12.0, 0.0, 42.0], &[3], Device::Cpu)?.short()?;
    assert_eq!(sh.dtype(), DType::I16);
    assert_eq!(sh.to_i16_vec()?, vec![-12, 0, 42]);

    // 6. `I16` arithmetic, unary, compare, reduce, bitwise, scan, sort, indexing
    let a = Tensor::from_i16(&[-6, 4, 0, -11, 8, 2], &[2, 3], Device::Cpu)?;
    let b = Tensor::from_i16(&[10, 2, 3, -1, 5, -4], &[2, 3], Device::Cpu)?;
    let shifts = Tensor::from_i16(&[1, 2, 1, 0, 1, 0], &[2, 3], Device::Cpu)?;

    assert_eq!(a.add(&b)?.to_i16_vec()?, vec![4, 6, 3, -12, 13, -2]);
    assert_eq!(a.sub(&b)?.to_i16_vec()?, vec![-16, 2, -3, -10, 3, 6]);
    assert_eq!(a.mul(&b)?.to_i16_vec()?, vec![-60, 8, 0, 11, 40, -8]);
    assert_eq!(a.maximum(&b)?.to_i16_vec()?, vec![10, 4, 3, -1, 8, 2]);
    assert_eq!(a.minimum(&b)?.to_i16_vec()?, vec![-6, 2, 0, -11, 5, -4]);

    assert_eq!(a.neg()?.to_i16_vec()?, vec![6, -4, 0, 11, -8, -2]);
    assert_eq!(a.abs()?.to_i16_vec()?, vec![6, 4, 0, 11, 8, 2]);
    assert_eq!(a.sign()?.to_i16_vec()?, vec![-1, 1, 0, -1, 1, 1]);

    assert_eq!(
        a.lt_tensor(&b)?.to_bool_vec()?,
        vec![true, false, true, true, false, false]
    );
    assert_eq!(
        a.eq_tensor(&a)?.to_bool_vec()?,
        vec![true, true, true, true, true, true]
    );
    assert_eq!(
        a.gt_tensor(&b)?.to_bool_vec()?,
        vec![false, true, false, false, true, true]
    );

    assert_eq!(a.sum_dim(1, false)?.to_i16_vec()?, vec![-2, -1]);
    assert_eq!(a.max_dim(1, false)?.to_i16_vec()?, vec![4, 8]);
    assert_eq!(a.argmax_dim(1, false)?.to_i32_vec()?, vec![1, 1]);

    assert_eq!(
        bitwise_and(&a, &b)?.to_i16_vec()?,
        vec![-6 & 10, 4 & 2, 0, -11, 8 & 5, 2 & -4]
    );
    assert_eq!(
        bitwise_or(&a, &b)?.to_i16_vec()?,
        vec![-6 | 10, 4 | 2, 3, -11 | -1, 8 | 5, 2 | -4]
    );
    assert_eq!(
        bitwise_xor(&a, &b)?.to_i16_vec()?,
        vec![-6 ^ 10, 4 ^ 2, 3, -11 ^ -1, 8 ^ 5, 2 ^ -4]
    );
    assert_eq!(
        bitwise_not(&b)?.to_i16_vec()?,
        vec![!10i16, !2, !3, !-1, !5, !-4]
    );
    assert_eq!(
        bitwise_left_shift(&b, &shifts)?.to_i16_vec()?,
        vec![10 << 1, 2 << 2, 3 << 1, -1, 5 << 1, -4]
    );
    assert_eq!(
        bitwise_right_shift(&a, &shifts)?.to_i16_vec()?,
        vec![-6 >> 1, 4 >> 2, 0 >> 1, -11, 8 >> 1, 2]
    );

    assert_eq!(a.cumsum(1)?.to_i16_vec()?, vec![-6, -2, -2, -11, -3, -1]);
    assert_eq!(b.cumprod(1)?.to_i16_vec()?, vec![10, 20, 60, -1, -5, 20]);

    let (sorted_vals, sorted_idx) = a.sort(1, false)?;
    assert_eq!(sorted_vals.to_i16_vec()?, vec![-6, 0, 4, -11, 2, 8]);
    assert_eq!(sorted_idx.to_i32_vec()?, vec![0, 2, 1, 0, 2, 1]);

    let sel_idx = Tensor::from_i32(&[2, 0], &[2], Device::Cpu)?;
    assert_eq!(
        a.index_select(1, &sel_idx)?.to_i16_vec()?,
        vec![0, -6, 2, -11]
    );
    let g_idx = Tensor::from_i32(&[1, 0, 2, 1], &[2, 2], Device::Cpu)?;
    assert_eq!(a.gather(1, &g_idx)?.to_i16_vec()?, vec![4, -6, 2, 8]);
    let mask = a.gt_tensor(&b)?;
    assert_eq!(
        Tensor::where_cond(&mask, &a, &b)?.to_i16_vec()?,
        vec![10, 4, 3, -1, 8, 2]
    );

    // 7. Safetensors `"I16"` / `"U16"` / `"U32"` / `"U64"` save + load roundtrip
    let path = std::env::temp_dir().join(format!(
        "fire_wave13_safetensors_{}.safetensors",
        std::process::id()
    ));
    let st_i16 = Tensor::from_i16(&[i16::MIN, -1, 0, i16::MAX], &[2, 2], Device::Cpu)?;
    let st_u16 = Tensor::from_u16(&[0, 1234, u16::MAX], &[3], Device::Cpu)?;
    let st_u32 = Tensor::from_u32(&[0, 100_000, u32::MAX], &[3], Device::Cpu)?;
    let st_u64 = Tensor::from_u64(&[0, high_u64, u64::MAX], &[3], Device::Cpu)?;

    save_safetensors(
        &path,
        &[
            ("w_i16", &st_i16),
            ("w_u16", &st_u16),
            ("w_u32", &st_u32),
            ("w_u64", &st_u64),
        ],
    )?;
    let raw = std::fs::read(&path).expect("read safetensors file");
    let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let header_str = std::str::from_utf8(&raw[8..8 + header_len]).expect("utf8 header");
    assert!(header_str.contains("\"I16\""));
    assert!(header_str.contains("\"U16\""));
    assert!(header_str.contains("\"U32\""));
    assert!(header_str.contains("\"U64\""));

    let loaded = load_safetensors(&path, Device::Cpu)?;
    let _ = std::fs::remove_file(&path);
    assert_eq!(loaded["w_i16"].dtype(), DType::I16);
    assert_eq!(
        loaded["w_i16"].to_i16_vec()?,
        vec![i16::MIN, -1, 0, i16::MAX]
    );
    assert_eq!(loaded["w_u16"].dtype(), DType::U16);
    assert_eq!(loaded["w_u16"].to_u16_vec()?, vec![0, 1234, u16::MAX]);
    assert_eq!(loaded["w_u32"].dtype(), DType::U32);
    assert_eq!(loaded["w_u32"].to_u32_vec()?, vec![0, 100_000, u32::MAX]);
    assert_eq!(loaded["w_u64"].dtype(), DType::U64);
    assert_eq!(loaded["w_u64"].to_u64_vec()?, vec![0, high_u64, u64::MAX]);

    Ok(())
}

// ============================================================================
// Group 32: Longtail Ops, `matrix_sqrth`, Hooks, `retain_grad`, Views & In-Place
// ============================================================================

#[test]
fn group32_kron_ger_msort_renorm_hardshrink_and_gradchecks() -> FireResult<()> {
    let gc_cfg = GradcheckConfig::default();
    let ggc_cfg = GradgradcheckConfig::default();

    // 1. kron (real, I16, Complex64 + gradcheck + gradgradcheck)
    {
        let a_f = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let b_f = Tensor::from_f64(&[0.5, -1.0, 2.0], &[3], Device::Cpu)?;
        let k_pad = kron(&a_f, &b_f)?;
        assert_eq!(k_pad.dims(), &[2, 6]);
        assert_close_f64(
            "kron left-pad",
            &k_pad.to_f64_vec()?,
            &[
                0.5, -1.0, 2.0, 1.0, -2.0, 4.0, 1.5, -3.0, 6.0, 2.0, -4.0, 8.0,
            ],
            1e-12,
        );

        let a_i8 = Tensor::from_i8(&[-2, 3], &[2], Device::Cpu)?;
        let b_u8 = Tensor::from_bytes(&[4u8, 5], &[2], DType::U8, Device::Cpu)?;
        let k_i16 = kron(&a_i8, &b_u8)?;
        assert_eq!(k_i16.dtype(), DType::I16);
        assert_eq!(k_i16.to_i16_vec()?, vec![-8, -10, 12, 15]);

        let ac = complex(
            &Tensor::from_f32(&[1.0, 0.0], &[2], Device::Cpu)?,
            &Tensor::from_f32(&[2.0, -1.0], &[2], Device::Cpu)?,
        )?;
        let bc = complex(
            &Tensor::from_f32(&[3.0, 1.0], &[2], Device::Cpu)?,
            &Tensor::from_f32(&[-1.0, 2.0], &[2], Device::Cpu)?,
        )?;
        let kc = kron(&ac, &bc)?;
        assert_eq!(kc.dtype(), DType::Complex64);
        assert_close_f32(
            "kron c64 re",
            &real(&kc)?.to_f32_vec()?,
            &[5.0, -3.0, -1.0, 2.0],
            1e-5,
        );
        assert_close_f32(
            "kron c64 im",
            &imag(&kc)?.to_f32_vec()?,
            &[5.0, 4.0, -3.0, -1.0],
            1e-5,
        );

        let ka = Tensor::from_f64(&[0.7, -1.2, 0.4, 1.5], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let kb = Tensor::from_f64(&[-0.5, 0.8, 1.1, -0.3], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|xs| kron(&xs[0], &xs[1]), &[&ka, &kb], gc_cfg)?;
        gradgradcheck(
            |xs| Ok(vec![kron(&xs[0], &xs[1])?]),
            &[ka, kb],
            None,
            ggc_cfg,
        )?;
    }

    // 2. ger (+ 2D error + gradcheck)
    {
        let v1 = Tensor::from_f64(&[1.5, -2.0, 0.5], &[3], Device::Cpu)?.with_requires_grad(true);
        let v2 = Tensor::from_f64(&[2.0, -1.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let out = ger(&v1, &v2)?;
        assert_eq!(out.dims(), &[3, 2]);
        assert_close_f64(
            "ger",
            &out.to_f64_vec()?,
            &[3.0, -1.5, -4.0, 2.0, 1.0, -0.5],
            1e-12,
        );

        let mat2d = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?;
        assert!(matches!(
            ger(&mat2d, &v2),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ger(&v1, &mat2d),
            Err(FireError::InvalidArgument(_))
        ));

        gradcheck(|xs| ger(&xs[0], &xs[1]), &[&v1, &v2], gc_cfg)?;
    }

    // 3. msort (+ gradcheck)
    {
        let x = Tensor::from_f64(&[3.1, -0.5, 1.2, 2.4, -1.8, 0.9], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let y = msort(&x)?;
        assert_close_f64(
            "msort",
            &y.to_f64_vec()?,
            &[-1.8, -0.5, 1.2, 0.9, 3.1, 2.4],
            1e-12,
        );
        gradcheck(|xs| msort(&xs[0]), &[&x], gc_cfg)?;
    }

    // 4. renorm & renorm_ (`p = 1, 2, 3, inf` + gradcheck + gradgradcheck)
    {
        let x = Tensor::from_f64(&[3.0, 4.0, 0.5, 0.2, -0.3, 0.1], &[2, 3], Device::Cpu)?;
        for &p in &[1.0, 2.0, 3.0, f64::INFINITY] {
            let maxnorm = 2.0;
            let r = renorm(&x, p, 0, maxnorm)?;
            let r_ip = x.clone_tensor()?;
            let v_before = r_ip.storage_version();
            r_ip.renorm_(p, 0, maxnorm)?;
            assert_eq!(r_ip.storage_version(), v_before + 1);
            assert_close_f64(
                &format!("renorm_ p={p}"),
                &r_ip.to_f64_vec()?,
                &r.to_f64_vec()?,
                1e-12,
            );

            let rv = r.to_f64_vec()?;
            // Row 1 has norm < 2.0 for all p >= 1, so it must stay unchanged.
            assert_close_f64(
                &format!("renorm unchanged row p={p}"),
                &rv[3..6],
                &[0.2, -0.3, 0.1],
                1e-12,
            );
            // Row 0 has norm > 2.0 and must be scaled by maxnorm / (norm + 1e-7).
            let norm0 = if p == f64::INFINITY {
                4.0_f64
            } else {
                (3.0_f64.powf(p) + 4.0_f64.powf(p) + 0.5_f64.powf(p)).powf(1.0 / p)
            };
            let s0 = maxnorm / (norm0 + 1e-7);
            assert_close_f64(
                &format!("renorm scaled row p={p}"),
                &rv[0..3],
                &[3.0 * s0, 4.0 * s0, 0.5 * s0],
                1e-10,
            );
        }

        let xg = Tensor::from_f64(&[2.4, -1.8, 1.3, 0.25, -0.35, 0.15], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        for &p in &[1.0, 2.0, 3.0] {
            gradcheck(|xs| renorm(&xs[0], p, 0, 1.5), &[&xg], gc_cfg)?;
            gradgradcheck(
                |xs| Ok(vec![renorm(&xs[0], p, 0, 1.5)?]),
                std::slice::from_ref(&xg),
                None,
                ggc_cfg,
            )?;
        }
    }

    // 5. hardshrink (+ gradcheck + gradgradcheck)
    {
        let hs_x = Tensor::from_f64(&[-1.2, -0.5, -0.2, 0.0, 0.5, 1.4], &[6], Device::Cpu)?;
        let hs_y = hardshrink(&hs_x, 0.5)?;
        assert_close_f64(
            "hardshrink",
            &hs_y.to_f64_vec()?,
            &[-1.2, 0.0, 0.0, 0.0, 0.0, 1.4],
            1e-12,
        );

        let hs_mod = Hardshrink::new(0.5)?;
        assert_close_f64(
            "Hardshrink module",
            &hs_mod.forward(&hs_x)?.to_f64_vec()?,
            &[-1.2, 0.0, 0.0, 0.0, 0.0, 1.4],
            1e-12,
        );

        let xg = Tensor::from_f64(&[-1.3, -0.2, 0.15, 0.95], &[4], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|xs| hardshrink(&xs[0], 0.5), &[&xg], gc_cfg)?;
        gradgradcheck(
            |xs| Ok(vec![hardshrink(&xs[0], 0.5)?]),
            &[xg],
            None,
            ggc_cfg,
        )?;
    }

    Ok(())
}

#[test]
fn group32_matrix_sqrth_psd_complex_and_higher_order_gradcheck() -> FireResult<()> {
    // 1. Symmetric PSD with negative eigenvalue clamped to 0:
    //    Q = orthogonal rotation in (0, 1) plane, D = diag(-2, 0, 4, 9) => sqrt_clamped = diag(0, 0, 2, 3)
    let c = (0.6_f64).cos();
    let s = (0.6_f64).sin();
    let q = Tensor::from_f64(
        &[
            c, -s, 0.0, 0.0, //
            s, c, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ],
        &[4, 4],
        Device::Cpu,
    )?;
    let d_neg = Tensor::from_f64(
        &[
            -2.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 4.0, 0.0, //
            0.0, 0.0, 0.0, 9.0,
        ],
        &[4, 4],
        Device::Cpu,
    )?;
    let d_sqrt_expected = Tensor::from_f64(
        &[
            0.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 2.0, 0.0, //
            0.0, 0.0, 0.0, 3.0,
        ],
        &[4, 4],
        Device::Cpu,
    )?;
    let a_indef = q.matmul(&d_neg)?.matmul(&q.t()?)?;
    let s_psd = matrix_sqrth(&a_indef)?;
    let expected_s = q.matmul(&d_sqrt_expected)?.matmul(&q.t()?)?;
    assert_close_f64(
        "matrix_sqrth PSD clamp",
        &s_psd.to_f64_vec()?,
        &expected_s.to_f64_vec()?,
        1e-10,
    );

    // 2. Complex64 & Complex128 Hermitian positive definite A = B @ B^H + I
    {
        let b_re = Tensor::from_f32(&[1.2, -0.4, 0.5, 0.8], &[2, 2], Device::Cpu)?;
        let b_im = Tensor::from_f32(&[0.3, 0.7, -0.6, 0.2], &[2, 2], Device::Cpu)?;
        let b64 = complex(&b_re, &b_im)?;
        let eye64 = complex(
            &Tensor::eye(2, None, DType::F32, Device::Cpu)?,
            &Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?,
        )?;
        let a64 = b64.matmul(&adjoint(&b64)?)?.add(&eye64)?;
        let s64 = matrix_sqrth(&a64)?;
        let sq64 = s64.matmul(&s64)?;
        assert_close_f32(
            "c64 sqrth^2 re",
            &real(&sq64)?.to_f32_vec()?,
            &real(&a64)?.to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "c64 sqrth^2 im",
            &imag(&sq64)?.to_f32_vec()?,
            &imag(&a64)?.to_f32_vec()?,
            1e-4,
        );
        let s64_h = adjoint(&s64)?;
        assert_close_f32(
            "c64 hermitian re",
            &real(&s64)?.to_f32_vec()?,
            &real(&s64_h)?.to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "c64 hermitian im",
            &imag(&s64)?.to_f32_vec()?,
            &imag(&s64_h)?.to_f32_vec()?,
            1e-4,
        );

        let b128 = complex(
            &Tensor::from_f64(&[1.2, -0.4, 0.5, 0.8], &[2, 2], Device::Cpu)?,
            &Tensor::from_f64(&[0.3, 0.7, -0.6, 0.2], &[2, 2], Device::Cpu)?,
        )?;
        let eye128 = complex(
            &Tensor::eye(2, None, DType::F64, Device::Cpu)?,
            &Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?,
        )?;
        let a128 = b128.matmul(&adjoint(&b128)?)?.add(&eye128)?;
        let s128 = matrix_sqrth(&a128)?;
        let sq128 = s128.matmul(&s128)?;
        assert_close_f64(
            "c128 sqrth^2 re",
            &real(&sq128)?.to_f64_vec()?,
            &real(&a128)?.to_f64_vec()?,
            1e-10,
        );
        assert_close_f64(
            "c128 sqrth^2 im",
            &imag(&sq128)?.to_f64_vec()?,
            &imag(&a128)?.to_f64_vec()?,
            1e-10,
        );
    }

    // 3. F64 SPD gradcheck & gradgradcheck
    let a_spd = Tensor::from_f64(
        &[
            4.0, 0.6, -0.3, //
            0.6, 3.0, 0.5, //
            -0.3, 0.5, 2.5,
        ],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let gc_cfg = GradcheckConfig {
        eps: 1e-6,
        atol: 1e-5,
        rtol: 1e-3,
    };
    let ggc_cfg = GradgradcheckConfig {
        eps: 1e-6,
        atol: 1e-4,
        rtol: 1e-3,
    };
    gradcheck(|xs| matrix_sqrth(&xs[0]), &[&a_spd], gc_cfg)?;
    gradgradcheck(
        |xs| Ok(vec![matrix_sqrth(&xs[0])?]),
        &[a_spd],
        None,
        ggc_cfg,
    )?;

    Ok(())
}

#[test]
fn group32_retain_grad_cycle_free_drop_and_post_accumulate_grad_hook() -> FireResult<()> {
    // 1. retain_grad() on non-leaf, leaf no-op, error on requires_grad=false
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let two = Tensor::full(&[3], 2.0, Device::Cpu)?;
    let y = x.mul(&two)?;
    assert!(!y.is_leaf());
    assert!(!y.retains_grad());
    y.retain_grad()?;
    assert!(y.retains_grad());

    // Leaf retain_grad() is a no-op and retains_grad() remains false.
    x.retain_grad()?;
    assert!(!x.retains_grad());

    // Non-grad tensor rejects retain_grad().
    let no_g = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
    assert!(matches!(
        no_g.retain_grad(),
        Err(FireError::InvalidArgument(_))
    ));

    let z = y.mul(&y)?.sum_dims(&[], false)?;
    z.backward()?;
    // dz/dy = 2*y = [4, 8, 12]; dz/dx = 4*y = [8, 16, 24]
    assert_close_f32(
        "retained y.grad",
        &y.grad().expect("y grad").to_f32_vec()?,
        &[4.0, 8.0, 12.0],
        1e-5,
    );
    assert_close_f32(
        "leaf x.grad",
        &x.grad().expect("x grad").to_f32_vec()?,
        &[8.0, 16.0, 24.0],
        1e-5,
    );

    // 2. Cycle-free drop test under `backward_with_options(None, true, true)` (`create_graph = true`)
    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let inner_dropped = Arc::new(AtomicBool::new(false));
    {
        let flag = DropFlag(Arc::clone(&inner_dropped));
        let lx = Tensor::from_f32(&[1.5, -2.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let ly = lx.mul(&lx)?;
        ly.retain_grad()?;
        let _h = ly.register_hook(move |_g| {
            let _keep = &flag;
            Ok(None)
        })?;
        let lz = ly.mul(&ly)?.sum_dims(&[], false)?;
        lz.backward_with_options(None, true, true)?;

        let yg = ly.grad().expect("retained grad under create_graph=true");
        assert!(
            yg.requires_grad(),
            "retained grad must carry graph when create_graph=true"
        );
        assert_close_f32(
            "retained create_graph grad",
            &yg.to_f32_vec()?,
            &[4.5, 12.5],
            1e-5,
        );
        assert!(lx.grad().expect("leaf grad").requires_grad());
    }
    assert!(
        inner_dropped.load(Ordering::SeqCst),
        "TensorInner of retained non-leaf must drop cleanly with zero Arc cycles under create_graph=true"
    );

    // 3. register_post_accumulate_grad_hook: fires after accumulation, removable, rejects non-leaf
    let leaf = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let non_leaf = leaf.mul(&leaf)?;
    assert!(matches!(
        non_leaf.register_post_accumulate_grad_hook(Arc::new(|_| Ok(()))),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        no_g.register_post_accumulate_grad_hook(Arc::new(|_| Ok(()))),
        Err(FireError::InvalidArgument(_))
    ));

    let calls = Arc::new(AtomicUsize::new(0));
    let observed = Arc::new(Mutex::new(Vec::<Vec<f32>>::new()));
    let calls_c = Arc::clone(&calls);
    let observed_c = Arc::clone(&observed);
    let handle = leaf.register_post_accumulate_grad_hook(Arc::new(move |p| {
        calls_c.fetch_add(1, Ordering::SeqCst);
        let gv = p
            .grad()
            .expect("grad must be accumulated before hook fires")
            .to_f32_vec()?;
        observed_c.lock().unwrap().push(gv);
        Ok(())
    }))?;

    // Pass 1: d(sum(leaf^2))/d(leaf) = [4, 6]
    leaf.mul(&leaf)?.sum_dims(&[], false)?.backward()?;
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    // Pass 2 without zero_grad: accumulated grad becomes [8, 12]
    leaf.mul(&leaf)?.sum_dims(&[], false)?.backward()?;
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    {
        let obs = observed.lock().unwrap();
        assert_close_f32("post hook pass 1", &obs[0], &[4.0, 6.0], 1e-5);
        assert_close_f32("post hook pass 2", &obs[1], &[8.0, 12.0], 1e-5);
    }

    // Remove handle: subsequent backward must not fire the hook.
    handle.remove();
    leaf.mul(&leaf)?.sum_dims(&[], false)?.backward()?;
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    Ok(())
}

#[test]
fn group32_unfold_shape_utilities_view_mutators_and_extended_inplace_ops() -> FireResult<()> {
    let gc_cfg = GradcheckConfig::default();
    let ggc_cfg = GradgradcheckConfig::default();

    // 1. Tensor::unfold (overlapping windows + gradcheck + gradgradcheck)
    {
        let x = Tensor::from_f64(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            &[2, 5],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let u = x.unfold(1, 3, 1)?;
        assert!(u.is_view());
        assert_eq!(u.storage_id(), x.storage_id());
        assert_eq!(u.dims(), &[2, 3, 3]);
        assert_close_f64(
            "unfold overlapping",
            &u.to_f64_vec()?,
            &[
                1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, //
                6.0, 7.0, 8.0, 7.0, 8.0, 9.0, 8.0, 9.0, 10.0,
            ],
            1e-12,
        );
        gradcheck(|xs| xs[0].unfold(1, 3, 1), &[&x], gc_cfg)?;
        gradgradcheck(|xs| Ok(vec![xs[0].unfold(1, 3, 1)?]), &[x], None, ggc_cfg)?;
    }

    // 2. unflatten, sum_to_size, split_with_sizes, narrow_copy, expand_copy, is_same_size, isreal
    {
        let base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6], Device::Cpu)?;
        let uf = base.unflatten(0, &[2, -1])?;
        assert_eq!(uf.dims(), &[2, 3]);

        let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let s = m.sum_to_size(&[1, 3])?;
        assert_eq!(s.dims(), &[1, 3]);
        assert_close_f32("sum_to_size", &s.to_f32_vec()?, &[5.0, 7.0, 9.0], 1e-6);

        let parts = base.split_with_sizes(&[1, 0, 2, 3], 0)?;
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0].dims(), &[1]);
        assert_eq!(parts[1].dims(), &[0]);
        assert_eq!(parts[2].dims(), &[2]);
        assert_eq!(parts[3].to_f32_vec()?, vec![4.0, 5.0, 6.0]);

        let nc = base.narrow_copy(0, 2, 3)?;
        assert_ne!(nc.storage_id(), base.storage_id());
        assert_eq!(nc.to_f32_vec()?, vec![3.0, 4.0, 5.0]);

        let row = Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu)?;
        let ec = row.expand_copy(&[3, 2])?;
        assert!(ec.is_contiguous());
        assert_ne!(ec.storage_id(), row.storage_id());
        assert_eq!(ec.to_f32_vec()?, vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);

        let other_dt = Tensor::zeros(&[2, 3], DType::I16, Device::Cpu)?;
        assert!(m.is_same_size(&other_dt));
        assert!(!m.is_same_size(&base));

        assert_eq!(base.isreal()?.to_bool_vec()?, vec![true; 6]);
        let c = complex(
            &Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?,
            &Tensor::from_f32(&[0.0, 0.5, -0.0], &[3], Device::Cpu)?,
        )?;
        assert_eq!(c.isreal()?.to_bool_vec()?, vec![true, false, true]);
    }

    // 3. All 6 view mutators (`squeeze_`, `unsqueeze_`, `transpose_`, `t_`, `swapaxes_`, `swapdims_`)
    {
        let mut t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 2, 3], Device::Cpu)?;
        let mut ver = t.storage_version();
        t.squeeze_(Some(0))?;
        assert_eq!(t.dims(), &[2, 3]);
        assert_eq!(t.storage_version(), ver + 1);
        ver = t.storage_version();

        t.t_()?;
        assert_eq!(t.dims(), &[3, 2]);
        assert_eq!(t.storage_version(), ver + 1);
        ver = t.storage_version();

        t.unsqueeze_(0)?;
        assert_eq!(t.dims(), &[1, 3, 2]);
        assert_eq!(t.storage_version(), ver + 1);
        ver = t.storage_version();

        t.transpose_(1, 2)?;
        assert_eq!(t.dims(), &[1, 2, 3]);
        assert_eq!(t.storage_version(), ver + 1);
        ver = t.storage_version();

        t.swapaxes_(0, 2)?;
        assert_eq!(t.dims(), &[3, 2, 1]);
        assert_eq!(t.storage_version(), ver + 1);
        ver = t.storage_version();

        t.swapdims_(0, 1)?;
        assert_eq!(t.dims(), &[2, 3, 1]);
        assert_eq!(t.storage_version(), ver + 1);

        // Leaf with requires_grad=true must reject all 6 view mutators under grad mode.
        let mut leaf =
            Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        assert!(matches!(
            leaf.squeeze_(Some(0)),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            leaf.unsqueeze_(0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            leaf.transpose_(0, 1),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(leaf.t_(), Err(FireError::InvalidArgument(_))));
        assert!(matches!(
            leaf.swapaxes_(0, 1),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            leaf.swapdims_(0, 1),
            Err(FireError::InvalidArgument(_))
        ));
    }

    // 4. All extended value `*_` mutators
    {
        // tril_, triu_, cumsum_, cumprod_, nan_to_num_
        let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        m.tril_(0)?;
        assert_close_f32("tril_", &m.to_f32_vec()?, &[1.0, 0.0, 3.0, 4.0], 1e-6);

        let m2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        m2.triu_(0)?;
        assert_close_f32("triu_", &m2.to_f32_vec()?, &[1.0, 2.0, 0.0, 4.0], 1e-6);

        let cs = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        cs.cumsum_(1)?;
        assert_close_f32("cumsum_", &cs.to_f32_vec()?, &[1.0, 3.0, 3.0, 7.0], 1e-6);

        let cp = Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], &[2, 2], Device::Cpu)?;
        cp.cumprod_(1)?;
        assert_close_f32("cumprod_", &cp.to_f32_vec()?, &[2.0, 6.0, 4.0, 20.0], 1e-6);

        let nn = Tensor::from_f32(
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.5],
            &[4],
            Device::Cpu,
        )?;
        nn.nan_to_num_(Some(-1.0), Some(99.0), Some(-99.0))?;
        assert_close_f32(
            "nan_to_num_",
            &nn.to_f32_vec()?,
            &[-1.0, 99.0, -99.0, 2.5],
            1e-6,
        );

        // masked_scatter_, scatter_reduce_, index_reduce_
        let ms = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
        let mask = Tensor::from_bool(&[false, true, false, true], &[4], Device::Cpu)?;
        let src = Tensor::from_f32(&[10.0, 20.0], &[2], Device::Cpu)?;
        ms.masked_scatter_(&mask, &src)?;
        assert_close_f32(
            "masked_scatter_",
            &ms.to_f32_vec()?,
            &[1.0, 10.0, 3.0, 20.0],
            1e-6,
        );

        let sr = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        let sr_idx = Tensor::from_i32(&[0, 2, 0], &[3], Device::Cpu)?;
        let sr_src = Tensor::from_f32(&[4.0, 5.0, 6.0], &[3], Device::Cpu)?;
        sr.scatter_reduce_(0, &sr_idx, &sr_src, "sum", true)?;
        assert_close_f32(
            "scatter_reduce_",
            &sr.to_f32_vec()?,
            &[11.0, 2.0, 8.0],
            1e-6,
        );

        let ir = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let ir_idx = Tensor::from_i32(&[0, 0], &[2], Device::Cpu)?;
        let ir_src = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu)?;
        ir.index_reduce_(0, &ir_idx, &ir_src, "sum", true)?;
        assert_close_f32(
            "index_reduce_",
            &ir.to_f32_vec()?,
            &[13.0, 16.0, 3.0, 4.0],
            1e-6,
        );

        // bitwise_*_ (tensor & scalar)
        let bw = Tensor::from_i32(&[0b1100, 0b1010], &[2], Device::Cpu)?;
        let bw_rhs = Tensor::from_i32(&[0b1010, 0b1100], &[2], Device::Cpu)?;
        bw.bitwise_and_(&bw_rhs)?;
        assert_eq!(bw.to_i32_vec()?, vec![0b1000, 0b1000]);
        bw.bitwise_or_(&bw_rhs)?;
        assert_eq!(bw.to_i32_vec()?, vec![0b1010, 0b1100]);
        bw.bitwise_xor_(&bw_rhs)?;
        assert_eq!(bw.to_i32_vec()?, vec![0, 0]);
        bw.bitwise_or_scalar_(0b0011)?;
        assert_eq!(bw.to_i32_vec()?, vec![3, 3]);
        bw.bitwise_left_shift_scalar_(2)?;
        assert_eq!(bw.to_i32_vec()?, vec![12, 12]);
        bw.bitwise_right_shift_scalar_(1)?;
        assert_eq!(bw.to_i32_vec()?, vec![6, 6]);
        bw.bitwise_and_scalar_(0b0100)?;
        assert_eq!(bw.to_i32_vec()?, vec![4, 4]);
        bw.bitwise_xor_scalar_(0b0101)?;
        assert_eq!(bw.to_i32_vec()?, vec![1, 1]);
        let sh_t = Tensor::from_i32(&[2, 3], &[2], Device::Cpu)?;
        bw.bitwise_left_shift_(&sh_t)?;
        assert_eq!(bw.to_i32_vec()?, vec![4, 8]);
        bw.bitwise_right_shift_(&sh_t)?;
        assert_eq!(bw.to_i32_vec()?, vec![1, 1]);
        bw.bitwise_not_()?;
        assert_eq!(bw.to_i32_vec()?, vec![!1i32, !1i32]);

        // eq_..ge_ (tensor & scalar) and logical_*_
        let rhs_c = Tensor::from_f32(&[2.0, 2.0, 2.0], &[3], Device::Cpu)?;
        let c1 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        c1.eq_(&rhs_c)?;
        assert_close_f32("eq_", &c1.to_f32_vec()?, &[0.0, 1.0, 0.0], 1e-6);
        let c2 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        c2.ne_(&rhs_c)?;
        assert_close_f32("ne_", &c2.to_f32_vec()?, &[1.0, 0.0, 1.0], 1e-6);
        let c3 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        c3.lt_(&rhs_c)?;
        assert_close_f32("lt_", &c3.to_f32_vec()?, &[1.0, 0.0, 0.0], 1e-6);
        let c4 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        c4.le_(&rhs_c)?;
        assert_close_f32("le_", &c4.to_f32_vec()?, &[1.0, 1.0, 0.0], 1e-6);
        let c5 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        c5.gt_(&rhs_c)?;
        assert_close_f32("gt_", &c5.to_f32_vec()?, &[0.0, 0.0, 1.0], 1e-6);
        let c6 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        c6.ge_(&rhs_c)?;
        assert_close_f32("ge_", &c6.to_f32_vec()?, &[0.0, 1.0, 1.0], 1e-6);

        let cs1 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        cs1.eq_scalar_(2.0)?;
        assert_close_f32("eq_scalar_", &cs1.to_f32_vec()?, &[0.0, 1.0, 0.0], 1e-6);
        cs1.ne_scalar_(0.0)?;
        assert_close_f32("ne_scalar_", &cs1.to_f32_vec()?, &[0.0, 1.0, 0.0], 1e-6);
        cs1.lt_scalar_(1.0)?;
        assert_close_f32("lt_scalar_", &cs1.to_f32_vec()?, &[1.0, 0.0, 1.0], 1e-6);
        cs1.le_scalar_(0.0)?;
        assert_close_f32("le_scalar_", &cs1.to_f32_vec()?, &[0.0, 1.0, 0.0], 1e-6);
        cs1.gt_scalar_(0.0)?;
        assert_close_f32("gt_scalar_", &cs1.to_f32_vec()?, &[0.0, 1.0, 0.0], 1e-6);
        cs1.ge_scalar_(1.0)?;
        assert_close_f32("ge_scalar_", &cs1.to_f32_vec()?, &[0.0, 1.0, 0.0], 1e-6);

        let lb = Tensor::from_bool(&[true, false, true], &[3], Device::Cpu)?;
        let lb2 = Tensor::from_bool(&[true, true, false], &[3], Device::Cpu)?;
        lb.logical_and_(&lb2)?;
        assert_eq!(lb.to_bool_vec()?, vec![true, false, false]);
        lb.logical_or_(&lb2)?;
        assert_eq!(lb.to_bool_vec()?, vec![true, true, false]);
        lb.logical_xor_(&lb2)?;
        assert_eq!(lb.to_bool_vec()?, vec![false, false, false]);
        lb.logical_not_()?;
        assert_eq!(lb.to_bool_vec()?, vec![true, true, true]);

        // Float & special in-place mutators: atan2_, fmod_, remainder_, copysign_, nextafter_,
        // hypot_, ldexp_, logit_, i0_, erfinv_, digamma_, lgamma_, polygamma_, xlogy_
        let f_y = Tensor::from_f64(&[1.0, -1.0], &[2], Device::Cpu)?;
        let f_x = Tensor::from_f64(&[1.0, 1.0], &[2], Device::Cpu)?;
        f_y.atan2_(&f_x)?;
        assert_close_f64(
            "atan2_",
            &f_y.to_f64_vec()?,
            &[std::f64::consts::FRAC_PI_4, -std::f64::consts::FRAC_PI_4],
            1e-12,
        );

        let fm = Tensor::from_f64(&[7.5, -7.5], &[2], Device::Cpu)?;
        fm.fmod_(&Tensor::from_f64(&[2.0, 2.0], &[2], Device::Cpu)?)?;
        assert_close_f64("fmod_", &fm.to_f64_vec()?, &[1.5, -1.5], 1e-12);
        fm.fmod_scalar_(1.0)?;
        assert_close_f64("fmod_scalar_", &fm.to_f64_vec()?, &[0.5, -0.5], 1e-12);

        let rem = Tensor::from_f64(&[7.5, -7.5], &[2], Device::Cpu)?;
        rem.remainder_(&Tensor::from_f64(&[2.0, 2.0], &[2], Device::Cpu)?)?;
        assert_close_f64("remainder_", &rem.to_f64_vec()?, &[1.5, 0.5], 1e-12);
        rem.remainder_scalar_(1.0)?;
        assert_close_f64("remainder_scalar_", &rem.to_f64_vec()?, &[0.5, 0.5], 1e-12);

        let csgn = Tensor::from_f64(&[3.0, -4.0], &[2], Device::Cpu)?;
        csgn.copysign_(&Tensor::from_f64(&[-1.0, 2.0], &[2], Device::Cpu)?)?;
        assert_close_f64("copysign_", &csgn.to_f64_vec()?, &[-3.0, 4.0], 1e-12);

        let na = Tensor::from_f64(&[1.0, 1.0], &[2], Device::Cpu)?;
        na.nextafter_(&Tensor::from_f64(&[2.0, 0.0], &[2], Device::Cpu)?)?;
        assert!(na.to_f64_vec()?[0] > 1.0 && na.to_f64_vec()?[1] < 1.0);

        let hyp = Tensor::from_f64(&[3.0, 5.0], &[2], Device::Cpu)?;
        hyp.hypot_(&Tensor::from_f64(&[4.0, 12.0], &[2], Device::Cpu)?)?;
        assert_close_f64("hypot_", &hyp.to_f64_vec()?, &[5.0, 13.0], 1e-12);

        let ldx = Tensor::from_f64(&[1.5, -2.0], &[2], Device::Cpu)?;
        ldx.ldexp_(&Tensor::from_i32(&[3, 2], &[2], Device::Cpu)?)?;
        assert_close_f64("ldexp_", &ldx.to_f64_vec()?, &[12.0, -8.0], 1e-12);

        let lg = Tensor::from_f64(&[0.5, 0.25], &[2], Device::Cpu)?;
        lg.logit_(None)?;
        assert_close_f64("logit_", &lg.to_f64_vec()?, &[0.0, -(3.0_f64).ln()], 1e-12);

        let i0t = Tensor::from_f64(&[0.0], &[1], Device::Cpu)?;
        i0t.i0_()?;
        assert_close_f64("i0_", &i0t.to_f64_vec()?, &[1.0], 1e-12);

        let ei = Tensor::from_f64(&[0.0, 0.5], &[2], Device::Cpu)?;
        ei.erfinv_()?;
        assert_close_f64(
            "erfinv_",
            &ei.to_f64_vec()?,
            &[0.0, 0.476_936_276_204_469_9],
            1e-10,
        );

        let dg = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?;
        dg.digamma_()?;
        assert_close_f64(
            "digamma_",
            &dg.to_f64_vec()?,
            &[-std::f64::consts::EULER_GAMMA],
            1e-6,
        );

        let lgm = Tensor::from_f64(&[3.0, 4.0], &[2], Device::Cpu)?;
        lgm.lgamma_()?;
        assert_close_f64(
            "lgamma_",
            &lgm.to_f64_vec()?,
            &[(2.0_f64).ln(), (6.0_f64).ln()],
            1e-10,
        );

        let pg = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?;
        pg.polygamma_(1)?;
        assert_close_f64(
            "polygamma_",
            &pg.to_f64_vec()?,
            &[std::f64::consts::PI * std::f64::consts::PI / 6.0],
            1e-6,
        );

        let xl = Tensor::from_f64(&[0.0, 2.0], &[2], Device::Cpu)?;
        xl.xlogy_(&Tensor::from_f64(
            &[0.0, std::f64::consts::E],
            &[2],
            Device::Cpu,
        )?)?;
        assert_close_f64("xlogy_", &xl.to_f64_vec()?, &[0.0, 2.0], 1e-12);

        // BLAS in-place mutators: addmm_, baddbmm_, addmv_, addbmm_, addr_
        let m_acc = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let m1 = Tensor::from_f64(&[1.0, 0.0, 0.0, 2.0], &[2, 2], Device::Cpu)?;
        let m2 = Tensor::from_f64(&[3.0, 1.0, 2.0, 4.0], &[2, 2], Device::Cpu)?;
        m_acc.addmm_(&m1, &m2, 2.0, 0.5)?;
        assert_close_f64(
            "addmm_",
            &m_acc.to_f64_vec()?,
            &[3.5, 4.5, 8.0, 12.0],
            1e-12,
        );

        let b_acc = Tensor::ones(&[2, 2, 2], DType::F64, Device::Cpu)?;
        let b1 = Tensor::from_f64(
            &[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0],
            &[2, 2, 2],
            Device::Cpu,
        )?;
        let b2 = Tensor::from_f64(
            &[2.0, 3.0, 4.0, 5.0, 1.0, 2.0, 3.0, 4.0],
            &[2, 2, 2],
            Device::Cpu,
        )?;
        b_acc.baddbmm_(&b1, &b2, 1.0, 1.0)?;
        assert_close_f64(
            "baddbmm_",
            &b_acc.to_f64_vec()?,
            &[3.0, 4.0, 5.0, 6.0, 3.0, 5.0, 7.0, 9.0],
            1e-12,
        );

        let v_acc = Tensor::from_f64(&[1.0, -1.0], &[2], Device::Cpu)?;
        let mv_v = Tensor::from_f64(&[2.0, 3.0], &[2], Device::Cpu)?;
        v_acc.addmv_(&m1, &mv_v, 1.0, 2.0)?;
        assert_close_f64("addmv_", &v_acc.to_f64_vec()?, &[5.0, 11.0], 1e-12);

        let ab_acc = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?;
        ab_acc.addbmm_(&b1, &b2, 0.0, 1.0)?;
        assert_close_f64(
            "addbmm_",
            &ab_acc.to_f64_vec()?,
            &[4.0, 7.0, 10.0, 13.0],
            1e-12,
        );

        let r_acc = Tensor::ones(&[2, 2], DType::F64, Device::Cpu)?;
        r_acc.addr_(
            &Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?,
            &Tensor::from_f64(&[3.0, 4.0], &[2], Device::Cpu)?,
            1.0,
            0.5,
        )?;
        assert_close_f64("addr_", &r_acc.to_f64_vec()?, &[2.5, 3.0, 4.0, 5.0], 1e-12);
    }

    Ok(())
}

// ============================================================================
// Group 33: Samplers, MoE Distributed Collectives, Grouped GEMM, NN Layers
// ============================================================================

#[test]
fn group33_distributed_and_weighted_random_samplers() -> FireResult<()> {
    // 1. DistributedSampler: drop_last=false (padding) vs drop_last=true, epoch=0 vs epoch=1
    assert!(matches!(
        DistributedSampler::new(10, 0, 0, true, 42, false),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        DistributedSampler::new(10, 3, 3, true, 42, false),
        Err(FireError::InvalidArgument(_))
    ));

    let mut s0 = DistributedSampler::new(10, 3, 0, true, 77, false)?;
    let mut s1 = DistributedSampler::new(10, 3, 1, true, 77, false)?;
    let mut s2 = DistributedSampler::new(10, 3, 2, true, 77, false)?;
    assert_eq!(s0.total_size(), 12);
    assert_eq!(s0.num_samples(), 4);
    assert_eq!(s0.len(), 4);

    let e0_r0 = s0.indices();
    let e0_r1 = s1.indices();
    let e0_r2 = s2.indices();
    assert_eq!(e0_r0.len(), 4);
    assert_eq!(e0_r1.len(), 4);
    assert_eq!(e0_r2.len(), 4);
    // All 10 unique dataset indices must be covered across the 3 ranks with 2 padded duplicates.
    let mut all_e0 = Vec::new();
    all_e0.extend(&e0_r0);
    all_e0.extend(&e0_r1);
    all_e0.extend(&e0_r2);
    assert_eq!(all_e0.len(), 12);
    let uniq_e0: std::collections::HashSet<usize> = all_e0.iter().copied().collect();
    assert_eq!(uniq_e0.len(), 10);

    // Changing epoch produces a new deterministic shuffle order.
    s0.set_epoch(1);
    s1.set_epoch(1);
    s2.set_epoch(1);
    let e1_r0 = s0.indices();
    assert_ne!(e0_r0, e1_r0);

    // drop_last=true yields 3 samples per rank (total_size = 9), all pairwise disjoint.
    let mut d0 = DistributedSampler::new(10, 3, 0, true, 77, true)?;
    let mut d1 = DistributedSampler::new(10, 3, 1, true, 77, true)?;
    let mut d2 = DistributedSampler::new(10, 3, 2, true, 77, true)?;
    assert_eq!(d0.total_size(), 9);
    assert_eq!(d0.num_samples(), 3);
    let mut all_drop = Vec::new();
    all_drop.extend(d0.indices());
    all_drop.extend(d1.indices());
    all_drop.extend(d2.indices());
    assert_eq!(all_drop.len(), 9);
    let uniq_drop: std::collections::HashSet<usize> = all_drop.iter().copied().collect();
    assert_eq!(uniq_drop.len(), 9);

    // Deterministic unshuffled padding check: [0..10] padded to [0..10, 0, 1]
    let u0 = DistributedSampler::new(10, 3, 0, false, 0, false)?.sample_indices();
    let u1 = DistributedSampler::new(10, 3, 1, false, 0, false)?.sample_indices();
    let u2 = DistributedSampler::new(10, 3, 2, false, 0, false)?.sample_indices();
    assert_eq!(u0, vec![0, 3, 6, 9]);
    assert_eq!(u1, vec![1, 4, 7, 0]);
    assert_eq!(u2, vec![2, 5, 8, 1]);

    // 2. WeightedRandomSampler: with & without replacement + validation errors
    assert!(matches!(
        WeightedRandomSampler::new(&[-1.0, 1.0], 2, true, 1),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        WeightedRandomSampler::new(&[f64::NAN, 1.0], 2, true, 1),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        WeightedRandomSampler::new(&[0.0, 0.0], 1, true, 1),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        WeightedRandomSampler::new(&[1.0, 0.0, 2.0], 3, false, 1),
        Err(FireError::InvalidArgument(_))
    ));

    let mut wr = WeightedRandomSampler::new(&[0.0, 100.0, 1.0, 0.0], 500, true, 123)?;
    let drawn = wr.indices();
    assert_eq!(drawn.len(), 500);
    assert!(drawn.iter().all(|&i| i == 1 || i == 2));
    let count_1 = drawn.iter().filter(|&&i| i == 1).count();
    assert!(
        count_1 > 450,
        "Expected index 1 (weight 100) to dominate, got {count_1}/500"
    );

    let mut w_no_rep = WeightedRandomSampler::new(&[0.0, 1.0, 2.0, 3.0, 0.0], 3, false, 456)?;
    let uniq_drawn = w_no_rep.indices();
    assert_eq!(uniq_drawn.len(), 3);
    let set: std::collections::HashSet<usize> = uniq_drawn.iter().copied().collect();
    assert_eq!(set.len(), 3);
    assert!(set.contains(&1) && set.contains(&2) && set.contains(&3));

    Ok(())
}

fn make_dist_groups(backend: DistBackend, world_size: usize) -> Vec<Arc<ProcessGroup>> {
    match backend {
        DistBackend::InProc => ProcessGroup::init_inproc(world_size).expect("init_inproc"),
        DistBackend::Tcp => {
            ProcessGroup::init_tcp_ephemeral(world_size).expect("init_tcp_ephemeral")
        }
    }
}

fn run_dist_ranks<T, F>(groups: Vec<Arc<ProcessGroup>>, f: F) -> Vec<T>
where
    T: Send + 'static,
    F: Fn(Arc<ProcessGroup>) -> T + Send + Sync + 'static,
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
        .map(|h| h.join().expect("distributed rank thread panicked"))
        .collect()
}

#[test]
fn group33_distributed_moe_collectives_subgroups_and_batch_p2p() {
    for backend in [DistBackend::InProc, DistBackend::Tcp] {
        // 1. all_to_all (3 ranks, variable shapes including 0-row chunk)
        {
            let rows: [[usize; 3]; 3] = [[1, 0, 2], [2, 1, 1], [0, 3, 1]];
            let results = run_dist_ranks(make_dist_groups(backend, 3), move |pg| {
                let r = pg.rank();
                let mut inputs = Vec::with_capacity(3);
                let mut outputs = Vec::with_capacity(3);
                for (peer, peer_rows) in rows.iter().enumerate() {
                    let s_rows = rows[r][peer];
                    let vals: Vec<f32> = (0..(s_rows * 2))
                        .map(|i| (r * 100 + peer * 10 + i) as f32)
                        .collect();
                    inputs.push(Tensor::from_f32(&vals, &[s_rows, 2], Device::Cpu).unwrap());
                    outputs
                        .push(Tensor::zeros(&[peer_rows[r], 2], DType::F32, Device::Cpu).unwrap());
                }
                all_to_all(&pg, &mut outputs, &inputs).unwrap();
                outputs
                    .iter()
                    .map(|t| t.to_f32_vec().unwrap())
                    .collect::<Vec<_>>()
            });
            for (dst, got_list) in results.iter().enumerate() {
                for (src, got) in got_list.iter().enumerate() {
                    let expected: Vec<f32> = (0..(rows[src][dst] * 2))
                        .map(|i| (src * 100 + dst * 10 + i) as f32)
                        .collect();
                    assert_eq!(got, &expected, "{backend:?} all_to_all src={src} dst={dst}");
                }
            }
        }

        // 2. all_to_all_single (variable MoE splits including 0-row split)
        {
            let splits: [[usize; 3]; 3] = [[2, 0, 1], [1, 2, 0], [0, 1, 3]];
            let results = run_dist_ranks(make_dist_groups(backend, 3), move |pg| {
                let r = pg.rank();
                let in_splits = splits[r];
                let out_splits = [splits[0][r], splits[1][r], splits[2][r]];
                let total_in: usize = in_splits.iter().sum();
                let total_out: usize = out_splits.iter().sum();

                let mut in_vals = Vec::with_capacity(total_in * 2);
                for (peer, &n_rows) in in_splits.iter().enumerate() {
                    for i in 0..(n_rows * 2) {
                        in_vals.push((r * 1000 + peer * 100 + i) as f32);
                    }
                }
                let input = Tensor::from_f32(&in_vals, &[total_in, 2], Device::Cpu).unwrap();
                let mut output = Tensor::zeros(&[total_out, 2], DType::F32, Device::Cpu).unwrap();
                all_to_all_single(
                    &pg,
                    &mut output,
                    &input,
                    Some(&out_splits),
                    Some(&in_splits),
                )
                .unwrap();
                output.to_f32_vec().unwrap()
            });
            for (dst, got) in results.iter().enumerate() {
                let mut expected = Vec::new();
                for (src, src_splits) in splits.iter().enumerate() {
                    for i in 0..(src_splits[dst] * 2) {
                        expected.push((src * 1000 + dst * 100 + i) as f32);
                    }
                }
                assert_eq!(got, &expected, "{backend:?} all_to_all_single dst={dst}");
            }
        }

        // 3. gather & scatter (3 ranks)
        {
            let results = run_dist_ranks(make_dist_groups(backend, 3), |pg| {
                let r = pg.rank();
                let send_t =
                    Tensor::from_f32(&[(r + 1) as f32, (r + 10) as f32], &[2], Device::Cpu)
                        .unwrap();
                let gathered = if r == 1 {
                    let mut g_list = vec![
                        Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap(),
                        Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap(),
                        Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap(),
                    ];
                    gather(&pg, &send_t, Some(&mut g_list), 1).unwrap();
                    Some(
                        g_list
                            .iter()
                            .map(|t| t.to_f32_vec().unwrap())
                            .collect::<Vec<_>>(),
                    )
                } else {
                    gather(&pg, &send_t, None, 1).unwrap();
                    None
                };

                let mut recv_t = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                if r == 2 {
                    let s_list = vec![
                        Tensor::from_f32(&[10.0, 11.0], &[2], Device::Cpu).unwrap(),
                        Tensor::from_f32(&[20.0, 21.0], &[2], Device::Cpu).unwrap(),
                        Tensor::from_f32(&[30.0, 31.0], &[2], Device::Cpu).unwrap(),
                    ];
                    scatter(&pg, &mut recv_t, Some(&s_list), 2).unwrap();
                } else {
                    scatter(&pg, &mut recv_t, None, 2).unwrap();
                }
                (gathered, recv_t.to_f32_vec().unwrap())
            });
            assert!(results[0].0.is_none());
            assert_eq!(
                results[1].0.as_ref().unwrap(),
                &vec![vec![1.0, 10.0], vec![2.0, 11.0], vec![3.0, 12.0]]
            );
            assert!(results[2].0.is_none());
            assert_eq!(results[0].1, vec![10.0, 11.0]);
            assert_eq!(results[1].1, vec![20.0, 21.0]);
            assert_eq!(results[2].1, vec![30.0, 31.0]);
        }

        // 4. new_group isolated subgroup all_reduce ([0, 1] and [2, 3])
        {
            let results = run_dist_ranks(make_dist_groups(backend, 4), |pg| {
                let r = pg.rank();
                let g01 = new_group(&pg, &[0, 1]).unwrap();
                let g23 = new_group(&pg, &[2, 3]).unwrap();
                if r < 2 {
                    assert!(g23.is_none());
                    let sub = g01.expect("rank 0/1 in [0, 1]");
                    let t = Tensor::from_f32(&[(r + 1) as f32], &[1], Device::Cpu).unwrap();
                    all_reduce(&sub, &t, DistReduceOp::Sum, false).unwrap();
                    t.to_f32_vec().unwrap()[0]
                } else {
                    assert!(g01.is_none());
                    let sub = g23.expect("rank 2/3 in [2, 3]");
                    let t = Tensor::from_f32(&[((r - 1) * 10) as f32], &[1], Device::Cpu).unwrap();
                    all_reduce(&sub, &t, DistReduceOp::Sum, false).unwrap();
                    t.to_f32_vec().unwrap()[0]
                }
            });
            assert_eq!(results, vec![3.0, 3.0, 30.0, 30.0]);
        }

        // 5. Deadlock-free batch_isend_irecv: bidirectional (2 ranks) + ring (4 ranks)
        {
            let bidir = run_dist_ranks(make_dist_groups(backend, 2), |pg| {
                let r = pg.rank();
                let peer = 1 - r;
                let send_t = Tensor::from_f32(
                    &[(r * 10 + 1) as f32, (r * 10 + 2) as f32],
                    &[2],
                    Device::Cpu,
                )
                .unwrap();
                let recv_t = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                let ops = [
                    P2POp::isend(send_t, peer).with_tag(7),
                    P2POp::irecv(recv_t.clone(), peer).with_tag(7),
                ];
                let works = batch_isend_irecv(&pg, &ops).unwrap();
                for w in works {
                    w.wait().unwrap();
                }
                recv_t.to_f32_vec().unwrap()
            });
            assert_eq!(bidir[0], vec![11.0, 12.0]);
            assert_eq!(bidir[1], vec![1.0, 2.0]);

            let ring = run_dist_ranks(make_dist_groups(backend, 4), |pg| {
                let r = pg.rank();
                let next = (r + 1) % 4;
                let prev = (r + 3) % 4;
                let send_t = Tensor::from_f32(&[(r + 100) as f32], &[1], Device::Cpu).unwrap();
                let recv_t = Tensor::zeros(&[1], DType::F32, Device::Cpu).unwrap();
                let ops = [
                    P2POp::isend(send_t, next).with_tag(13),
                    P2POp::irecv(recv_t.clone(), prev).with_tag(13),
                ];
                let works = batch_isend_irecv(&pg, &ops).unwrap();
                for w in works {
                    w.wait().unwrap();
                }
                recv_t.to_f32_vec().unwrap()[0]
            });
            assert_eq!(ring, vec![103.0, 100.0, 101.0, 102.0]);
        }
    }
}

#[test]
fn group33_grouped_mm_and_scaled_grouped_mm_all_modes_and_gradchecks() -> FireResult<()> {
    let gc_cfg = GradcheckConfig::default();
    let ggc_cfg = GradgradcheckConfig::default();

    // Mode 1: Batched 3D x 3D [G, M, K] x [G, K, N]
    {
        let a = Tensor::from_f64(
            &[
                1.0, 2.0, -1.0, 0.5, 0.2, -0.4, 1.5, -0.3, 0.7, 0.1, -0.8, 1.2,
            ],
            &[2, 2, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let b = Tensor::from_f64(
            &[
                0.5, -0.2, 1.0, 0.4, -0.6, 0.8, 0.3, 0.9, -0.5, 0.2, 1.1, -0.7,
            ],
            &[2, 3, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let bias = Tensor::from_f64(&[0.1, -0.2, 0.3, 0.4], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);

        let out = grouped_mm(&a, &b, None, Some(&bias), None)?;
        let expected = a.matmul(&b)?.add(&bias.unsqueeze(1)?)?;
        assert_close_f64(
            "grouped_mm 3d3d",
            &out.to_f64_vec()?,
            &expected.to_f64_vec()?,
            1e-12,
        );

        gradcheck(
            |xs| grouped_mm(&xs[0], &xs[1], None, Some(&xs[2]), None),
            &[&a, &b, &bias],
            gc_cfg,
        )?;
        gradgradcheck(
            |xs| Ok(vec![grouped_mm(&xs[0], &xs[1], None, Some(&xs[2]), None)?]),
            &[a.clone(), b.clone(), bias.clone()],
            None,
            ggc_cfg,
        )?;

        let sa = Tensor::from_f64(&[1.2, 0.8], &[2], Device::Cpu)?.with_requires_grad(true);
        let sb = Tensor::from_f64(&[0.7, 1.3], &[2], Device::Cpu)?.with_requires_grad(true);
        let s_out = scaled_grouped_mm(&a, &b, &sa, &sb, None, Some(&bias), Some(DType::F64))?;
        let s_exp = a
            .matmul(&b)?
            .mul(&sa.reshape(&[2, 1, 1])?)?
            .mul(&sb.reshape(&[2, 1, 1])?)?
            .add(&bias.unsqueeze(1)?)?;
        assert_close_f64(
            "scaled_grouped_mm 3d3d",
            &s_out.to_f64_vec()?,
            &s_exp.to_f64_vec()?,
            1e-12,
        );
        gradcheck(
            |xs| {
                scaled_grouped_mm(
                    &xs[0],
                    &xs[1],
                    &xs[2],
                    &xs[3],
                    None,
                    Some(&xs[4]),
                    Some(DType::F64),
                )
            },
            &[&a, &b, &sa, &sb, &bias],
            gc_cfg,
        )?;
        gradgradcheck(
            |xs| {
                Ok(vec![scaled_grouped_mm(
                    &xs[0],
                    &xs[1],
                    &xs[2],
                    &xs[3],
                    None,
                    Some(&xs[4]),
                    Some(DType::F64),
                )?])
            },
            &[a, b, sa, sb, bias],
            None,
            ggc_cfg,
        )?;
    }

    // Mode 2: Ragged 2D x 3D [total_M, K] x [G, K, N] with empty group in offs
    {
        let a = Tensor::from_f64(
            &[
                0.5, -0.3, 1.1, 0.2, 0.8, -0.6, -0.4, 0.7, 0.9, 1.2, -0.5, 0.3,
            ],
            &[4, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let b = Tensor::from_f64(
            &[
                0.4, -0.2, 0.7, 0.1, -0.5, 0.8, // group 0
                0.2, 0.3, -0.1, 0.6, 0.4, -0.2, // group 1 (empty in offs)
                -0.3, 0.9, 0.5, -0.4, 0.2, 0.7, // group 2
            ],
            &[3, 3, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let offs = Tensor::from_i32(&[2, 2, 4], &[3], Device::Cpu)?;
        let bias = Tensor::from_f64(&[0.1, -0.1, 0.2, -0.2, 0.3, -0.3], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);

        let out = grouped_mm(&a, &b, Some(&offs), Some(&bias), None)?;
        let g0 = a
            .narrow(0, 0, 2)?
            .matmul(&b.select(0, 0)?)?
            .add(&bias.narrow(0, 0, 1)?)?;
        let g2 = a
            .narrow(0, 2, 2)?
            .matmul(&b.select(0, 2)?)?
            .add(&bias.narrow(0, 2, 1)?)?;
        let exp = Tensor::cat(&[&g0, &g2], 0)?;
        assert_close_f64(
            "grouped_mm 2d3d",
            &out.to_f64_vec()?,
            &exp.to_f64_vec()?,
            1e-12,
        );

        gradcheck(
            |xs| grouped_mm(&xs[0], &xs[1], Some(&xs[3]), Some(&xs[2]), None),
            &[&a, &b, &bias, &offs],
            gc_cfg,
        )?;
        gradgradcheck(
            |xs| {
                Ok(vec![grouped_mm(
                    &xs[0],
                    &xs[1],
                    Some(&xs[3]),
                    Some(&xs[2]),
                    None,
                )?])
            },
            &[a.clone(), b.clone(), bias.clone(), offs.clone()],
            None,
            ggc_cfg,
        )?;

        // FP8 scaled_grouped_mm in ragged 2D x 3D mode
        let a_fp8 = a.detach().to_dtype(DType::F8E4M3Fn)?;
        let b_fp8 = b.detach().to_dtype(DType::F8E4M3Fn)?;
        let sa = Tensor::from_f32(&[1.0, 0.5, 1.5, 0.75], &[4], Device::Cpu)?;
        let sb = Tensor::from_f32(&[1.2, 0.8, 1.0, 1.0, 0.9, 1.1], &[3, 2], Device::Cpu)?;
        let fp8_out = scaled_grouped_mm(
            &a_fp8,
            &b_fp8,
            &sa,
            &sb,
            Some(&offs),
            None,
            Some(DType::F32),
        )?;
        assert_eq!(fp8_out.dtype(), DType::F32);
        assert_eq!(fp8_out.dims(), &[4, 2]);
        assert!(fp8_out.to_f32_vec()?.iter().all(|v| v.is_finite()));
    }

    // Mode 3: Ragged 3D x 2D [G, M, K] x [K, total_N] -> [M, total_N]
    {
        let a = Tensor::from_f64(
            &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5],
            &[2, 2, 2],
            Device::Cpu,
        )?;
        let b = Tensor::from_f64(&[0.5, 1.0, -0.5, 2.0, 1.5, -1.0], &[2, 3], Device::Cpu)?;
        let offs = Tensor::from_i32(&[1, 3], &[2], Device::Cpu)?;
        let out = grouped_mm(&a, &b, Some(&offs), None, None)?;
        let c0 = a.select(0, 0)?.matmul(&b.narrow(1, 0, 1)?)?;
        let c1 = a.select(0, 1)?.matmul(&b.narrow(1, 1, 2)?)?;
        let exp = Tensor::cat(&[&c0, &c1], 1)?;
        assert_close_f64(
            "grouped_mm 3d2d",
            &out.to_f64_vec()?,
            &exp.to_f64_vec()?,
            1e-12,
        );

        let sa = Tensor::from_f64(&[1.5], &[1], Device::Cpu)?;
        let sb = Tensor::from_f64(&[0.5, 1.0, 2.0], &[3], Device::Cpu)?;
        let sout = scaled_grouped_mm(&a, &b, &sa, &sb, Some(&offs), None, Some(DType::F64))?;
        let sexp = exp.mul(&sa)?.mul(&sb.unsqueeze(0)?)?;
        assert_close_f64(
            "scaled_grouped_mm 3d2d",
            &sout.to_f64_vec()?,
            &sexp.to_f64_vec()?,
            1e-12,
        );
    }

    // Mode 4: Ragged 2D x 2D [M, total_K] x [total_K, N] -> [G, M, N]
    {
        let a = Tensor::from_f64(
            &[1.0, 2.0, -1.0, 0.5, 0.2, 1.5, -0.4, 2.0],
            &[2, 4],
            Device::Cpu,
        )?;
        let b = Tensor::from_f64(
            &[0.5, -1.0, 2.0, 0.3, -0.7, 1.2, 0.4, 0.8],
            &[4, 2],
            Device::Cpu,
        )?;
        let offs = Tensor::from_i32(&[1, 4], &[2], Device::Cpu)?;
        let out = grouped_mm(&a, &b, Some(&offs), None, None)?;
        let g0 = a.narrow(1, 0, 1)?.matmul(&b.narrow(0, 0, 1)?)?;
        let g1 = a.narrow(1, 1, 3)?.matmul(&b.narrow(0, 1, 3)?)?;
        let exp = Tensor::stack(&[&g0, &g1], 0)?;
        assert_close_f64(
            "grouped_mm 2d2d",
            &out.to_f64_vec()?,
            &exp.to_f64_vec()?,
            1e-12,
        );

        let sa = Tensor::from_f64(&[2.0, 0.5], &[2], Device::Cpu)?;
        let sb = Tensor::from_f64(&[1.5], &[1], Device::Cpu)?;
        let sout = scaled_grouped_mm(&a, &b, &sa, &sb, Some(&offs), None, Some(DType::F64))?;
        let sexp = exp.mul(&sa.reshape(&[1, 2, 1])?)?.mul(&sb)?;
        assert_close_f64(
            "scaled_grouped_mm 2d2d",
            &sout.to_f64_vec()?,
            &sexp.to_f64_vec()?,
            1e-12,
        );
    }

    Ok(())
}

#[test]
fn group33_nn_layers_linear_ce_max_pool2d_ext_asm_fad_embedding_max_norm() -> FireResult<()> {
    // 1. LinearCrossEntropyLoss matches unfused Linear + CrossEntropy (forward + all grads)
    {
        let loss_mod = LinearCrossEntropyLoss::new(Some(-100), 0.1, ReductionMode::Mean, 2)?;
        let x1 =
            Tensor::deterministic_sin(&[5, 4], 11.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let w1 =
            Tensor::deterministic_sin(&[6, 4], 12.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let b1 = Tensor::deterministic_sin(&[6], 13.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let tgt = Tensor::from_i32(&[0, 3, -100, 5, 2], &[5], Device::Cpu)?;
        let fused_loss = loss_mod.forward(&x1, &w1, Some(&b1), &tgt)?;
        fused_loss.backward()?;

        let x2 = x1.detach().clone_tensor()?.with_requires_grad(true);
        let w2 = w1.detach().clone_tensor()?.with_requires_grad(true);
        let b2 = b1.detach().clone_tensor()?.with_requires_grad(true);
        let opts = CrossEntropyOpts {
            ignore_index: -100,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.1,
        };
        let unfused_loss = x2
            .matmul(&w2.t()?)?
            .add(&b2)?
            .cross_entropy_ext(&tgt, opts)?;
        unfused_loss.backward()?;

        assert_close_f32(
            "LinearCE loss",
            &fused_loss.to_f32_vec()?,
            &unfused_loss.to_f32_vec()?,
            1e-5,
        );
        assert_close_f32(
            "LinearCE dx",
            &x1.grad().unwrap().to_f32_vec()?,
            &x2.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close_f32(
            "LinearCE dw",
            &w1.grad().unwrap().to_f32_vec()?,
            &w2.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close_f32(
            "LinearCE db",
            &b1.grad().unwrap().to_f32_vec()?,
            &b2.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
    }

    // 2. max_pool2d_ext (dilation + ceil_mode + 3D/4D + backward)
    {
        let vals: Vec<f32> = (0..25).map(|i| i as f32).collect();
        let x4 = Tensor::from_f32(&vals, &[1, 1, 5, 5], Device::Cpu)?.with_requires_grad(true);
        let (out4, idx4) = x4.max_pool2d_ext([2, 2], [2, 2], [0, 0], [2, 2], true)?;
        assert_eq!(out4.dims(), &[1, 1, 2, 2]);
        assert_eq!(idx4.dtype(), DType::I32);
        // Window (0,0) covers rows {0,2}, cols {0,2} => max at (2,2) = 12 (flat idx 12)
        // Window (0,1) covers rows {0,2}, cols {2,4} => max at (2,4) = 14 (flat idx 14)
        // Window (1,0) covers rows {2,4}, cols {0,2} => max at (4,2) = 22 (flat idx 22)
        // Window (1,1) covers rows {2,4}, cols {2,4} => max at (4,4) = 24 (flat idx 24)
        assert_close_f32(
            "max_pool2d_ext vals",
            &out4.to_f32_vec()?,
            &[12.0, 14.0, 22.0, 24.0],
            1e-6,
        );
        assert_eq!(idx4.to_i32_vec()?, vec![12, 14, 22, 24]);
        out4.sum_dims(&[], false)?.backward()?;
        let gx = x4.grad().unwrap().to_f32_vec()?;
        assert_eq!(gx[12], 1.0);
        assert_eq!(gx[14], 1.0);
        assert_eq!(gx[22], 1.0);
        assert_eq!(gx[24], 1.0);
        assert_eq!(gx[0], 0.0);

        let x3 = Tensor::from_f32(&vals, &[1, 5, 5], Device::Cpu)?;
        let (out3, _) = x3.max_pool2d_ext([2, 2], [2, 2], [0, 0], [2, 2], true)?;
        assert_eq!(out3.dims(), &[1, 2, 2]);
    }

    // 3. AdaptiveLogSoftmaxWithLoss (Direct & Bottleneck, forward, log_prob, predict, backward)
    {
        for &div_val in &[1.0, 2.0] {
            let asm =
                AdaptiveLogSoftmaxWithLoss::new(8, 12, [4, 8], div_val, true, 42, Device::Cpu)?;
            let x =
                Tensor::deterministic_sin(&[6, 8], 5.0, 0.8, Device::Cpu)?.with_requires_grad(true);
            let tgt = Tensor::from_i32(&[0, 3, 4, 7, 8, 11], &[6], Device::Cpu)?;

            let res = asm.forward(&x, &tgt)?;
            assert_eq!(res.output.dims(), &[6]);
            assert_eq!(res.loss.rank(), 0);

            let lp = asm.log_prob(&x)?;
            assert_eq!(lp.dims(), &[6, 12]);
            let prob_sums = lp.exp()?.sum_dim(1, false)?;
            assert_close_f32(
                "ASM prob sum == 1",
                &prob_sums.to_f32_vec()?,
                &[1.0; 6],
                1e-4,
            );

            // Output target log-probs must match indexed entries of log_prob(x).
            let gathered = lp.gather(1, &tgt.unsqueeze(1)?)?.squeeze_dim(1)?;
            assert_close_f32(
                "ASM output vs log_prob",
                &res.output.to_f32_vec()?,
                &gathered.to_f32_vec()?,
                1e-4,
            );
            let exp_loss = -res.output.to_f32_vec()?.iter().sum::<f32>() / 6.0;
            assert!((res.loss.item_f32()? - exp_loss).abs() < 1e-5);

            let preds = asm.predict(&x)?;
            assert_eq!(preds.dtype(), DType::I64);
            assert_eq!(
                preds.to_i64_vec()?,
                lp.argmax_dim(1, false)?
                    .to_dtype(DType::I64)?
                    .to_i64_vec()?
            );

            res.loss.backward()?;
            assert!(x.grad().is_some());
            assert!(asm.head().weight().grad().is_some());
            for p in asm.parameters() {
                assert!(
                    p.grad().is_some(),
                    "Every active ASM parameter should receive grad"
                );
            }
        }
    }

    // 4. FeatureAlphaDropout (eval identity, channel-wise drop + affine rescaling, backward)
    {
        let mut fad = FeatureAlphaDropout::new(0.5)?;
        let x = Tensor::deterministic_sin(&[4, 8, 3, 3], 7.0, 1.0, Device::Cpu)?
            .with_requires_grad(true);
        fad.eval();
        let y_eval = fad.forward(&x)?;
        assert_close_f32(
            "FAD eval identity",
            &y_eval.to_f32_vec()?,
            &x.to_f32_vec()?,
            1e-6,
        );

        let mut gen = Generator::new(99);
        let y_train = feature_alpha_dropout_with_gen(&x, 0.5, true, Some(&mut gen))?;
        let yv = y_train.to_f32_vec()?;
        let alpha = FeatureAlphaDropout::ALPHA;
        let q = 0.5_f64;
        let a = (q + alpha * alpha * q * 0.5).powf(-0.5);
        let b = -a * 0.5 * alpha;
        let dropped_val = (a * alpha + b) as f32;
        let mut saw_dropped = false;
        let mut saw_kept = false;
        for ch in 0..(4 * 8) {
            let slice = &yv[ch * 9..(ch + 1) * 9];
            let all_dropped = slice.iter().all(|&v| (v - dropped_val).abs() < 1e-4);
            if all_dropped {
                saw_dropped = true;
            } else {
                saw_kept = true;
            }
        }
        assert!(
            saw_dropped && saw_kept,
            "Expected both dropped and kept channels"
        );
        y_train.sum_dims(&[], false)?.backward()?;
        assert!(x.grad().is_some());
    }

    // 5. Embedding::with_max_norm (clamps accessed rows, leaves unaccessed rows untouched)
    {
        let w = Tensor::from_f32(
            &[
                3.0, 4.0, // row 0: L2 norm = 5.0 > 2.0 (accessed -> clamped)
                0.3, 0.4, // row 1: L2 norm = 0.5 <= 2.0 (accessed -> unchanged)
                6.0, 8.0, // row 2: L2 norm = 10.0 > 2.0 (NOT accessed -> untouched!)
            ],
            &[3, 2],
            Device::Cpu,
        )?;
        let emb = Embedding::from_weight(w)?.with_max_norm(2.0, 2.0)?;
        let idx = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
        let out = emb.forward_indices(&idx)?;
        let scale0 = (2.0 / (5.0 + 1e-7)) as f32;
        assert_close_f32(
            "Embedding max_norm output",
            &out.to_f32_vec()?,
            &[3.0 * scale0, 4.0 * scale0, 0.3, 0.4],
            1e-5,
        );
        // Verify accessed row 0 was clamped in place and unaccessed row 2 was NOT modified.
        let w_after = emb.weight().to_f32_vec()?;
        assert_close_f32(
            "Embedding clamped row 0",
            &w_after[0..2],
            &[3.0 * scale0, 4.0 * scale0],
            1e-5,
        );
        assert_close_f32(
            "Embedding unaccessed row 2",
            &w_after[4..6],
            &[6.0, 8.0],
            1e-6,
        );
    }

    Ok(())
}

// ============================================================================
// Group 34 + Live OpenCL iGPU Zero-Fallback Gate (`cpu_fallback_ops == 0`)
// ============================================================================

#[test]
fn group34_pin_memory_and_to_device_async_roundtrip() -> FireResult<()> {
    let x =
        Tensor::from_f32(&[1.25, -2.5, 3.75, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    assert!(!x.is_pinned());

    let px = x.pin_memory()?;
    assert!(px.is_pinned());
    assert_close_f32(
        "pin_memory data",
        &px.to_f32_vec()?,
        &[1.25, -2.5, 3.75, 4.0],
        1e-6,
    );

    // Same-device async transfer is a no-op preserving storage.
    let same = px.to_device_async(Device::Cpu, true)?;
    assert_eq!(same.storage_id(), px.storage_id());

    // Roundtrip through live iGPU if available, preserving values & autograd.
    if igpu_is_available() {
        let gpu = px.to_device_async(Device::Igpu, true)?;
        assert_eq!(gpu.device(), Device::Igpu);
        assert!(!gpu.is_pinned());
        let back = gpu.to_device_async(Device::Cpu, true)?;
        assert_eq!(back.device(), Device::Cpu);
        assert_close_f32(
            "async roundtrip",
            &back.to_f32_vec()?,
            &[1.25, -2.5, 3.75, 4.0],
            1e-6,
        );
        back.mul(&back)?.sum_dims(&[], false)?.backward()?;
        assert_close_f32(
            "async roundtrip grad",
            &x.grad().expect("x grad").to_f32_vec()?,
            &[2.5, -5.0, 7.5, 8.0],
            1e-5,
        );
    } else {
        px.mul(&px)?.sum_dims(&[], false)?.backward()?;
        assert_close_f32(
            "pin_memory grad",
            &x.grad().expect("x grad").to_f32_vec()?,
            &[2.5, -5.0, 7.5, 8.0],
            1e-5,
        );
    }

    Ok(())
}

#[test]
fn wave13_igpu_zero_fallback_gate() -> FireResult<()> {
    if !igpu_is_available() {
        return Ok(());
    }
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Igpu;

    // Pre-build CPU reference baselines outside the GPU telemetry window.
    let a_i16_vals = [-6i16, 4, 0, -11, 8, 2];
    let b_i16_vals = [10i16, 2, 3, -1, 5, -4];
    let sh_i16_vals = [1i16, 2, 1, 0, 1, 0];
    let a_i16_c = Tensor::from_i16(&a_i16_vals, &[2, 3], Device::Cpu)?;
    let b_i16_c = Tensor::from_i16(&b_i16_vals, &[2, 3], Device::Cpu)?;
    let sh_i16_c = Tensor::from_i16(&sh_i16_vals, &[2, 3], Device::Cpu)?;
    let (sort_vals_c, sort_idx_c) = a_i16_c.sort(1, false)?;

    let ga_vals: Vec<f32> = (0..15).map(|i| ((i as f32) * 0.21 - 0.7).sin()).collect();
    let gb_vals: Vec<f32> = (0..18).map(|i| ((i as f32) * 0.17 + 0.4).cos()).collect();
    let goffs_vals = [2i32, 2, 5];
    let gbias_vals = [0.1f32, -0.2, 0.3, -0.4, 0.5, 0.6];
    let gsa_vals = [1.2f32, 0.8, 1.5, 0.9, 1.1];
    let gsb_vals = [0.5f32, 1.3, 0.7, 1.1, 1.4, 0.6];

    let ga_c = Tensor::from_f32(&ga_vals, &[5, 3], Device::Cpu)?.with_requires_grad(true);
    let gb_c = Tensor::from_f32(&gb_vals, &[3, 3, 2], Device::Cpu)?.with_requires_grad(true);
    let goffs_c = Tensor::from_i32(&goffs_vals, &[3], Device::Cpu)?;
    let gbias_c = Tensor::from_f32(&gbias_vals, &[3, 2], Device::Cpu)?.with_requires_grad(true);
    let gmm_c = grouped_mm(&ga_c, &gb_c, Some(&goffs_c), Some(&gbias_c), None)?;
    weighted_loss_f32(&gmm_c)?.backward()?;

    let gsa_c = Tensor::from_f32(&gsa_vals, &[5], Device::Cpu)?;
    let gsb_c = Tensor::from_f32(&gsb_vals, &[3, 2], Device::Cpu)?;
    let sgmm_c = scaled_grouped_mm(
        &ga_c.detach(),
        &gb_c.detach(),
        &gsa_c,
        &gsb_c,
        Some(&goffs_c),
        Some(&gbias_c.detach()),
        Some(DType::F32),
    )?;

    let ka_vals = [1.5f32, -2.0, 0.5, 3.0];
    let kb_vals = [0.25f32, -1.0, 2.0, 1.5, 0.0, -0.5];
    let ka_c = Tensor::from_f32(&ka_vals, &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let kb_c = Tensor::from_f32(&kb_vals, &[2, 3], Device::Cpu)?.with_requires_grad(true);
    let kron_c = kron(&ka_c, &kb_c)?;
    weighted_loss_f32(&kron_c)?.backward()?;

    let rn_vals = [3.0f32, 4.0, 0.0, 0.2, -0.3, 0.1];
    let rn_xc = Tensor::from_f32(&rn_vals, &[2, 3], Device::Cpu)?.with_requires_grad(true);
    let rn_yc = renorm(&rn_xc, 2.0, 0, 2.0)?;
    weighted_loss_f32(&rn_yc)?.backward()?;

    let hs_vals = [-1.2f32, -0.4, 0.0, 0.3, 0.8, 1.5];
    let hs_xc = Tensor::from_f32(&hs_vals, &[2, 3], Device::Cpu)?.with_requires_grad(true);
    let hs_yc = hardshrink(&hs_xc, 0.5)?;
    weighted_loss_f32(&hs_yc)?.backward()?;

    let unf_vals: Vec<f32> = (0..10).map(|i| (i as f32) * 0.5 - 2.0).collect();
    let unf_xc = Tensor::from_f32(&unf_vals, &[2, 5], Device::Cpu)?.with_requires_grad(true);
    let unf_yc = unf_xc.unfold(1, 3, 1)?;
    weighted_loss_f32(&unf_yc)?.backward()?;

    // Snapshot counters right before running the Wave 13 iGPU workloads.
    let stats_before = execution_stats();

    // 1. 17-DType casts (`I16`/`U16`/`U32`/`U64` <-> `F32`/`I64`) on Device::Igpu
    {
        let f32_g = Tensor::from_f32(&[0.0, 15.0, 250.0], &[3], dev)?;
        let i64_g = Tensor::from_i64(&[0, 99, 5000], &[3], dev)?;

        for &int_dt in &[DType::I16, DType::U16, DType::U32, DType::U64] {
            let from_f32 = f32_g.to_dtype(int_dt)?;
            assert_eq!(from_f32.device(), dev);
            assert_eq!(from_f32.dtype(), int_dt);
            let back_f32 = from_f32.to_dtype(DType::F32)?;
            assert_close_f32(
                &format!("igpu f32->{int_dt}->f32"),
                &back_f32.to_f32_vec()?,
                &[0.0, 15.0, 250.0],
                1e-4,
            );

            let from_i64 = i64_g.to_dtype(int_dt)?;
            assert_eq!(from_i64.device(), dev);
            assert_eq!(from_i64.dtype(), int_dt);
            let back_i64 = from_i64.to_dtype(DType::I64)?;
            assert_eq!(back_i64.to_i64_vec()?, vec![0, 99, 5000]);
        }
    }

    // 2. `I16` unary / binary / reduce / bitwise / compare / native iGPU sort
    {
        let ag = Tensor::from_i16(&a_i16_vals, &[2, 3], dev)?;
        let bg = Tensor::from_i16(&b_i16_vals, &[2, 3], dev)?;
        let shg = Tensor::from_i16(&sh_i16_vals, &[2, 3], dev)?;

        // Unary
        assert_eq!(ag.neg()?.to_i16_vec()?, a_i16_c.neg()?.to_i16_vec()?);
        assert_eq!(ag.abs()?.to_i16_vec()?, a_i16_c.abs()?.to_i16_vec()?);
        assert_eq!(ag.sign()?.to_i16_vec()?, a_i16_c.sign()?.to_i16_vec()?);

        // Binary
        assert_eq!(
            ag.add(&bg)?.to_i16_vec()?,
            a_i16_c.add(&b_i16_c)?.to_i16_vec()?
        );
        assert_eq!(
            ag.sub(&bg)?.to_i16_vec()?,
            a_i16_c.sub(&b_i16_c)?.to_i16_vec()?
        );
        assert_eq!(
            ag.mul(&bg)?.to_i16_vec()?,
            a_i16_c.mul(&b_i16_c)?.to_i16_vec()?
        );

        // Reduce
        assert_eq!(
            ag.sum_dim(1, false)?.to_i16_vec()?,
            a_i16_c.sum_dim(1, false)?.to_i16_vec()?
        );
        assert_eq!(
            ag.max_dim(1, false)?.to_i16_vec()?,
            a_i16_c.max_dim(1, false)?.to_i16_vec()?
        );

        // Bitwise
        assert_eq!(
            bitwise_and(&ag, &bg)?.to_i16_vec()?,
            bitwise_and(&a_i16_c, &b_i16_c)?.to_i16_vec()?
        );
        assert_eq!(
            bitwise_or(&ag, &bg)?.to_i16_vec()?,
            bitwise_or(&a_i16_c, &b_i16_c)?.to_i16_vec()?
        );
        assert_eq!(
            bitwise_xor(&ag, &bg)?.to_i16_vec()?,
            bitwise_xor(&a_i16_c, &b_i16_c)?.to_i16_vec()?
        );
        assert_eq!(
            bitwise_not(&bg)?.to_i16_vec()?,
            bitwise_not(&b_i16_c)?.to_i16_vec()?
        );
        assert_eq!(
            bitwise_left_shift(&bg, &shg)?.to_i16_vec()?,
            bitwise_left_shift(&b_i16_c, &sh_i16_c)?.to_i16_vec()?
        );
        assert_eq!(
            bitwise_right_shift(&ag, &shg)?.to_i16_vec()?,
            bitwise_right_shift(&a_i16_c, &sh_i16_c)?.to_i16_vec()?
        );

        // Compare
        assert_eq!(
            ag.eq_tensor(&bg)?.to_bool_vec()?,
            a_i16_c.eq_tensor(&b_i16_c)?.to_bool_vec()?
        );
        assert_eq!(
            ag.lt_tensor(&bg)?.to_bool_vec()?,
            a_i16_c.lt_tensor(&b_i16_c)?.to_bool_vec()?
        );
        assert_eq!(
            ag.gt_tensor(&bg)?.to_bool_vec()?,
            a_i16_c.gt_tensor(&b_i16_c)?.to_bool_vec()?
        );

        // Native iGPU sort for I16
        let sort_shape = Shape::new(&[2, 3]);
        let sort_strides = Strides::contiguous(&sort_shape);
        let sort_bytes: Vec<u8> = a_i16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sort_buf = StorageBuffer::from_bytes(dev, &sort_bytes)?;
        let sort_view = TensorView {
            buf: &sort_buf,
            shape: &sort_shape,
            strides: &sort_strides,
            offset: 0,
            dtype: DType::I16,
        };
        let (sv_buf, si_buf) = run_sort_igpu(sort_view, 1, false)?;
        assert_eq!(sv_buf.device(), dev);
        assert_eq!(sv_buf.copy_to_host_i16()?, sort_vals_c.to_i16_vec()?);
        assert_eq!(si_buf.copy_to_host_i32()?, sort_idx_c.to_i32_vec()?);
    }

    // 3. `grouped_mm` (fwd + bwd) & `scaled_grouped_mm` on Device::Igpu
    {
        let ga_g = Tensor::from_f32(&ga_vals, &[5, 3], dev)?.with_requires_grad(true);
        let gb_g = Tensor::from_f32(&gb_vals, &[3, 3, 2], dev)?.with_requires_grad(true);
        let goffs_g = Tensor::from_i32(&goffs_vals, &[3], dev)?;
        let gbias_g = Tensor::from_f32(&gbias_vals, &[3, 2], dev)?.with_requires_grad(true);

        let gmm_g = grouped_mm(&ga_g, &gb_g, Some(&goffs_g), Some(&gbias_g), None)?;
        assert_eq!(gmm_g.device(), dev);
        assert_close_f32(
            "igpu grouped_mm fwd",
            &gmm_g.to_f32_vec()?,
            &gmm_c.to_f32_vec()?,
            1e-4,
        );
        weighted_loss_f32(&gmm_g)?.backward()?;
        assert_close_f32(
            "igpu grouped_mm da",
            &ga_g.grad().unwrap().to_f32_vec()?,
            &ga_c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "igpu grouped_mm db",
            &gb_g.grad().unwrap().to_f32_vec()?,
            &gb_c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "igpu grouped_mm dbias",
            &gbias_g.grad().unwrap().to_f32_vec()?,
            &gbias_c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );

        let gsa_g = Tensor::from_f32(&gsa_vals, &[5], dev)?;
        let gsb_g = Tensor::from_f32(&gsb_vals, &[3, 2], dev)?;
        let sgmm_g = scaled_grouped_mm(
            &ga_g.detach(),
            &gb_g.detach(),
            &gsa_g,
            &gsb_g,
            Some(&goffs_g),
            Some(&gbias_g.detach()),
            Some(DType::F32),
        )?;
        assert_eq!(sgmm_g.device(), dev);
        assert_close_f32(
            "igpu scaled_grouped_mm",
            &sgmm_g.to_f32_vec()?,
            &sgmm_c.to_f32_vec()?,
            1e-4,
        );
    }

    // 4. `kron` (F32 fwd+bwd, I16, Complex64) on Device::Igpu
    {
        let ka_g = Tensor::from_f32(&ka_vals, &[2, 2], dev)?.with_requires_grad(true);
        let kb_g = Tensor::from_f32(&kb_vals, &[2, 3], dev)?.with_requires_grad(true);
        let kron_g = kron(&ka_g, &kb_g)?;
        assert_eq!(kron_g.device(), dev);
        assert_close_f32(
            "igpu kron f32",
            &kron_g.to_f32_vec()?,
            &kron_c.to_f32_vec()?,
            1e-4,
        );
        weighted_loss_f32(&kron_g)?.backward()?;
        assert_close_f32(
            "igpu kron ga",
            &ka_g.grad().unwrap().to_f32_vec()?,
            &ka_c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "igpu kron gb",
            &kb_g.grad().unwrap().to_f32_vec()?,
            &kb_c.grad().unwrap().to_f32_vec()?,
            1e-4,
        );

        let ki_a = Tensor::from_i16(&[-3, 4], &[2], dev)?;
        let ki_b = Tensor::from_i16(&[2, -5, 1], &[3], dev)?;
        let ki_g = kron(&ki_a, &ki_b)?;
        assert_eq!(ki_g.device(), dev);
        assert_eq!(ki_g.to_i16_vec()?, vec![-6, 15, -3, 8, -20, 4]);

        let kc_a = complex(
            &Tensor::from_f32(&[1.0, 0.0], &[2], dev)?,
            &Tensor::from_f32(&[2.0, -1.0], &[2], dev)?,
        )?;
        let kc_b = complex(
            &Tensor::from_f32(&[3.0, 1.0], &[2], dev)?,
            &Tensor::from_f32(&[-1.0, 2.0], &[2], dev)?,
        )?;
        let kc_g = kron(&kc_a, &kc_b)?;
        assert_eq!(kc_g.device(), dev);
        let kc_pairs = read_c64_bytes(&kc_g.to_bytes()?);
        let kc_exp = [(5.0f32, 5.0), (-3.0, 4.0), (-1.0, -3.0), (2.0, -1.0)];
        for (idx, (&(gr, gi), &(er, ei))) in kc_pairs.iter().zip(&kc_exp).enumerate() {
            assert!(
                (gr - er).abs() <= 1e-4 && (gi - ei).abs() <= 1e-4,
                "igpu kron c64[{idx}]: got ({gr}, {gi}), expected ({er}, {ei})"
            );
        }
    }

    // 5. `renorm` (fwd + bwd) on Device::Igpu
    {
        let rn_xg = Tensor::from_f32(&rn_vals, &[2, 3], dev)?.with_requires_grad(true);
        let rn_yg = renorm(&rn_xg, 2.0, 0, 2.0)?;
        assert_eq!(rn_yg.device(), dev);
        assert_close_f32(
            "igpu renorm fwd",
            &rn_yg.to_f32_vec()?,
            &rn_yc.to_f32_vec()?,
            1e-4,
        );
        weighted_loss_f32(&rn_yg)?.backward()?;
        assert_close_f32(
            "igpu renorm bwd",
            &rn_xg.grad().unwrap().to_f32_vec()?,
            &rn_xc.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
    }

    // 6. `hardshrink` (fwd + bwd) on Device::Igpu
    {
        let hs_xg = Tensor::from_f32(&hs_vals, &[2, 3], dev)?.with_requires_grad(true);
        let hs_yg = hardshrink(&hs_xg, 0.5)?;
        assert_eq!(hs_yg.device(), dev);
        assert_close_f32(
            "igpu hardshrink fwd",
            &hs_yg.to_f32_vec()?,
            &hs_yc.to_f32_vec()?,
            1e-4,
        );
        weighted_loss_f32(&hs_yg)?.backward()?;
        assert_close_f32(
            "igpu hardshrink bwd",
            &hs_xg.grad().unwrap().to_f32_vec()?,
            &hs_xc.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
    }

    // 7. `Tensor::unfold` (fwd + bwd) on Device::Igpu
    {
        let unf_xg = Tensor::from_f32(&unf_vals, &[2, 5], dev)?.with_requires_grad(true);
        let unf_yg = unf_xg.unfold(1, 3, 1)?;
        assert_eq!(unf_yg.device(), dev);
        assert_close_f32(
            "igpu unfold fwd",
            &unf_yg.to_f32_vec()?,
            &unf_yc.to_f32_vec()?,
            1e-4,
        );
        weighted_loss_f32(&unf_yg)?.backward()?;
        assert_close_f32(
            "igpu unfold bwd",
            &unf_xg.grad().unwrap().to_f32_vec()?,
            &unf_xc.grad().unwrap().to_f32_vec()?,
            1e-4,
        );
    }

    let stats_after = execution_stats();
    assert!(
        stats_after.igpu_ops > stats_before.igpu_ops,
        "Expected live OpenCL iGPU ops to increment ({} -> {})",
        stats_before.igpu_ops,
        stats_after.igpu_ops
    );
    assert_eq!(
        stats_after.cpu_fallback_ops, stats_before.cpu_fallback_ops,
        "Wave 13 live OpenCL iGPU zero-fallback gate failed: cpu_fallback_ops increased from {} to {}",
        stats_before.cpu_fallback_ops, stats_after.cpu_fallback_ops
    );

    Ok(())
}
