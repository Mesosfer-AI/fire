#![forbid(unsafe_code)]
//! Isolated integration test for Wave 12 native discrete-GPU (`Device::Cuda` / `Device::Rocm`)
//! 56-kernel standalone catalogs, zero-fallback native dispatch across supported dtypes
//! (`F32`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, `Complex64`), and clean `F64` host fallback.
//!
//! Kept in its own integration-test binary (isolated from `fire-backend --lib`) so discrete-GPU
//! telemetry assertions never race with parallel OpenCL iGPU `CPU_FALLBACK_OPS` unit tests.

use std::collections::HashSet;
use std::sync::Mutex;

use fire_backend::cpu::fft::{dispatch_fft_1d, FftNorm};
use fire_backend::cpu::spatial_ext::{
    run_conv3d, run_conv_transpose2d, run_csr_spmm_dispatch, Conv3dParams, ConvTranspose2dParams,
};
use fire_backend::cuda::ops_dispatch::{
    install_test_cuda_context, new_mock_cuda_context, remove_test_cuda_context,
};
use fire_backend::dispatch_gpu_reduce_spatial::try_run_logsumexp_backward_gpu;
use fire_backend::rocm::ops_dispatch::{
    install_test_rocm_context, new_mock_rocm_context, remove_test_rocm_context,
};
use fire_backend::{
    cuda, execution_stats, reset_execution_stats, rocm, run_addcdiv, run_addcmul, run_affine_grid,
    run_amax, run_amax_amin_backward, run_amin, run_dropin_pred, run_grid_sample,
    run_grid_sample_backward, run_kthvalue_dim, run_logsumexp, run_median_dim, run_mode_dim,
    run_nan_reduce_dim, run_nan_to_num, run_prod, run_prod_backward, run_quantile_dim,
    run_scatter_reduce, run_scatter_reduce_backward, run_segment_reduce,
    run_segment_reduce_backward, DropinPredOp, GridSampleMode, GridSamplePaddingMode,
    QuantileInterp, ScatterReduceMode, SegmentReduceMode, StorageBuffer, TensorView,
};
use fire_types::{DType, Device, Shape, Strides};

/// Serializes telemetry-sensitive tests inside this integration-test binary.
static TELEMETRY_LOCK: Mutex<()> = Mutex::new(());

struct MockCudaContextGuard(usize);
impl MockCudaContextGuard {
    fn install(ordinal: usize) -> Self {
        let ctx = new_mock_cuda_context(ordinal).expect("new_mock_cuda_context");
        let _ = install_test_cuda_context(ordinal, ctx);
        Self(ordinal)
    }
}
impl Drop for MockCudaContextGuard {
    fn drop(&mut self) {
        remove_test_cuda_context(self.0);
    }
}

struct MockRocmContextGuard(usize);
impl MockRocmContextGuard {
    fn install(ordinal: usize) -> Self {
        let ctx = new_mock_rocm_context(ordinal).expect("new_mock_rocm_context");
        let _ = install_test_rocm_context(ordinal, ctx);
        Self(ordinal)
    }
}
impl Drop for MockRocmContextGuard {
    fn drop(&mut self) {
        remove_test_rocm_context(self.0);
    }
}

fn encode_float_bytes(vals: &[f32], dtype: DType) -> Vec<u8> {
    match dtype {
        DType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::F64 => vals
            .iter()
            .flat_map(|&v| f64::from(v).to_le_bytes())
            .collect(),
        DType::F16 => vals
            .iter()
            .flat_map(|&v| DType::f32_to_f16_bits(v).to_le_bytes())
            .collect(),
        DType::BF16 => vals
            .iter()
            .flat_map(|&v| DType::f32_to_bf16_bits(v).to_le_bytes())
            .collect(),
        DType::F8E4M3Fn => vals
            .iter()
            .map(|&v| DType::f32_to_f8e4m3fn_bits(v))
            .collect(),
        DType::F8E5M2 => vals.iter().map(|&v| DType::f32_to_f8e5m2_bits(v)).collect(),
        other => panic!("Unsupported float test encoding dtype {other}"),
    }
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    encode_float_bytes(vals, DType::F32)
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn c64_bytes(vals: &[(f32, f32)]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&(re, im)| re.to_le_bytes().into_iter().chain(im.to_le_bytes()))
        .collect()
}

fn read_f64s(buf: &StorageBuffer) -> Vec<f64> {
    buf.copy_to_host_bytes()
        .expect("d2h f64")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

fn view<'a>(
    buf: &'a StorageBuffer,
    shape: &'a Shape,
    strides: &'a Strides,
    dtype: DType,
) -> TensorView<'a> {
    TensorView {
        buf,
        shape,
        strides,
        offset: 0,
        dtype,
    }
}

/// Validates balanced `{}` and `()` delimiters while ignoring C/C++ comments and literals.
fn assert_balanced_delimiters(backend: &str, entry: &str, src: &str) {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut brace_depth: isize = 0;
    let mut paren_depth: isize = 0;
    let mut in_line_comment = false;
    let mut in_block_comment = false;
    let mut in_string = false;
    let mut in_char = false;

    while i < len {
        let b = bytes[i];
        if in_line_comment {
            if b == b'\n' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }
        if in_block_comment {
            if b == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if in_string {
            if b == b'\\' && i + 1 < len {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if in_char {
            if b == b'\\' && i + 1 < len {
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_char = false;
            }
            i += 1;
            continue;
        }

        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            in_line_comment = true;
            i += 2;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            in_block_comment = true;
            i += 2;
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_char = true;
            i += 1;
            continue;
        }
        match b {
            b'{' => brace_depth += 1,
            b'}' => {
                brace_depth -= 1;
                assert!(
                    brace_depth >= 0,
                    "{backend} kernel '{entry}' has unmatched '}}'"
                );
            }
            b'(' => paren_depth += 1,
            b')' => {
                paren_depth -= 1;
                assert!(
                    paren_depth >= 0,
                    "{backend} kernel '{entry}' has unmatched ')'"
                );
            }
            _ => {}
        }
        i += 1;
    }

    assert_eq!(
        brace_depth, 0,
        "{backend} kernel '{entry}' has unclosed '{{' (depth={brace_depth})"
    );
    assert_eq!(
        paren_depth, 0,
        "{backend} kernel '{entry}' has unclosed '(' (depth={paren_depth})"
    );
}

fn assert_valid_kernel_entry(backend: &str, entry: &str, src: &str) {
    assert!(
        !src.is_empty(),
        "{backend} kernel '{entry}' source is empty"
    );
    assert!(
        !src.contains("#include"),
        "{backend} kernel '{entry}' must compile standalone with zero #include directives"
    );
    let sig = format!(r#"extern "C" __global__ void {entry}("#);
    let sig_pos = src
        .find(&sig)
        .unwrap_or_else(|| panic!("{backend} kernel '{entry}' missing signature '{sig}'"));
    let after_sig = &src[sig_pos + sig.len()..];
    let close_paren = after_sig
        .find(')')
        .unwrap_or_else(|| panic!("{backend} kernel '{entry}' parameter list missing ')'"));
    let params = after_sig[..close_paren].trim();
    assert!(
        !params.is_empty(),
        "{backend} kernel '{entry}' must declare typed parameters"
    );
    let after_params = after_sig[close_paren + 1..].trim_start();
    assert!(
        after_params.starts_with('{'),
        "{backend} kernel '{entry}' signature must be followed by a function body"
    );
    assert_balanced_delimiters(backend, entry, src);
}

// ============================================================================
// 1. Standalone 56-Kernel CUDA & ROCm Catalog Audits
// ============================================================================

#[test]
fn cuda_and_rocm_full_kernel_catalogs_have_56_unique_valid_standalone_kernels() {
    let cuda_cat = cuda::full_kernel_catalog();
    let cuda_names = cuda::cuda_kernel_names();
    assert_eq!(cuda_cat.len(), 56, "CUDA catalog must have 56 kernels");
    assert_eq!(
        cuda_names.len(),
        56,
        "CUDA kernel name list must have 56 entries"
    );

    let mut cuda_seen = HashSet::new();
    for (entry, src) in &cuda_cat {
        assert!(
            cuda_seen.insert(*entry),
            "Duplicate CUDA kernel entry '{entry}'"
        );
        assert_valid_kernel_entry("CUDA", entry, src);
    }
    assert_eq!(cuda_seen.len(), 56);

    let rocm_cat = rocm::kernels::full_kernel_catalog();
    let rocm_names = rocm::kernels::rocm_kernel_names();
    assert_eq!(rocm_cat.len(), 56, "ROCm catalog must have 56 kernels");
    assert_eq!(
        rocm_names.len(),
        56,
        "ROCm kernel name list must have 56 entries"
    );

    let mut rocm_seen = HashSet::new();
    for (entry, src) in rocm_cat {
        assert!(
            rocm_seen.insert(*entry),
            "Duplicate ROCm kernel entry '{entry}'"
        );
        assert_valid_kernel_entry("ROCm", entry, src);
    }
    assert_eq!(rocm_seen.len(), 56);
}

// ============================================================================
// 2. Native Zero-Fallback Routing Across F32 / F16 / BF16 / FP8 / Complex64
// ============================================================================

#[test]
fn wave12_native_cuda_and_rocm_zero_fallback_routing_all_supported_dtypes() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cuda_ord = 920usize;
    let rocm_ord = 921usize;
    let _cuda_guard = MockCudaContextGuard::install(cuda_ord);
    let _rocm_guard = MockRocmContextGuard::install(rocm_ord);

    let before = execution_stats();

    let s23 = Shape::new(&[2, 3]);
    let st23 = Strides::contiguous(&s23);
    let s2 = Shape::new(&[2]);
    let st2 = Strides::contiguous(&s2);
    let s4 = Shape::new(&[4]);
    let st4 = Strides::contiguous(&s4);

    for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
        // --- A. Full Wave 12 F32 routing suite ---
        let x =
            StorageBuffer::from_bytes(dev, &f32_bytes(&[1.0, 2.0, 2.0, 0.0, 3.0, 4.0])).expect("x");
        let y = StorageBuffer::from_bytes(dev, &f32_bytes(&[2.0, 4.0])).expect("y");
        let go = StorageBuffer::from_bytes(dev, &f32_bytes(&[1.0, 2.0])).expect("go");
        let xv = view(&x, &s23, &st23, DType::F32);
        let yv = view(&y, &s2, &st2, DType::F32);
        let gov = view(&go, &s2, &st2, DType::F32);

        let lse = run_logsumexp(xv, 1, false).expect("logsumexp");
        assert_eq!(lse.device(), dev);
        let lse_v = view(&lse, &s2, &st2, DType::F32);
        let lse_bwd = try_run_logsumexp_backward_gpu(gov, xv, lse_v, 1)
            .expect("native lse bwd route")
            .expect("lse bwd ok");
        assert_eq!(lse_bwd.device(), dev);

        let amax = run_amax(xv, 1, false).expect("amax");
        let amin = run_amin(xv, 1, false).expect("amin");
        let abwd = run_amax_amin_backward(gov, xv, yv, 1).expect("amax_amin_bwd");
        let pr = run_prod(xv, 1, false).expect("prod");
        let pbwd = run_prod_backward(gov, xv, 1).expect("prod_bwd");
        let acm = run_addcmul(xv, xv, xv, 0.5).expect("addcmul");
        let acd = run_addcdiv(xv, xv, xv, 0.5).expect("addcdiv");
        for buf in [&amax, &amin, &abwd, &pr, &pbwd, &acm, &acd] {
            assert_eq!(buf.device(), dev);
        }
        assert_eq!(amax.copy_to_host_f32().expect("amax"), vec![2.0, 4.0]);
        assert_eq!(amin.copy_to_host_f32().expect("amin"), vec![1.0, 0.0]);
        assert_eq!(pr.copy_to_host_f32().expect("prod"), vec![4.0, 0.0]);
        assert_eq!(
            pbwd.copy_to_host_f32().expect("prod_bwd"),
            vec![4.0, 2.0, 2.0, 24.0, 0.0, 0.0]
        );

        let (_, nsum) = run_nan_reduce_dim(xv, 1, false, false).expect("nansum");
        let (_, nmean) = run_nan_reduce_dim(xv, 1, false, true).expect("nanmean");
        let fin = run_dropin_pred(DropinPredOp::IsFinite, xv).expect("isfinite");
        let ntn = run_nan_to_num(xv, 0.0, 1.0, -1.0).expect("nan_to_num");
        assert_eq!(nsum.device(), dev);
        assert_eq!(nmean.device(), dev);
        assert_eq!(fin.device(), dev);
        assert_eq!(ntn.device(), dev);
        // Strided integer `nan_to_num` must also execute natively with zero CPU fallback.
        let i_buf =
            StorageBuffer::from_bytes(dev, &i32_bytes(&[10, 20, 30, 40, 50, 60])).expect("i32");
        let s32 = Shape::new(&[3, 2]);
        let st_t = Strides::new(&[1, 3]);
        let ntn_i32 = run_nan_to_num(view(&i_buf, &s32, &st_t, DType::I32), 0.0, 1.0, -1.0)
            .expect("strided i32 nan_to_num");
        assert_eq!(ntn_i32.device(), dev);
        let ntn_i32_vals: Vec<i32> = ntn_i32
            .copy_to_host_bytes()
            .expect("d2h i32")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        assert_eq!(ntn_i32_vals, vec![10, 40, 20, 50, 30, 60]);

        let idx = StorageBuffer::from_bytes(dev, &i32_bytes(&[0, 1, 1, 0, 2, 2])).expect("idx");
        let idxv = view(&idx, &s23, &st23, DType::I32);
        let sr = run_scatter_reduce(xv, 1, idxv, xv, ScatterReduceMode::Sum, true)
            .expect("scatter_reduce");
        let srv = view(&sr, &s23, &st23, DType::F32);
        let (sgi, sgs) =
            run_scatter_reduce_backward(xv, xv, srv, 1, idxv, xv, ScatterReduceMode::Sum, true)
                .expect("scatter_reduce_bwd");
        assert_eq!(sr.device(), dev);
        assert_eq!(sgi.device(), dev);
        assert_eq!(sgs.device(), dev);

        let (seg_sh, seg_out) = run_segment_reduce(xv, &[1, 1], 0, SegmentReduceMode::Sum, None)
            .expect("segment_reduce");
        assert_eq!(seg_sh, s23);
        let seg_ov = view(&seg_out, &s23, &st23, DType::F32);
        let seg_gd =
            run_segment_reduce_backward(xv, xv, seg_ov, &[1, 1], 0, SegmentReduceMode::Sum, None)
                .expect("segment_reduce_bwd");
        assert_eq!(seg_gd.device(), dev);

        let (_, mv, mi) = run_median_dim(xv, 1, false, false).expect("median");
        let (_, kv, ki) = run_kthvalue_dim(xv, 2, 1, false).expect("kthvalue");
        let (_, modv, modi) = run_mode_dim(xv, 1, false).expect("mode");
        let (_, qv) = run_quantile_dim(xv, &[0.5], 1, false, QuantileInterp::Linear, false)
            .expect("quantile");
        for buf in [&mv, &mi, &kv, &ki, &modv, &modi, &qv] {
            assert_eq!(buf.device(), dev);
        }

        let sc3 = Shape::new(&[1, 1, 2, 2, 2]);
        let stc3 = Strides::contiguous(&sc3);
        let c3x = StorageBuffer::from_bytes(dev, &f32_bytes(&[1.0; 8])).expect("c3x");
        let c3w = StorageBuffer::from_bytes(dev, &f32_bytes(&[1.0; 8])).expect("c3w");
        let (_, c3_o) = run_conv3d(
            view(&c3x, &sc3, &stc3, DType::F32),
            view(&c3w, &sc3, &stc3, DType::F32),
            None,
            Conv3dParams::default(),
        )
        .expect("conv3d");
        assert_eq!(c3_o.device(), dev);

        let sct = Shape::new(&[1, 1, 2, 2]);
        let stct = Strides::contiguous(&sct);
        let ctx_b = StorageBuffer::from_bytes(dev, &f32_bytes(&[1.0; 4])).expect("ctx");
        let ctw_b = StorageBuffer::from_bytes(dev, &f32_bytes(&[1.0; 4])).expect("ctw");
        let (_, ct_o) = run_conv_transpose2d(
            view(&ctx_b, &sct, &stct, DType::F32),
            view(&ctw_b, &sct, &stct, DType::F32),
            None,
            ConvTranspose2dParams::default(),
        )
        .expect("conv_transpose2d");
        assert_eq!(ct_o.device(), dev);

        let sth = Shape::new(&[1, 2, 3]);
        let stth = Strides::contiguous(&sth);
        let th_b = StorageBuffer::from_bytes(dev, &f32_bytes(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
            .expect("theta");
        let (ag_sh, ag_o) =
            run_affine_grid(view(&th_b, &sth, &stth, DType::F32), &[1, 1, 2, 2], false)
                .expect("affine_grid");
        let stag = Strides::contiguous(&ag_sh);
        let (_, gs_o) = run_grid_sample(
            view(&ctx_b, &sct, &stct, DType::F32),
            view(&ag_o, &ag_sh, &stag, DType::F32),
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            false,
        )
        .expect("grid_sample");
        let (gs_gi, gs_gg) = run_grid_sample_backward(
            view(&gs_o, &sct, &stct, DType::F32),
            view(&ctx_b, &sct, &stct, DType::F32),
            view(&ag_o, &ag_sh, &stag, DType::F32),
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            false,
            true,
            true,
        )
        .expect("grid_sample_bwd");
        assert_eq!(gs_gi.expect("gi").device(), dev);
        assert_eq!(gs_gg.expect("gg").device(), dev);

        let scrow = Shape::new(&[3]);
        let stcrow = Strides::contiguous(&scrow);
        let snnz = Shape::new(&[2]);
        let stnnz = Strides::contiguous(&snnz);
        let srhs = Shape::new(&[2, 2]);
        let strhs = Strides::contiguous(&srhs);
        let crow = StorageBuffer::from_bytes(dev, &i32_bytes(&[0, 1, 2])).expect("crow");
        let col = StorageBuffer::from_bytes(dev, &i32_bytes(&[0, 1])).expect("col");
        let vals = StorageBuffer::from_bytes(dev, &f32_bytes(&[2.0, 3.0])).expect("vals");
        let rhs = StorageBuffer::from_bytes(dev, &f32_bytes(&[1.0, 4.0, 5.0, 6.0])).expect("rhs");
        let sp = run_csr_spmm_dispatch(
            view(&crow, &scrow, &stcrow, DType::I32),
            view(&col, &snnz, &stnnz, DType::I32),
            view(&vals, &snnz, &stnnz, DType::F32),
            view(&rhs, &srhs, &strhs, DType::F32),
            2,
            2,
            2,
        )
        .expect("csr_spmm");
        assert_eq!(sp.device(), dev);

        // --- B. Low-precision native Wave 12 dtypes: F16, BF16, F8E4M3Fn, F8E5M2 ---
        for dt in [DType::F16, DType::BF16, DType::F8E4M3Fn, DType::F8E5M2] {
            let bx = StorageBuffer::from_bytes(
                dev,
                &encode_float_bytes(&[1.0, 2.0, 1.5, 0.5, 1.0, 2.0], dt),
            )
            .expect("lowp x");
            let bv = view(&bx, &s23, &st23, dt);
            assert_eq!(run_logsumexp(bv, 1, false).expect("lowp lse").device(), dev);
            assert_eq!(run_amax(bv, 1, false).expect("lowp amax").device(), dev);
            assert_eq!(run_amin(bv, 1, false).expect("lowp amin").device(), dev);
            assert_eq!(run_prod(bv, 1, false).expect("lowp prod").device(), dev);
            assert_eq!(
                run_addcmul(bv, bv, bv, 0.5).expect("lowp addcmul").device(),
                dev
            );
            assert_eq!(
                run_addcdiv(bv, bv, bv, 0.5).expect("lowp addcdiv").device(),
                dev
            );
        }

        // --- C. Native Complex64 FFT forward & inverse ---
        let cx = StorageBuffer::from_bytes(
            dev,
            &c64_bytes(&[(1.0, 0.5), (-0.5, 1.0), (2.0, -0.25), (0.0, 0.75)]),
        )
        .expect("c64 x");
        let (fsh, fdt, f_out) = dispatch_fft_1d(
            view(&cx, &s4, &st4, DType::Complex64),
            4,
            0,
            false,
            FftNorm::Backward,
        )
        .expect("c64 fft");
        assert_eq!(fsh, s4);
        assert_eq!(fdt, DType::Complex64);
        assert_eq!(f_out.device(), dev);

        let (_, ifdt, if_out) = dispatch_fft_1d(
            view(&f_out, &s4, &st4, DType::Complex64),
            4,
            0,
            true,
            FftNorm::Backward,
        )
        .expect("c64 ifft");
        assert_eq!(ifdt, DType::Complex64);
        assert_eq!(if_out.device(), dev);
    }

    let after = execution_stats();
    assert!(
        after.cuda_ops >= before.cuda_ops + 50,
        "Expected CUDA native ops to increment across F32/F16/BF16/FP8/C64 (delta={})",
        after.cuda_ops.saturating_sub(before.cuda_ops)
    );
    assert!(
        after.rocm_ops >= before.rocm_ops + 50,
        "Expected ROCm native ops to increment across F32/F16/BF16/FP8/C64 (delta={})",
        after.rocm_ops.saturating_sub(before.rocm_ops)
    );
    assert_eq!(
        after.cpu_fallback_ops, before.cpu_fallback_ops,
        "Expected zero CPU fallbacks for supported Wave 12 dtypes on mock CUDA & ROCm"
    );
}

// ============================================================================
// 3. Unsupported `F64` Clean Host Fallback & Telemetry Restoration
// ============================================================================

#[test]
fn wave12_unsupported_f64_cleanly_falls_back_and_restores_telemetry() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cuda_ord = 922usize;
    let rocm_ord = 923usize;
    let _cuda_guard = MockCudaContextGuard::install(cuda_ord);
    let _rocm_guard = MockRocmContextGuard::install(rocm_ord);

    let s23 = Shape::new(&[2, 3]);
    let st23 = Strides::contiguous(&s23);
    let raw_vals = [1.0f32, 2.0, 3.0, 2.0, 0.5, 4.0];
    let f64_raw = encode_float_bytes(&raw_vals, DType::F64);

    let before = execution_stats();
    for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
        let bx = StorageBuffer::from_bytes(dev, &f64_raw).expect("f64 x");
        let xv = view(&bx, &s23, &st23, DType::F64);

        let fb0 = execution_stats().cpu_fallback_ops;

        let lse = run_logsumexp(xv, 1, false).expect("f64 lse fallback");
        let amax = run_amax(xv, 1, false).expect("f64 amax fallback");
        let amin = run_amin(xv, 1, false).expect("f64 amin fallback");
        let pr = run_prod(xv, 1, false).expect("f64 prod fallback");
        let acm = run_addcmul(xv, xv, xv, 0.5).expect("f64 addcmul fallback");
        let acd = run_addcdiv(xv, xv, xv, 0.5).expect("f64 addcdiv fallback");

        let fb1 = execution_stats().cpu_fallback_ops;
        assert!(
            fb1 >= fb0 + 6,
            "Expected all 6 F64 ops on {dev} to record explicit host fallback (delta={})",
            fb1.saturating_sub(fb0)
        );

        assert_eq!(lse.device(), dev);
        assert_eq!(amax.device(), dev);
        assert_eq!(amin.device(), dev);
        assert_eq!(pr.device(), dev);
        assert_eq!(acm.device(), dev);
        assert_eq!(acd.device(), dev);

        assert_eq!(read_f64s(&amax), vec![3.0, 4.0]);
        assert_eq!(read_f64s(&amin), vec![1.0, 0.5]);
        assert_eq!(read_f64s(&pr), vec![6.0, 4.0]);
        assert_eq!(read_f64s(&acm), vec![1.5, 4.0, 7.5, 4.0, 0.625, 12.0]);
        assert_eq!(read_f64s(&acd), vec![1.5, 2.5, 3.5, 2.5, 1.0, 4.5]);
    }

    let after = execution_stats();
    assert!(
        after.cpu_fallback_ops >= before.cpu_fallback_ops + 12,
        "Expected >= 12 explicit F64 host fallbacks across CUDA + ROCm"
    );

    // Restore clean telemetry state after deliberate fallback test.
    reset_execution_stats();
    let restored = execution_stats();
    assert_eq!(restored.cpu_fallback_ops, 0);
    assert_eq!(restored.cuda_ops, 0);
    assert_eq!(restored.rocm_ops, 0);
}
