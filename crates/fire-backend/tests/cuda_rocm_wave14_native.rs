#![forbid(unsafe_code)]
//! Isolated integration test for Wave 14 native discrete-GPU (`Device::Cuda` / `Device::Rocm`)
//! 80-kernel standalone catalogs (+12 Wave 14 kernels per backend), zero-fallback native Wave 14
//! dispatch across FlexAttention, channels-last 2D/3D permute, `as_strided_scatter`, `conv_tbc`,
//! `fractional_max_pool2d`/`3d`, `threshold`/`rrelu`, `bsr_spmm`, and `sampled_addmm_csr`,
//! plus CUDA/ROCm device properties, `mem_get_info`, rich memory stats/summary, per-GPU RNG,
//! NVTX/ROCTX range stacks, and graceful NCCL/RCCL probes.
//!
//! Kept in its own integration-test binary so discrete-GPU telemetry assertions never race with
//! parallel OpenCL iGPU `CPU_FALLBACK_OPS` unit tests.

use std::collections::HashSet;
use std::sync::Mutex;

use fire_backend::cuda::ops_dispatch::{
    install_test_cuda_context, new_mock_cuda_context, remove_test_cuda_context,
};
use fire_backend::dispatch_flex_sparse::{
    run_as_strided_scatter, run_bsr_spmm, run_channels_last_permute, run_conv_tbc_bwd,
    run_conv_tbc_fwd, run_flex_attention_bwd, run_flex_attention_fwd,
    run_fractional_max_pool2d_bwd, run_fractional_max_pool2d_fwd, run_fractional_max_pool3d_bwd,
    run_fractional_max_pool3d_fwd, run_rrelu_bwd, run_rrelu_fwd, run_sampled_addmm_csr,
    run_threshold_bwd, run_threshold_fwd, FlexScoreModKind,
};
use fire_backend::rocm::ops_dispatch::{
    install_test_rocm_context, new_mock_rocm_context, remove_test_rocm_context,
};
use fire_backend::{cuda, execution_stats, rocm, StorageBuffer, TensorView};
use fire_types::{DType, Device, Shape, Strides};

/// Serializes telemetry-sensitive and global-hook tests inside this integration-test binary.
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

struct MockCudaPropsGuard(usize);
impl Drop for MockCudaPropsGuard {
    fn drop(&mut self) {
        let _ = cuda::remove_mock_device_properties(self.0);
    }
}

struct MockRocmPropsGuard(usize);
impl Drop for MockRocmPropsGuard {
    fn drop(&mut self) {
        let _ = rocm::remove_mock_rocm_device_properties(self.0);
    }
}

struct MockCudaMemInfoGuard(usize);
impl Drop for MockCudaMemInfoGuard {
    fn drop(&mut self) {
        let _ = cuda::remove_mock_mem_info(self.0);
    }
}

struct MockRocmMemInfoGuard(usize);
impl Drop for MockRocmMemInfoGuard {
    fn drop(&mut self) {
        let _ = rocm::remove_mock_rocm_mem_info(self.0);
    }
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f64_bytes(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i64_bytes(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bool_bytes(vals: &[bool]) -> Vec<u8> {
    vals.iter().map(|&b| u8::from(b)).collect()
}

fn read_i64s(buf: &StorageBuffer) -> Vec<i64> {
    let bytes = buf.copy_to_host_bytes().expect("d2h i64");
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

fn read_f64s(buf: &StorageBuffer) -> Vec<f64> {
    let bytes = buf.copy_to_host_bytes().expect("d2h f64");
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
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

fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        got.len(),
        expected.len()
    );
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if e.is_infinite() && e.is_sign_negative() {
            assert!(
                g.is_infinite() && g.is_sign_negative(),
                "{label}[{i}]: expected -inf, got {g}"
            );
            continue;
        }
        assert!(
            g.is_finite() && (g - e).abs() <= tol,
            "{label}[{i}]: got {g}, expected {e}, diff={} (tol={tol})",
            (g - e).abs()
        );
    }
}

/// Validates balanced `{}`, `()`, and `[]` delimiters while ignoring C/C++ comments and literals.
fn assert_balanced_delimiters(backend: &str, entry: &str, src: &str) {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut brace_depth: isize = 0;
    let mut paren_depth: isize = 0;
    let mut bracket_depth: isize = 0;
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
            b'[' => bracket_depth += 1,
            b']' => {
                bracket_depth -= 1;
                assert!(
                    bracket_depth >= 0,
                    "{backend} kernel '{entry}' has unmatched ']'"
                );
            }
            _ => {}
        }
        i += 1;
    }

    assert!(
        !in_string,
        "{backend} kernel '{entry}' has unterminated string"
    );
    assert!(!in_char, "{backend} kernel '{entry}' has unterminated char");
    assert_eq!(
        brace_depth, 0,
        "{backend} kernel '{entry}' has unclosed '{{' (depth={brace_depth})"
    );
    assert_eq!(
        paren_depth, 0,
        "{backend} kernel '{entry}' has unclosed '(' (depth={paren_depth})"
    );
    assert_eq!(
        bracket_depth, 0,
        "{backend} kernel '{entry}' has unclosed '[' (depth={bracket_depth})"
    );
}

fn assert_valid_kernel_entry(backend: &str, entry: &str, src: &str) {
    assert!(!entry.is_empty(), "{backend} kernel name must be non-empty");
    assert!(
        !src.is_empty(),
        "{backend} kernel '{entry}' source is empty"
    );
    assert!(
        !src.contains("#include"),
        "{backend} kernel '{entry}' must compile standalone with zero #include directives"
    );
    let lower = src.to_ascii_lowercase();
    for forbidden in ["todo", "fixme", "unimplemented", "placeholder"] {
        assert!(
            !lower.contains(forbidden),
            "{backend} kernel '{entry}' must not contain placeholder marker '{forbidden}'"
        );
    }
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
// 1. Standalone 80-Kernel CUDA & ROCm Catalog Parity Audit (`68 + 12 = 80`)
// ============================================================================

#[test]
fn wave14_cuda_and_rocm_80_kernel_catalogs_are_unique_standalone_and_placeholder_free() {
    let expected_cuda_w14 = [
        "fire_cuda_flex_attention_fwd_f32",
        "fire_cuda_flex_attention_bwd_f32",
        "fire_cuda_channels_last_2d_permute",
        "fire_cuda_channels_last_3d_permute",
        "fire_cuda_as_strided_scatter",
        "fire_cuda_conv_tbc_fwd_f32",
        "fire_cuda_conv_tbc_bwd_f32",
        "fire_cuda_fractional_max_pool2d_fwd_f32",
        "fire_cuda_fractional_max_pool2d_bwd_f32",
        "fire_cuda_bsr_spmm_f32",
        "fire_cuda_sampled_addmm_csr_f32",
        "fire_cuda_rrelu_threshold_f32",
    ];
    let expected_rocm_w14 = [
        "fire_rocm_flex_attention_fwd_f32",
        "fire_rocm_flex_attention_bwd_f32",
        "fire_rocm_channels_last_2d_permute",
        "fire_rocm_channels_last_3d_permute",
        "fire_rocm_as_strided_scatter",
        "fire_rocm_conv_tbc_fwd_f32",
        "fire_rocm_conv_tbc_bwd_f32",
        "fire_rocm_fractional_max_pool2d_fwd_f32",
        "fire_rocm_fractional_max_pool2d_bwd_f32",
        "fire_rocm_bsr_spmm_f32",
        "fire_rocm_sampled_addmm_csr_f32",
        "fire_rocm_rrelu_threshold_f32",
    ];

    assert_eq!(cuda::WAVE14_CUDA_KERNELS.len(), 12);
    assert_eq!(rocm::WAVE14_ROCM_KERNELS.len(), 12);
    assert_eq!(cuda::wave14_cuda_kernel_catalog().len(), 12);
    assert_eq!(rocm::wave14_rocm_kernel_catalog().len(), 12);

    let cuda_w14_names: Vec<&str> = cuda::WAVE14_CUDA_KERNELS.iter().map(|(n, _)| *n).collect();
    let rocm_w14_names: Vec<&str> = rocm::WAVE14_ROCM_KERNELS.iter().map(|(n, _)| *n).collect();
    assert_eq!(cuda_w14_names, expected_cuda_w14);
    assert_eq!(rocm_w14_names, expected_rocm_w14);

    let cuda_cat = cuda::cuda_full_kernel_catalog();
    let rocm_cat = rocm::rocm_full_kernel_catalog();
    assert_eq!(cuda_cat.len(), 80);
    assert_eq!(rocm_cat.len(), 80);
    assert_eq!(cuda::cuda_kernel_catalog_count(), 80);
    assert_eq!(rocm::rocm_kernel_catalog_count(), 80);
    assert_eq!(cuda_cat.len(), rocm_cat.len());

    let mut cuda_seen = HashSet::new();
    for (entry, src) in &cuda_cat {
        assert!(
            cuda_seen.insert(*entry),
            "Duplicate CUDA kernel entry '{entry}'"
        );
        assert_valid_kernel_entry("CUDA", entry, src);
    }
    assert_eq!(cuda_seen.len(), 80);

    let mut rocm_seen = HashSet::new();
    for (entry, src) in &rocm_cat {
        assert!(
            rocm_seen.insert(*entry),
            "Duplicate ROCm kernel entry '{entry}'"
        );
        assert_valid_kernel_entry("ROCm", entry, src);
    }
    assert_eq!(rocm_seen.len(), 80);
}

// ============================================================================
// 2. Mock CUDA & ROCm Native Wave 14 Dispatch (`cpu_fallback_ops == 0`)
// ============================================================================

#[test]
fn wave14_mock_cuda_and_rocm_native_dispatch_matches_cpu_with_zero_fallback() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cuda_ord = 940usize;
    let rocm_ord = 941usize;
    let _cuda_guard = MockCudaContextGuard::install(cuda_ord);
    let _rocm_guard = MockRocmContextGuard::install(rocm_ord);

    // ------------------------------------------------------------------------
    // Shared test inputs & CPU reference baselines (computed before GPU snapshots)
    // ------------------------------------------------------------------------

    // A. FlexAttention (GQA: B=1, Hq=2, Hkv=1, Tq=3, Tk=3, D=2)
    let q_sh = Shape::new(&[1, 2, 3, 2]);
    let kv_sh = Shape::new(&[1, 1, 3, 2]);
    let lse_sh = Shape::new(&[1, 2, 3]);
    let bias_sh = Shape::new(&[1, 1, 3, 3]);
    let bm_sh = Shape::new(&[1, 1, 3, 3]);
    let doc1d_sh = Shape::new(&[3]);
    let doc2d_sh = Shape::new(&[1, 3]);
    let sl_sh = Shape::new(&[2]);
    let q_st = Strides::contiguous(&q_sh);
    let kv_st = Strides::contiguous(&kv_sh);
    let lse_st = Strides::contiguous(&lse_sh);
    let bias_st = Strides::contiguous(&bias_sh);
    let bm_st = Strides::contiguous(&bm_sh);
    let doc1d_st = Strides::contiguous(&doc1d_sh);
    let doc2d_st = Strides::contiguous(&doc2d_sh);
    let sl_st = Strides::contiguous(&sl_sh);

    let q_vals = [
        0.3f32, -0.4, 0.5, 0.2, -0.1, 0.7, 0.2, 0.6, -0.3, 0.4, 0.8, -0.2,
    ];
    let k_vals = [0.4f32, 0.1, -0.2, 0.5, 0.6, -0.3];
    let v_vals = [1.0f32, 0.5, -0.5, 0.8, 0.2, -0.4];
    let go_vals = [
        0.2f32, -0.3, 0.4, 0.1, -0.5, 0.6, 0.3, -0.1, 0.2, 0.5, -0.4, 0.7,
    ];
    let bias_vals = [0.1f32, -0.2, 0.05, 0.0, 0.15, -0.1, 0.2, 0.0, -0.05];
    let doc_vals = [0i32, 0, 1];
    let slopes_vals = [0.25f32, 0.5];
    // Lower-triangular block mask (3x3 -> block_size 1x1) for causal ALiBi parity.
    let causal_bm_vals = [true, false, false, true, true, false, true, true, true];
    // All-masked row 0 block mask to verify exact 0.0 output & -inf LSE.
    let all_masked_bm_vals = [false, false, false, true, true, false, true, true, true];

    let cpu_q = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&q_vals)).expect("cpu q");
    let cpu_k = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&k_vals)).expect("cpu k");
    let cpu_v = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&v_vals)).expect("cpu v");
    let cpu_go = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&go_vals)).expect("cpu go");
    let cpu_bias =
        StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&bias_vals)).expect("cpu bias");
    let cpu_doc = StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&doc_vals)).expect("cpu doc");
    let cpu_sl =
        StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&slopes_vals)).expect("cpu slopes");
    let cpu_cbm =
        StorageBuffer::from_bytes(Device::Cpu, &bool_bytes(&causal_bm_vals)).expect("cpu cbm");
    let cpu_mbm =
        StorageBuffer::from_bytes(Device::Cpu, &bool_bytes(&all_masked_bm_vals)).expect("cpu mbm");

    type FlexCase<'a> = (
        &'a str,
        FlexScoreModKind,
        bool, // use_bias
        u8,   // mask_kind: 0=none, 1=causal_bm, 2=all_masked_bm
        u8,   // doc_kind: 0=none, 1=1d, 2=2d
        bool, // use_slopes
        f32,  // scale
        f32,  // softcap
        i32,  // window
    );
    let flex_cases: Vec<FlexCase<'_>> = vec![
        (
            "noop",
            FlexScoreModKind::Noop,
            false,
            0,
            0,
            false,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0,
        ),
        (
            "causal",
            FlexScoreModKind::Causal,
            false,
            0,
            0,
            false,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0,
        ),
        (
            "sliding_window",
            FlexScoreModKind::SlidingWindow,
            false,
            0,
            0,
            false,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            2,
        ),
        (
            "alibi_causal_mask",
            FlexScoreModKind::Alibi,
            false,
            1,
            0,
            true,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0,
        ),
        (
            "softcap",
            FlexScoreModKind::Softcap,
            false,
            0,
            0,
            false,
            0.7,
            2.0,
            0,
        ),
        (
            "softcap_causal",
            FlexScoreModKind::SoftcapCausal,
            false,
            0,
            0,
            false,
            0.7,
            1.5,
            0,
        ),
        (
            "doc_mask_1d",
            FlexScoreModKind::DocumentMask,
            false,
            0,
            1,
            false,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0,
        ),
        (
            "doc_mask_2d",
            FlexScoreModKind::DocumentMask,
            false,
            0,
            2,
            false,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0,
        ),
        (
            "bias_tensor",
            FlexScoreModKind::BiasTensor,
            true,
            0,
            0,
            false,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0,
        ),
        (
            "all_masked_row",
            FlexScoreModKind::Noop,
            false,
            2,
            0,
            false,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0,
        ),
    ];

    type FlexRef = (
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Option<Vec<f32>>,
    );
    let mut flex_refs: Vec<FlexRef> = Vec::with_capacity(flex_cases.len());
    for &(name, mode, use_b, mask_k, doc_k, use_sl, sc, cap, win) in &flex_cases {
        let bv = use_b.then(|| view(&cpu_bias, &bias_sh, &bias_st, DType::F32));
        let mv = match mask_k {
            1 => Some(view(&cpu_cbm, &bm_sh, &bm_st, DType::Bool)),
            2 => Some(view(&cpu_mbm, &bm_sh, &bm_st, DType::Bool)),
            _ => None,
        };
        let dv = match doc_k {
            1 => Some(view(&cpu_doc, &doc1d_sh, &doc1d_st, DType::I32)),
            2 => Some(view(&cpu_doc, &doc2d_sh, &doc2d_st, DType::I32)),
            _ => None,
        };
        let sv = use_sl.then(|| view(&cpu_sl, &sl_sh, &sl_st, DType::F32));
        let (out_b, lse_b) = run_flex_attention_fwd(
            view(&cpu_q, &q_sh, &q_st, DType::F32),
            view(&cpu_k, &kv_sh, &kv_st, DType::F32),
            view(&cpu_v, &kv_sh, &kv_st, DType::F32),
            bv,
            mv,
            dv,
            sv,
            mode,
            sc,
            cap,
            win,
        )
        .unwrap_or_else(|e| panic!("cpu flex fwd {name}: {e}"));
        let (dq_b, dk_b, dv_b, db_b) = run_flex_attention_bwd(
            view(&cpu_go, &q_sh, &q_st, DType::F32),
            view(&cpu_q, &q_sh, &q_st, DType::F32),
            view(&cpu_k, &kv_sh, &kv_st, DType::F32),
            view(&cpu_v, &kv_sh, &kv_st, DType::F32),
            view(&out_b, &q_sh, &q_st, DType::F32),
            view(&lse_b, &lse_sh, &lse_st, DType::F32),
            bv,
            mv,
            dv,
            sv,
            mode,
            sc,
            cap,
            win,
        )
        .unwrap_or_else(|e| panic!("cpu flex bwd {name}: {e}"));
        flex_refs.push((
            out_b.copy_to_host_f32().expect("ref out"),
            lse_b.copy_to_host_f32().expect("ref lse"),
            dq_b.copy_to_host_f32().expect("ref dq"),
            dk_b.copy_to_host_f32().expect("ref dk"),
            dv_b.copy_to_host_f32().expect("ref dv"),
            db_b.map(|b| b.copy_to_host_f32().expect("ref db")),
        ));
    }

    // B. Channels-last 2D & 3D + padded arbitrary strides
    let cl4_sh = Shape::new(&[1, 2, 2, 3]);
    let cl4_contig = Strides::contiguous(&cl4_sh);
    let cl4_nhwc_st = Strides::new(&[12, 1, 6, 2]);
    let cl4_vals: Vec<f32> = (0..12).map(|i| i as f32 + 0.5).collect();
    let cl5_sh = Shape::new(&[1, 2, 2, 2, 2]);
    let cl5_contig = Strides::contiguous(&cl5_sh);
    let cl5_ndhwc_st = Strides::new(&[16, 1, 8, 4, 2]);
    let cl5_vals: Vec<f32> = (0..16).map(|i| i as f32 - 3.25).collect();
    let cl_pad_sh = Shape::new(&[2, 2]);
    let cl_pad_st = Strides::contiguous(&cl_pad_sh);
    let cl_pad_dst_st = [4usize, 1];
    let cl_pad_vals = [1.0f32, 2.0, 3.0, 4.0];

    let (cl4_to_ref, cl4_back_ref, cl5_to_ref, cl5_back_ref, cl_pad_ref) = {
        let b4 = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&cl4_vals)).expect("cl4 cpu");
        let nhwc = run_channels_last_permute(
            view(&b4, &cl4_sh, &cl4_contig, DType::F32),
            cl4_nhwc_st.as_slice(),
            12,
        )
        .expect("cpu cl4 to");
        let back = run_channels_last_permute(
            view(&nhwc, &cl4_sh, &cl4_nhwc_st, DType::F32),
            cl4_contig.as_slice(),
            12,
        )
        .expect("cpu cl4 back");
        let b5 = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&cl5_vals)).expect("cl5 cpu");
        let ndhwc = run_channels_last_permute(
            view(&b5, &cl5_sh, &cl5_contig, DType::F32),
            cl5_ndhwc_st.as_slice(),
            16,
        )
        .expect("cpu cl5 to");
        let back5 = run_channels_last_permute(
            view(&ndhwc, &cl5_sh, &cl5_ndhwc_st, DType::F32),
            cl5_contig.as_slice(),
            16,
        )
        .expect("cpu cl5 back");
        let bp = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&cl_pad_vals)).expect("clp cpu");
        let padded = run_channels_last_permute(
            view(&bp, &cl_pad_sh, &cl_pad_st, DType::F32),
            &cl_pad_dst_st,
            8,
        )
        .expect("cpu cl pad");
        (
            nhwc.copy_to_host_f32().expect("nhwc"),
            back.copy_to_host_f32().expect("back"),
            ndhwc.copy_to_host_f32().expect("ndhwc"),
            back5.copy_to_host_f32().expect("back5"),
            padded.copy_to_host_f32().expect("padded"),
        )
    };

    // C. as_strided_scatter
    let sc_base_sh = Shape::new(&[3, 4]);
    let sc_base_st = Strides::contiguous(&sc_base_sh);
    let sc_src_sh = Shape::new(&[2, 2]);
    let sc_src_st = Strides::contiguous(&sc_src_sh);
    let sc_base_vals: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let sc_src_vals = [100.0f32, 200.0, 300.0, 400.0];
    let sc_ref = {
        let bb = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&sc_base_vals)).expect("sc b");
        let sb = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&sc_src_vals)).expect("sc s");
        run_as_strided_scatter(
            view(&bb, &sc_base_sh, &sc_base_st, DType::F32),
            view(&sb, &sc_src_sh, &sc_src_st, DType::F32),
            &[2, 2],
            &[4, 2],
            1,
        )
        .expect("cpu scatter")
        .copy_to_host_f32()
        .expect("sc ref")
    };

    // D. conv_tbc fwd & bwd (pad = 1)
    let tbc_in_sh = Shape::new(&[4, 2, 3]);
    let tbc_w_sh = Shape::new(&[3, 3, 2]);
    let tbc_b_sh = Shape::new(&[2]);
    let tbc_out_sh = Shape::new(&[4, 2, 2]);
    let tbc_in_st = Strides::contiguous(&tbc_in_sh);
    let tbc_w_st = Strides::contiguous(&tbc_w_sh);
    let tbc_b_st = Strides::contiguous(&tbc_b_sh);
    let tbc_out_st = Strides::contiguous(&tbc_out_sh);
    let tbc_in_vals: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.21 - 1.1).sin()).collect();
    let tbc_w_vals: Vec<f32> = (0..18).map(|i| ((i as f32) * 0.37 + 0.4).cos()).collect();
    let tbc_b_vals = [0.25f32, -0.75];
    let tbc_go_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.15 - 0.6).collect();
    let (tbc_fwd_ref, tbc_dx_ref, tbc_dw_ref, tbc_db_ref) = {
        let xi = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&tbc_in_vals)).expect("xi");
        let wi = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&tbc_w_vals)).expect("wi");
        let bi = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&tbc_b_vals)).expect("bi");
        let go = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&tbc_go_vals)).expect("go");
        let fwd = run_conv_tbc_fwd(
            view(&xi, &tbc_in_sh, &tbc_in_st, DType::F32),
            view(&wi, &tbc_w_sh, &tbc_w_st, DType::F32),
            view(&bi, &tbc_b_sh, &tbc_b_st, DType::F32),
            1,
        )
        .expect("cpu tbc fwd");
        let (dx, dw, db) = run_conv_tbc_bwd(
            view(&go, &tbc_out_sh, &tbc_out_st, DType::F32),
            view(&xi, &tbc_in_sh, &tbc_in_st, DType::F32),
            view(&wi, &tbc_w_sh, &tbc_w_st, DType::F32),
            1,
        )
        .expect("cpu tbc bwd");
        (
            fwd.copy_to_host_f32().expect("fwd"),
            dx.copy_to_host_f32().expect("dx"),
            dw.copy_to_host_f32().expect("dw"),
            db.copy_to_host_f32().expect("db"),
        )
    };

    // E. fractional_max_pool2d & 3d fwd/bwd
    let f2_sh = Shape::new(&[1, 2, 5, 5]);
    let f2_st = Strides::contiguous(&f2_sh);
    let f2_out_sh = Shape::new(&[1, 2, 3, 3]);
    let f2_out_st = Strides::contiguous(&f2_out_sh);
    let rs2_sh = Shape::new(&[1, 2, 2]);
    let rs2_st = Strides::contiguous(&rs2_sh);
    let f2_vals: Vec<f32> = (0..50).map(|i| ((i as f32) * 0.43).sin() * 5.0).collect();
    let rs2_vals = [0.25f32, 0.75, 0.5, 0.125];
    let f2_go_vals: Vec<f32> = (0..18).map(|i| (i as f32) * 0.2 + 0.1).collect();
    let (f2_out_ref, f2_idx_ref, f2_gi_ref) = {
        let bx = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&f2_vals)).expect("f2 x");
        let br = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&rs2_vals)).expect("f2 rs");
        let bgo = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&f2_go_vals)).expect("f2 go");
        let (o, idx) = run_fractional_max_pool2d_fwd(
            view(&bx, &f2_sh, &f2_st, DType::F32),
            [2, 2],
            [3, 3],
            view(&br, &rs2_sh, &rs2_st, DType::F32),
        )
        .expect("cpu f2 fwd");
        let gi = run_fractional_max_pool2d_bwd(
            view(&bgo, &f2_out_sh, &f2_out_st, DType::F32),
            view(&idx, &f2_out_sh, &f2_out_st, DType::I64),
            [1, 2, 5, 5],
        )
        .expect("cpu f2 bwd");
        (
            o.copy_to_host_f32().expect("f2 o"),
            read_i64s(&idx),
            gi.copy_to_host_f32().expect("f2 gi"),
        )
    };

    let f3_sh = Shape::new(&[1, 1, 4, 4, 4]);
    let f3_st = Strides::contiguous(&f3_sh);
    let f3_out_sh = Shape::new(&[1, 1, 2, 2, 2]);
    let f3_out_st = Strides::contiguous(&f3_out_sh);
    let rs3_sh = Shape::new(&[1, 1, 3]);
    let rs3_st = Strides::contiguous(&rs3_sh);
    let f3_vals: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.29).cos() * 4.0).collect();
    let rs3_vals = [0.5f32, 0.25, 0.75];
    let f3_go_vals: Vec<f32> = (0..8).map(|i| (i as f32) + 0.5).collect();
    let (f3_out_ref, f3_idx_ref, f3_gi_ref) = {
        let bx = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&f3_vals)).expect("f3 x");
        let br = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&rs3_vals)).expect("f3 rs");
        let bgo = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&f3_go_vals)).expect("f3 go");
        let (o, idx) = run_fractional_max_pool3d_fwd(
            view(&bx, &f3_sh, &f3_st, DType::F32),
            [2, 2, 2],
            [2, 2, 2],
            view(&br, &rs3_sh, &rs3_st, DType::F32),
        )
        .expect("cpu f3 fwd");
        let gi = run_fractional_max_pool3d_bwd(
            view(&bgo, &f3_out_sh, &f3_out_st, DType::F32),
            view(&idx, &f3_out_sh, &f3_out_st, DType::I64),
            [1, 1, 4, 4, 4],
        )
        .expect("cpu f3 bwd");
        (
            o.copy_to_host_f32().expect("f3 o"),
            read_i64s(&idx),
            gi.copy_to_host_f32().expect("f3 gi"),
        )
    };

    // F. Threshold & RReLU fwd/bwd (plus F64 on-device cast verification)
    let act_sh = Shape::new(&[6]);
    let act_st = Strides::contiguous(&act_sh);
    let act_vals = [-2.5f32, -0.5, 0.0, 0.5, 1.5, 3.0];
    let act_go_vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let noise_vals = [0.15f32, 0.25, 0.35, 0.45, 0.55, 0.65];
    let act_f64_vals: Vec<f64> = act_vals.iter().map(|&v| f64::from(v)).collect();
    let (th_fwd_ref, th_bwd_ref, rr_fwd_ref, rr_bwd_ref, th_f64_ref) = {
        let bx = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&act_vals)).expect("act x");
        let bgo = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&act_go_vals)).expect("act go");
        let bn = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&noise_vals)).expect("act n");
        let bx64 =
            StorageBuffer::from_bytes(Device::Cpu, &f64_bytes(&act_f64_vals)).expect("act x64");
        let tf = run_threshold_fwd(view(&bx, &act_sh, &act_st, DType::F32), 0.5, -1.0)
            .expect("cpu th fwd");
        let tb = run_threshold_bwd(
            view(&bgo, &act_sh, &act_st, DType::F32),
            view(&bx, &act_sh, &act_st, DType::F32),
            0.5,
        )
        .expect("cpu th bwd");
        let rf = run_rrelu_fwd(
            view(&bx, &act_sh, &act_st, DType::F32),
            view(&bn, &act_sh, &act_st, DType::F32),
        )
        .expect("cpu rr fwd");
        let rb = run_rrelu_bwd(
            view(&bgo, &act_sh, &act_st, DType::F32),
            view(&bx, &act_sh, &act_st, DType::F32),
            view(&bn, &act_sh, &act_st, DType::F32),
        )
        .expect("cpu rr bwd");
        let tf64 = run_threshold_fwd(view(&bx64, &act_sh, &act_st, DType::F64), 0.5, -1.0)
            .expect("cpu th f64");
        (
            tf.copy_to_host_f32().expect("tf"),
            tb.copy_to_host_f32().expect("tb"),
            rf.copy_to_host_f32().expect("rf"),
            rb.copy_to_host_f32().expect("rb"),
            read_f64s(&tf64),
        )
    };

    // G. BSR SpMM & Sampled AddMM CSR (verifying non-equal beta/alpha order!)
    let bsr_crow_sh = Shape::new(&[3]);
    let bsr_col_sh = Shape::new(&[3]);
    let bsr_val_sh = Shape::new(&[3, 2, 2]);
    let bsr_dense_sh = Shape::new(&[4, 3]);
    let bsr_crow_st = Strides::contiguous(&bsr_crow_sh);
    let bsr_col_st = Strides::contiguous(&bsr_col_sh);
    let bsr_val_st = Strides::contiguous(&bsr_val_sh);
    let bsr_dense_st = Strides::contiguous(&bsr_dense_sh);
    let bsr_crow_vals = [0i64, 2, 3];
    let bsr_col_vals = [0i64, 1, 1];
    let bsr_val_vals: Vec<f32> = (1..=12).map(|i| i as f32 * 0.5).collect();
    let bsr_dense_vals: Vec<f32> = (1..=12).map(|i| (i as f32) - 4.5).collect();
    let bsr_ref = {
        let cr = StorageBuffer::from_bytes(Device::Cpu, &i64_bytes(&bsr_crow_vals)).expect("cr");
        let cl = StorageBuffer::from_bytes(Device::Cpu, &i64_bytes(&bsr_col_vals)).expect("cl");
        let vl = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&bsr_val_vals)).expect("vl");
        let dn = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&bsr_dense_vals)).expect("dn");
        run_bsr_spmm(
            view(&cr, &bsr_crow_sh, &bsr_crow_st, DType::I64),
            view(&cl, &bsr_col_sh, &bsr_col_st, DType::I64),
            view(&vl, &bsr_val_sh, &bsr_val_st, DType::F32),
            view(&dn, &bsr_dense_sh, &bsr_dense_st, DType::F32),
            2,
            2,
            2,
            3,
        )
        .expect("cpu bsr")
        .copy_to_host_f32()
        .expect("bsr ref")
    };

    let csr_crow_sh = Shape::new(&[4]);
    let csr_nnz_sh = Shape::new(&[3]);
    let m1_sh = Shape::new(&[3, 2]);
    let m2_sh = Shape::new(&[2, 3]);
    let csr_crow_st = Strides::contiguous(&csr_crow_sh);
    let csr_nnz_st = Strides::contiguous(&csr_nnz_sh);
    let m1_st = Strides::contiguous(&m1_sh);
    let m2_st = Strides::contiguous(&m2_sh);
    let csr_crow_vals = [0i32, 2, 2, 3]; // empty row 1
    let csr_col_vals = [0i32, 2, 1];
    let csr_val_vals = [10.0f32, -5.0, 20.0];
    let m1_vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, -1.0];
    let m2_vals = [2.0f32, 1.0, -3.0, 4.0, 5.0, 0.5];
    let sddmm_beta = 0.25f32;
    let sddmm_alpha = 2.5f32;
    let sddmm_ref = {
        let cr = StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&csr_crow_vals)).expect("cr");
        let cl = StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&csr_col_vals)).expect("cl");
        let vl = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&csr_val_vals)).expect("vl");
        let m1 = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&m1_vals)).expect("m1");
        let m2 = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&m2_vals)).expect("m2");
        run_sampled_addmm_csr(
            view(&cr, &csr_crow_sh, &csr_crow_st, DType::I32),
            view(&cl, &csr_nnz_sh, &csr_nnz_st, DType::I32),
            view(&vl, &csr_nnz_sh, &csr_nnz_st, DType::F32),
            view(&m1, &m1_sh, &m1_st, DType::F32),
            view(&m2, &m2_sh, &m2_st, DType::F32),
            3,
            2,
            3,
            sddmm_beta,
            sddmm_alpha,
        )
        .expect("cpu sddmm")
        .copy_to_host_f32()
        .expect("sddmm ref")
    };

    // ------------------------------------------------------------------------
    // Execute ALL 16 Wave 14 ops natively on BOTH mock CUDA and mock ROCm
    // ------------------------------------------------------------------------
    let mut alibi_default_outputs: Vec<Vec<f32>> = Vec::new();

    for (label, dev, expect_cuda) in [
        ("CUDA", Device::Cuda(cuda_ord), true),
        ("ROCm", Device::Rocm(rocm_ord), false),
    ] {
        let before = execution_stats();

        // 1 & 2. FlexAttention fwd + bwd across all modes
        let dq_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&q_vals)).expect("q");
        let dk_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&k_vals)).expect("k");
        let dv_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&v_vals)).expect("v");
        let dgo_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&go_vals)).expect("go");
        let dbias_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&bias_vals)).expect("bias");
        let ddoc_buf = StorageBuffer::from_bytes(dev, &i32_bytes(&doc_vals)).expect("doc");
        let dsl_buf = StorageBuffer::from_bytes(dev, &f32_bytes(&slopes_vals)).expect("sl");
        let dcbm_buf = StorageBuffer::from_bytes(dev, &bool_bytes(&causal_bm_vals)).expect("cbm");
        let dmbm_buf =
            StorageBuffer::from_bytes(dev, &bool_bytes(&all_masked_bm_vals)).expect("mbm");

        for (idx, &(name, mode, use_b, mask_k, doc_k, use_sl, sc, cap, win)) in
            flex_cases.iter().enumerate()
        {
            let bv = use_b.then(|| view(&dbias_buf, &bias_sh, &bias_st, DType::F32));
            let mv = match mask_k {
                1 => Some(view(&dcbm_buf, &bm_sh, &bm_st, DType::Bool)),
                2 => Some(view(&dmbm_buf, &bm_sh, &bm_st, DType::Bool)),
                _ => None,
            };
            let dv = match doc_k {
                1 => Some(view(&ddoc_buf, &doc1d_sh, &doc1d_st, DType::I32)),
                2 => Some(view(&ddoc_buf, &doc2d_sh, &doc2d_st, DType::I32)),
                _ => None,
            };
            let sv = use_sl.then(|| view(&dsl_buf, &sl_sh, &sl_st, DType::F32));
            let (out_b, lse_b) = run_flex_attention_fwd(
                view(&dq_buf, &q_sh, &q_st, DType::F32),
                view(&dk_buf, &kv_sh, &kv_st, DType::F32),
                view(&dv_buf, &kv_sh, &kv_st, DType::F32),
                bv,
                mv,
                dv,
                sv,
                mode,
                sc,
                cap,
                win,
            )
            .unwrap_or_else(|e| panic!("{label} flex fwd {name}: {e}"));
            let (dq_g, dk_g, dv_g, db_g) = run_flex_attention_bwd(
                view(&dgo_buf, &q_sh, &q_st, DType::F32),
                view(&dq_buf, &q_sh, &q_st, DType::F32),
                view(&dk_buf, &kv_sh, &kv_st, DType::F32),
                view(&dv_buf, &kv_sh, &kv_st, DType::F32),
                view(&out_b, &q_sh, &q_st, DType::F32),
                view(&lse_b, &lse_sh, &lse_st, DType::F32),
                bv,
                mv,
                dv,
                sv,
                mode,
                sc,
                cap,
                win,
            )
            .unwrap_or_else(|e| panic!("{label} flex bwd {name}: {e}"));

            let (ref ro, ref rl, ref rdq, ref rdk, ref rdv, ref rdb) = flex_refs[idx];
            assert_close_f32(
                &format!("{label} flex fwd out ({name})"),
                &out_b.copy_to_host_f32().expect("out"),
                ro,
                1e-4,
            );
            assert_close_f32(
                &format!("{label} flex fwd lse ({name})"),
                &lse_b.copy_to_host_f32().expect("lse"),
                rl,
                1e-4,
            );
            assert_close_f32(
                &format!("{label} flex bwd dq ({name})"),
                &dq_g.copy_to_host_f32().expect("dq"),
                rdq,
                1e-4,
            );
            assert_close_f32(
                &format!("{label} flex bwd dk ({name})"),
                &dk_g.copy_to_host_f32().expect("dk"),
                rdk,
                1e-4,
            );
            assert_close_f32(
                &format!("{label} flex bwd dv ({name})"),
                &dv_g.copy_to_host_f32().expect("dv"),
                rdv,
                1e-4,
            );
            if let Some(exp_db) = rdb {
                let got_db = db_g
                    .expect("dbias must be Some")
                    .copy_to_host_f32()
                    .expect("dbias f32");
                assert_close_f32(
                    &format!("{label} flex bwd dbias ({name})"),
                    &got_db,
                    exp_db,
                    1e-4,
                );
            }
        }

        // Also exercise ALiBi with default slopes (`slopes = None`) for CUDA == ROCm parity.
        let (alibi_def_o, _) = run_flex_attention_fwd(
            view(&dq_buf, &q_sh, &q_st, DType::F32),
            view(&dk_buf, &kv_sh, &kv_st, DType::F32),
            view(&dv_buf, &kv_sh, &kv_st, DType::F32),
            None,
            None,
            None,
            None,
            FlexScoreModKind::Alibi,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0,
        )
        .expect("alibi default slopes");
        alibi_default_outputs.push(alibi_def_o.copy_to_host_f32().expect("alibi def f32"));

        // 3. channels_last_permute (2D, 3D, roundtrip, padded)
        let db4 = StorageBuffer::from_bytes(dev, &f32_bytes(&cl4_vals)).expect("cl4");
        let d_nhwc = run_channels_last_permute(
            view(&db4, &cl4_sh, &cl4_contig, DType::F32),
            cl4_nhwc_st.as_slice(),
            12,
        )
        .expect("cl4 to");
        assert_eq!(d_nhwc.copy_to_host_f32().expect("nhwc"), cl4_to_ref);
        let d_back4 = run_channels_last_permute(
            view(&d_nhwc, &cl4_sh, &cl4_nhwc_st, DType::F32),
            cl4_contig.as_slice(),
            12,
        )
        .expect("cl4 back");
        assert_eq!(d_back4.copy_to_host_f32().expect("back4"), cl4_back_ref);

        let db5 = StorageBuffer::from_bytes(dev, &f32_bytes(&cl5_vals)).expect("cl5");
        let d_ndhwc = run_channels_last_permute(
            view(&db5, &cl5_sh, &cl5_contig, DType::F32),
            cl5_ndhwc_st.as_slice(),
            16,
        )
        .expect("cl5 to");
        assert_eq!(d_ndhwc.copy_to_host_f32().expect("ndhwc"), cl5_to_ref);
        let d_back5 = run_channels_last_permute(
            view(&d_ndhwc, &cl5_sh, &cl5_ndhwc_st, DType::F32),
            cl5_contig.as_slice(),
            16,
        )
        .expect("cl5 back");
        assert_eq!(d_back5.copy_to_host_f32().expect("back5"), cl5_back_ref);

        let dbp = StorageBuffer::from_bytes(dev, &f32_bytes(&cl_pad_vals)).expect("clp");
        let d_pad = run_channels_last_permute(
            view(&dbp, &cl_pad_sh, &cl_pad_st, DType::F32),
            &cl_pad_dst_st,
            8,
        )
        .expect("cl pad");
        assert_eq!(d_pad.copy_to_host_f32().expect("pad"), cl_pad_ref);

        // 4. as_strided_scatter
        let d_sc_b = StorageBuffer::from_bytes(dev, &f32_bytes(&sc_base_vals)).expect("sc b");
        let d_sc_s = StorageBuffer::from_bytes(dev, &f32_bytes(&sc_src_vals)).expect("sc s");
        let d_sc = run_as_strided_scatter(
            view(&d_sc_b, &sc_base_sh, &sc_base_st, DType::F32),
            view(&d_sc_s, &sc_src_sh, &sc_src_st, DType::F32),
            &[2, 2],
            &[4, 2],
            1,
        )
        .expect("as_strided_scatter");
        assert_eq!(d_sc.copy_to_host_f32().expect("sc"), sc_ref);

        // 5 & 6. conv_tbc fwd & bwd
        let d_xi = StorageBuffer::from_bytes(dev, &f32_bytes(&tbc_in_vals)).expect("xi");
        let d_wi = StorageBuffer::from_bytes(dev, &f32_bytes(&tbc_w_vals)).expect("wi");
        let d_bi = StorageBuffer::from_bytes(dev, &f32_bytes(&tbc_b_vals)).expect("bi");
        let d_go = StorageBuffer::from_bytes(dev, &f32_bytes(&tbc_go_vals)).expect("go");
        let d_tbc_fwd = run_conv_tbc_fwd(
            view(&d_xi, &tbc_in_sh, &tbc_in_st, DType::F32),
            view(&d_wi, &tbc_w_sh, &tbc_w_st, DType::F32),
            view(&d_bi, &tbc_b_sh, &tbc_b_st, DType::F32),
            1,
        )
        .expect("tbc fwd");
        assert_close_f32(
            &format!("{label} conv_tbc fwd"),
            &d_tbc_fwd.copy_to_host_f32().expect("fwd"),
            &tbc_fwd_ref,
            1e-4,
        );
        let (d_dx, d_dw, d_db) = run_conv_tbc_bwd(
            view(&d_go, &tbc_out_sh, &tbc_out_st, DType::F32),
            view(&d_xi, &tbc_in_sh, &tbc_in_st, DType::F32),
            view(&d_wi, &tbc_w_sh, &tbc_w_st, DType::F32),
            1,
        )
        .expect("tbc bwd");
        assert_close_f32(
            &format!("{label} conv_tbc dx"),
            &d_dx.copy_to_host_f32().expect("dx"),
            &tbc_dx_ref,
            1e-4,
        );
        assert_close_f32(
            &format!("{label} conv_tbc dw"),
            &d_dw.copy_to_host_f32().expect("dw"),
            &tbc_dw_ref,
            1e-4,
        );
        assert_close_f32(
            &format!("{label} conv_tbc db"),
            &d_db.copy_to_host_f32().expect("db"),
            &tbc_db_ref,
            1e-4,
        );

        // 7 & 8. fractional_max_pool2d fwd & bwd
        let d_f2x = StorageBuffer::from_bytes(dev, &f32_bytes(&f2_vals)).expect("f2 x");
        let d_f2r = StorageBuffer::from_bytes(dev, &f32_bytes(&rs2_vals)).expect("f2 r");
        let d_f2go = StorageBuffer::from_bytes(dev, &f32_bytes(&f2_go_vals)).expect("f2 go");
        let (d_f2o, d_f2i) = run_fractional_max_pool2d_fwd(
            view(&d_f2x, &f2_sh, &f2_st, DType::F32),
            [2, 2],
            [3, 3],
            view(&d_f2r, &rs2_sh, &rs2_st, DType::F32),
        )
        .expect("f2 fwd");
        assert_close_f32(
            &format!("{label} fmp2d out"),
            &d_f2o.copy_to_host_f32().expect("f2 o"),
            &f2_out_ref,
            1e-5,
        );
        assert_eq!(read_i64s(&d_f2i), f2_idx_ref);
        let d_f2gi = run_fractional_max_pool2d_bwd(
            view(&d_f2go, &f2_out_sh, &f2_out_st, DType::F32),
            view(&d_f2i, &f2_out_sh, &f2_out_st, DType::I64),
            [1, 2, 5, 5],
        )
        .expect("f2 bwd");
        assert_close_f32(
            &format!("{label} fmp2d gi"),
            &d_f2gi.copy_to_host_f32().expect("f2 gi"),
            &f2_gi_ref,
            1e-5,
        );

        // 9 & 10. fractional_max_pool3d fwd & bwd
        let d_f3x = StorageBuffer::from_bytes(dev, &f32_bytes(&f3_vals)).expect("f3 x");
        let d_f3r = StorageBuffer::from_bytes(dev, &f32_bytes(&rs3_vals)).expect("f3 r");
        let d_f3go = StorageBuffer::from_bytes(dev, &f32_bytes(&f3_go_vals)).expect("f3 go");
        let (d_f3o, d_f3i) = run_fractional_max_pool3d_fwd(
            view(&d_f3x, &f3_sh, &f3_st, DType::F32),
            [2, 2, 2],
            [2, 2, 2],
            view(&d_f3r, &rs3_sh, &rs3_st, DType::F32),
        )
        .expect("f3 fwd");
        assert_close_f32(
            &format!("{label} fmp3d out"),
            &d_f3o.copy_to_host_f32().expect("f3 o"),
            &f3_out_ref,
            1e-5,
        );
        assert_eq!(read_i64s(&d_f3i), f3_idx_ref);
        let d_f3gi = run_fractional_max_pool3d_bwd(
            view(&d_f3go, &f3_out_sh, &f3_out_st, DType::F32),
            view(&d_f3i, &f3_out_sh, &f3_out_st, DType::I64),
            [1, 1, 4, 4, 4],
        )
        .expect("f3 bwd");
        assert_close_f32(
            &format!("{label} fmp3d gi"),
            &d_f3gi.copy_to_host_f32().expect("f3 gi"),
            &f3_gi_ref,
            1e-5,
        );

        // 11..14. threshold & rrelu fwd/bwd (+ F64 on-device cast path)
        let d_ax = StorageBuffer::from_bytes(dev, &f32_bytes(&act_vals)).expect("ax");
        let d_ago = StorageBuffer::from_bytes(dev, &f32_bytes(&act_go_vals)).expect("ago");
        let d_an = StorageBuffer::from_bytes(dev, &f32_bytes(&noise_vals)).expect("an");
        let d_ax64 = StorageBuffer::from_bytes(dev, &f64_bytes(&act_f64_vals)).expect("ax64");
        let d_tf = run_threshold_fwd(view(&d_ax, &act_sh, &act_st, DType::F32), 0.5, -1.0)
            .expect("th fwd");
        assert_eq!(d_tf.copy_to_host_f32().expect("tf"), th_fwd_ref);
        let d_tb = run_threshold_bwd(
            view(&d_ago, &act_sh, &act_st, DType::F32),
            view(&d_ax, &act_sh, &act_st, DType::F32),
            0.5,
        )
        .expect("th bwd");
        assert_eq!(d_tb.copy_to_host_f32().expect("tb"), th_bwd_ref);
        let d_rf = run_rrelu_fwd(
            view(&d_ax, &act_sh, &act_st, DType::F32),
            view(&d_an, &act_sh, &act_st, DType::F32),
        )
        .expect("rr fwd");
        assert_close_f32(
            &format!("{label} rrelu fwd"),
            &d_rf.copy_to_host_f32().expect("rf"),
            &rr_fwd_ref,
            1e-6,
        );
        let d_rb = run_rrelu_bwd(
            view(&d_ago, &act_sh, &act_st, DType::F32),
            view(&d_ax, &act_sh, &act_st, DType::F32),
            view(&d_an, &act_sh, &act_st, DType::F32),
        )
        .expect("rr bwd");
        assert_close_f32(
            &format!("{label} rrelu bwd"),
            &d_rb.copy_to_host_f32().expect("rb"),
            &rr_bwd_ref,
            1e-6,
        );
        let d_tf64 = run_threshold_fwd(view(&d_ax64, &act_sh, &act_st, DType::F64), 0.5, -1.0)
            .expect("th f64");
        assert_eq!(read_f64s(&d_tf64), th_f64_ref);

        // 15. bsr_spmm
        let d_bcr = StorageBuffer::from_bytes(dev, &i64_bytes(&bsr_crow_vals)).expect("bcr");
        let d_bcl = StorageBuffer::from_bytes(dev, &i64_bytes(&bsr_col_vals)).expect("bcl");
        let d_bvl = StorageBuffer::from_bytes(dev, &f32_bytes(&bsr_val_vals)).expect("bvl");
        let d_bdn = StorageBuffer::from_bytes(dev, &f32_bytes(&bsr_dense_vals)).expect("bdn");
        let d_bsr = run_bsr_spmm(
            view(&d_bcr, &bsr_crow_sh, &bsr_crow_st, DType::I64),
            view(&d_bcl, &bsr_col_sh, &bsr_col_st, DType::I64),
            view(&d_bvl, &bsr_val_sh, &bsr_val_st, DType::F32),
            view(&d_bdn, &bsr_dense_sh, &bsr_dense_st, DType::F32),
            2,
            2,
            2,
            3,
        )
        .expect("bsr_spmm");
        assert_close_f32(
            &format!("{label} bsr_spmm"),
            &d_bsr.copy_to_host_f32().expect("bsr"),
            &bsr_ref,
            1e-4,
        );

        // 16. sampled_addmm_csr
        let d_scr = StorageBuffer::from_bytes(dev, &i32_bytes(&csr_crow_vals)).expect("scr");
        let d_scl = StorageBuffer::from_bytes(dev, &i32_bytes(&csr_col_vals)).expect("scl");
        let d_svl = StorageBuffer::from_bytes(dev, &f32_bytes(&csr_val_vals)).expect("svl");
        let d_m1 = StorageBuffer::from_bytes(dev, &f32_bytes(&m1_vals)).expect("m1");
        let d_m2 = StorageBuffer::from_bytes(dev, &f32_bytes(&m2_vals)).expect("m2");
        let d_sddmm = run_sampled_addmm_csr(
            view(&d_scr, &csr_crow_sh, &csr_crow_st, DType::I32),
            view(&d_scl, &csr_nnz_sh, &csr_nnz_st, DType::I32),
            view(&d_svl, &csr_nnz_sh, &csr_nnz_st, DType::F32),
            view(&d_m1, &m1_sh, &m1_st, DType::F32),
            view(&d_m2, &m2_sh, &m2_st, DType::F32),
            3,
            2,
            3,
            sddmm_beta,
            sddmm_alpha,
        )
        .expect("sampled_addmm_csr");
        assert_close_f32(
            &format!("{label} sampled_addmm_csr"),
            &d_sddmm.copy_to_host_f32().expect("sddmm"),
            &sddmm_ref,
            1e-4,
        );

        let after = execution_stats();
        assert_eq!(
            after.cpu_fallback_ops, before.cpu_fallback_ops,
            "{label} Wave 14 dispatch must have ZERO CPU fallbacks"
        );
        if expect_cuda {
            assert!(
                after.cuda_ops > before.cuda_ops,
                "CUDA Wave 14 dispatch must increment cuda_ops ({} -> {})",
                before.cuda_ops,
                after.cuda_ops
            );
        } else {
            assert!(
                after.rocm_ops > before.rocm_ops,
                "ROCm Wave 14 dispatch must increment rocm_ops ({} -> {})",
                before.rocm_ops,
                after.rocm_ops
            );
        }
    }

    assert_eq!(alibi_default_outputs.len(), 2);
    assert_close_f32(
        "CUDA vs ROCm ALiBi default slopes",
        &alibi_default_outputs[0],
        &alibi_default_outputs[1],
        1e-6,
    );
}

// ============================================================================
// 3. Device Properties, `mem_get_info`, Memory Stats & Formatted Summary
// ============================================================================

#[test]
fn wave14_cuda_and_rocm_device_properties_mem_info_and_memory_stats_summary() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cuda_ord = 942usize;
    let rocm_ord = 943usize;
    let _cuda_guard = MockCudaContextGuard::install(cuda_ord);
    let _rocm_guard = MockRocmContextGuard::install(rocm_ord);

    // 1. Mock device properties & mem_get_info hooks (CUDA + ROCm)
    let _c_props_guard = MockCudaPropsGuard(cuda_ord);
    let _r_props_guard = MockRocmPropsGuard(rocm_ord);
    let _c_mem_guard = MockCudaMemInfoGuard(cuda_ord);
    let _r_mem_guard = MockRocmMemInfoGuard(rocm_ord);

    let c_props_in = cuda::CudaDeviceProperties::new(
        cuda_ord,
        "Mock NVIDIA H100 80GB",
        9,
        0,
        80 * 1024 * 1024 * 1024,
        132,
        1024,
        32,
    );
    cuda::install_mock_device_properties(c_props_in.clone());
    assert_eq!(
        cuda::cuda_get_device_properties(cuda_ord).expect("cuda props"),
        c_props_in
    );
    cuda::install_mock_mem_info(cuda_ord, 64_000_000_000, 80_000_000_000);
    assert_eq!(
        cuda::cuda_mem_get_info(cuda_ord).expect("cuda mem_get_info"),
        (64_000_000_000, 80_000_000_000)
    );

    let r_props_in = rocm::RocmDeviceProperties::new(
        rocm_ord,
        "Mock AMD Instinct MI300X",
        9,
        4,
        192 * 1024 * 1024 * 1024,
        304,
        1024,
        64,
    );
    rocm::install_mock_rocm_device_properties(r_props_in.clone());
    assert_eq!(
        rocm::rocm_get_device_properties(rocm_ord).expect("rocm props"),
        r_props_in
    );
    rocm::install_mock_rocm_mem_info(rocm_ord, 160_000_000_000, 192_000_000_000);
    assert_eq!(
        rocm::rocm_mem_get_info(rocm_ord).expect("rocm mem_get_info"),
        (160_000_000_000, 192_000_000_000)
    );

    // Removing mock hooks falls back cleanly to installed mock CudaContext/RocmContext.
    cuda::remove_mock_device_properties(cuda_ord);
    rocm::remove_mock_rocm_device_properties(rocm_ord);
    cuda::remove_mock_mem_info(cuda_ord);
    rocm::remove_mock_rocm_mem_info(rocm_ord);
    let c_ctx_props = cuda::cuda_get_device_properties(cuda_ord).expect("cuda ctx fallback props");
    let r_ctx_props = rocm::rocm_get_device_properties(rocm_ord).expect("rocm ctx fallback props");
    assert_eq!(c_ctx_props.ordinal, cuda_ord);
    assert_eq!(r_ctx_props.ordinal, rocm_ord);
    assert!(c_ctx_props.total_memory > 0);
    assert!(r_ctx_props.total_memory > 0);
    let (c_free, c_total) = cuda::cuda_mem_get_info(cuda_ord).expect("cuda ctx mem info");
    let (r_free, r_total) = rocm::rocm_mem_get_info(rocm_ord).expect("rocm ctx mem info");
    assert!(c_free <= c_total && c_total > 0);
    assert!(r_free <= r_total && r_total > 0);

    // 2. Rich memory_stats, peak reset, and memory_summary on both CUDA & ROCm
    let c_buf1 = StorageBuffer::from_bytes(Device::Cuda(cuda_ord), &[1u8; 4096]).expect("c_buf1");
    let c_buf2 = StorageBuffer::from_bytes(Device::Cuda(cuda_ord), &[2u8; 8192]).expect("c_buf2");
    let c_stats_hi = cuda::cuda_memory_stats(cuda_ord);
    assert!(c_stats_hi.allocated_bytes_current >= 12_288);
    assert!(c_stats_hi.allocated_bytes_peak >= c_stats_hi.allocated_bytes_current);
    assert!(c_stats_hi.num_allocs >= 2);
    drop(c_buf2);
    cuda::cuda_reset_peak_memory_stats(cuda_ord);
    let c_stats_lo = cuda::cuda_memory_stats(cuda_ord);
    assert_eq!(
        c_stats_lo.allocated_bytes_peak,
        c_stats_lo.allocated_bytes_current
    );
    assert!(c_stats_lo.num_frees >= 1);
    let c_summary = cuda::cuda_memory_summary(cuda_ord);
    assert!(c_summary.contains(&format!("cuda:{cuda_ord}")));
    assert!(c_summary.contains("Allocated memory"));
    drop(c_buf1);

    let r_buf1 = StorageBuffer::from_bytes(Device::Rocm(rocm_ord), &[1u8; 4096]).expect("r_buf1");
    let r_buf2 = StorageBuffer::from_bytes(Device::Rocm(rocm_ord), &[2u8; 8192]).expect("r_buf2");
    let r_stats_hi = rocm::rocm_memory_stats(rocm_ord);
    assert!(r_stats_hi.allocated_bytes_current >= 12_288);
    assert!(r_stats_hi.allocated_bytes_peak >= r_stats_hi.allocated_bytes_current);
    assert!(r_stats_hi.num_allocs >= 2);
    drop(r_buf2);
    rocm::rocm_reset_peak_memory_stats(rocm_ord);
    let r_stats_lo = rocm::rocm_memory_stats(rocm_ord);
    assert_eq!(
        r_stats_lo.allocated_bytes_peak,
        r_stats_lo.allocated_bytes_current
    );
    assert!(r_stats_lo.num_frees >= 1);
    let r_summary = rocm::rocm_memory_summary(rocm_ord);
    assert!(r_summary.contains(&format!("rocm:{rocm_ord}")));
    assert!(r_summary.contains("Allocated memory"));
    drop(r_buf1);
}

// ============================================================================
// 4. Per-GPU RNG, NVTX/ROCTX Range Stacks, and Graceful NCCL/RCCL Probes
// ============================================================================

#[test]
fn wave14_cuda_and_rocm_per_gpu_rng_nvtx_roctx_and_nccl_rccl_probes() {
    // 1. Per-device CUDA RNG isolation & state roundtrip
    let c0 = 944usize;
    let c1 = 945usize;
    cuda::cuda_manual_seed(c0, 0x1234_5678);
    cuda::cuda_manual_seed(c1, 0x8765_4321);
    assert_eq!(cuda::cuda_initial_seed(c0), 0x1234_5678);
    assert_eq!(cuda::cuda_initial_seed(c1), 0x8765_4321);

    let c0_state = cuda::cuda_get_rng_state(c0);
    assert_eq!(c0_state.len(), cuda::introspect_nccl::CUDA_RNG_STATE_BYTES);
    let c0_draw1 = cuda::with_cuda_rng(c0, |g| g.next_u64());
    let _ = cuda::with_cuda_rng(c1, |g| g.next_u64());
    cuda::cuda_set_rng_state(c0, &c0_state).expect("cuda_set_rng_state");
    assert_eq!(cuda::with_cuda_rng(c0, |g| g.next_u64()), c0_draw1);
    assert!(cuda::cuda_set_rng_state(c0, &[0u8; 4]).is_err());

    cuda::cuda_manual_seed_all(0xCAFE_BABE);
    assert_eq!(cuda::cuda_initial_seed(0), 0xCAFE_BABE);
    assert!(!cuda::cuda_get_rng_state_all().is_empty());

    // 2. Per-device ROCm RNG isolation & state roundtrip
    let r0 = 946usize;
    let r1 = 947usize;
    rocm::rocm_manual_seed(r0, 0xABCD_EF01);
    rocm::rocm_manual_seed(r1, 0x10FE_DCBA);
    assert_eq!(rocm::rocm_initial_seed(r0), 0xABCD_EF01);
    assert_eq!(rocm::rocm_initial_seed(r1), 0x10FE_DCBA);

    let r0_state = rocm::rocm_get_rng_state(r0);
    assert_eq!(r0_state.len(), rocm::introspect_rccl::ROCM_RNG_STATE_BYTES);
    let r0_draw1 = rocm::with_rocm_rng(r0, |g| g.next_u64());
    let _ = rocm::with_rocm_rng(r1, |g| g.next_u64());
    rocm::rocm_set_rng_state(r0, &r0_state).expect("rocm_set_rng_state");
    assert_eq!(rocm::with_rocm_rng(r0, |g| g.next_u64()), r0_draw1);
    assert!(rocm::rocm_set_rng_state(r0, &[0u8; 4]).is_err());

    rocm::rocm_manual_seed_all(0xFEED_FACE);
    assert_eq!(rocm::rocm_initial_seed(0), 0xFEED_FACE);
    assert!(!rocm::rocm_get_rng_state_all().is_empty());

    // 3. NVTX & ROCTX nested range push/pop/mark stacks
    while cuda::nvtx_current_depth() > 0 {
        let _ = cuda::nvtx_range_pop();
    }
    assert_eq!(cuda::nvtx_range_pop(), -1);
    assert_eq!(cuda::nvtx_range_push("wave14_cuda_outer"), 0);
    assert_eq!(cuda::nvtx_range_push("wave14_cuda_inner"), 1);
    cuda::nvtx_mark("wave14_cuda_mark");
    assert_eq!(cuda::nvtx_current_depth(), 2);
    assert_eq!(cuda::nvtx_range_pop(), 1);
    assert_eq!(cuda::nvtx_range_pop(), 0);
    assert_eq!(cuda::nvtx_range_pop(), -1);

    while rocm::roctx_current_depth() > 0 {
        let _ = rocm::roctx_range_pop();
    }
    assert_eq!(rocm::roctx_range_pop(), -1);
    assert_eq!(rocm::roctx_range_push("wave14_rocm_outer"), 0);
    assert_eq!(rocm::roctx_range_push("wave14_rocm_inner"), 1);
    rocm::roctx_mark("wave14_rocm_mark");
    assert_eq!(rocm::roctx_current_depth(), 2);
    assert_eq!(rocm::roctx_range_pop(), 1);
    assert_eq!(rocm::roctx_range_pop(), 0);
    assert_eq!(rocm::roctx_range_pop(), -1);

    // 4. Graceful NCCL & RCCL probes (never panic when shared libraries are absent)
    let nccl_avail = cuda::nccl_is_available();
    let nccl_ver = cuda::nccl_version();
    let nccl_caps = cuda::nccl_capabilities();
    if nccl_ver.is_some() {
        assert!(nccl_avail);
    }
    if !nccl_avail {
        assert!(nccl_ver.is_none());
        assert!(!nccl_caps.has_all_reduce);
    }

    let rccl_avail = rocm::rccl_is_available();
    let rccl_ver = rocm::rccl_version();
    let rccl_caps = rocm::rccl_capabilities();
    if rccl_ver.is_some() {
        assert!(rccl_avail);
    }
    if !rccl_avail {
        assert!(rccl_ver.is_none());
        assert!(!rccl_caps.has_all_reduce);
    }
}

#[test]
fn wave14_cuda_and_rocm_2d_slopes_asymmetric_dv_and_doc_mask_gate_match_cpu() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cuda_ord = 948usize;
    let rocm_ord = 949usize;
    let _cuda_guard = MockCudaContextGuard::install(cuda_ord);
    let _rocm_guard = MockRocmContextGuard::install(rocm_ord);

    // Asymmetric Dv != D (D=2, Dv=3) with B=2, Hq=2, Hkv=1, Tq=2, Tk=3 and 2D [B, Hq] slopes.
    let q_sh = Shape::new(&[2, 2, 2, 2]);
    let k_sh = Shape::new(&[2, 1, 3, 2]);
    let v_sh = Shape::new(&[2, 1, 3, 3]);
    let o_sh = Shape::new(&[2, 2, 2, 3]);
    let lse_sh = Shape::new(&[2, 2, 2]);
    let sl2d_sh = Shape::new(&[2, 2]);
    let doc_sh = Shape::new(&[3]);
    let q_st = Strides::contiguous(&q_sh);
    let k_st = Strides::contiguous(&k_sh);
    let v_st = Strides::contiguous(&v_sh);
    let o_st = Strides::contiguous(&o_sh);
    let lse_st = Strides::contiguous(&lse_sh);
    let sl2d_st = Strides::contiguous(&sl2d_sh);
    let doc_st = Strides::contiguous(&doc_sh);

    let q_vals: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.31 - 1.2).sin()).collect();
    let k_vals: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.47 + 0.3).cos()).collect();
    let v_vals: Vec<f32> = (0..18).map(|i| ((i as f32) * 0.23 - 0.5).sin()).collect();
    let go_vals: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.19 + 0.1).cos()).collect();
    let sl2d_vals = [0.125f32, 0.25, 0.5, 0.75];
    let doc_vals = [0i32, 1, 1];
    let scale = std::f32::consts::FRAC_1_SQRT_2;

    let cpu_q = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&q_vals)).expect("cq");
    let cpu_k = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&k_vals)).expect("ck");
    let cpu_v = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&v_vals)).expect("cv");
    let cpu_go = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&go_vals)).expect("cgo");
    let cpu_sl = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&sl2d_vals)).expect("csl");
    let cpu_doc = StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&doc_vals)).expect("cdoc");

    // Case 1: ALiBi with 2D [B, Hq] slopes + asymmetric Dv != D + unused doc_ids (must be ignored).
    let (ref_o, ref_l) = run_flex_attention_fwd(
        view(&cpu_q, &q_sh, &q_st, DType::F32),
        view(&cpu_k, &k_sh, &k_st, DType::F32),
        view(&cpu_v, &v_sh, &v_st, DType::F32),
        None,
        None,
        Some(view(&cpu_doc, &doc_sh, &doc_st, DType::I32)),
        Some(view(&cpu_sl, &sl2d_sh, &sl2d_st, DType::F32)),
        FlexScoreModKind::Alibi,
        scale,
        0.0,
        0,
    )
    .expect("cpu alibi 2d fwd");
    let (ref_dq, ref_dk, ref_dv, _) = run_flex_attention_bwd(
        view(&cpu_go, &o_sh, &o_st, DType::F32),
        view(&cpu_q, &q_sh, &q_st, DType::F32),
        view(&cpu_k, &k_sh, &k_st, DType::F32),
        view(&cpu_v, &v_sh, &v_st, DType::F32),
        view(&ref_o, &o_sh, &o_st, DType::F32),
        view(&ref_l, &lse_sh, &lse_st, DType::F32),
        None,
        None,
        Some(view(&cpu_doc, &doc_sh, &doc_st, DType::I32)),
        Some(view(&cpu_sl, &sl2d_sh, &sl2d_st, DType::F32)),
        FlexScoreModKind::Alibi,
        scale,
        0.0,
        0,
    )
    .expect("cpu alibi 2d bwd");
    let ro = ref_o.copy_to_host_f32().expect("ro");
    let rl = ref_l.copy_to_host_f32().expect("rl");
    let rdq = ref_dq.copy_to_host_f32().expect("rdq");
    let rdk = ref_dk.copy_to_host_f32().expect("rdk");
    let rdv = ref_dv.copy_to_host_f32().expect("rdv");

    for (label, dev) in [
        ("CUDA", Device::Cuda(cuda_ord)),
        ("ROCm", Device::Rocm(rocm_ord)),
    ] {
        let before = execution_stats();
        let dq_b = StorageBuffer::from_bytes(dev, &f32_bytes(&q_vals)).expect("q");
        let dk_b = StorageBuffer::from_bytes(dev, &f32_bytes(&k_vals)).expect("k");
        let dv_b = StorageBuffer::from_bytes(dev, &f32_bytes(&v_vals)).expect("v");
        let dgo_b = StorageBuffer::from_bytes(dev, &f32_bytes(&go_vals)).expect("go");
        let dsl_b = StorageBuffer::from_bytes(dev, &f32_bytes(&sl2d_vals)).expect("sl");
        let ddoc_b = StorageBuffer::from_bytes(dev, &i32_bytes(&doc_vals)).expect("doc");

        let (o, l) = run_flex_attention_fwd(
            view(&dq_b, &q_sh, &q_st, DType::F32),
            view(&dk_b, &k_sh, &k_st, DType::F32),
            view(&dv_b, &v_sh, &v_st, DType::F32),
            None,
            None,
            Some(view(&ddoc_b, &doc_sh, &doc_st, DType::I32)),
            Some(view(&dsl_b, &sl2d_sh, &sl2d_st, DType::F32)),
            FlexScoreModKind::Alibi,
            scale,
            0.0,
            0,
        )
        .expect("gpu alibi 2d fwd");
        let (dq, dk, dv, _) = run_flex_attention_bwd(
            view(&dgo_b, &o_sh, &o_st, DType::F32),
            view(&dq_b, &q_sh, &q_st, DType::F32),
            view(&dk_b, &k_sh, &k_st, DType::F32),
            view(&dv_b, &v_sh, &v_st, DType::F32),
            view(&o, &o_sh, &o_st, DType::F32),
            view(&l, &lse_sh, &lse_st, DType::F32),
            None,
            None,
            Some(view(&ddoc_b, &doc_sh, &doc_st, DType::I32)),
            Some(view(&dsl_b, &sl2d_sh, &sl2d_st, DType::F32)),
            FlexScoreModKind::Alibi,
            scale,
            0.0,
            0,
        )
        .expect("gpu alibi 2d bwd");

        assert_close_f32(
            &format!("{label} 2d slopes out"),
            &o.copy_to_host_f32().expect("o"),
            &ro,
            1e-4,
        );
        assert_close_f32(
            &format!("{label} 2d slopes lse"),
            &l.copy_to_host_f32().expect("l"),
            &rl,
            1e-4,
        );
        assert_close_f32(
            &format!("{label} 2d slopes dq"),
            &dq.copy_to_host_f32().expect("dq"),
            &rdq,
            1e-4,
        );
        assert_close_f32(
            &format!("{label} 2d slopes dk"),
            &dk.copy_to_host_f32().expect("dk"),
            &rdk,
            1e-4,
        );
        assert_close_f32(
            &format!("{label} 2d slopes dv"),
            &dv.copy_to_host_f32().expect("dv"),
            &rdv,
            1e-4,
        );

        let after = execution_stats();
        assert_eq!(after.cpu_fallback_ops, before.cpu_fallback_ops);
    }
}
