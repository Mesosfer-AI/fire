#![forbid(unsafe_code)]
//! Isolated integration test for Wave 13 (`longtail_async_moe`) native discrete-GPU
//! (`Device::Cuda` / `Device::Rocm`) 68-kernel standalone catalogs, zero-fallback native dispatch
//! across spatial backwards, MoE grouped GEMM, longtail ops, 17-dtype casts, and `I16` primitives,
//! plus async streams/events/graphs, page-aligned pinned host storage, and cuSOLVER/rocSOLVER probes.
//!
//! Kept in its own integration-test binary so discrete-GPU telemetry assertions never race with
//! parallel OpenCL iGPU `CPU_FALLBACK_OPS` unit tests.

use std::collections::HashSet;
use std::sync::Mutex;
use std::thread;

use fire_backend::cpu::spatial_ext::{
    run_adaptive_avg_pool2d_backward, run_adaptive_max_pool2d_backward, run_conv3d_backward,
    run_conv_transpose2d_backward, run_fold_col2im, run_unfold_im2col, Conv3dParams,
    ConvTranspose2dParams,
};
use fire_backend::cuda::cusolver::cusolver_status;
use fire_backend::cuda::ops_dispatch::{
    install_test_cuda_context, new_mock_cuda_context, remove_test_cuda_context,
};
use fire_backend::rocm::ops_dispatch::{
    install_test_rocm_context, new_mock_rocm_context, remove_test_rocm_context,
};
use fire_backend::rocm::rocsolver::rocsolver_status;
use fire_backend::{
    cuda, current_cuda_stream, current_rocm_stream, execution_stats, materialize_contiguous, rocm,
    run_binary, run_bitwise_not, run_cast, run_comp_int_binary, run_grouped_mm,
    run_grouped_mm_backward, run_hardshrink, run_hardshrink_backward, run_kron, run_reduce,
    run_renorm, run_renorm_backward, run_scaled_grouped_mm, run_unary, run_unfold1d_view_backward,
    set_current_cuda_stream, set_current_rocm_stream, BinaryOp, CompIntBinaryOp, CudaEvent,
    CudaGraph, CudaStream, HipGraph, ReduceOp, RocmEvent, RocmStream, StorageBuffer, TensorView,
    UnaryOp,
};
use fire_types::{DType, Device, FireError, Shape, Strides};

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

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i16_bytes(vals: &[i16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i64_bytes(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u64_bytes(vals: &[u64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bool_bytes(vals: &[bool]) -> Vec<u8> {
    vals.iter().map(|&v| u8::from(v)).collect()
}

fn c64_bytes(vals: &[(f32, f32)]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&(re, im)| re.to_le_bytes().into_iter().chain(im.to_le_bytes()))
        .collect()
}

fn read_c64s(buf: &StorageBuffer) -> Vec<(f32, f32)> {
    let bytes = buf.copy_to_host_bytes().expect("d2h c64");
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
// 1. Standalone 80-Kernel CUDA & ROCm Catalog Audit
// ============================================================================

#[test]
fn wave13_cuda_and_rocm_full_kernel_catalogs_have_80_unique_valid_standalone_kernels() {
    let cuda_w13 = cuda::wave13_cuda_kernel_catalog();
    assert_eq!(
        cuda_w13.len(),
        12,
        "Wave 13 adds 12 CUDA standalone kernels"
    );

    let cuda_cat = cuda::cuda_full_kernel_catalog();
    assert_eq!(cuda_cat.len(), 80, "CUDA full catalog must have 80 kernels");
    assert_eq!(
        cuda::cuda_kernel_catalog_count(),
        80,
        "cuda_kernel_catalog_count() must return 80"
    );

    let mut cuda_seen = HashSet::new();
    for (entry, src) in &cuda_cat {
        assert!(
            cuda_seen.insert(*entry),
            "Duplicate CUDA kernel entry '{entry}'"
        );
        assert_valid_kernel_entry("CUDA", entry, src);
    }
    assert_eq!(cuda_seen.len(), 80);

    let rocm_w13 = rocm::kernels_wave13::wave13_rocm_kernel_catalog();
    assert_eq!(
        rocm_w13.len(),
        12,
        "Wave 13 adds 12 ROCm standalone kernels"
    );

    let rocm_cat = rocm::rocm_full_kernel_catalog();
    assert_eq!(rocm_cat.len(), 80, "ROCm full catalog must have 80 kernels");
    assert_eq!(
        rocm::rocm_kernel_catalog_count(),
        80,
        "rocm_kernel_catalog_count() must return 80"
    );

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
// 2. Mock CUDA & ROCm Native Zero-Fallback Execution (`cpu_fallback_ops == 0`)
// ============================================================================

#[test]
fn wave13_mock_cuda_and_rocm_spatial_longtail_cast_i16_zero_fallback_exactness() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cuda_ord = 930usize;
    let rocm_ord = 931usize;
    let _cuda_guard = MockCudaContextGuard::install(cuda_ord);
    let _rocm_guard = MockRocmContextGuard::install(rocm_ord);

    // Prepare CPU reference baselines BEFORE taking GPU telemetry snapshot.
    // --- A. conv3d_backward ---
    let c3_x_shape = Shape::new(&[1, 2, 3, 3, 3]);
    let c3_w_shape = Shape::new(&[2, 2, 2, 2, 2]);
    let c3_go_shape = Shape::new(&[1, 2, 2, 2, 2]);
    let c3_x_st = Strides::contiguous(&c3_x_shape);
    let c3_w_st = Strides::contiguous(&c3_w_shape);
    let c3_go_st = Strides::contiguous(&c3_go_shape);
    let c3_x_vals: Vec<f32> = (0..c3_x_shape.numel())
        .map(|i| ((i as f32) * 0.23 - 1.5).sin())
        .collect();
    let c3_w_vals: Vec<f32> = (0..c3_w_shape.numel())
        .map(|i| ((i as f32) * 0.41 + 0.3).cos())
        .collect();
    let c3_go_vals: Vec<f32> = (0..c3_go_shape.numel())
        .map(|i| ((i as f32) * 0.17 + 0.8).sin())
        .collect();
    let c3_params = Conv3dParams {
        stride: [1, 1, 1],
        padding: [0, 0, 0],
        dilation: [1, 1, 1],
        groups: 1,
    };
    let (c3_dx_ref, c3_dw_ref, c3_db_ref) = {
        let bx = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&c3_x_vals)).expect("c3 x cpu");
        let bw = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&c3_w_vals)).expect("c3 w cpu");
        let bgo =
            StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&c3_go_vals)).expect("c3 go cpu");
        let (dx, dw, db) = run_conv3d_backward(
            view(&bgo, &c3_go_shape, &c3_go_st, DType::F32),
            view(&bx, &c3_x_shape, &c3_x_st, DType::F32),
            view(&bw, &c3_w_shape, &c3_w_st, DType::F32),
            true,
            c3_params,
        )
        .expect("conv3d_backward cpu");
        (
            dx.copy_to_host_f32().expect("dx"),
            dw.copy_to_host_f32().expect("dw"),
            db.expect("db").copy_to_host_f32().expect("db"),
        )
    };

    // --- B. conv_transpose2d_backward ---
    let ct_x_shape = Shape::new(&[1, 2, 2, 2]);
    let ct_w_shape = Shape::new(&[2, 2, 2, 2]);
    let ct_go_shape = Shape::new(&[1, 2, 3, 3]);
    let ct_x_st = Strides::contiguous(&ct_x_shape);
    let ct_w_st = Strides::contiguous(&ct_w_shape);
    let ct_go_st = Strides::contiguous(&ct_go_shape);
    let ct_x_vals: Vec<f32> = (0..ct_x_shape.numel())
        .map(|i| ((i as f32) * 0.31 - 0.4).sin())
        .collect();
    let ct_w_vals: Vec<f32> = (0..ct_w_shape.numel())
        .map(|i| ((i as f32) * 0.19 + 0.2).cos())
        .collect();
    let ct_go_vals: Vec<f32> = (0..ct_go_shape.numel())
        .map(|i| ((i as f32) * 0.29 + 0.5).sin())
        .collect();
    let ct_params = ConvTranspose2dParams {
        stride: [1, 1],
        padding: [0, 0],
        output_padding: [0, 0],
        dilation: [1, 1],
        groups: 1,
    };
    let (ct_dx_ref, ct_dw_ref, ct_db_ref) = {
        let bx = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&ct_x_vals)).expect("ct x cpu");
        let bw = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&ct_w_vals)).expect("ct w cpu");
        let bgo =
            StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&ct_go_vals)).expect("ct go cpu");
        let (dx, dw, db) = run_conv_transpose2d_backward(
            view(&bgo, &ct_go_shape, &ct_go_st, DType::F32),
            view(&bx, &ct_x_shape, &ct_x_st, DType::F32),
            view(&bw, &ct_w_shape, &ct_w_st, DType::F32),
            true,
            ct_params,
        )
        .expect("conv_transpose2d_backward cpu");
        (
            dx.copy_to_host_f32().expect("dx"),
            dw.copy_to_host_f32().expect("dw"),
            db.expect("db").copy_to_host_f32().expect("db"),
        )
    };

    // --- C. unfold_im2col & fold_col2im ---
    let img_shape = Shape::new(&[1, 2, 4, 4]);
    let img_st = Strides::contiguous(&img_shape);
    let img_vals: Vec<f32> = (0..img_shape.numel())
        .map(|i| (i as f32) * 0.25 - 2.0)
        .collect();
    let (unfold_shape_ref, unfold_ref, fold_ref) = {
        let bimg = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&img_vals)).expect("img cpu");
        let (ush, ub) = run_unfold_im2col(
            view(&bimg, &img_shape, &img_st, DType::F32),
            [2, 2],
            [1, 1],
            [0, 0],
            [1, 1],
        )
        .expect("unfold cpu");
        let ust = Strides::contiguous(&ush);
        let (fsh, fb) = run_fold_col2im(
            view(&ub, &ush, &ust, DType::F32),
            [4, 4],
            [2, 2],
            [1, 1],
            [0, 0],
            [1, 1],
        )
        .expect("fold cpu");
        assert_eq!(fsh, img_shape);
        (
            ush,
            ub.copy_to_host_f32().expect("unfold f32"),
            fb.copy_to_host_f32().expect("fold f32"),
        )
    };

    // --- D. adaptive_avg_pool2d_backward & adaptive_max_pool2d_backward ---
    let ap_in_shape = Shape::new(&[1, 2, 4, 4]);
    let ap_go_shape = Shape::new(&[1, 2, 2, 2]);
    let ap_go_st = Strides::contiguous(&ap_go_shape);
    let ap_go_vals = [1.0f32, -2.0, 3.5, 0.5, -1.5, 2.5, 4.0, -0.5];
    let ap_idx_vals = [0i32, 3, 8, 15, 1, 6, 10, 14];
    let (avg_bwd_ref, max_bwd_ref) = {
        let bgo =
            StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&ap_go_vals)).expect("ap go cpu");
        let bidx =
            StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&ap_idx_vals)).expect("ap idx cpu");
        let avg_b = run_adaptive_avg_pool2d_backward(
            view(&bgo, &ap_go_shape, &ap_go_st, DType::F32),
            &ap_in_shape,
        )
        .expect("avg_bwd cpu");
        let max_b = run_adaptive_max_pool2d_backward(
            view(&bgo, &ap_go_shape, &ap_go_st, DType::F32),
            view(&bidx, &ap_go_shape, &ap_go_st, DType::I32),
            &ap_in_shape,
        )
        .expect("max_bwd cpu");
        (
            avg_b.copy_to_host_f32().expect("avg_bwd"),
            max_b.copy_to_host_f32().expect("max_bwd"),
        )
    };

    // --- E. grouped_mm (3D batched + 2D ragged), scaled_grouped_mm, grouped_mm_backward ---
    let g3_a_shape = Shape::new(&[2, 2, 3]);
    let g3_b_shape = Shape::new(&[2, 3, 2]);
    let g3_bias_shape = Shape::new(&[2, 2]);
    let g3_a_st = Strides::contiguous(&g3_a_shape);
    let g3_b_st = Strides::contiguous(&g3_b_shape);
    let g3_bias_st = Strides::contiguous(&g3_bias_shape);
    let g3_a_vals: Vec<f32> = (0..12).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let g3_b_vals: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.3 + 0.1).cos()).collect();
    let g3_bias_vals = [0.2f32, -0.3, 0.5, 0.1];
    let g3_ref = {
        let ba = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&g3_a_vals)).expect("g3a");
        let bb = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&g3_b_vals)).expect("g3b");
        let bbi = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&g3_bias_vals)).expect("g3bi");
        let (sh, out) = run_grouped_mm(
            view(&ba, &g3_a_shape, &g3_a_st, DType::F32),
            view(&bb, &g3_b_shape, &g3_b_st, DType::F32),
            None,
            Some(view(&bbi, &g3_bias_shape, &g3_bias_st, DType::F32)),
            None,
        )
        .expect("g3 cpu");
        assert_eq!(sh.dims(), &[2, 2, 2]);
        out.copy_to_host_f32().expect("g3 f32")
    };

    let gr_a_shape = Shape::new(&[5, 3]);
    let gr_b_shape = Shape::new(&[3, 3, 2]);
    let gr_offs_shape = Shape::new(&[3]);
    let gr_bias_shape = Shape::new(&[3, 2]);
    let gr_sa_shape = Shape::new(&[5]);
    let gr_sb_shape = Shape::new(&[3, 2]);
    let gr_out_shape = Shape::new(&[5, 2]);
    let gr_a_st = Strides::contiguous(&gr_a_shape);
    let gr_b_st = Strides::contiguous(&gr_b_shape);
    let gr_offs_st = Strides::contiguous(&gr_offs_shape);
    let gr_bias_st = Strides::contiguous(&gr_bias_shape);
    let gr_sa_st = Strides::contiguous(&gr_sa_shape);
    let gr_sb_st = Strides::contiguous(&gr_sb_shape);
    let gr_out_st = Strides::contiguous(&gr_out_shape);
    let gr_a_vals: Vec<f32> = (0..15).map(|i| ((i as f32) * 0.21 - 0.7).sin()).collect();
    let gr_b_vals: Vec<f32> = (0..18).map(|i| ((i as f32) * 0.17 + 0.4).cos()).collect();
    let gr_offs_vals = [2i32, 2, 5]; // includes an empty group (group 1 has 0 rows)
    let gr_bias_vals = [0.1f32, -0.2, 0.3, -0.4, 0.5, 0.6];
    let gr_sa_vals = [1.2f32, 0.8, 1.5, 0.9, 1.1];
    let gr_sb_vals = [0.5f32, 1.3, 0.7, 1.1, 1.4, 0.6];
    let gr_go_vals: Vec<f32> = (0..10).map(|i| ((i as f32) * 0.33 + 0.2).sin()).collect();

    let (gr_ref, sgr_ref, da_ref, db_ref, dbias_ref) = {
        let ba = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&gr_a_vals)).expect("gra");
        let bb = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&gr_b_vals)).expect("grb");
        let bo = StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&gr_offs_vals)).expect("gro");
        let bbi = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&gr_bias_vals)).expect("grbi");
        let bsa = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&gr_sa_vals)).expect("grsa");
        let bsb = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&gr_sb_vals)).expect("grsb");
        let bgo = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&gr_go_vals)).expect("grgo");

        let (_, gr_out) = run_grouped_mm(
            view(&ba, &gr_a_shape, &gr_a_st, DType::F32),
            view(&bb, &gr_b_shape, &gr_b_st, DType::F32),
            Some(view(&bo, &gr_offs_shape, &gr_offs_st, DType::I32)),
            Some(view(&bbi, &gr_bias_shape, &gr_bias_st, DType::F32)),
            None,
        )
        .expect("gr cpu");
        let (_, sgr_out) = run_scaled_grouped_mm(
            view(&ba, &gr_a_shape, &gr_a_st, DType::F32),
            view(&bb, &gr_b_shape, &gr_b_st, DType::F32),
            view(&bsa, &gr_sa_shape, &gr_sa_st, DType::F32),
            view(&bsb, &gr_sb_shape, &gr_sb_st, DType::F32),
            Some(view(&bo, &gr_offs_shape, &gr_offs_st, DType::I32)),
            Some(view(&bbi, &gr_bias_shape, &gr_bias_st, DType::F32)),
            Some(DType::F32),
        )
        .expect("sgr cpu");
        let (da, db, dbias) = run_grouped_mm_backward(
            view(&bgo, &gr_out_shape, &gr_out_st, DType::F32),
            view(&ba, &gr_a_shape, &gr_a_st, DType::F32),
            view(&bb, &gr_b_shape, &gr_b_st, DType::F32),
            Some(view(&bo, &gr_offs_shape, &gr_offs_st, DType::I32)),
            true,
            true,
            true,
        )
        .expect("gr bwd cpu");
        (
            gr_out.copy_to_host_f32().expect("gr"),
            sgr_out.copy_to_host_f32().expect("sgr"),
            da.expect("da").copy_to_host_f32().expect("da"),
            db.expect("db").copy_to_host_f32().expect("db"),
            dbias.expect("dbias").copy_to_host_f32().expect("dbias"),
        )
    };

    // --- F. kron (F32, I16, Complex64), renorm (fwd+bwd), hardshrink (fwd+bwd), unfold1d_view_backward ---
    let ka_shape = Shape::new(&[2, 2]);
    let kb_shape = Shape::new(&[2, 3]);
    let ka_st = Strides::contiguous(&ka_shape);
    let kb_st = Strides::contiguous(&kb_shape);
    let ka_f32 = [1.5f32, -2.0, 0.5, 3.0];
    let kb_f32 = [0.25f32, -1.0, 2.0, 1.5, 0.0, -0.5];
    let ka_i16 = [-3i16, 4, 7, -2];
    let kb_i16 = [2i16, -5, 1, 6, 0, -3];
    let ka_c64 = [(1.0f32, 2.0), (-1.5, 0.5), (0.0, -1.0), (2.0, -0.5)];
    let kb_c64 = [
        (0.5f32, -1.0),
        (1.0, 1.5),
        (-2.0, 0.0),
        (0.25, 0.75),
        (-1.0, -0.5),
        (2.0, 1.0),
    ];
    let (kron_f32_ref, kron_i16_ref, kron_c64_ref) = {
        let baf = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&ka_f32)).expect("kaf");
        let bbf = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&kb_f32)).expect("kbf");
        let (_, kf) = run_kron(
            view(&baf, &ka_shape, &ka_st, DType::F32),
            view(&bbf, &kb_shape, &kb_st, DType::F32),
            DType::F32,
        )
        .expect("kron f32 cpu");
        let bai = StorageBuffer::from_bytes(Device::Cpu, &i16_bytes(&ka_i16)).expect("kai");
        let bbi = StorageBuffer::from_bytes(Device::Cpu, &i16_bytes(&kb_i16)).expect("kbi");
        let (_, ki) = run_kron(
            view(&bai, &ka_shape, &ka_st, DType::I16),
            view(&bbi, &kb_shape, &kb_st, DType::I16),
            DType::I16,
        )
        .expect("kron i16 cpu");
        let bac = StorageBuffer::from_bytes(Device::Cpu, &c64_bytes(&ka_c64)).expect("kac");
        let bbc = StorageBuffer::from_bytes(Device::Cpu, &c64_bytes(&kb_c64)).expect("kbc");
        let (_, kc) = run_kron(
            view(&bac, &ka_shape, &ka_st, DType::Complex64),
            view(&bbc, &kb_shape, &kb_st, DType::Complex64),
            DType::Complex64,
        )
        .expect("kron c64 cpu");
        (
            kf.copy_to_host_f32().expect("kf"),
            ki.copy_to_host_i16().expect("ki"),
            read_c64s(&kc),
        )
    };

    let rn_shape = Shape::new(&[2, 3]);
    let rn_st = Strides::contiguous(&rn_shape);
    let rn_x_vals = [3.0f32, 4.0, 0.0, 0.2, -0.3, 0.1];
    let rn_go_vals = [0.7f32, -1.2, 0.5, 1.1, 0.4, -0.9];
    let (rn_fwd_ref, rn_bwd_ref, hs_fwd_ref, hs_bwd_ref) = {
        let bx = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&rn_x_vals)).expect("rnx");
        let bgo = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&rn_go_vals)).expect("rngo");
        let rf = run_renorm(view(&bx, &rn_shape, &rn_st, DType::F32), 2.0, 0, 2.0).expect("rf");
        let rb = run_renorm_backward(
            view(&bgo, &rn_shape, &rn_st, DType::F32),
            view(&bx, &rn_shape, &rn_st, DType::F32),
            2.0,
            0,
            2.0,
        )
        .expect("rb");
        let hf = run_hardshrink(view(&bx, &rn_shape, &rn_st, DType::F32), 0.25).expect("hf");
        let hb = run_hardshrink_backward(
            view(&bgo, &rn_shape, &rn_st, DType::F32),
            view(&bx, &rn_shape, &rn_st, DType::F32),
            0.25,
        )
        .expect("hb");
        (
            rf.copy_to_host_f32().expect("rf"),
            rb.copy_to_host_f32().expect("rb"),
            hf.copy_to_host_f32().expect("hf"),
            hb.copy_to_host_f32().expect("hb"),
        )
    };

    let u1d_in_shape = Shape::new(&[2, 5]);
    let u1d_go_shape = Shape::new(&[2, 2, 3]);
    let u1d_go_st = Strides::contiguous(&u1d_go_shape);
    let u1d_go_vals: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 - 2.0).collect();
    let u1d_bwd_ref = {
        let bgo = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&u1d_go_vals)).expect("u1d");
        run_unfold1d_view_backward(
            view(&bgo, &u1d_go_shape, &u1d_go_st, DType::F32),
            &u1d_in_shape,
            1,
            3,
            2,
        )
        .expect("u1d cpu")
        .copy_to_host_f32()
        .expect("u1d f32")
    };

    // Snapshot execution telemetry before running ALL Wave 13 ops on mock CUDA & ROCm.
    let before = execution_stats();

    for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
        let tag = format!("{dev}");

        // 1. conv3d_backward
        {
            let bx = StorageBuffer::from_bytes(dev, &f32_bytes(&c3_x_vals)).expect("c3 x gpu");
            let bw = StorageBuffer::from_bytes(dev, &f32_bytes(&c3_w_vals)).expect("c3 w gpu");
            let bgo = StorageBuffer::from_bytes(dev, &f32_bytes(&c3_go_vals)).expect("c3 go gpu");
            let (dx, dw, db) = run_conv3d_backward(
                view(&bgo, &c3_go_shape, &c3_go_st, DType::F32),
                view(&bx, &c3_x_shape, &c3_x_st, DType::F32),
                view(&bw, &c3_w_shape, &c3_w_st, DType::F32),
                true,
                c3_params,
            )
            .expect("conv3d_backward gpu");
            assert_eq!(dx.device(), dev);
            assert_eq!(dw.device(), dev);
            let db = db.expect("conv3d db");
            assert_eq!(db.device(), dev);
            assert_close_f32(
                &format!("{tag} c3 dx"),
                &dx.copy_to_host_f32().unwrap(),
                &c3_dx_ref,
                1e-4,
            );
            assert_close_f32(
                &format!("{tag} c3 dw"),
                &dw.copy_to_host_f32().unwrap(),
                &c3_dw_ref,
                1e-4,
            );
            assert_close_f32(
                &format!("{tag} c3 db"),
                &db.copy_to_host_f32().unwrap(),
                &c3_db_ref,
                1e-4,
            );
        }

        // 2. conv_transpose2d_backward
        {
            let bx = StorageBuffer::from_bytes(dev, &f32_bytes(&ct_x_vals)).expect("ct x gpu");
            let bw = StorageBuffer::from_bytes(dev, &f32_bytes(&ct_w_vals)).expect("ct w gpu");
            let bgo = StorageBuffer::from_bytes(dev, &f32_bytes(&ct_go_vals)).expect("ct go gpu");
            let (dx, dw, db) = run_conv_transpose2d_backward(
                view(&bgo, &ct_go_shape, &ct_go_st, DType::F32),
                view(&bx, &ct_x_shape, &ct_x_st, DType::F32),
                view(&bw, &ct_w_shape, &ct_w_st, DType::F32),
                true,
                ct_params,
            )
            .expect("conv_transpose2d_backward gpu");
            assert_eq!(dx.device(), dev);
            let db = db.expect("ct db");
            assert_close_f32(
                &format!("{tag} ct dx"),
                &dx.copy_to_host_f32().unwrap(),
                &ct_dx_ref,
                1e-4,
            );
            assert_close_f32(
                &format!("{tag} ct dw"),
                &dw.copy_to_host_f32().unwrap(),
                &ct_dw_ref,
                1e-4,
            );
            assert_close_f32(
                &format!("{tag} ct db"),
                &db.copy_to_host_f32().unwrap(),
                &ct_db_ref,
                1e-4,
            );
        }

        // 3 & 4. unfold_im2col + fold_col2im
        {
            let bimg = StorageBuffer::from_bytes(dev, &f32_bytes(&img_vals)).expect("img gpu");
            let (ush, ub) = run_unfold_im2col(
                view(&bimg, &img_shape, &img_st, DType::F32),
                [2, 2],
                [1, 1],
                [0, 0],
                [1, 1],
            )
            .expect("unfold gpu");
            assert_eq!(ush, unfold_shape_ref);
            assert_eq!(ub.device(), dev);
            assert_close_f32(
                &format!("{tag} unfold"),
                &ub.copy_to_host_f32().unwrap(),
                &unfold_ref,
                1e-4,
            );

            let ust = Strides::contiguous(&ush);
            let (fsh, fb) = run_fold_col2im(
                view(&ub, &ush, &ust, DType::F32),
                [4, 4],
                [2, 2],
                [1, 1],
                [0, 0],
                [1, 1],
            )
            .expect("fold gpu");
            assert_eq!(fsh, img_shape);
            assert_eq!(fb.device(), dev);
            assert_close_f32(
                &format!("{tag} fold"),
                &fb.copy_to_host_f32().unwrap(),
                &fold_ref,
                1e-4,
            );
        }

        // 5 & 6. adaptive_avg_pool2d_backward & adaptive_max_pool2d_backward
        {
            let bgo = StorageBuffer::from_bytes(dev, &f32_bytes(&ap_go_vals)).expect("ap go gpu");
            let bidx =
                StorageBuffer::from_bytes(dev, &i32_bytes(&ap_idx_vals)).expect("ap idx gpu");
            let avg_b = run_adaptive_avg_pool2d_backward(
                view(&bgo, &ap_go_shape, &ap_go_st, DType::F32),
                &ap_in_shape,
            )
            .expect("avg_bwd gpu");
            assert_eq!(avg_b.device(), dev);
            assert_close_f32(
                &format!("{tag} avg_bwd"),
                &avg_b.copy_to_host_f32().unwrap(),
                &avg_bwd_ref,
                1e-4,
            );

            let max_b = run_adaptive_max_pool2d_backward(
                view(&bgo, &ap_go_shape, &ap_go_st, DType::F32),
                view(&bidx, &ap_go_shape, &ap_go_st, DType::I32),
                &ap_in_shape,
            )
            .expect("max_bwd gpu");
            assert_eq!(max_b.device(), dev);
            assert_close_f32(
                &format!("{tag} max_bwd"),
                &max_b.copy_to_host_f32().unwrap(),
                &max_bwd_ref,
                1e-4,
            );
        }

        // 7, 8, 9. grouped_mm (3D batched + 2D ragged), scaled_grouped_mm, grouped_mm_backward
        {
            let ba = StorageBuffer::from_bytes(dev, &f32_bytes(&g3_a_vals)).expect("g3a gpu");
            let bb = StorageBuffer::from_bytes(dev, &f32_bytes(&g3_b_vals)).expect("g3b gpu");
            let bbi = StorageBuffer::from_bytes(dev, &f32_bytes(&g3_bias_vals)).expect("g3bi gpu");
            let (sh, out) = run_grouped_mm(
                view(&ba, &g3_a_shape, &g3_a_st, DType::F32),
                view(&bb, &g3_b_shape, &g3_b_st, DType::F32),
                None,
                Some(view(&bbi, &g3_bias_shape, &g3_bias_st, DType::F32)),
                None,
            )
            .expect("g3 gpu");
            assert_eq!(sh.dims(), &[2, 2, 2]);
            assert_eq!(out.device(), dev);
            assert_close_f32(
                &format!("{tag} gmm3d"),
                &out.copy_to_host_f32().unwrap(),
                &g3_ref,
                1e-4,
            );

            let rba = StorageBuffer::from_bytes(dev, &f32_bytes(&gr_a_vals)).expect("gra gpu");
            let rbb = StorageBuffer::from_bytes(dev, &f32_bytes(&gr_b_vals)).expect("grb gpu");
            let rbo = StorageBuffer::from_bytes(dev, &i32_bytes(&gr_offs_vals)).expect("gro gpu");
            let rbbi = StorageBuffer::from_bytes(dev, &f32_bytes(&gr_bias_vals)).expect("grbi gpu");
            let rbsa = StorageBuffer::from_bytes(dev, &f32_bytes(&gr_sa_vals)).expect("grsa gpu");
            let rbsb = StorageBuffer::from_bytes(dev, &f32_bytes(&gr_sb_vals)).expect("grsb gpu");
            let rbgo = StorageBuffer::from_bytes(dev, &f32_bytes(&gr_go_vals)).expect("grgo gpu");

            let (_, gr_out) = run_grouped_mm(
                view(&rba, &gr_a_shape, &gr_a_st, DType::F32),
                view(&rbb, &gr_b_shape, &gr_b_st, DType::F32),
                Some(view(&rbo, &gr_offs_shape, &gr_offs_st, DType::I32)),
                Some(view(&rbbi, &gr_bias_shape, &gr_bias_st, DType::F32)),
                None,
            )
            .expect("gr gpu");
            assert_eq!(gr_out.device(), dev);
            assert_close_f32(
                &format!("{tag} gmm_ragged"),
                &gr_out.copy_to_host_f32().unwrap(),
                &gr_ref,
                1e-4,
            );

            let (_, sgr_out) = run_scaled_grouped_mm(
                view(&rba, &gr_a_shape, &gr_a_st, DType::F32),
                view(&rbb, &gr_b_shape, &gr_b_st, DType::F32),
                view(&rbsa, &gr_sa_shape, &gr_sa_st, DType::F32),
                view(&rbsb, &gr_sb_shape, &gr_sb_st, DType::F32),
                Some(view(&rbo, &gr_offs_shape, &gr_offs_st, DType::I32)),
                Some(view(&rbbi, &gr_bias_shape, &gr_bias_st, DType::F32)),
                Some(DType::F32),
            )
            .expect("sgr gpu");
            assert_eq!(sgr_out.device(), dev);
            assert_close_f32(
                &format!("{tag} scaled_gmm"),
                &sgr_out.copy_to_host_f32().unwrap(),
                &sgr_ref,
                1e-4,
            );

            let (da, db, dbias) = run_grouped_mm_backward(
                view(&rbgo, &gr_out_shape, &gr_out_st, DType::F32),
                view(&rba, &gr_a_shape, &gr_a_st, DType::F32),
                view(&rbb, &gr_b_shape, &gr_b_st, DType::F32),
                Some(view(&rbo, &gr_offs_shape, &gr_offs_st, DType::I32)),
                true,
                true,
                true,
            )
            .expect("gr bwd gpu");
            let da = da.expect("da gpu");
            let db = db.expect("db gpu");
            let dbias = dbias.expect("dbias gpu");
            assert_eq!(da.device(), dev);
            assert_eq!(db.device(), dev);
            assert_eq!(dbias.device(), dev);
            assert_close_f32(
                &format!("{tag} gmm da"),
                &da.copy_to_host_f32().unwrap(),
                &da_ref,
                1e-4,
            );
            assert_close_f32(
                &format!("{tag} gmm db"),
                &db.copy_to_host_f32().unwrap(),
                &db_ref,
                1e-4,
            );
            assert_close_f32(
                &format!("{tag} gmm dbias"),
                &dbias.copy_to_host_f32().unwrap(),
                &dbias_ref,
                1e-4,
            );
        }

        // 10. kron (F32, I16, Complex64)
        {
            let baf = StorageBuffer::from_bytes(dev, &f32_bytes(&ka_f32)).expect("kaf gpu");
            let bbf = StorageBuffer::from_bytes(dev, &f32_bytes(&kb_f32)).expect("kbf gpu");
            let (ksh, kf) = run_kron(
                view(&baf, &ka_shape, &ka_st, DType::F32),
                view(&bbf, &kb_shape, &kb_st, DType::F32),
                DType::F32,
            )
            .expect("kron f32 gpu");
            assert_eq!(ksh.dims(), &[4, 6]);
            assert_eq!(kf.device(), dev);
            assert_close_f32(
                &format!("{tag} kron f32"),
                &kf.copy_to_host_f32().unwrap(),
                &kron_f32_ref,
                1e-4,
            );

            let bai = StorageBuffer::from_bytes(dev, &i16_bytes(&ka_i16)).expect("kai gpu");
            let bbi = StorageBuffer::from_bytes(dev, &i16_bytes(&kb_i16)).expect("kbi gpu");
            let (_, ki) = run_kron(
                view(&bai, &ka_shape, &ka_st, DType::I16),
                view(&bbi, &kb_shape, &kb_st, DType::I16),
                DType::I16,
            )
            .expect("kron i16 gpu");
            assert_eq!(ki.device(), dev);
            assert_eq!(ki.copy_to_host_i16().unwrap(), kron_i16_ref);

            let bac = StorageBuffer::from_bytes(dev, &c64_bytes(&ka_c64)).expect("kac gpu");
            let bbc = StorageBuffer::from_bytes(dev, &c64_bytes(&kb_c64)).expect("kbc gpu");
            let (_, kc) = run_kron(
                view(&bac, &ka_shape, &ka_st, DType::Complex64),
                view(&bbc, &kb_shape, &kb_st, DType::Complex64),
                DType::Complex64,
            )
            .expect("kron c64 gpu");
            assert_eq!(kc.device(), dev);
            let kc_got = read_c64s(&kc);
            assert_eq!(kc_got.len(), kron_c64_ref.len());
            for (idx, (&(gr, gi), &(er, ei))) in kc_got.iter().zip(&kron_c64_ref).enumerate() {
                assert!(
                    (gr - er).abs() <= 1e-4 && (gi - ei).abs() <= 1e-4,
                    "{tag} kron c64[{idx}]: got ({gr}, {gi}), expected ({er}, {ei})"
                );
            }
        }

        // 11 & 12. renorm (fwd + bwd) & hardshrink (fwd + bwd)
        {
            let bx = StorageBuffer::from_bytes(dev, &f32_bytes(&rn_x_vals)).expect("rnx gpu");
            let bgo = StorageBuffer::from_bytes(dev, &f32_bytes(&rn_go_vals)).expect("rngo gpu");
            let rf =
                run_renorm(view(&bx, &rn_shape, &rn_st, DType::F32), 2.0, 0, 2.0).expect("rf gpu");
            let rb = run_renorm_backward(
                view(&bgo, &rn_shape, &rn_st, DType::F32),
                view(&bx, &rn_shape, &rn_st, DType::F32),
                2.0,
                0,
                2.0,
            )
            .expect("rb gpu");
            assert_eq!(rf.device(), dev);
            assert_eq!(rb.device(), dev);
            assert_close_f32(
                &format!("{tag} renorm fwd"),
                &rf.copy_to_host_f32().unwrap(),
                &rn_fwd_ref,
                1e-4,
            );
            assert_close_f32(
                &format!("{tag} renorm bwd"),
                &rb.copy_to_host_f32().unwrap(),
                &rn_bwd_ref,
                1e-4,
            );

            let hf =
                run_hardshrink(view(&bx, &rn_shape, &rn_st, DType::F32), 0.25).expect("hf gpu");
            let hb = run_hardshrink_backward(
                view(&bgo, &rn_shape, &rn_st, DType::F32),
                view(&bx, &rn_shape, &rn_st, DType::F32),
                0.25,
            )
            .expect("hb gpu");
            assert_eq!(hf.device(), dev);
            assert_eq!(hb.device(), dev);
            assert_close_f32(
                &format!("{tag} hardshrink fwd"),
                &hf.copy_to_host_f32().unwrap(),
                &hs_fwd_ref,
                1e-4,
            );
            assert_close_f32(
                &format!("{tag} hardshrink bwd"),
                &hb.copy_to_host_f32().unwrap(),
                &hs_bwd_ref,
                1e-4,
            );
        }

        // 13. unfold1d_view_backward
        {
            let bgo = StorageBuffer::from_bytes(dev, &f32_bytes(&u1d_go_vals)).expect("u1d gpu");
            let ub = run_unfold1d_view_backward(
                view(&bgo, &u1d_go_shape, &u1d_go_st, DType::F32),
                &u1d_in_shape,
                1,
                3,
                2,
            )
            .expect("u1d bwd gpu");
            assert_eq!(ub.device(), dev);
            assert_close_f32(
                &format!("{tag} unfold1d bwd"),
                &ub.copy_to_host_f32().unwrap(),
                &u1d_bwd_ref,
                1e-4,
            );
        }

        // 14. 17-DType `run_cast` (`I16`, `U16`, `U32`, `U64` <-> `F32`, `I64`, `Bool`)
        {
            let s3 = Shape::new(&[3]);
            let st3 = Strides::contiguous(&s3);

            let bi16 = StorageBuffer::from_bytes(dev, &i16_bytes(&[-12, 0, 321])).expect("i16");
            let bu16 = StorageBuffer::from_bytes(dev, &u16_bytes(&[0, 42, 65000])).expect("u16");
            let bu32 =
                StorageBuffer::from_bytes(dev, &u32_bytes(&[0, 1000, 100_000])).expect("u32");
            let bu64 =
                StorageBuffer::from_bytes(dev, &u64_bytes(&[0, 77, 1_000_000])).expect("u64");
            let bf32 =
                StorageBuffer::from_bytes(dev, &f32_bytes(&[0.0, 15.0, 250.0])).expect("f32");
            let bi64 = StorageBuffer::from_bytes(dev, &i64_bytes(&[0, 99, 5000])).expect("i64");
            let bbool =
                StorageBuffer::from_bytes(dev, &bool_bytes(&[false, true, true])).expect("bool");

            // {I16, U16, U32, U64} -> {F32, I64, Bool}
            assert_close_f32(
                &format!("{tag} i16->f32"),
                &run_cast(view(&bi16, &s3, &st3, DType::I16), DType::F32)
                    .unwrap()
                    .copy_to_host_f32()
                    .unwrap(),
                &[-12.0, 0.0, 321.0],
                1e-4,
            );
            assert_eq!(
                run_cast(view(&bi16, &s3, &st3, DType::I16), DType::I64)
                    .unwrap()
                    .copy_to_host_i64()
                    .unwrap(),
                vec![-12, 0, 321]
            );
            assert_eq!(
                run_cast(view(&bi16, &s3, &st3, DType::I16), DType::Bool)
                    .unwrap()
                    .copy_to_host_bool()
                    .unwrap(),
                vec![true, false, true]
            );

            assert_close_f32(
                &format!("{tag} u16->f32"),
                &run_cast(view(&bu16, &s3, &st3, DType::U16), DType::F32)
                    .unwrap()
                    .copy_to_host_f32()
                    .unwrap(),
                &[0.0, 42.0, 65000.0],
                1e-4,
            );
            assert_eq!(
                run_cast(view(&bu16, &s3, &st3, DType::U16), DType::I64)
                    .unwrap()
                    .copy_to_host_i64()
                    .unwrap(),
                vec![0, 42, 65000]
            );
            assert_eq!(
                run_cast(view(&bu16, &s3, &st3, DType::U16), DType::Bool)
                    .unwrap()
                    .copy_to_host_bool()
                    .unwrap(),
                vec![false, true, true]
            );

            assert_close_f32(
                &format!("{tag} u32->f32"),
                &run_cast(view(&bu32, &s3, &st3, DType::U32), DType::F32)
                    .unwrap()
                    .copy_to_host_f32()
                    .unwrap(),
                &[0.0, 1000.0, 100_000.0],
                1e-4,
            );
            assert_eq!(
                run_cast(view(&bu32, &s3, &st3, DType::U32), DType::I64)
                    .unwrap()
                    .copy_to_host_i64()
                    .unwrap(),
                vec![0, 1000, 100_000]
            );
            assert_eq!(
                run_cast(view(&bu32, &s3, &st3, DType::U32), DType::Bool)
                    .unwrap()
                    .copy_to_host_bool()
                    .unwrap(),
                vec![false, true, true]
            );

            assert_close_f32(
                &format!("{tag} u64->f32"),
                &run_cast(view(&bu64, &s3, &st3, DType::U64), DType::F32)
                    .unwrap()
                    .copy_to_host_f32()
                    .unwrap(),
                &[0.0, 77.0, 1_000_000.0],
                1e-4,
            );
            assert_eq!(
                run_cast(view(&bu64, &s3, &st3, DType::U64), DType::I64)
                    .unwrap()
                    .copy_to_host_i64()
                    .unwrap(),
                vec![0, 77, 1_000_000]
            );
            assert_eq!(
                run_cast(view(&bu64, &s3, &st3, DType::U64), DType::Bool)
                    .unwrap()
                    .copy_to_host_bool()
                    .unwrap(),
                vec![false, true, true]
            );

            // {F32, I64, Bool} -> {I16, U16, U32, U64}
            assert_eq!(
                run_cast(view(&bf32, &s3, &st3, DType::F32), DType::I16)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![0, 15, 250]
            );
            assert_eq!(
                run_cast(view(&bf32, &s3, &st3, DType::F32), DType::U16)
                    .unwrap()
                    .copy_to_host_u16()
                    .unwrap(),
                vec![0, 15, 250]
            );
            assert_eq!(
                run_cast(view(&bf32, &s3, &st3, DType::F32), DType::U32)
                    .unwrap()
                    .copy_to_host_u32()
                    .unwrap(),
                vec![0, 15, 250]
            );
            assert_eq!(
                run_cast(view(&bf32, &s3, &st3, DType::F32), DType::U64)
                    .unwrap()
                    .copy_to_host_u64()
                    .unwrap(),
                vec![0, 15, 250]
            );

            assert_eq!(
                run_cast(view(&bi64, &s3, &st3, DType::I64), DType::I16)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![0, 99, 5000]
            );
            assert_eq!(
                run_cast(view(&bi64, &s3, &st3, DType::I64), DType::U16)
                    .unwrap()
                    .copy_to_host_u16()
                    .unwrap(),
                vec![0, 99, 5000]
            );
            assert_eq!(
                run_cast(view(&bi64, &s3, &st3, DType::I64), DType::U32)
                    .unwrap()
                    .copy_to_host_u32()
                    .unwrap(),
                vec![0, 99, 5000]
            );
            assert_eq!(
                run_cast(view(&bi64, &s3, &st3, DType::I64), DType::U64)
                    .unwrap()
                    .copy_to_host_u64()
                    .unwrap(),
                vec![0, 99, 5000]
            );

            assert_eq!(
                run_cast(view(&bbool, &s3, &st3, DType::Bool), DType::I16)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![0, 1, 1]
            );
            assert_eq!(
                run_cast(view(&bbool, &s3, &st3, DType::Bool), DType::U16)
                    .unwrap()
                    .copy_to_host_u16()
                    .unwrap(),
                vec![0, 1, 1]
            );
            assert_eq!(
                run_cast(view(&bbool, &s3, &st3, DType::Bool), DType::U32)
                    .unwrap()
                    .copy_to_host_u32()
                    .unwrap(),
                vec![0, 1, 1]
            );
            assert_eq!(
                run_cast(view(&bbool, &s3, &st3, DType::Bool), DType::U64)
                    .unwrap()
                    .copy_to_host_u64()
                    .unwrap(),
                vec![0, 1, 1]
            );
        }

        // 15. `I16` unary / binary / reduce / bitwise / strided materialize
        {
            let s22 = Shape::new(&[2, 2]);
            let st22 = Strides::contiguous(&s22);
            let a_vals = [-6i16, 4, 0, -11];
            let b_vals = [10i16, 2, 3, -1];
            let sh_vals = [1i16, 2, 1, 0];
            let ba = StorageBuffer::from_bytes(dev, &i16_bytes(&a_vals)).expect("i16 a");
            let bb = StorageBuffer::from_bytes(dev, &i16_bytes(&b_vals)).expect("i16 b");
            let bs = StorageBuffer::from_bytes(dev, &i16_bytes(&sh_vals)).expect("i16 sh");
            let av = view(&ba, &s22, &st22, DType::I16);
            let bv = view(&bb, &s22, &st22, DType::I16);
            let sv = view(&bs, &s22, &st22, DType::I16);

            // Unary: Neg, Abs, Sign
            assert_eq!(
                run_unary(UnaryOp::Neg, av)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![6, -4, 0, 11]
            );
            assert_eq!(
                run_unary(UnaryOp::Abs, av)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![6, 4, 0, 11]
            );
            assert_eq!(
                run_unary(UnaryOp::Sign, av)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![-1, 1, 0, -1]
            );

            // Binary: Add, Sub, Mul, Maximum, Minimum
            assert_eq!(
                run_binary(BinaryOp::Add, av, bv, &s22)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![4, 6, 3, -12]
            );
            assert_eq!(
                run_binary(BinaryOp::Sub, av, bv, &s22)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![-16, 2, -3, -10]
            );
            assert_eq!(
                run_binary(BinaryOp::Mul, av, bv, &s22)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![-60, 8, 0, 11]
            );
            assert_eq!(
                run_binary(BinaryOp::Maximum, av, bv, &s22)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![10, 4, 3, -1]
            );
            assert_eq!(
                run_binary(BinaryOp::Minimum, av, bv, &s22)
                    .unwrap()
                    .copy_to_host_i16()
                    .unwrap(),
                vec![-6, 2, 0, -11]
            );

            // Reduce: Sum, Max
            let (sum_sh, sum_b) = run_reduce(ReduceOp::Sum, bv, 1, false).expect("i16 sum");
            assert_eq!(sum_sh.dims(), &[2]);
            assert_eq!(sum_b.copy_to_host_i16().unwrap(), vec![12, 2]);
            let (max_sh, max_b) = run_reduce(ReduceOp::Max, bv, 1, false).expect("i16 max");
            assert_eq!(max_sh.dims(), &[2]);
            assert_eq!(max_b.copy_to_host_i16().unwrap(), vec![10, 3]);

            // Bitwise: And, Or, Xor, LeftShift, RightShift, Not
            let (_, band) =
                run_comp_int_binary(CompIntBinaryOp::BitwiseAnd, av, bv).expect("i16 and");
            assert_eq!(
                band.copy_to_host_i16().unwrap(),
                vec![-6 & 10, 4 & 2, 0, -11]
            );
            let (_, bor) = run_comp_int_binary(CompIntBinaryOp::BitwiseOr, av, bv).expect("i16 or");
            assert_eq!(
                bor.copy_to_host_i16().unwrap(),
                vec![-6 | 10, 4 | 2, 3, -11 | -1]
            );
            let (_, bxor) =
                run_comp_int_binary(CompIntBinaryOp::BitwiseXor, av, bv).expect("i16 xor");
            assert_eq!(
                bxor.copy_to_host_i16().unwrap(),
                vec![-6 ^ 10, 4 ^ 2, 3, -11 ^ -1]
            );
            let (_, bshl) =
                run_comp_int_binary(CompIntBinaryOp::BitwiseLeftShift, bv, sv).expect("i16 shl");
            assert_eq!(
                bshl.copy_to_host_i16().unwrap(),
                vec![10 << 1, 2 << 2, 3 << 1, -1]
            );
            let (_, bshr) =
                run_comp_int_binary(CompIntBinaryOp::BitwiseRightShift, av, sv).expect("i16 shr");
            assert_eq!(
                bshr.copy_to_host_i16().unwrap(),
                vec![-6 >> 1, 4 >> 2, 0 >> 1, -11]
            );
            let bnot = run_bitwise_not(bv).expect("i16 not");
            assert_eq!(
                bnot.copy_to_host_i16().unwrap(),
                vec![!10i16, !2i16, !3i16, !-1i16]
            );

            // Strided materialize_contiguous (2x2 transpose: strides [1, 2])
            let st_t = Strides::new(&[1, 2]);
            let transposed = TensorView {
                buf: &bb,
                shape: &s22,
                strides: &st_t,
                offset: 0,
                dtype: DType::I16,
            };
            let mat = materialize_contiguous(transposed).expect("i16 strided materialize");
            assert_eq!(mat.device(), dev);
            assert_eq!(mat.copy_to_host_i16().unwrap(), vec![10, 3, 2, -1]);
        }
    }

    let after = execution_stats();
    assert!(
        after.cuda_ops > before.cuda_ops,
        "Expected CUDA native ops to increment ({} -> {})",
        before.cuda_ops,
        after.cuda_ops
    );
    assert!(
        after.rocm_ops > before.rocm_ops,
        "Expected ROCm native ops to increment ({} -> {})",
        before.rocm_ops,
        after.rocm_ops
    );
    assert_eq!(
        after.cpu_fallback_ops, before.cpu_fallback_ops,
        "Wave 13 mock CUDA & ROCm native ops must incur zero CPU fallbacks (before={}, after={})",
        before.cpu_fallback_ops, after.cpu_fallback_ops
    );
}

// ============================================================================
// 3. Async Runtime (Streams, Events, Graphs), Pinned Memory, & Dense Solvers
// ============================================================================

#[test]
fn wave13_cuda_and_rocm_streams_thread_local_isolation_and_sync() {
    // --- CUDA Streams ---
    let cu_def = CudaStream::default_for(0);
    assert!(cu_def.is_default());
    assert_eq!(cu_def.stream_id(), 0);
    assert_eq!(cu_def.ordinal(), 0);

    let cu_s1 = CudaStream::new(0, -1).expect("CudaStream::new s1");
    let cu_s2 = CudaStream::new(0, 0).expect("CudaStream::new s2");
    assert!(!cu_s1.is_default());
    assert_ne!(cu_s1.stream_id(), cu_s2.stream_id());
    assert_eq!(cu_s1.priority(), -1);

    let cu_prev = set_current_cuda_stream(cu_s1.clone());
    assert_eq!(current_cuda_stream(0), cu_s1);

    // Worker thread sees its own default stream and mutating it does not leak to main thread.
    let s1_id = cu_s1.stream_id();
    let cu_worker = thread::spawn(move || {
        let initial = current_cuda_stream(0);
        assert!(initial.is_default());
        let local = CudaStream::new(0, 0).expect("worker CudaStream::new");
        let old = set_current_cuda_stream(local.clone());
        assert!(old.is_default());
        assert_eq!(current_cuda_stream(0), local);
        assert_ne!(local.stream_id(), s1_id);
        set_current_cuda_stream(old);
    });
    cu_worker.join().expect("cuda stream worker thread");
    assert_eq!(current_cuda_stream(0), cu_s1);

    cu_s1.synchronize().expect("cu_s1 synchronize");
    assert!(cu_s1.query().expect("cu_s1 query"));
    let cu_ev = cu_s1.record_event(None).expect("cu_s1 record_event");
    cu_s2.wait_event(&cu_ev).expect("cu_s2 wait_event");
    cu_s2.wait_stream(&cu_s1).expect("cu_s2 wait_stream");
    cu_s2.synchronize().expect("cu_s2 synchronize");
    set_current_cuda_stream(cu_prev);

    // --- ROCm Streams ---
    let hip_def = RocmStream::default_for(0);
    assert!(hip_def.is_default());
    assert_eq!(hip_def.stream_id(), 0);
    assert_eq!(hip_def.ordinal(), 0);

    let hip_s1 = RocmStream::new(0, -1).expect("RocmStream::new s1");
    let hip_s2 = RocmStream::new(0, 0).expect("RocmStream::new s2");
    assert!(!hip_s1.is_default());
    assert_ne!(hip_s1.stream_id(), hip_s2.stream_id());
    assert_eq!(hip_s1.priority(), -1);

    let hip_prev = set_current_rocm_stream(hip_s1.clone());
    assert_eq!(current_rocm_stream(0), hip_s1);

    let hip_s1_id = hip_s1.stream_id();
    let hip_worker = thread::spawn(move || {
        let initial = current_rocm_stream(0);
        assert!(initial.is_default());
        let local = RocmStream::new(0, 0).expect("worker RocmStream::new");
        let old = set_current_rocm_stream(local.clone());
        assert!(old.is_default());
        assert_eq!(current_rocm_stream(0), local);
        assert_ne!(local.stream_id(), hip_s1_id);
        set_current_rocm_stream(old);
    });
    hip_worker.join().expect("rocm stream worker thread");
    assert_eq!(current_rocm_stream(0), hip_s1);

    hip_s1.synchronize().expect("hip_s1 synchronize");
    assert!(hip_s1.query().expect("hip_s1 query"));
    let hip_ev = hip_s1.record_event(None).expect("hip_s1 record_event");
    hip_s2.wait_event(&hip_ev).expect("hip_s2 wait_event");
    hip_s2.wait_stream(&hip_s1).expect("hip_s2 wait_stream");
    hip_s2.synchronize().expect("hip_s2 synchronize");
    set_current_rocm_stream(hip_prev);
}

#[test]
fn wave13_cuda_and_rocm_events_timing_and_error_checks() {
    // --- CUDA Events ---
    let cu_stream = CudaStream::new(0, 0).expect("cuda stream");
    let cu_start = CudaEvent::new(0, true).expect("cu_start");
    let cu_end = CudaEvent::new(0, true).expect("cu_end");
    let cu_unrecorded = CudaEvent::new(0, true).expect("cu_unrecorded");
    let cu_no_timing = CudaEvent::new(0, false).expect("cu_no_timing");

    assert!(cu_start.enable_timing());
    assert!(!cu_no_timing.enable_timing());
    assert!(cu_unrecorded.query().expect("unrecorded query"));

    // Unrecorded event must error on elapsed_time.
    assert!(matches!(
        cu_start.elapsed_time(&cu_unrecorded),
        Err(FireError::InvalidArgument(_))
    ));

    cu_start.record(Some(&cu_stream)).expect("cu_start record");
    cu_end.record(Some(&cu_stream)).expect("cu_end record");
    cu_end.synchronize().expect("cu_end sync");
    assert!(cu_end.query().expect("cu_end query"));
    let cu_ms = cu_start.elapsed_time(&cu_end).expect("cu elapsed_time");
    assert!(
        cu_ms.is_finite() && cu_ms >= 0.0,
        "Expected non-negative ms, got {cu_ms}"
    );

    // Timing-disabled event must error on elapsed_time even when recorded.
    cu_no_timing
        .record(Some(&cu_stream))
        .expect("cu_no_timing record");
    assert!(matches!(
        cu_no_timing.elapsed_time(&cu_end),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        cu_start.elapsed_time(&cu_no_timing),
        Err(FireError::InvalidArgument(_))
    ));

    // --- ROCm Events ---
    let hip_stream = RocmStream::new(0, 0).expect("rocm stream");
    let hip_start = RocmEvent::new(0, true).expect("hip_start");
    let hip_end = RocmEvent::new(0, true).expect("hip_end");
    let hip_unrecorded = RocmEvent::new(0, true).expect("hip_unrecorded");
    let hip_no_timing = RocmEvent::new(0, false).expect("hip_no_timing");

    assert!(hip_start.enable_timing());
    assert!(!hip_no_timing.enable_timing());
    assert!(hip_unrecorded.query().expect("hip unrecorded query"));

    assert!(matches!(
        hip_start.elapsed_time(&hip_unrecorded),
        Err(FireError::InvalidArgument(_))
    ));

    hip_start
        .record(Some(&hip_stream))
        .expect("hip_start record");
    hip_end.record(Some(&hip_stream)).expect("hip_end record");
    hip_end.synchronize().expect("hip_end sync");
    assert!(hip_end.query().expect("hip_end query"));
    let hip_ms = hip_start.elapsed_time(&hip_end).expect("hip elapsed_time");
    assert!(
        hip_ms.is_finite() && hip_ms >= 0.0,
        "Expected non-negative ms, got {hip_ms}"
    );

    hip_no_timing
        .record(Some(&hip_stream))
        .expect("hip_no_timing record");
    assert!(matches!(
        hip_no_timing.elapsed_time(&hip_end),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        hip_start.elapsed_time(&hip_no_timing),
        Err(FireError::InvalidArgument(_))
    ));
}

#[test]
fn wave13_cuda_and_hip_graph_capture_replay_state_machine() {
    // --- CudaGraph ---
    let cu_stream = CudaStream::new(0, 0).expect("cu graph stream");
    let cu_graph = CudaGraph::new(0);
    assert!(!cu_graph.is_capturing());
    assert!(!cu_graph.is_captured());
    assert_eq!(cu_graph.replay_count(), 0);
    assert!(matches!(
        cu_graph.replay(),
        Err(FireError::InvalidArgument(_))
    ));

    cu_graph
        .capture_begin(Some(&cu_stream))
        .expect("cu capture_begin");
    assert!(cu_graph.is_capturing());
    assert!(matches!(
        cu_graph.capture_begin(Some(&cu_stream)),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        cu_graph.replay(),
        Err(FireError::InvalidArgument(_))
    ));

    cu_graph.capture_end().expect("cu capture_end");
    assert!(!cu_graph.is_capturing());
    assert!(cu_graph.is_captured());
    assert_eq!(cu_graph.replay_count(), 0);

    cu_graph.replay().expect("cu replay 1");
    assert_eq!(cu_graph.replay_count(), 1);
    cu_graph.replay().expect("cu replay 2");
    assert_eq!(cu_graph.replay_count(), 2);

    cu_graph.reset();
    assert!(!cu_graph.is_capturing());
    assert!(!cu_graph.is_captured());
    assert_eq!(cu_graph.replay_count(), 0);
    assert!(matches!(
        cu_graph.replay(),
        Err(FireError::InvalidArgument(_))
    ));

    // --- HipGraph ---
    let hip_stream = RocmStream::new(0, 0).expect("hip graph stream");
    let hip_graph = HipGraph::new(0);
    assert!(!hip_graph.is_capturing());
    assert!(!hip_graph.is_captured());
    assert_eq!(hip_graph.replay_count(), 0);
    assert!(matches!(
        hip_graph.replay(),
        Err(FireError::InvalidArgument(_))
    ));

    hip_graph
        .capture_begin(Some(&hip_stream))
        .expect("hip capture_begin");
    assert!(hip_graph.is_capturing());
    assert!(matches!(
        hip_graph.capture_begin(Some(&hip_stream)),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        hip_graph.replay(),
        Err(FireError::InvalidArgument(_))
    ));

    hip_graph.capture_end().expect("hip capture_end");
    assert!(!hip_graph.is_capturing());
    assert!(hip_graph.is_captured());
    assert_eq!(hip_graph.replay_count(), 0);

    hip_graph.replay().expect("hip replay 1");
    assert_eq!(hip_graph.replay_count(), 1);
    hip_graph.replay().expect("hip replay 2");
    assert_eq!(hip_graph.replay_count(), 2);

    hip_graph.reset();
    assert!(!hip_graph.is_capturing());
    assert!(!hip_graph.is_captured());
    assert_eq!(hip_graph.replay_count(), 0);
    assert!(matches!(
        hip_graph.replay(),
        Err(FireError::InvalidArgument(_))
    ));
}

#[test]
fn wave13_pinned_storage_buffers_and_dense_solver_probes() {
    // 1. StorageBuffer::alloc_pinned_zeroed & StorageBuffer::from_pinned_bytes
    {
        let zeroed = StorageBuffer::alloc_pinned_zeroed(512).expect("alloc_pinned_zeroed");
        assert!(zeroed.is_pinned());
        assert_eq!(zeroed.device(), Device::Cpu);
        assert_eq!(zeroed.byte_len(), 512);
        let z_bytes = zeroed.cpu_bytes().expect("zeroed cpu_bytes");
        assert!(
            (z_bytes.as_ptr() as usize).is_multiple_of(4096),
            "Pinned zeroed buffer must be 4096-byte page-aligned"
        );
        assert!(z_bytes.iter().all(|&b| b == 0));

        let payload: Vec<u8> = (0..256)
            .map(|i| (i as u8).wrapping_mul(7).wrapping_add(3))
            .collect();
        let pinned = StorageBuffer::from_pinned_bytes(&payload).expect("from_pinned_bytes");
        assert!(pinned.is_pinned());
        assert_eq!(pinned.device(), Device::Cpu);
        assert_eq!(pinned.byte_len(), payload.len());
        let p_bytes = pinned.cpu_bytes().expect("pinned cpu_bytes");
        assert!(
            (p_bytes.as_ptr() as usize).is_multiple_of(4096),
            "Pinned copied buffer must be 4096-byte page-aligned"
        );
        assert_eq!(p_bytes, payload.as_slice());

        // Explicit drop verifies clean deallocation without leaks or panics.
        drop(pinned);
        drop(zeroed);
    }

    // 2. cuSOLVER & rocSOLVER dynamic runtime probes must never panic.
    let cu_status = cusolver_status();
    if !cu_status.available {
        assert!(!cu_status.has_potrf);
        assert!(!cu_status.has_geqrf);
        assert!(!cu_status.has_gesvd);
        assert!(!cu_status.has_syevd);
    }

    let roc_status = rocsolver_status();
    assert_eq!(
        roc_status.available,
        roc_status.has_potrf
            || roc_status.has_geqrf
            || roc_status.has_gesvd
            || roc_status.has_syevd
    );
}
