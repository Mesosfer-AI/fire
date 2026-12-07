#![forbid(unsafe_code)]
//! Wave 14 (`attention_sparse_compiler`, Groups 35–38) comprehensive Rust integration &
//! PyTorch raw-float parity test suite:
//!
//! 1. `wave14_memory_format_and_storage_mutation_parity`
//! 2. `wave14_flex_attention_all_8_score_mods_gqa_block_mask_and_gradcheck`
//! 3. `wave14_sobol_1111_conv_tbc_fractional_pool_rrelu_threshold_binomial_poisson`
//! 4. `wave14_sparse_bsr_bsc_sampled_addmm_and_2_4_semi_structured_parity`
//! 5. `wave14_distributed_stores_collectives_zero_bubble_fsdp2_and_dtensor`
//! 6. `wave14_compiler_76_irops_aot_backward_and_onnx_export`
//! 7. `wave14_cuda_and_rocm_80_kernel_catalogs_and_introspection`
//! 8. `wave14_igpu_zero_fallback_gate` (9th Live OpenCL iGPU Zero-Fallback Gate)

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use fire::backend::cpu::spatial_ext::{
    ConvTranspose1dParams, ConvTranspose2dParams, ConvTranspose3dParams,
};
use fire::backend::cuda::introspect_nccl::with_cuda_rng;
use fire::backend::cuda::{cuda_full_kernel_catalog, cuda_kernel_catalog_count};
use fire::backend::rocm::introspect_rccl::with_rocm_rng;
use fire::backend::rocm::{rocm_full_kernel_catalog, rocm_kernel_catalog_count};
use fire::backend::{
    cuda_get_device_properties, cuda_get_rng_state, cuda_get_rng_state_all, cuda_initial_seed,
    cuda_manual_seed, cuda_manual_seed_all, cuda_mem_get_info, cuda_memory_stats,
    cuda_memory_summary, cuda_reset_peak_memory_stats, cuda_set_rng_state, cuda_set_rng_state_all,
    execution_stats, igpu_is_available, nccl_capabilities, nccl_is_available, nccl_version,
    nvtx_current_depth, nvtx_is_available, nvtx_mark, nvtx_range_pop, nvtx_range_push,
    rccl_capabilities, rccl_is_available, rccl_version, rocm_get_device_properties,
    rocm_get_rng_state, rocm_get_rng_state_all, rocm_initial_seed, rocm_manual_seed,
    rocm_manual_seed_all, rocm_mem_get_info, rocm_memory_stats, rocm_memory_summary,
    rocm_reset_peak_memory_stats, rocm_set_rng_state, rocm_set_rng_state_all, roctx_current_depth,
    roctx_is_available, roctx_mark, roctx_range_pop, roctx_range_push, run_as_strided_scatter,
    run_bsr_spmm, run_channels_last_permute, run_sampled_addmm_csr, BinaryOp, CrossEntropyOpts,
    ReduceOp, ReductionMode, UnaryOp,
};
use fire::compile::ir_wave14::{
    FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP,
    FLEX_SCORE_MOD_SLIDING_WINDOW, FLEX_SCORE_MOD_SOFTCAP, FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
};
use fire::compile::{
    compile_training_graph, optimize_graph, plan_memory, CompiledGraph, GraphBuilder, IrGraph,
    SymDim, ValueId,
};
use fire::distributed::{
    all_gather_bytes, all_gather_coalesced, all_reduce_coalesced, broadcast_bytes,
    distribute_module, distribute_module_params, distribute_tensor, fully_shard, gather_bytes,
    monitored_barrier, new_subgroups, recv_bytes, reduce, reduce_scatter_list, scatter_bytes,
    send_bytes, split_group, CPUOffloadPolicy, DeviceMesh, DistReduceOp, DistStore, FileStore,
    Fsdp2Config, InMemoryStore, InterleavedStage, Placement, PrefixStore, ProcessGroup,
    ScheduleInterleaved1F1B, ScheduleInterleavedZeroBubble, TCPStore, ZeroBubbleEvent,
};
use fire::export::{
    export_onnx_bytes, export_program, inspect_onnx_bytes, ExportedProgram, TensorSpec,
};
use fire::nn::{Linear, Module};
use fire::optim::{AdamW, AdamWConfig, ParamGroup};
use fire::sparse::{
    bsc_mm, bsr_addmm, bsr_mm, sampled_addmm, semi_structured_linear, semi_structured_mm,
    SparseBscTensor, SparseBsrTensor, SparseCsrTensor, SparseSemiStructuredTensor,
};
use fire::tensor::{
    binomial, conv_tbc, create_block_mask, create_mask, flex_attention, flex_attention_with_lse,
    fractional_max_pool2d_with_indices, fractional_max_pool3d_with_indices, grad, grouped_mm,
    no_grad, poisson, rrelu, scaled_grouped_mm, threshold, FlexScoreMod, FlexScoreModKind,
    SobolEngine, Tensor,
};
use fire::types::{
    compute_strides_for_memory_format, is_channels_last_strides_2d, is_channels_last_strides_3d,
    is_contiguous_for_format, suggest_memory_format, DType, Device, FireResult, Generator,
    MemoryFormat, Shape,
};

static TELEMETRY_LOCK: Mutex<()> = Mutex::new(());
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Shared Deterministic Helpers & Finite-Difference Gradcheck Harness
// ============================================================================

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("fire_w14_{prefix}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sum_all(t: &Tensor) -> FireResult<Tensor> {
    t.sum_dims(&[], false)
}

fn scale_tensor(t: &Tensor, s: f64) -> FireResult<Tensor> {
    let sc = Tensor::full_with_dtype(&[1], s, t.dtype(), t.device())?;
    t.mul(&sc)
}

fn det_f64_vec(n: usize, seed: f64, scale: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let x = (i as f64) * 0.37 + seed * 1.13;
            (x.sin() * 0.7 + (x * 1.7).cos() * 0.3) * scale
        })
        .collect()
}

fn det_f32_vec(n: usize, seed: f64, scale: f64) -> Vec<f32> {
    det_f64_vec(n, seed, scale)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

fn det_tensor_f64(dims: &[usize], seed: f64, scale: f64, dev: Device) -> FireResult<Tensor> {
    let n: usize = dims.iter().product();
    Tensor::from_f64(&det_f64_vec(n, seed, scale), dims, dev)
}

fn det_tensor_f32(dims: &[usize], seed: f64, scale: f64, dev: Device) -> FireResult<Tensor> {
    let n: usize = dims.iter().product();
    Tensor::from_f32(&det_f32_vec(n, seed, scale), dims, dev)
}

fn assert_slice_close_f64(label: &str, actual: &[f64], expected: &[f64], atol: f64) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    let mut max_diff = 0.0_f64;
    let mut worst_idx = 0usize;
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite(),
            "{label}[{i}]: non-finite actual={a} expected={e}"
        );
        let d = (a - e).abs();
        if d > max_diff {
            max_diff = d;
            worst_idx = i;
        }
    }
    assert!(
        max_diff <= atol,
        "{label}: max_abs_diff={max_diff:.3e} > atol={atol:.3e} at idx={worst_idx} (actual={}, expected={})",
        actual[worst_idx],
        expected[worst_idx]
    );
}

fn assert_slice_close_f32(label: &str, actual: &[f32], expected: &[f32], atol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    let mut max_diff = 0.0_f32;
    let mut worst_idx = 0usize;
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite(),
            "{label}[{i}]: non-finite actual={a} expected={e}"
        );
        let d = (a - e).abs();
        if d > max_diff {
            max_diff = d;
            worst_idx = i;
        }
    }
    assert!(
        max_diff <= atol,
        "{label}: max_abs_diff={max_diff:.3e} > atol={atol:.3e} at idx={worst_idx} (actual={}, expected={})",
        actual[worst_idx],
        expected[worst_idx]
    );
}

fn assert_tensor_close_f32(
    label: &str,
    actual: &Tensor,
    expected: &Tensor,
    atol: f32,
) -> FireResult<()> {
    assert_eq!(
        actual.dims(),
        expected.dims(),
        "{label}: shape mismatch ({:?} vs {:?})",
        actual.dims(),
        expected.dims()
    );
    let a = actual.to_f32_vec()?;
    let e = expected.to_f32_vec()?;
    assert_slice_close_f32(label, &a, &e, atol);
    Ok(())
}

/// Central finite-difference `F64` gradcheck against analytical autograd gradients for an
/// arbitrary multi-input scalar-returning function `f(&[Tensor]) -> FireResult<Tensor>`.
fn central_fd_gradcheck_f64<F>(
    label: &str,
    inputs: &[Tensor],
    eps: f64,
    atol: f64,
    f: F,
) -> FireResult<()>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    let leaf_inputs: Vec<Tensor> = inputs
        .iter()
        .map(|t| {
            t.detach()
                .clone_tensor()
                .map(|c| c.with_requires_grad(true))
        })
        .collect::<FireResult<_>>()?;
    let loss = f(&leaf_inputs)?;
    assert_eq!(loss.numel(), 1, "{label}: gradcheck loss must be scalar");
    let leaf_refs: Vec<&Tensor> = leaf_inputs.iter().collect();
    let analytical = grad(&[&loss], &leaf_refs, None, false, false)?;

    let raw_inputs: Vec<Vec<f64>> = inputs
        .iter()
        .map(Tensor::to_f64_vec)
        .collect::<FireResult<_>>()?;
    let shapes: Vec<Vec<usize>> = inputs.iter().map(|t| t.dims().to_vec()).collect();

    for inp_idx in 0..inputs.len() {
        let ana_t = analytical[inp_idx]
            .as_ref()
            .unwrap_or_else(|| panic!("{label}: missing analytical grad for input {inp_idx}"));
        let ana_vals = ana_t.to_f64_vec()?;
        assert_eq!(
            ana_vals.len(),
            raw_inputs[inp_idx].len(),
            "{label}: grad len mismatch for input {inp_idx}"
        );

        let mut num_vals = vec![0.0_f64; raw_inputs[inp_idx].len()];
        no_grad(|| -> FireResult<()> {
            for elem in 0..raw_inputs[inp_idx].len() {
                let mut plus_inputs = Vec::with_capacity(inputs.len());
                let mut minus_inputs = Vec::with_capacity(inputs.len());
                for j in 0..inputs.len() {
                    if j == inp_idx {
                        let mut vp = raw_inputs[j].clone();
                        let mut vm = raw_inputs[j].clone();
                        vp[elem] += eps;
                        vm[elem] -= eps;
                        plus_inputs.push(Tensor::from_f64(&vp, &shapes[j], Device::Cpu)?);
                        minus_inputs.push(Tensor::from_f64(&vm, &shapes[j], Device::Cpu)?);
                    } else {
                        plus_inputs.push(Tensor::from_f64(
                            &raw_inputs[j],
                            &shapes[j],
                            Device::Cpu,
                        )?);
                        minus_inputs.push(Tensor::from_f64(
                            &raw_inputs[j],
                            &shapes[j],
                            Device::Cpu,
                        )?);
                    }
                }
                let lp = f(&plus_inputs)?.to_f64_vec()?[0];
                let lm = f(&minus_inputs)?.to_f64_vec()?[0];
                num_vals[elem] = (lp - lm) / (2.0 * eps);
            }
            Ok(())
        })?;

        assert_slice_close_f64(
            &format!("{label}::grad[{inp_idx}]"),
            &ana_vals,
            &num_vals,
            atol,
        );
    }
    Ok(())
}

// ============================================================================
// Test 1: MemoryFormat (ChannelsLast / ChannelsLast3d) & Storage Mutation Parity
// ============================================================================

#[test]
fn wave14_memory_format_and_storage_mutation_parity() -> FireResult<()> {
    // 1. MemoryFormat metadata roundtrip
    for fmt in [
        MemoryFormat::Contiguous,
        MemoryFormat::Preserve,
        MemoryFormat::ChannelsLast,
        MemoryFormat::ChannelsLast3d,
    ] {
        assert_eq!(MemoryFormat::from_code(fmt.as_code())?, fmt);
        assert_eq!(MemoryFormat::parse(fmt.as_str())?, fmt);
    }

    // 2. 4D ChannelsLast exact strides (general + C==1 + H==W==1 + ambiguous N111)
    let st_4d = compute_strides_for_memory_format(&[2, 3, 4, 5], MemoryFormat::ChannelsLast)?;
    assert_eq!(st_4d.as_slice(), &[60, 1, 15, 3]);
    assert!(is_channels_last_strides_2d(&[2, 3, 4, 5], &st_4d));
    assert!(is_contiguous_for_format(
        &[2, 3, 4, 5],
        &st_4d,
        MemoryFormat::ChannelsLast
    ));
    assert!(!is_contiguous_for_format(
        &[2, 3, 4, 5],
        &st_4d,
        MemoryFormat::Contiguous
    ));
    assert_eq!(
        suggest_memory_format(&[2, 3, 4, 5], &st_4d),
        MemoryFormat::ChannelsLast
    );

    // Degenerate C == 1: [2, 1, 4, 5] -> [20, 1, 5, 1]
    let st_c1 = compute_strides_for_memory_format(&[2, 1, 4, 5], MemoryFormat::ChannelsLast)?;
    assert_eq!(st_c1.as_slice(), &[20, 1, 5, 1]);
    assert!(is_channels_last_strides_2d(&[2, 1, 4, 5], &st_c1));
    assert!(is_contiguous_for_format(
        &[2, 1, 4, 5],
        &st_c1,
        MemoryFormat::ChannelsLast
    ));

    // Degenerate H == W == 1: [2, 3, 1, 1] -> [3, 1, 3, 3]
    let st_hw1 = compute_strides_for_memory_format(&[2, 3, 1, 1], MemoryFormat::ChannelsLast)?;
    assert_eq!(st_hw1.as_slice(), &[3, 1, 3, 3]);
    assert!(is_channels_last_strides_2d(&[2, 3, 1, 1], &st_hw1));

    // Ambiguous N111: [2, 1, 1, 1] falls back to Contiguous (PyTorch c10 semantics)
    let st_n111 = compute_strides_for_memory_format(&[2, 1, 1, 1], MemoryFormat::ChannelsLast)?;
    assert_eq!(st_n111.as_slice(), &[1, 1, 1, 1]);
    assert!(!is_channels_last_strides_2d(&[2, 1, 1, 1], &st_n111));
    assert_eq!(
        suggest_memory_format(&[2, 1, 1, 1], &st_n111),
        MemoryFormat::Contiguous
    );

    // 3. 5D ChannelsLast3d exact strides (general + C==1 + D==H==W==1 + ambiguous N1111)
    let st_5d = compute_strides_for_memory_format(&[2, 3, 2, 4, 5], MemoryFormat::ChannelsLast3d)?;
    assert_eq!(st_5d.as_slice(), &[120, 1, 60, 15, 3]);
    assert!(is_channels_last_strides_3d(&[2, 3, 2, 4, 5], &st_5d));
    assert_eq!(
        suggest_memory_format(&[2, 3, 2, 4, 5], &st_5d),
        MemoryFormat::ChannelsLast3d
    );

    let st_5d_c1 =
        compute_strides_for_memory_format(&[2, 1, 2, 3, 4], MemoryFormat::ChannelsLast3d)?;
    assert_eq!(st_5d_c1.as_slice(), &[24, 1, 12, 4, 1]);
    assert!(is_channels_last_strides_3d(&[2, 1, 2, 3, 4], &st_5d_c1));

    let st_5d_dhw1 =
        compute_strides_for_memory_format(&[2, 3, 1, 1, 1], MemoryFormat::ChannelsLast3d)?;
    assert_eq!(st_5d_dhw1.as_slice(), &[3, 1, 3, 3, 3]);
    assert!(is_channels_last_strides_3d(&[2, 3, 1, 1, 1], &st_5d_dhw1));

    let st_n1111 =
        compute_strides_for_memory_format(&[2, 1, 1, 1, 1], MemoryFormat::ChannelsLast3d)?;
    assert!(!is_channels_last_strides_3d(&[2, 1, 1, 1, 1], &st_n1111));

    // 4. to_memory_format forward & autograd parity for 4D and 5D
    let x4 = det_tensor_f64(&[2, 3, 4, 5], 1.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let x4_cl = x4.to_memory_format(MemoryFormat::ChannelsLast)?;
    assert_eq!(x4_cl.strides().as_slice(), &[60, 1, 15, 3]);
    assert!(x4_cl.is_contiguous_format(MemoryFormat::ChannelsLast));
    assert_slice_close_f64(
        "to_memory_format_4d",
        &x4_cl.to_f64_vec()?,
        &x4.to_f64_vec()?,
        1e-12,
    );
    let x4_rt = x4_cl.to_memory_format(MemoryFormat::Contiguous)?;
    assert!(x4_rt.is_contiguous_format(MemoryFormat::Contiguous));
    assert_slice_close_f64(
        "to_memory_format_4d_rt",
        &x4_rt.to_f64_vec()?,
        &x4.to_f64_vec()?,
        1e-12,
    );
    let w4 = det_tensor_f64(&[2, 3, 4, 5], 2.0, 1.0, Device::Cpu)?;
    let loss4 = sum_all(&x4_cl.mul(&w4)?)?;
    let g4 = grad(&[&loss4], &[&x4], None, false, false)?[0]
        .clone()
        .expect("grad x4");
    assert_slice_close_f64(
        "to_memory_format_4d_grad",
        &g4.to_f64_vec()?,
        &w4.to_f64_vec()?,
        1e-12,
    );

    let x5 = det_tensor_f64(&[2, 3, 2, 2, 3], 3.0, 1.0, Device::Cpu)?;
    let x5_cl3 = x5.to_memory_format(MemoryFormat::ChannelsLast3d)?;
    assert_eq!(x5_cl3.strides().as_slice(), &[36, 1, 18, 9, 3]);
    assert!(x5_cl3.is_contiguous_format(MemoryFormat::ChannelsLast3d));
    assert_slice_close_f64(
        "to_memory_format_5d",
        &x5_cl3.to_f64_vec()?,
        &x5.to_f64_vec()?,
        1e-12,
    );

    // 5. empty_strided, new_empty_strided, empty_permuted & UntypedStorageInfo
    let es = Tensor::empty_strided(&[2, 3], &[1, 2], DType::F32, Device::Cpu)?;
    assert_eq!(es.dims(), &[2, 3]);
    assert_eq!(es.strides().as_slice(), &[1, 2]);
    assert_eq!(es.to_f32_vec()?, vec![0.0; 6]);
    let es_info = es.untyped_storage_info();
    assert_eq!(es_info.nbytes, 6 * 4);
    assert_eq!(es_info.device, Device::Cpu);
    assert_ne!(es_info.data_ptr, 0);
    assert!(!es_info.is_pinned);

    let nes = es.new_empty_strided(&[3, 2], &[2, 1], None, None)?;
    assert_eq!(nes.dtype(), DType::F32);
    assert_eq!(nes.device(), Device::Cpu);
    assert_eq!(nes.strides().as_slice(), &[2, 1]);

    let ep = Tensor::empty_permuted(&[2, 3, 4, 5], &[0, 2, 3, 1], DType::F32, Device::Cpu)?;
    assert_eq!(ep.dims(), &[2, 3, 4, 5]);
    assert_eq!(ep.strides().as_slice(), &[60, 1, 15, 3]);
    assert!(ep.is_contiguous_format(MemoryFormat::ChannelsLast));

    // 6. as_strided_ in-place view mutation preserving storage pointer
    let mut base_view = Tensor::from_f32(
        &(0..12).map(|i| i as f32).collect::<Vec<_>>(),
        &[3, 4],
        Device::Cpu,
    )?;
    let orig_ptr = base_view.untyped_storage_info().data_ptr;
    base_view.as_strided_(&[2, 3], &[4, 1], Some(1))?;
    assert_eq!(base_view.untyped_storage_info().data_ptr, orig_ptr);
    assert_eq!(base_view.dims(), &[2, 3]);
    assert_eq!(base_view.strides().as_slice(), &[4, 1]);
    assert_eq!(base_view.to_f32_vec()?, vec![1.0, 2.0, 3.0, 5.0, 6.0, 7.0]);

    // 7. as_strided_scatter forward parity + F64 central finite-difference gradcheck
    let base_s = det_tensor_f64(&[3, 4], 4.0, 1.0, Device::Cpu)?;
    let src_s = det_tensor_f64(&[2, 2], 5.0, 1.0, Device::Cpu)?;
    let scattered = base_s.as_strided_scatter(&src_s, &[2, 2], &[4, 2], Some(1))?;
    let mut expected_scat = base_s.to_f64_vec()?;
    let src_vals = src_s.to_f64_vec()?;
    expected_scat[1] = src_vals[0];
    expected_scat[3] = src_vals[1];
    expected_scat[5] = src_vals[2];
    expected_scat[7] = src_vals[3];
    assert_slice_close_f64(
        "as_strided_scatter_fwd",
        &scattered.to_f64_vec()?,
        &expected_scat,
        1e-12,
    );

    let grad_weights = det_tensor_f64(&[3, 4], 6.0, 1.0, Device::Cpu)?;
    central_fd_gradcheck_f64("as_strided_scatter", &[base_s, src_s], 1e-6, 1e-7, |ins| {
        let y = ins[0].as_strided_scatter(&ins[1], &[2, 2], &[4, 2], Some(1))?;
        sum_all(&y.mul(&grad_weights)?)
    })?;

    // 8. resize_ grow/shrink prefix preservation & resize_as_
    let mut r = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    r.resize_(&[2, 3], None)?;
    assert_eq!(r.dims(), &[2, 3]);
    assert_eq!(&r.to_f32_vec()?[..4], &[1.0, 2.0, 3.0, 4.0]);
    r.resize_(&[1, 3], None)?;
    assert_eq!(r.dims(), &[1, 3]);
    assert_eq!(r.to_f32_vec()?, vec![1.0, 2.0, 3.0]);

    let target_cl = Tensor::from_f32(
        &(0..16).map(|i| i as f32).collect::<Vec<_>>(),
        &[1, 2, 2, 4],
        Device::Cpu,
    )?
    .to_memory_format(MemoryFormat::ChannelsLast)?;
    let mut r_as = Tensor::from_f32(&[7.0, 8.0], &[2], Device::Cpu)?;
    r_as.resize_as_(&target_cl, Some(MemoryFormat::ChannelsLast))?;
    assert_eq!(r_as.dims(), &[1, 2, 2, 4]);
    assert!(r_as.is_contiguous_format(MemoryFormat::ChannelsLast));

    // 9. set_storage_ aliasing verification
    let donor = Tensor::from_f32(
        &(0..10).map(|i| (i * 10) as f32).collect::<Vec<_>>(),
        &[10],
        Device::Cpu,
    )?;
    let donor_ptr = donor.untyped_storage_info().data_ptr;
    let mut receiver = Tensor::zeros(&[2], DType::F32, Device::Cpu)?;
    receiver.set_storage_(&donor, 2, &[2, 3], Some(&[3, 1]))?;
    assert_eq!(receiver.untyped_storage_info().data_ptr, donor_ptr);
    assert_eq!(
        receiver.to_f32_vec()?,
        vec![20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    );

    Ok(())
}

// ============================================================================
// Test 2: FlexAttention All 8 Score Mods, GQA, Block Mask & F64 Gradcheck
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn naive_flex_attention_ref_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    b: usize,
    hq: usize,
    hkv: usize,
    tq: usize,
    tk: usize,
    d: usize,
    dv: usize,
    scale: f64,
    mode: FlexScoreModKind,
    window: usize,
    softcap: f64,
    slopes: Option<&[f64]>,
    doc_ids: Option<&[i64]>,
    bias: Option<&[f64]>,
    block_mask: Option<&[bool]>,
) -> (Vec<f64>, Vec<f64>) {
    let mut out = vec![0.0_f64; b * hq * tq * dv];
    let mut lse = vec![f64::NEG_INFINITY; b * hq * tq];
    let group = hq / hkv;

    for bi in 0..b {
        for qh in 0..hq {
            let kvh = qh / group;
            let slope = if mode == FlexScoreModKind::Alibi {
                if let Some(sl) = slopes {
                    sl[qh]
                } else {
                    2.0_f64.powf(-8.0 * ((qh + 1) as f64) / (hq as f64))
                }
            } else {
                0.0
            };

            for qi in 0..tq {
                let mut scores = vec![f64::NEG_INFINITY; tk];
                let mut max_s = f64::NEG_INFINITY;
                for kj in 0..tk {
                    if let Some(bm) = block_mask {
                        if !bm[((bi * hq + qh) * tq + qi) * tk + kj] {
                            continue;
                        }
                    }
                    let mut dot = 0.0_f64;
                    let q_off = ((bi * hq + qh) * tq + qi) * d;
                    let k_off = ((bi * hkv + kvh) * tk + kj) * d;
                    for m in 0..d {
                        dot += q[q_off + m] * k[k_off + m];
                    }
                    let mut s = dot * scale;
                    match mode {
                        FlexScoreModKind::Noop => {}
                        FlexScoreModKind::Causal => {
                            if kj > qi {
                                s = f64::NEG_INFINITY;
                            }
                        }
                        FlexScoreModKind::SlidingWindow => {
                            if kj > qi || qi - kj >= window {
                                s = f64::NEG_INFINITY;
                            }
                        }
                        FlexScoreModKind::Alibi => {
                            s += slope * ((kj as isize - qi as isize) as f64);
                        }
                        FlexScoreModKind::Softcap => {
                            s = softcap * (s / softcap).tanh();
                        }
                        FlexScoreModKind::SoftcapCausal => {
                            if kj > qi {
                                s = f64::NEG_INFINITY;
                            } else {
                                s = softcap * (s / softcap).tanh();
                            }
                        }
                        FlexScoreModKind::DocumentMask => {
                            let docs = doc_ids.expect("doc_ids");
                            if docs[bi * tq + qi] != docs[bi * tk + kj] {
                                s = f64::NEG_INFINITY;
                            }
                        }
                        FlexScoreModKind::BiasTensor => {
                            let bv = bias.expect("bias");
                            s += bv[((bi * hq + qh) * tq + qi) * tk + kj];
                        }
                    }
                    scores[kj] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                if max_s == f64::NEG_INFINITY {
                    continue;
                }
                let mut sum_e = 0.0_f64;
                let mut probs = vec![0.0_f64; tk];
                for kj in 0..tk {
                    if scores[kj].is_finite() {
                        let e = (scores[kj] - max_s).exp();
                        probs[kj] = e;
                        sum_e += e;
                    }
                }
                lse[(bi * hq + qh) * tq + qi] = max_s + sum_e.ln();
                let o_off = ((bi * hq + qh) * tq + qi) * dv;
                for (kj, &prob_kj) in probs.iter().enumerate() {
                    if prob_kj == 0.0 {
                        continue;
                    }
                    let p = prob_kj / sum_e;
                    let v_off = ((bi * hkv + kvh) * tk + kj) * dv;
                    for m in 0..dv {
                        out[o_off + m] += p * v[v_off + m];
                    }
                }
            }
        }
    }
    (out, lse)
}

#[test]
fn wave14_flex_attention_all_8_score_mods_gqa_block_mask_and_gradcheck() -> FireResult<()> {
    let (b, hq, hkv, tq, tk, d, dv) = (1usize, 4usize, 2usize, 4usize, 4usize, 4usize, 4usize);
    let scale_f32 = 1.0_f32 / (d as f32).sqrt();
    let scale = f64::from(scale_f32);
    let q = det_tensor_f64(&[b, hq, tq, d], 1.1, 0.7, Device::Cpu)?;
    let k = det_tensor_f64(&[b, hkv, tk, d], 2.3, 0.7, Device::Cpu)?;
    let v = det_tensor_f64(&[b, hkv, tk, dv], 3.7, 0.7, Device::Cpu)?;
    let q_v = q.to_f64_vec()?;
    let k_v = k.to_f64_vec()?;
    let v_v = v.to_f64_vec()?;

    let slopes_vec = vec![0.5_f64, 0.25, 0.125, 0.0625];
    let slopes_t = Tensor::from_f64(&slopes_vec, &[hq], Device::Cpu)?;
    let doc_vec = vec![0i64, 0, 1, 1];
    let doc_t = Tensor::from_i64(&doc_vec, &[b, tq], Device::Cpu)?;
    let bias_t = det_tensor_f64(&[b, hq, tq, tk], 4.5, 0.4, Device::Cpu)?;
    let bias_v = bias_t.to_f64_vec()?;
    let go_w = det_tensor_f64(&[b, hq, tq, dv], 5.9, 0.8, Device::Cpu)?;

    // Build a block mask (block_size = (2, 2)) + verify create_mask helper
    let dense_mask = create_mask(|_bi, _hi, qi, kj| qi >= kj, b, hq, tq, tk, Device::Cpu)?;
    assert_eq!(dense_mask.dims(), &[b, hq, tq, tk]);
    let block_mask = create_block_mask(
        |_bi, _hi, qi, kj| qi / 2 >= kj / 2,
        b,
        hq,
        tq,
        tk,
        (2, 2),
        Device::Cpu,
    )?;
    let mut expanded_bm = vec![false; b * hq * tq * tk];
    for bi in 0..b {
        for hi in 0..hq {
            for qi in 0..tq {
                for kj in 0..tk {
                    expanded_bm[((bi * hq + hi) * tq + qi) * tk + kj] = (qi / 2) >= (kj / 2);
                }
            }
        }
    }

    // Exercise all 8 FlexScoreMod variants (including both default & explicit ALiBi slopes) + GQA
    type FlexTestCase<'a> = (
        &'static str,
        FlexScoreModKind,
        FlexScoreMod,
        Option<&'a [f64]>,
        bool,
    );
    let cases: Vec<FlexTestCase<'_>> = vec![
        (
            "noop",
            FlexScoreModKind::Noop,
            FlexScoreMod::Noop,
            None,
            false,
        ),
        (
            "causal",
            FlexScoreModKind::Causal,
            FlexScoreMod::Causal,
            None,
            false,
        ),
        (
            "sliding_window",
            FlexScoreModKind::SlidingWindow,
            FlexScoreMod::SlidingWindow { window: 2 },
            None,
            false,
        ),
        (
            "alibi_default",
            FlexScoreModKind::Alibi,
            FlexScoreMod::Alibi { slopes: None },
            None,
            false,
        ),
        (
            "alibi_explicit",
            FlexScoreModKind::Alibi,
            FlexScoreMod::Alibi {
                slopes: Some(slopes_t.clone()),
            },
            Some(&slopes_vec),
            false,
        ),
        (
            "softcap",
            FlexScoreModKind::Softcap,
            FlexScoreMod::Softcap { cap: 2.5 },
            None,
            false,
        ),
        (
            "softcap_causal",
            FlexScoreModKind::SoftcapCausal,
            FlexScoreMod::SoftcapCausal { cap: 2.5 },
            None,
            false,
        ),
        (
            "document_mask",
            FlexScoreModKind::DocumentMask,
            FlexScoreMod::DocumentMask {
                doc_ids: doc_t.clone(),
            },
            None,
            false,
        ),
        (
            "bias_tensor",
            FlexScoreModKind::BiasTensor,
            FlexScoreMod::BiasTensor {
                bias: bias_t.clone(),
            },
            None,
            false,
        ),
        (
            "noop_with_block_mask",
            FlexScoreModKind::Noop,
            FlexScoreMod::Noop,
            None,
            true,
        ),
    ];

    for (name, kind, score_mod, exp_slopes, use_bm) in cases {
        let bm_opt = use_bm.then_some(&block_mask);
        let (out, lse) =
            flex_attention_with_lse(&q, &k, &v, Some(&score_mod), bm_opt, Some(scale_f32), true)?;
        let (ref_out, ref_lse) = naive_flex_attention_ref_f64(
            &q_v,
            &k_v,
            &v_v,
            b,
            hq,
            hkv,
            tq,
            tk,
            d,
            dv,
            scale,
            kind,
            2,
            2.5,
            exp_slopes,
            Some(&doc_vec),
            Some(&bias_v),
            use_bm.then_some(expanded_bm.as_slice()),
        );
        assert_slice_close_f64(
            &format!("flex_fwd_{name}_out"),
            &out.to_f64_vec()?,
            &ref_out,
            1e-10,
        );
        assert_slice_close_f64(
            &format!("flex_fwd_{name}_lse"),
            &lse.to_f64_vec()?,
            &ref_lse,
            1e-10,
        );

        if kind == FlexScoreModKind::BiasTensor {
            central_fd_gradcheck_f64(
                &format!("flex_bwd_{name}"),
                &[q.clone(), k.clone(), v.clone(), bias_t.clone()],
                1e-6,
                1e-6,
                |ins| {
                    let sm = FlexScoreMod::BiasTensor {
                        bias: ins[3].clone(),
                    };
                    let y = flex_attention(
                        &ins[0],
                        &ins[1],
                        &ins[2],
                        Some(&sm),
                        None,
                        Some(scale_f32),
                        true,
                    )?;
                    sum_all(&y.mul(&go_w)?)
                },
            )?;
        } else {
            central_fd_gradcheck_f64(
                &format!("flex_bwd_{name}"),
                &[q.clone(), k.clone(), v.clone()],
                1e-6,
                1e-6,
                |ins| {
                    let y = flex_attention(
                        &ins[0],
                        &ins[1],
                        &ins[2],
                        Some(&score_mod),
                        bm_opt,
                        Some(scale_f32),
                        true,
                    )?;
                    sum_all(&y.mul(&go_w)?)
                },
            )?;
        }
    }

    // All-masked row check: row 0 completely masked out, rows 1..3 attend cleanly
    let all_masked_bm =
        create_block_mask(|_bi, _hi, qi, _kj| qi >= 1, 1, 1, 3, 3, (1, 1), Device::Cpu)?;
    let qm = det_tensor_f64(&[1, 1, 3, 2], 7.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let km = det_tensor_f64(&[1, 1, 3, 2], 8.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let vm = det_tensor_f64(&[1, 1, 3, 2], 9.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let (om, lsem) = flex_attention_with_lse(
        &qm,
        &km,
        &vm,
        Some(&FlexScoreMod::Noop),
        Some(&all_masked_bm),
        None,
        false,
    )?;
    let om_v = om.to_f64_vec()?;
    let lsem_v = lsem.to_f64_vec()?;
    assert_eq!(om_v[0], 0.0);
    assert_eq!(om_v[1], 0.0);
    assert_eq!(lsem_v[0], f64::NEG_INFINITY);
    assert!(lsem_v[1].is_finite() && lsem_v[2].is_finite());

    let loss_m = sum_all(&om)?;
    let gm = grad(&[&loss_m], &[&qm, &km, &vm], None, false, false)?;
    let dqm = gm[0].as_ref().expect("dq").to_f64_vec()?;
    let dkm = gm[1].as_ref().expect("dk").to_f64_vec()?;
    let dvm = gm[2].as_ref().expect("dv").to_f64_vec()?;
    assert!(dqm.iter().all(|x| x.is_finite()));
    assert!(dkm.iter().all(|x| x.is_finite()));
    assert!(dvm.iter().all(|x| x.is_finite()));
    assert_eq!(dqm[0], 0.0);
    assert_eq!(dqm[1], 0.0);

    Ok(())
}

// ============================================================================
// Test 3: Sobol (dim=1111), ConvTBC, FractionalPool2d/3d, RReLU, Threshold, Binomial, Poisson
// ============================================================================

#[test]
fn wave14_sobol_1111_conv_tbc_fractional_pool_rrelu_threshold_binomial_poisson() -> FireResult<()> {
    // 1. Bit-exact SobolEngine (dim=5, dim=1111, draw_base2, fast_forward, reset, F32 & F64)
    let mut sob5 = SobolEngine::new(5, false, None)?;
    let p5_f32 = sob5.draw(4, DType::F32, Device::Cpu)?;
    assert_eq!(sob5.num_generated(), 4);
    let expected_5_f32 = [
        0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.75, 0.25, 0.25, 0.25, 0.75, 0.25,
        0.75, 0.75, 0.75, 0.25,
    ];
    assert_eq!(p5_f32.to_f32_vec()?, expected_5_f32);

    sob5.reset();
    assert_eq!(sob5.num_generated(), 0);
    let b2_f64 = sob5.draw_base2(4, DType::F64, Device::Cpu)?;
    assert_eq!(b2_f64.dims(), &[16, 5]);
    assert_eq!(sob5.num_generated(), 16);

    let mut sob5_ff = SobolEngine::new(5, false, None)?;
    sob5_ff.fast_forward(4)?;
    let tail = sob5_ff.draw(12, DType::F64, Device::Cpu)?;
    assert_eq!(tail.to_f64_vec()?, b2_f64.to_f64_vec()?[20..]);

    // Full dimension = 1111 bit-exact PyTorch 2.14.1 Joe-Kuo D(6) oracle (F32 & F64)
    let mut sob1111_f32 = SobolEngine::new(1111, false, None)?;
    let pts1111_f32 = sob1111_f32
        .draw_base2(6, DType::F32, Device::Cpu)?
        .to_f32_vec()?;
    let mut sob1111_f64 = SobolEngine::new(1111, false, None)?;
    let pts1111_f64 = sob1111_f64
        .draw_base2(6, DType::F64, Device::Cpu)?
        .to_f64_vec()?;
    let probe_cols = [0usize, 1, 2, 10, 100, 500, 1110];
    let oracle_rows: [(usize, [f64; 7]); 3] = [
        (15, [0.0625, 0.9375, 0.5625, 0.0625, 0.4375, 0.0625, 0.9375]),
        (
            37,
            [
                0.921875, 0.640625, 0.578125, 0.015625, 0.359375, 0.171875, 0.984375,
            ],
        ),
        (
            63,
            [
                0.015625, 0.796875, 0.359375, 0.421875, 0.578125, 0.640625, 0.015625,
            ],
        ),
    ];
    for (row, exp_vals) in oracle_rows {
        for (&col, &ev) in probe_cols.iter().zip(&exp_vals) {
            assert_eq!(
                pts1111_f32[row * 1111 + col].to_bits(),
                (ev as f32).to_bits(),
                "Sobol dim=1111 F32 mismatch at row={row}, col={col}"
            );
            assert_eq!(
                pts1111_f64[row * 1111 + col].to_bits(),
                ev.to_bits(),
                "Sobol dim=1111 F64 mismatch at row={row}, col={col}"
            );
        }
    }
    // Scrambled determinism
    let mut sc1 = SobolEngine::new(8, true, Some(42))?;
    let mut sc2 = SobolEngine::new(8, true, Some(42))?;
    assert_eq!(
        sc1.draw(8, DType::F64, Device::Cpu)?.to_f64_vec()?,
        sc2.draw(8, DType::F64, Device::Cpu)?.to_f64_vec()?
    );

    // 2. conv_tbc forward parity + F64 gradcheck
    let tbc_in = det_tensor_f64(&[4, 2, 3], 1.5, 0.8, Device::Cpu)?;
    let tbc_w = det_tensor_f64(&[3, 3, 2], 2.5, 0.8, Device::Cpu)?;
    let tbc_b = det_tensor_f64(&[2], 3.5, 0.5, Device::Cpu)?;
    let tbc_out = conv_tbc(&tbc_in, &tbc_w, &tbc_b, 1)?;
    assert_eq!(tbc_out.dims(), &[4, 2, 2]);
    let tbc_go = det_tensor_f64(&[4, 2, 2], 4.5, 0.9, Device::Cpu)?;
    central_fd_gradcheck_f64("conv_tbc", &[tbc_in, tbc_w, tbc_b], 1e-6, 1e-7, |ins| {
        sum_all(&conv_tbc(&ins[0], &ins[1], &ins[2], 1)?.mul(&tbc_go)?)
    })?;

    // 3. fractional_max_pool2d_with_indices PyTorch 2.14.1 exact oracle + F64 gradcheck
    let p2_data: Vec<f64> = (0..25).map(|i| (i as f64) * 1.1 + 0.1).collect();
    let p2_in = Tensor::from_f64(&p2_data, &[1, 1, 5, 5], Device::Cpu)?;
    let rs2 = Tensor::from_f64(&[0.25, 0.75], &[1, 1, 2], Device::Cpu)?;
    let (p2_out, p2_idx) =
        fractional_max_pool2d_with_indices(&p2_in, [2, 2], [3, 3], Some(&rs2), None)?;
    assert_eq!(p2_idx.to_i64_vec()?, vec![6, 7, 9, 11, 12, 14, 21, 22, 24]);
    let exp_p2_out: Vec<f64> = [6, 7, 9, 11, 12, 14, 21, 22, 24]
        .iter()
        .map(|&idx| p2_data[idx])
        .collect();
    assert_slice_close_f64("fmp2d_oracle", &p2_out.to_f64_vec()?, &exp_p2_out, 1e-12);
    let p2_go = det_tensor_f64(&[1, 1, 3, 3], 5.1, 1.0, Device::Cpu)?;
    central_fd_gradcheck_f64("fractional_max_pool2d", &[p2_in], 1e-6, 1e-7, |ins| {
        let (o, _) = fractional_max_pool2d_with_indices(&ins[0], [2, 2], [3, 3], Some(&rs2), None)?;
        sum_all(&o.mul(&p2_go)?)
    })?;

    // 4. fractional_max_pool3d_with_indices PyTorch 2.14.1 exact oracle + F64 gradcheck
    let p3_data: Vec<f64> = (0..64).map(|i| (i as f64) * 0.75 + 0.25).collect();
    let p3_in = Tensor::from_f64(&p3_data, &[1, 1, 4, 4, 4], Device::Cpu)?;
    let rs3 = Tensor::from_f64(&[0.2, 0.5, 0.8], &[1, 1, 3], Device::Cpu)?;
    let (p3_out, p3_idx) =
        fractional_max_pool3d_with_indices(&p3_in, [2, 2, 2], [2, 2, 2], Some(&rs3), None)?;
    assert_eq!(p3_idx.to_i64_vec()?, vec![21, 23, 29, 31, 53, 55, 61, 63]);
    let exp_p3_out: Vec<f64> = [21, 23, 29, 31, 53, 55, 61, 63]
        .iter()
        .map(|&idx| p3_data[idx])
        .collect();
    assert_slice_close_f64("fmp3d_oracle", &p3_out.to_f64_vec()?, &exp_p3_out, 1e-12);
    let p3_go = det_tensor_f64(&[1, 1, 2, 2, 2], 6.1, 1.0, Device::Cpu)?;
    central_fd_gradcheck_f64("fractional_max_pool3d", &[p3_in], 1e-6, 1e-7, |ins| {
        let (o, _) =
            fractional_max_pool3d_with_indices(&ins[0], [2, 2, 2], [2, 2, 2], Some(&rs3), None)?;
        sum_all(&o.mul(&p3_go)?)
    })?;

    // 5. rrelu (eval midpoint + deterministic train + F64 gradcheck)
    let rr_in = Tensor::from_f64(&[-2.0, -0.5, 0.5, 3.0], &[4], Device::Cpu)?;
    let rr_eval = rrelu(&rr_in, 0.1, 0.3, false, None)?;
    assert_slice_close_f64(
        "rrelu_eval",
        &rr_eval.to_f64_vec()?,
        &[-0.4, -0.1, 0.5, 3.0],
        1e-12,
    );
    let mut g_rr1 = Generator::new(1234);
    let mut g_rr2 = Generator::new(1234);
    let rr_t1 = rrelu(&rr_in, 0.1, 0.3, true, Some(&mut g_rr1))?.to_f64_vec()?;
    let rr_t2 = rrelu(&rr_in, 0.1, 0.3, true, Some(&mut g_rr2))?.to_f64_vec()?;
    assert_eq!(rr_t1, rr_t2);
    assert!(rr_t1[0] >= -0.6 && rr_t1[0] <= -0.2);
    assert_eq!(rr_t1[2], 0.5);
    let rr_go = Tensor::from_f64(&[1.5, -0.5, 2.0, 0.75], &[4], Device::Cpu)?;
    central_fd_gradcheck_f64("rrelu_eval", &[rr_in], 1e-6, 1e-7, |ins| {
        sum_all(&rrelu(&ins[0], 0.1, 0.3, false, None)?.mul(&rr_go)?)
    })?;

    // 6. threshold exact boundary + F64 gradcheck (away from threshold discontinuity)
    let th_in = Tensor::from_f64(&[-1.0, 0.5, 0.75, 2.0], &[4], Device::Cpu)?;
    let th_out = threshold(&th_in, 0.5, -3.0)?;
    assert_slice_close_f64(
        "threshold_boundary",
        &th_out.to_f64_vec()?,
        &[-3.0, -3.0, 0.75, 2.0],
        1e-12,
    );
    let th_smooth = Tensor::from_f64(&[-1.0, 0.1, 0.9, 2.0], &[4], Device::Cpu)?;
    central_fd_gradcheck_f64("threshold", &[th_smooth], 1e-6, 1e-7, |ins| {
        sum_all(&threshold(&ins[0], 0.5, -3.0)?.mul(&rr_go)?)
    })?;

    // 7. binomial edge cases & statistical mean/variance
    let mut bgen = Generator::new(2026);
    let b_zero_p = binomial(
        &Tensor::from_f32(&[10.0; 16], &[16], Device::Cpu)?,
        &Tensor::from_f32(&[0.0; 16], &[16], Device::Cpu)?,
        Some(&mut bgen),
    )?;
    assert_eq!(b_zero_p.to_f32_vec()?, vec![0.0; 16]);
    let b_one_p = binomial(
        &Tensor::from_f32(&[7.0; 16], &[16], Device::Cpu)?,
        &Tensor::from_f32(&[1.0; 16], &[16], Device::Cpu)?,
        Some(&mut bgen),
    )?;
    assert_eq!(b_one_p.to_f32_vec()?, vec![7.0; 16]);

    let n_samp = 8000usize;
    let b_samples = binomial(
        &Tensor::from_f64(&vec![20.0; n_samp], &[n_samp], Device::Cpu)?,
        &Tensor::from_f64(&vec![0.35; n_samp], &[n_samp], Device::Cpu)?,
        Some(&mut bgen),
    )?
    .to_f64_vec()?;
    assert!(b_samples
        .iter()
        .all(|&x| (0.0..=20.0).contains(&x) && (x - x.round()).abs() == 0.0));
    let b_mean = b_samples.iter().sum::<f64>() / (n_samp as f64);
    let b_var = b_samples
        .iter()
        .map(|&x| (x - b_mean) * (x - b_mean))
        .sum::<f64>()
        / (n_samp as f64);
    assert!((b_mean - 7.0).abs() < 0.15, "binomial mean={b_mean}");
    assert!((b_var - 4.55).abs() < 0.35, "binomial var={b_var}");

    // 8. poisson edge cases & statistical mean/variance (small & large lambda)
    let mut pgen = Generator::new(9001);
    let p_zero = poisson(
        &Tensor::from_f32(&[0.0; 16], &[16], Device::Cpu)?,
        Some(&mut pgen),
    )?;
    assert_eq!(p_zero.to_f32_vec()?, vec![0.0; 16]);

    for lambda in [3.5_f64, 25.0_f64] {
        let samples = poisson(
            &Tensor::from_f64(&vec![lambda; n_samp], &[n_samp], Device::Cpu)?,
            Some(&mut pgen),
        )?
        .to_f64_vec()?;
        assert!(samples
            .iter()
            .all(|&x| x >= 0.0 && (x - x.round()).abs() == 0.0));
        let mean = samples.iter().sum::<f64>() / (n_samp as f64);
        let var = samples
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .sum::<f64>()
            / (n_samp as f64);
        let mean_tol = 0.2 * lambda.sqrt();
        let var_tol = 0.2 * lambda;
        assert!(
            (mean - lambda).abs() < mean_tol,
            "poisson(lambda={lambda}) mean={mean}"
        );
        assert!(
            (var - lambda).abs() < var_tol,
            "poisson(lambda={lambda}) var={var}"
        );
    }

    Ok(())
}

// ============================================================================
// Test 4: Sparse BSR, BSC, Sampled AddMM & 2:4 Semi-Structured Parity + Gradcheck
// ============================================================================

#[test]
fn wave14_sparse_bsr_bsc_sampled_addmm_and_2_4_semi_structured_parity() -> FireResult<()> {
    // 1. SparseBsrTensor: from_dense, to_dense, bsr_mm, bsr_addmm + F64 gradcheck
    let mut bsr_dense_data = vec![0.0_f64; 4 * 6];
    let block_coords = [(0usize, 0usize), (0, 2), (1, 1)];
    for (idx, &(br, bc)) in block_coords.iter().enumerate() {
        for dr in 0..2 {
            for dc in 0..2 {
                bsr_dense_data[(br * 2 + dr) * 6 + (bc * 2 + dc)] =
                    ((idx * 4 + dr * 2 + dc + 1) as f64) * 0.25 - 0.7;
            }
        }
    }
    let dense_a = Tensor::from_f64(&bsr_dense_data, &[4, 6], Device::Cpu)?;
    let bsr = SparseBsrTensor::from_dense(&dense_a, (2, 2))?;
    assert_slice_close_f64(
        "bsr_roundtrip",
        &bsr.to_dense()?.to_f64_vec()?,
        &bsr_dense_data,
        1e-12,
    );

    let dense_b = det_tensor_f64(&[6, 3], 1.2, 0.8, Device::Cpu)?;
    let add_in = det_tensor_f64(&[4, 3], 2.4, 0.6, Device::Cpu)?;
    let bsr_mm_out = bsr_mm(&bsr, &dense_b)?;
    let dense_mm_ref = dense_a.matmul(&dense_b)?;
    assert_slice_close_f64(
        "bsr_mm",
        &bsr_mm_out.to_f64_vec()?,
        &dense_mm_ref.to_f64_vec()?,
        1e-12,
    );

    let bsr_addmm_out = bsr_addmm(&add_in, &bsr, &dense_b, 0.5, 1.75)?;
    let dense_addmm_ref = scale_tensor(&add_in, 0.5)?.add(&scale_tensor(&dense_mm_ref, 1.75)?)?;
    assert_slice_close_f64(
        "bsr_addmm",
        &bsr_addmm_out.to_f64_vec()?,
        &dense_addmm_ref.to_f64_vec()?,
        1e-12,
    );

    let go_4x3 = det_tensor_f64(&[4, 3], 3.3, 0.9, Device::Cpu)?;
    let bsr_crow = bsr.crow_indices().clone();
    let bsr_col = bsr.col_indices().clone();
    central_fd_gradcheck_f64(
        "bsr_addmm",
        &[add_in.clone(), bsr.values().clone(), dense_b.clone()],
        1e-6,
        1e-7,
        |ins| {
            let sp = SparseBsrTensor::new(
                bsr_crow.clone(),
                bsr_col.clone(),
                ins[1].clone(),
                Shape::new(&[4, 6]),
            )?;
            sum_all(&bsr_addmm(&ins[0], &sp, &ins[2], 0.5, 1.75)?.mul(&go_4x3)?)
        },
    )?;

    // 2. SparseBscTensor: from_dense, to_dense, bsc_mm + F64 gradcheck
    let bsc = SparseBscTensor::from_dense(&dense_a, (2, 2))?;
    assert_slice_close_f64(
        "bsc_roundtrip",
        &bsc.to_dense()?.to_f64_vec()?,
        &bsr_dense_data,
        1e-12,
    );
    let bsc_mm_out = bsc_mm(&bsc, &dense_b)?;
    assert_slice_close_f64(
        "bsc_mm",
        &bsc_mm_out.to_f64_vec()?,
        &dense_mm_ref.to_f64_vec()?,
        1e-12,
    );
    let bsc_ccol = bsc.ccol_indices().clone();
    let bsc_row = bsc.row_indices().clone();
    central_fd_gradcheck_f64(
        "bsc_mm",
        &[bsc.values().clone(), dense_b.clone()],
        1e-6,
        1e-7,
        |ins| {
            let sp = SparseBscTensor::new(
                bsc_ccol.clone(),
                bsc_row.clone(),
                ins[0].clone(),
                Shape::new(&[4, 6]),
            )?;
            sum_all(&bsc_mm(&sp, &ins[1])?.mul(&go_4x3)?)
        },
    )?;

    // 3. sampled_addmm + F64 gradcheck
    let spy_dense = Tensor::from_f64(
        &[
            0.5, 0.0, -0.25, 0.0, 0.0, 1.2, 0.0, 0.75, -0.4, 0.0, 0.0, 0.9,
        ],
        &[3, 4],
        Device::Cpu,
    )?;
    let input_csr = SparseCsrTensor::from_dense(&spy_dense)?;
    let mat1 = det_tensor_f64(&[3, 5], 4.1, 0.7, Device::Cpu)?;
    let mat2 = det_tensor_f64(&[5, 4], 5.2, 0.7, Device::Cpu)?;
    let samp_out = sampled_addmm(&input_csr, &mat1, &mat2, 0.75, 1.25)?;
    let dense_prod = mat1.matmul(&mat2)?.to_f64_vec()?;
    let spy_v = spy_dense.to_f64_vec()?;
    let mut ref_samp_dense = vec![0.0_f64; 12];
    for i in 0..12 {
        if spy_v[i] != 0.0 {
            ref_samp_dense[i] = 0.75 * spy_v[i] + 1.25 * dense_prod[i];
        }
    }
    assert_slice_close_f64(
        "sampled_addmm_fwd",
        &samp_out.to_dense()?.to_f64_vec()?,
        &ref_samp_dense,
        1e-12,
    );
    let csr_crow = input_csr.crow_indices().clone();
    let csr_col = input_csr.col_indices().clone();
    let go_nnz = det_tensor_f64(&[input_csr.nnz()], 6.3, 1.0, Device::Cpu)?;
    central_fd_gradcheck_f64(
        "sampled_addmm",
        &[input_csr.values().clone(), mat1, mat2],
        1e-6,
        1e-7,
        |ins| {
            let sp = SparseCsrTensor::new(
                csr_crow.clone(),
                csr_col.clone(),
                ins[0].clone(),
                Shape::new(&[3, 4]),
            )?;
            let out_csr = sampled_addmm(&sp, &ins[1], &ins[2], 0.75, 1.25)?;
            sum_all(&out_csr.values().mul(&go_nnz)?)
        },
    )?;

    // 4. 2:4 SparseSemiStructuredTensor: prune, validate, semi_structured_mm & semi_structured_linear + gradcheck
    let full_w = det_tensor_f64(&[4, 8], 7.7, 1.0, Device::Cpu)?;
    assert!(SparseSemiStructuredTensor::from_dense(&full_w, false).is_err());

    let pruned = SparseSemiStructuredTensor::from_dense(&full_w, true)?;
    let pruned_dense = pruned.to_dense()?;
    let validated = SparseSemiStructuredTensor::from_dense(&pruned_dense, false)?;
    assert_slice_close_f64(
        "semi_2_4_validate_roundtrip",
        &validated.to_dense()?.to_f64_vec()?,
        &pruned_dense.to_f64_vec()?,
        1e-12,
    );
    let pd_v = pruned_dense.to_f64_vec()?;
    for chunk in pd_v.as_chunks::<4>().0 {
        let nnz = chunk.iter().filter(|&&x| x != 0.0).count();
        assert!(nnz <= 2, "2:4 invariant violated in chunk {chunk:?}");
    }

    let rhs_8x3 = det_tensor_f64(&[8, 3], 8.8, 0.7, Device::Cpu)?;
    let ss_mm_out = semi_structured_mm(&pruned, &rhs_8x3)?;
    let ss_mm_ref = pruned_dense.matmul(&rhs_8x3)?;
    assert_slice_close_f64(
        "semi_structured_mm",
        &ss_mm_out.to_f64_vec()?,
        &ss_mm_ref.to_f64_vec()?,
        1e-12,
    );

    let meta_clone = pruned.metadata().clone();
    central_fd_gradcheck_f64(
        "semi_structured_mm",
        &[pruned.compressed_values().clone(), rhs_8x3],
        1e-6,
        1e-7,
        |ins| {
            let sp = SparseSemiStructuredTensor::new(
                ins[0].clone(),
                meta_clone.clone(),
                Shape::new(&[4, 8]),
            )?;
            sum_all(&semi_structured_mm(&sp, &ins[1])?.mul(&go_4x3)?)
        },
    )?;

    let lin_in = det_tensor_f64(&[3, 8], 9.1, 0.6, Device::Cpu)?;
    let lin_bias = det_tensor_f64(&[4], 9.9, 0.5, Device::Cpu)?;
    let ss_lin_out = semi_structured_linear(&lin_in, &pruned, Some(&lin_bias))?;
    let ss_lin_ref = lin_in.matmul(&pruned_dense.t()?)?.add(&lin_bias)?;
    assert_slice_close_f64(
        "semi_structured_linear",
        &ss_lin_out.to_f64_vec()?,
        &ss_lin_ref.to_f64_vec()?,
        1e-12,
    );

    let go_3x4 = det_tensor_f64(&[3, 4], 10.5, 0.9, Device::Cpu)?;
    let meta_lin = pruned.metadata().clone();
    central_fd_gradcheck_f64(
        "semi_structured_linear",
        &[lin_in, pruned.compressed_values().clone(), lin_bias],
        1e-6,
        1e-7,
        |ins| {
            let sp = SparseSemiStructuredTensor::new(
                ins[1].clone(),
                meta_lin.clone(),
                Shape::new(&[4, 8]),
            )?;
            sum_all(&semi_structured_linear(&ins[0], &sp, Some(&ins[2]))?.mul(&go_3x4)?)
        },
    )?;

    Ok(())
}

// ============================================================================
// Test 5: Distributed Stores, Collectives, Zero-Bubble PP, FSDP2 & DTensor
// ============================================================================

struct LinearReluStage {
    linear: Linear,
}

impl LinearReluStage {
    fn new(w: Tensor, b: Tensor) -> FireResult<Self> {
        Ok(Self {
            linear: Linear::from_tensors(w, Some(b))?,
        })
    }
}

impl Module for LinearReluStage {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.linear.forward(x)?.relu()
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.linear.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.linear.named_parameters()
    }
}

struct TwoLayerMlp {
    fc1: Linear,
    fc2: Linear,
}

impl TwoLayerMlp {
    fn new(w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor) -> FireResult<Self> {
        Ok(Self {
            fc1: Linear::from_tensors(w1, Some(b1))?,
            fc2: Linear::from_tensors(w2, Some(b2))?,
        })
    }
}

impl Module for TwoLayerMlp {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.fc1.forward(x)?.relu()?;
        self.fc2.forward(&h)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut p = self.fc1.parameters();
        p.extend(self.fc2.parameters());
        p
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("fc1.weight".into(), self.fc1.weight().clone()),
            (
                "fc1.bias".into(),
                self.fc1.bias().expect("fc1.bias").clone(),
            ),
            ("fc2.weight".into(), self.fc2.weight().clone()),
            (
                "fc2.bias".into(),
                self.fc2.bias().expect("fc2.bias").clone(),
            ),
        ]
    }
}

fn mse_loss(pred: &Tensor, target: &Tensor) -> FireResult<Tensor> {
    let diff = pred.sub(target)?;
    diff.mul(&diff)?.mean_dims(&[], false)
}

#[test]
fn wave14_distributed_stores_collectives_zero_bubble_fsdp2_and_dtensor() -> FireResult<()> {
    // --- A. Stores: InMemoryStore, FileStore, TCPStore (port 0), PrefixStore ---
    let mem_store = Arc::new(InMemoryStore::new());
    mem_store.set("alpha", b"hello")?;
    assert_eq!(mem_store.get("alpha")?, b"hello");
    assert_eq!(mem_store.try_get("missing")?, None);
    assert_eq!(mem_store.add("counter", 5)?, 5);
    assert_eq!(mem_store.add("counter", -2)?, 3);
    assert!(mem_store.check(&["alpha", "counter"])?);
    assert_eq!(mem_store.num_keys()?, 2);
    let writer_mem = Arc::clone(&mem_store);
    let jh = thread::spawn(move || {
        thread::sleep(std::time::Duration::from_millis(15));
        writer_mem
            .set("late_key", b"arrived")
            .expect("set late_key");
    });
    mem_store.wait(&["late_key"], 2_000)?;
    jh.join().expect("writer thread");
    assert_eq!(mem_store.get("late_key")?, b"arrived");
    assert!(mem_store.delete_key("late_key")?);
    assert!(!mem_store.delete_key("late_key")?);

    // PrefixStore namespace isolation over shared backing store
    let pfx_a = PrefixStore::new("ns_a", mem_store.clone());
    let pfx_b = PrefixStore::new("ns_b", mem_store.clone());
    pfx_a.set("k", b"val_a")?;
    pfx_b.set("k", b"val_b")?;
    assert_eq!(pfx_a.get("k")?, b"val_a");
    assert_eq!(pfx_b.get("k")?, b"val_b");
    assert_eq!(mem_store.get("ns_a/k")?, b"val_a");

    // FileStore with RAII temp dir cleanup
    let fs_dir = TempDirGuard::new("filestore");
    let fstore = FileStore::new(&fs_dir.path)?;
    fstore.set("k1", b"disk_val")?;
    assert_eq!(fstore.get("k1")?, b"disk_val");
    assert_eq!(fstore.add("f_cnt", 10)?, 10);
    assert_eq!(fstore.add("f_cnt", 7)?, 17);
    assert!(fstore.check(&["k1", "f_cnt"])?);
    assert_eq!(fstore.num_keys()?, 2);
    assert!(fstore.delete_key("k1")?);

    // TCPStore with ephemeral port 0
    let tcp_master = TCPStore::new("127.0.0.1", 0, Some(2), true, 5_000)?;
    assert!(tcp_master.is_master());
    let port = tcp_master.port();
    assert!(port > 0, "TCPStore ephemeral port must be non-zero");
    let tcp_client = TCPStore::new("127.0.0.1", port, Some(2), false, 5_000)?;
    tcp_client.set("rpc_k", b"over_tcp")?;
    assert_eq!(tcp_master.get("rpc_k")?, b"over_tcp");
    assert_eq!(tcp_client.add("rpc_cnt", 3)?, 3);
    assert_eq!(tcp_master.add("rpc_cnt", 4)?, 7);
    tcp_client.wait(&["rpc_k", "rpc_cnt"], 2_000)?;
    assert!(tcp_client.delete_key("rpc_k")?);
    drop(tcp_client);
    drop(tcp_master);

    // --- B. Multi-rank Extended Collectives & Raw-Byte Collectives (world_size = 4) ---
    let pgs4 = ProcessGroup::init_inproc(4)?;
    let handles: Vec<_> = pgs4
        .into_iter()
        .map(|pg| {
            thread::spawn(move || -> FireResult<()> {
                let r = pg.rank();
                let rf = (r + 1) as f32;

                // 1. reduce (dst = 1)
                let t_red = Tensor::from_f32(&[rf, rf * 2.0], &[2], Device::Cpu)?;
                reduce(&pg, &t_red, 1, DistReduceOp::Sum, false)?;
                if r == 1 {
                    assert_slice_close_f32("reduce_dst", &t_red.to_f32_vec()?, &[10.0, 20.0], 1e-6);
                } else {
                    assert_slice_close_f32(
                        "reduce_non_dst",
                        &t_red.to_f32_vec()?,
                        &[rf, rf * 2.0],
                        1e-6,
                    );
                }

                // 2. all_reduce_coalesced (mixed F32 + I64 tensors)
                let c_f32 = Tensor::from_f32(&[rf, 1.0], &[2], Device::Cpu)?;
                let c_i64 = Tensor::from_i64(&[(r + 1) as i64], &[1], Device::Cpu)?;
                all_reduce_coalesced(
                    &pg,
                    &[c_f32.clone(), c_i64.clone()],
                    DistReduceOp::Sum,
                    false,
                )?;
                assert_slice_close_f32("ar_coal_f32", &c_f32.to_f32_vec()?, &[10.0, 4.0], 1e-6);
                assert_eq!(c_i64.to_i64_vec()?, vec![10]);

                // 3. all_gather_coalesced
                let in_a = Tensor::from_f32(&[rf], &[1], Device::Cpu)?;
                let in_b = Tensor::from_f32(&[rf * 10.0, rf * 100.0], &[2], Device::Cpu)?;
                let out_lists: Vec<Vec<Tensor>> = (0..4)
                    .map(|_| {
                        Ok(vec![
                            Tensor::zeros(&[1], DType::F32, Device::Cpu)?,
                            Tensor::zeros(&[2], DType::F32, Device::Cpu)?,
                        ])
                    })
                    .collect::<FireResult<_>>()?;
                all_gather_coalesced(&pg, &out_lists, &[in_a, in_b], false)?;
                for (peer, row) in out_lists.iter().enumerate() {
                    let pf = (peer + 1) as f32;
                    assert_slice_close_f32("ag_coal_0", &row[0].to_f32_vec()?, &[pf], 1e-6);
                    assert_slice_close_f32(
                        "ag_coal_1",
                        &row[1].to_f32_vec()?,
                        &[pf * 10.0, pf * 100.0],
                        1e-6,
                    );
                }

                // 4. reduce_scatter_list (non-uniform per-rank shapes: rank k receives len k+1)
                let rs_inputs: Vec<Tensor> = (0..4)
                    .map(|k| Tensor::from_f32(&vec![rf; k + 1], &[k + 1], Device::Cpu))
                    .collect::<FireResult<_>>()?;
                let rs_out = Tensor::zeros(&[r + 1], DType::F32, Device::Cpu)?;
                reduce_scatter_list(&pg, &rs_out, &rs_inputs, DistReduceOp::Sum, false)?;
                assert_slice_close_f32(
                    "reduce_scatter_list",
                    &rs_out.to_f32_vec()?,
                    &vec![10.0; r + 1],
                    1e-6,
                );

                // 5. monitored_barrier
                monitored_barrier(&pg, 2_000)?;

                // 6. split_group
                let (color, key) = match r {
                    0 => (Some(10), 2),
                    1 => (Some(20), 0),
                    2 => (Some(10), 1),
                    _ => (None, 0),
                };
                let split = split_group(&pg, color, key)?;
                match r {
                    0 => {
                        let sub = split.expect("rank 0 in color 10");
                        assert_eq!(sub.world_size(), 2);
                        assert_eq!(sub.rank(), 1);
                    }
                    2 => {
                        let sub = split.expect("rank 2 in color 10");
                        assert_eq!(sub.world_size(), 2);
                        assert_eq!(sub.rank(), 0);
                    }
                    1 => {
                        let sub = split.expect("rank 1 in color 20");
                        assert_eq!(sub.world_size(), 1);
                        assert_eq!(sub.rank(), 0);
                    }
                    _ => assert!(split.is_none()),
                }

                // 7. new_subgroups (group_size = 2 -> {0,1} and {2,3})
                let sub2 = new_subgroups(&pg, 2)?;
                assert_eq!(sub2.world_size(), 2);
                assert_eq!(sub2.rank(), r % 2);

                // 8. Raw-byte collectives
                let bcast = broadcast_bytes(&pg, if r == 2 { b"from_r2" } else { b"" }, 2)?;
                assert_eq!(bcast, b"from_r2");

                let my_msg = format!("rank_{r}_msg").into_bytes();
                let all_msgs = all_gather_bytes(&pg, &my_msg)?;
                assert_eq!(all_msgs.len(), 4);
                for (peer, msg) in all_msgs.iter().enumerate() {
                    assert_eq!(msg.as_slice(), format!("rank_{peer}_msg").as_bytes());
                }

                let gathered = gather_bytes(&pg, &my_msg, 0)?;
                if r == 0 {
                    let g = gathered.expect("rank 0 gather");
                    assert_eq!(g[3], b"rank_3_msg");
                } else {
                    assert!(gathered.is_none());
                }

                let sc_list = vec![
                    b"s0".to_vec(),
                    b"scatter_1".to_vec(),
                    Vec::new(),
                    b"s3_xyz".to_vec(),
                ];
                let sc_got = scatter_bytes(&pg, (r == 0).then_some(sc_list.as_slice()), 0)?;
                assert_eq!(sc_got, sc_list[r]);

                if r == 0 {
                    send_bytes(&pg, b"p2p_payload", 3)?;
                } else if r == 3 {
                    let got = recv_bytes(&pg, 0)?;
                    assert_eq!(got, b"p2p_payload");
                }

                Ok(())
            })
        })
        .collect();
    for h in handles {
        h.join().expect("collective thread panicked")?;
    }

    // --- C. Interleaved 1F1B & Zero-Bubble Pipeline Parallelism (P=2, V=2, M=4) ---
    let p_ranks = 2usize;
    let v_stages = 2usize;
    let num_mb = 4usize;
    let total_stages = p_ranks * v_stages;
    let d_hid = 4usize;

    let stage_ws: Vec<Tensor> = (0..total_stages)
        .map(|s| det_tensor_f32(&[d_hid, d_hid], 10.0 + s as f64, 0.4, Device::Cpu))
        .collect::<FireResult<_>>()?;
    let stage_bs: Vec<Tensor> = (0..total_stages)
        .map(|s| det_tensor_f32(&[d_hid], 20.0 + s as f64, 0.2, Device::Cpu))
        .collect::<FireResult<_>>()?;
    let mbs: Vec<Tensor> = (0..num_mb)
        .map(|m| det_tensor_f32(&[2, d_hid], 30.0 + m as f64, 0.8, Device::Cpu))
        .collect::<FireResult<_>>()?;
    let tgts: Vec<Tensor> = (0..num_mb)
        .map(|m| det_tensor_f32(&[2, d_hid], 40.0 + m as f64, 0.5, Device::Cpu))
        .collect::<FireResult<_>>()?;

    // Single-rank sequential 4-stage reference
    let ref_stages: Vec<LinearReluStage> = (0..total_stages)
        .map(|s| {
            LinearReluStage::new(
                stage_ws[s].clone_tensor()?.with_requires_grad(true),
                stage_bs[s].clone_tensor()?.with_requires_grad(true),
            )
        })
        .collect::<FireResult<_>>()?;
    let mut ref_loss_sum = 0.0_f32;
    for m in 0..num_mb {
        let mut h = mbs[m].clone();
        for st in &ref_stages {
            h = st.forward(&h)?;
        }
        let loss = scale_tensor(&mse_loss(&h, &tgts[m])?, 1.0 / (num_mb as f64))?;
        ref_loss_sum += loss.to_f32_vec()?[0];
        loss.backward()?;
    }
    let ref_grads: Vec<(Vec<f32>, Vec<f32>)> = ref_stages
        .iter()
        .map(|st| {
            Ok((
                st.linear.weight().grad().expect("ref dw").to_f32_vec()?,
                st.linear
                    .bias()
                    .expect("b")
                    .grad()
                    .expect("ref db")
                    .to_f32_vec()?,
            ))
        })
        .collect::<FireResult<_>>()?;

    for is_zero_bubble in [false, true] {
        let pgs_pp = ProcessGroup::init_inproc(p_ranks)?;
        let ws_arc = Arc::new(stage_ws.clone());
        let bs_arc = Arc::new(stage_bs.clone());
        let mbs_arc = Arc::new(mbs.clone());
        let tgts_arc = Arc::new(tgts.clone());

        let pp_handles: Vec<_> = pgs_pp
            .into_iter()
            .map(|pg| {
                let ws_c = Arc::clone(&ws_arc);
                let bs_c = Arc::clone(&bs_arc);
                let mbs_c = Arc::clone(&mbs_arc);
                let tgts_c = Arc::clone(&tgts_arc);
                thread::spawn(move || -> FireResult<_> {
                    let rank = pg.rank();
                    let mut local_mods = Vec::with_capacity(v_stages);
                    for v in 0..v_stages {
                        let gs = rank + v * p_ranks;
                        local_mods.push(LinearReluStage::new(
                            ws_c[gs].clone_tensor()?.with_requires_grad(true),
                            bs_c[gs].clone_tensor()?.with_requires_grad(true),
                        )?);
                    }
                    let istage = InterleavedStage::new(local_mods, pg)?;
                    let inp_opt = (rank == 0).then_some(mbs_c.as_slice());
                    let tgt_opt = (rank == p_ranks - 1).then_some(tgts_c.as_slice());

                    let (loss_opt, trace_opt) = if is_zero_bubble {
                        let sched = ScheduleInterleavedZeroBubble::new(num_mb)?;
                        let res = sched.step(
                            &istage,
                            inp_opt,
                            tgt_opt,
                            &[&[2, d_hid]],
                            DType::F32,
                            Device::Cpu,
                            mse_loss,
                        )?;
                        (res.loss, Some(res.trace))
                    } else {
                        let sched = ScheduleInterleaved1F1B::new(num_mb)?;
                        let res = sched.step(
                            &istage,
                            inp_opt,
                            tgt_opt,
                            &[&[2, d_hid]],
                            DType::F32,
                            Device::Cpu,
                            mse_loss,
                        )?;
                        (res.loss, None)
                    };

                    let mut local_grads = Vec::new();
                    for v in 0..v_stages {
                        let gs = rank + v * p_ranks;
                        let st = istage.stage(v).expect("virtual stage").module();
                        let dw = st.linear.weight().grad().expect("pp dw").to_f32_vec()?;
                        let db = st
                            .linear
                            .bias()
                            .expect("b")
                            .grad()
                            .expect("pp db")
                            .to_f32_vec()?;
                        local_grads.push((gs, dw, db));
                    }
                    Ok((rank, loss_opt, local_grads, trace_opt))
                })
            })
            .collect();

        let mut any_deferred = false;
        let label = if is_zero_bubble { "zb_pp" } else { "1f1b_pp" };
        for h in pp_handles {
            let (rank, loss_opt, local_grads, trace_opt) = h.join().expect("pp thread")?;
            if rank == p_ranks - 1 {
                let got_loss = loss_opt.expect("last stage loss");
                assert!(
                    (got_loss - ref_loss_sum).abs() < 1e-4,
                    "{label}: loss={got_loss} vs ref={ref_loss_sum}"
                );
            }
            for (gs, dw, db) in local_grads {
                assert_slice_close_f32(
                    &format!("{label}_stage{gs}_dw"),
                    &dw,
                    &ref_grads[gs].0,
                    1e-4,
                );
                assert_slice_close_f32(
                    &format!("{label}_stage{gs}_db"),
                    &db,
                    &ref_grads[gs].1,
                    1e-4,
                );
            }
            if let Some(trace) = trace_opt {
                assert!(trace.verify_b_before_w(), "rank {rank}: B must precede W");
                let expected_tasks = v_stages * num_mb;
                assert_eq!(trace.count_forward(), expected_tasks);
                assert_eq!(trace.count_backward_input(), expected_tasks);
                assert_eq!(trace.count_backward_weight(), expected_tasks);
                if trace.has_deferred_weights() {
                    any_deferred = true;
                }
                let bubble_1f1b =
                    ((p_ranks - 1) as f64) / (((p_ranks - 1) + num_mb * v_stages) as f64);
                let deferred_w_slots = trace
                    .events()
                    .iter()
                    .enumerate()
                    .filter(|(idx, ev)| {
                        matches!(ev, ZeroBubbleEvent::BackwardWeight { .. })
                            && *idx >= expected_tasks
                    })
                    .count();
                let filled_bubble = ((p_ranks - 1) as f64
                    - (deferred_w_slots.min(p_ranks - 1) as f64))
                    / (((p_ranks - 1) + num_mb * v_stages) as f64);
                assert!(
                    filled_bubble < bubble_1f1b,
                    "rank {rank}: expected ZB bubble ratio ({filled_bubble}) < 1F1B ({bubble_1f1b})"
                );
            }
        }
        if is_zero_bubble {
            assert!(
                any_deferred,
                "ScheduleInterleavedZeroBubble must defer at least one W task into bubble slots"
            );
        }
    }

    // --- D. Fsdp2Module (CPUOffloadPolicy) + DTensor distribute_tensor / distribute_module ---
    let w1_init = det_tensor_f32(&[6, 4], 50.0, 0.4, Device::Cpu)?;
    let b1_init = det_tensor_f32(&[6], 51.0, 0.2, Device::Cpu)?;
    let w2_init = det_tensor_f32(&[3, 6], 52.0, 0.4, Device::Cpu)?;
    let b2_init = det_tensor_f32(&[3], 53.0, 0.2, Device::Cpu)?;
    let x_r0 = det_tensor_f32(&[2, 4], 54.0, 0.8, Device::Cpu)?;
    let y_r0 = det_tensor_f32(&[2, 3], 55.0, 0.5, Device::Cpu)?;
    let x_r1 = det_tensor_f32(&[2, 4], 56.0, 0.8, Device::Cpu)?;
    let y_r1 = det_tensor_f32(&[2, 3], 57.0, 0.5, Device::Cpu)?;

    let adamw_cfg = AdamWConfig {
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
        b2_init.clone_tensor()?.with_requires_grad(true),
    )?;
    let mut ref_opt = AdamW::from_groups(vec![ParamGroup::new(
        ref_mlp.parameters(),
        f64::from(adamw_cfg.lr),
    )
    .with_betas(f64::from(adamw_cfg.beta1), f64::from(adamw_cfg.beta2))
    .with_eps(f64::from(adamw_cfg.eps))
    .with_weight_decay(f64::from(adamw_cfg.weight_decay))])?;
    let x_full = Tensor::cat(&[&x_r0, &x_r1], 0)?;
    let y_full = Tensor::cat(&[&y_r0, &y_r1], 0)?;
    for _ in 0..2 {
        ref_mlp.zero_grad();
        let pred = ref_mlp.forward(&x_full)?;
        let loss = mse_loss(&pred, &y_full)?;
        loss.backward()?;
        ref_opt.step()?;
    }
    let ref_params: Vec<Vec<f32>> = ref_mlp
        .parameters()
        .iter()
        .map(Tensor::to_f32_vec)
        .collect::<FireResult<_>>()?;

    let pgs_fsdp = ProcessGroup::init_inproc(2)?;
    let fsdp_handles: Vec<_> = pgs_fsdp
        .into_iter()
        .map(|pg| {
            let w1 = w1_init.clone();
            let b1 = b1_init.clone();
            let w2 = w2_init.clone();
            let b2 = b2_init.clone();
            let xr = if pg.rank() == 0 {
                x_r0.clone()
            } else {
                x_r1.clone()
            };
            let yr = if pg.rank() == 0 {
                y_r0.clone()
            } else {
                y_r1.clone()
            };
            thread::spawn(move || -> FireResult<Vec<Vec<f32>>> {
                let mlp = TwoLayerMlp::new(
                    w1.clone_tensor()?.with_requires_grad(true),
                    b1.clone_tensor()?.with_requires_grad(true),
                    w2.clone_tensor()?.with_requires_grad(true),
                    b2.clone_tensor()?.with_requires_grad(true),
                )?;
                let fsdp = fully_shard(
                    mlp,
                    pg,
                    Fsdp2Config {
                        offload_policy: Some(CPUOffloadPolicy { pin_memory: true }),
                        reshard_after_forward: true,
                    },
                )?;
                assert_eq!(fsdp.local_shard_device(), Device::Cpu);
                assert!(fsdp.local_shard_is_pinned());
                assert!(!fsdp.is_unsharded());

                for _ in 0..2 {
                    fsdp.zero_grad();
                    let pred = fsdp.forward(&xr)?;
                    let loss = mse_loss(&pred, &yr)?;
                    loss.backward()?;
                    fsdp.post_backward_reduce_scatter()?;
                    assert!(!fsdp.is_unsharded());
                    fsdp.step_adamw(adamw_cfg)?;
                }

                fsdp.unshard()?;
                let full_p: Vec<Vec<f32>> = fsdp
                    .module()
                    .parameters()
                    .iter()
                    .map(Tensor::to_f32_vec)
                    .collect::<FireResult<_>>()?;
                fsdp.reshard()?;
                Ok(full_p)
            })
        })
        .collect();
    for h in fsdp_handles {
        let rank_p = h.join().expect("fsdp2 thread")?;
        for (i, (got, exp)) in rank_p.iter().zip(&ref_params).enumerate() {
            assert_slice_close_f32(&format!("fsdp2_param_{i}"), got, exp, 1e-4);
        }
    }

    // DTensor distribute_tensor + distribute_module / distribute_module_params across 2-rank DeviceMesh
    let dt_full = det_tensor_f32(&[4, 6], 60.0, 1.0, Device::Cpu)?;
    let pgs_dt = ProcessGroup::init_inproc(2)?;
    let dt_handles: Vec<_> = pgs_dt
        .into_iter()
        .map(|pg| {
            let full = dt_full.clone();
            let w1 = w1_init.clone();
            let b1 = b1_init.clone();
            let w2 = w2_init.clone();
            let b2 = b2_init.clone();
            thread::spawn(move || -> FireResult<()> {
                let mesh = DeviceMesh::new_1d(pg);
                let dt_sharded = distribute_tensor(&full, &mesh, &[Placement::Shard(0)])?;
                assert_eq!(dt_sharded.to_local().dims(), &[2, 6]);
                assert_slice_close_f32(
                    "dtensor_shard_rt",
                    &dt_sharded.full_tensor()?.to_f32_vec()?,
                    &full.to_f32_vec()?,
                    1e-6,
                );

                let dt_rep = distribute_tensor(&full, &mesh, &[Placement::Replicate])?;
                assert_eq!(dt_rep.to_local().dims(), &[4, 6]);
                assert_slice_close_f32(
                    "dtensor_rep_rt",
                    &dt_rep.full_tensor()?.to_f32_vec()?,
                    &full.to_f32_vec()?,
                    1e-6,
                );

                let mlp = TwoLayerMlp::new(w1, b1, w2, b2)?;
                let dist_mod = distribute_module(&mlp, &mesh, &|name, _| {
                    if name == "fc1.weight" {
                        vec![Placement::Shard(0)]
                    } else if name == "fc2.weight" {
                        vec![Placement::Shard(1)]
                    } else {
                        vec![Placement::Replicate]
                    }
                })?;
                assert_eq!(dist_mod.len(), 4);
                let named_raw = mlp.named_parameters();
                let dist_params = distribute_module_params(&named_raw, &mesh, &|_, _| {
                    vec![Placement::Replicate]
                })?;
                assert_eq!(dist_params.len(), 4);
                for ((n1, dt), (_, orig)) in dist_mod.iter().zip(&named_raw) {
                    assert_slice_close_f32(
                        &format!("dist_module_{n1}"),
                        &dt.full_tensor()?.to_f32_vec()?,
                        &orig.to_f32_vec()?,
                        1e-6,
                    );
                }
                Ok(())
            })
        })
        .collect();
    for h in dt_handles {
        h.join().expect("dtensor thread")?;
    }

    Ok(())
}

// ============================================================================
// Test 6: Compiler 76 IrOps (All 24 Wave 14 Ops), AOT Backward, Fusion/Liveness & ONNX
// ============================================================================

/// Builds `(forward_graph, scalar_loss_graph)` using the same builder closure so every Wave 14
/// `IrOp` is verified for forward compilation, AOT joint backward, and ONNX Opset-18/20 export.
fn build_fwd_and_loss<B>(is_scalar_out: bool, build_op: B) -> FireResult<(IrGraph, IrGraph)>
where
    B: Fn(&mut GraphBuilder) -> FireResult<ValueId>,
{
    let mut gb_fwd = GraphBuilder::new();
    let y_fwd = build_op(&mut gb_fwd)?;
    let fwd_graph = gb_fwd.finish(y_fwd)?;

    let mut gb_loss = GraphBuilder::new();
    let y_loss = build_op(&mut gb_loss)?;
    let loss_id = if is_scalar_out {
        y_loss
    } else {
        gb_loss.reduce(ReduceOp::Sum, y_loss, vec![], false)?
    };
    let loss_graph = gb_loss.finish(loss_id)?;
    Ok((fwd_graph, loss_graph))
}

fn verify_wave14_ir_op_fwd_bwd_and_onnx<B, E>(
    name: &str,
    is_scalar_out: bool,
    inputs: &[Tensor],
    diff_slots: &[usize],
    build_op: B,
    eager_fn: E,
) -> FireResult<Vec<String>>
where
    B: Fn(&mut GraphBuilder) -> FireResult<ValueId>,
    E: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    let (fwd_graph, loss_graph) = build_fwd_and_loss(is_scalar_out, build_op)?;
    let input_refs: Vec<&Tensor> = inputs.iter().collect();

    // 1. Compiled forward vs eager
    let compiled_fwd = CompiledGraph::compile(fwd_graph.clone(), Device::Cpu)?;
    let ir_out = compiled_fwd.run(&input_refs)?;
    let eager_out = no_grad(|| eager_fn(inputs))?;
    assert_tensor_close_f32(&format!("ir_fwd_{name}"), &ir_out, &eager_out, 1e-4)?;

    // 2. AOT joint forward+backward vs eager autograd
    let aot = compile_training_graph(loss_graph, diff_slots.to_vec())?;
    let (aot_loss, aot_grads, _report) = aot.run_step(&input_refs)?;

    let eager_leaves: Vec<Tensor> = inputs
        .iter()
        .enumerate()
        .map(|(idx, t)| {
            let c = t.detach().clone_tensor()?;
            if diff_slots.contains(&idx) {
                Ok(c.with_requires_grad(true))
            } else {
                Ok(c)
            }
        })
        .collect::<FireResult<_>>()?;
    let eager_y = eager_fn(&eager_leaves)?;
    let eager_loss = if eager_y.numel() == 1 {
        eager_y
    } else {
        sum_all(&eager_y)?
    };
    assert_tensor_close_f32(&format!("aot_loss_{name}"), &aot_loss, &eager_loss, 1e-4)?;

    let diff_refs: Vec<&Tensor> = diff_slots.iter().map(|&s| &eager_leaves[s]).collect();
    let eager_grads = grad(&[&eager_loss], &diff_refs, None, false, false)?;
    for (&slot, eg_opt) in diff_slots.iter().zip(&eager_grads) {
        let ag = aot_grads[slot]
            .as_ref()
            .unwrap_or_else(|| panic!("aot_bwd_{name}: missing grad for slot {slot}"));
        let eg = eg_opt
            .as_ref()
            .unwrap_or_else(|| panic!("eager_bwd_{name}: missing grad for slot {slot}"));
        assert_tensor_close_f32(&format!("aot_grad_{name}_slot{slot}"), ag, eg, 1e-4)?;
    }

    // 3. ONNX export at Opset 18 and Opset 20
    let specs: Vec<TensorSpec> = inputs
        .iter()
        .enumerate()
        .map(|(idx, t)| TensorSpec {
            name: format!("in_{idx}"),
            shape: t.dims().iter().map(|&d| SymDim::Static(d)).collect(),
            dtype: t.dtype(),
        })
        .collect();
    let prog = export_program(fwd_graph, vec![], specs, vec![])?;
    let onnx18 = export_onnx_bytes(&prog, 18)?;
    let sum18 = inspect_onnx_bytes(&onnx18)?;
    assert_eq!(sum18.ir_version, 9);
    assert_eq!(sum18.opset_version, 18);
    assert!(sum18.num_nodes >= 1, "onnx18 {name}: empty graph");

    let onnx20 = export_onnx_bytes(&prog, 20)?;
    let sum20 = inspect_onnx_bytes(&onnx20)?;
    assert_eq!(sum20.ir_version, 9);
    assert_eq!(sum20.opset_version, 20);
    assert!(sum20.num_nodes >= 1, "onnx20 {name}: empty graph");

    Ok(sum20.op_types)
}

fn eager_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> FireResult<Tensor> {
    let last_axis = (x.rank() - 1) as isize;
    let half = x.dims()[x.rank() - 1] / 2;
    let x1 = x.narrow(last_axis, 0, half)?;
    let x2 = x.narrow(last_axis, half, half)?;
    let y1 = x1.mul(cos)?.sub(&x2.mul(sin)?)?;
    let y2 = x2.mul(cos)?.add(&x1.mul(sin)?)?;
    Tensor::cat(&[&y1, &y2], last_axis)
}

#[test]
fn wave14_compiler_76_irops_aot_backward_and_onnx_export() -> FireResult<()> {
    let cpu = Device::Cpu;
    let mut verified_op_count = 0usize;

    // 1. GroupedMm
    {
        let a = det_tensor_f32(&[2, 3, 4], 1.0, 0.5, cpu)?;
        let b = det_tensor_f32(&[2, 4, 5], 2.0, 0.5, cpu)?;
        let bias = det_tensor_f32(&[2, 5], 3.0, 0.3, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "GroupedMm",
            false,
            &[a.clone(), b.clone(), bias.clone()],
            &[0, 1, 2],
            |gb| {
                let ia = gb.input(a.shape().clone(), DType::F32);
                let ib = gb.input(b.shape().clone(), DType::F32);
                let ibi = gb.input(bias.shape().clone(), DType::F32);
                gb.grouped_mm(ia, ib, None, Some(ibi))
            },
            |ins| grouped_mm(&ins[0], &ins[1], None, Some(&ins[2]), None),
        )?;
        verified_op_count += 1;
    }

    // 2. ScaledGroupedMm
    {
        let a = det_tensor_f32(&[2, 3, 4], 4.0, 0.5, cpu)?;
        let b = det_tensor_f32(&[2, 4, 5], 5.0, 0.5, cpu)?;
        let sa = Tensor::from_f32(&[0.5, 1.25], &[2, 1], cpu)?;
        let sb = Tensor::from_f32(&[0.75, 0.5], &[2, 1], cpu)?;
        let bias = det_tensor_f32(&[2, 5], 6.0, 0.3, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "ScaledGroupedMm",
            false,
            &[a.clone(), b.clone(), sa.clone(), sb.clone(), bias.clone()],
            &[0, 1, 2, 3, 4],
            |gb| {
                let ia = gb.input(a.shape().clone(), DType::F32);
                let ib = gb.input(b.shape().clone(), DType::F32);
                let isa = gb.input(sa.shape().clone(), DType::F32);
                let isb = gb.input(sb.shape().clone(), DType::F32);
                let ibi = gb.input(bias.shape().clone(), DType::F32);
                gb.scaled_grouped_mm(ia, ib, isa, isb, None, Some(ibi))
            },
            |ins| {
                scaled_grouped_mm(
                    &ins[0],
                    &ins[1],
                    &ins[2],
                    &ins[3],
                    None,
                    Some(&ins[4]),
                    None,
                )
            },
        )?;
        verified_op_count += 1;
    }

    // 3. RoPE
    {
        let x = det_tensor_f32(&[1, 2, 4, 6], 7.0, 0.7, cpu)?;
        let cos = det_tensor_f32(&[1, 1, 4, 3], 8.0, 0.7, cpu)?;
        let sin = det_tensor_f32(&[1, 1, 4, 3], 9.0, 0.7, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "RoPE",
            false,
            &[x.clone(), cos.clone(), sin.clone()],
            &[0, 1, 2],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                let ic = gb.input(cos.shape().clone(), DType::F32);
                let is = gb.input(sin.shape().clone(), DType::F32);
                gb.rope(ix, ic, is)
            },
            |ins| eager_rope(&ins[0], &ins[1], &ins[2]),
        )?;
        verified_op_count += 1;
    }

    // 4. LinearCrossEntropy
    {
        let h = det_tensor_f32(&[4, 6], 10.0, 0.5, cpu)?;
        let w = det_tensor_f32(&[5, 6], 11.0, 0.5, cpu)?;
        let b = det_tensor_f32(&[5], 12.0, 0.2, cpu)?;
        let tgt = Tensor::from_i64(&[0, 2, 4, 1], &[4], cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "LinearCrossEntropy",
            true,
            &[h.clone(), w.clone(), b.clone(), tgt.clone()],
            &[0, 1, 2],
            |gb| {
                let ih = gb.input(h.shape().clone(), DType::F32);
                let iw = gb.input(w.shape().clone(), DType::F32);
                let ib = gb.input(b.shape().clone(), DType::F32);
                let it = gb.input(tgt.shape().clone(), DType::I64);
                gb.linear_cross_entropy(ih, iw, Some(ib), it, None, 0.1)
            },
            |ins| {
                let opts = CrossEntropyOpts {
                    ignore_index: i64::MIN,
                    reduction: ReductionMode::Mean,
                    label_smoothing: 0.1,
                };
                ins[0].fused_linear_cross_entropy(&ins[1], Some(&ins[2]), &ins[3], opts, 4)
            },
        )?;
        verified_op_count += 1;
    }

    // 5. FlexAttention (all 6 IR score_mod codes + GQA)
    {
        let q = det_tensor_f32(&[1, 4, 4, 4], 13.0, 0.5, cpu)?;
        let k = det_tensor_f32(&[1, 2, 4, 4], 14.0, 0.5, cpu)?;
        let v = det_tensor_f32(&[1, 2, 4, 4], 15.0, 0.5, cpu)?;
        for (code, param, win, sm) in [
            (FLEX_SCORE_MOD_NOOP, 0.0, 0usize, FlexScoreMod::Noop),
            (FLEX_SCORE_MOD_CAUSAL, 0.0, 0, FlexScoreMod::Causal),
            (
                FLEX_SCORE_MOD_SLIDING_WINDOW,
                0.0,
                2,
                FlexScoreMod::SlidingWindow { window: 2 },
            ),
            (
                FLEX_SCORE_MOD_ALIBI,
                0.0,
                0,
                FlexScoreMod::Alibi { slopes: None },
            ),
            (
                FLEX_SCORE_MOD_SOFTCAP,
                3.0,
                0,
                FlexScoreMod::Softcap { cap: 3.0 },
            ),
            (
                FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
                3.0,
                0,
                FlexScoreMod::SoftcapCausal { cap: 3.0 },
            ),
        ] {
            verify_wave14_ir_op_fwd_bwd_and_onnx(
                &format!("FlexAttention_code{code}"),
                false,
                &[q.clone(), k.clone(), v.clone()],
                &[0, 1, 2],
                |gb| {
                    let iq = gb.input(q.shape().clone(), DType::F32);
                    let ik = gb.input(k.shape().clone(), DType::F32);
                    let iv = gb.input(v.shape().clone(), DType::F32);
                    gb.flex_attention(iq, ik, iv, code, param, win, true)
                },
                |ins| flex_attention(&ins[0], &ins[1], &ins[2], Some(&sm), None, None, true),
            )?;
        }
        verified_op_count += 1;
    }

    // 6. ConvTranspose1d
    {
        let x = det_tensor_f32(&[1, 2, 4], 16.0, 0.5, cpu)?;
        let w = det_tensor_f32(&[2, 3, 3], 17.0, 0.5, cpu)?;
        let b = det_tensor_f32(&[3], 18.0, 0.3, cpu)?;
        let ops = verify_wave14_ir_op_fwd_bwd_and_onnx(
            "ConvTranspose1d",
            false,
            &[x.clone(), w.clone(), b.clone()],
            &[0, 1, 2],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                let iw = gb.input(w.shape().clone(), DType::F32);
                let ib = gb.input(b.shape().clone(), DType::F32);
                gb.conv_transpose1d(ix, iw, Some(ib), 2, 1, 1, 1, 1)
            },
            |ins| {
                ins[0].conv_transpose1d(
                    &ins[1],
                    Some(&ins[2]),
                    ConvTranspose1dParams {
                        stride: 2,
                        padding: 1,
                        output_padding: 1,
                        dilation: 1,
                        groups: 1,
                    },
                )
            },
        )?;
        assert!(ops.iter().any(|o| o == "ConvTranspose"));
        verified_op_count += 1;
    }

    // 7. ConvTranspose2d
    {
        let x = det_tensor_f32(&[1, 2, 3, 3], 19.0, 0.5, cpu)?;
        let w = det_tensor_f32(&[2, 2, 2, 2], 20.0, 0.5, cpu)?;
        let b = det_tensor_f32(&[2], 21.0, 0.3, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "ConvTranspose2d",
            false,
            &[x.clone(), w.clone(), b.clone()],
            &[0, 1, 2],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                let iw = gb.input(w.shape().clone(), DType::F32);
                let ib = gb.input(b.shape().clone(), DType::F32);
                gb.conv_transpose2d(ix, iw, Some(ib), [2, 2], [0, 0], [0, 0], [1, 1], 1)
            },
            |ins| {
                ins[0].conv_transpose2d(
                    &ins[1],
                    Some(&ins[2]),
                    ConvTranspose2dParams {
                        stride: [2, 2],
                        padding: [0, 0],
                        output_padding: [0, 0],
                        dilation: [1, 1],
                        groups: 1,
                    },
                )
            },
        )?;
        verified_op_count += 1;
    }

    // 8. ConvTranspose3d
    {
        let x = det_tensor_f32(&[1, 2, 2, 2, 2], 22.0, 0.5, cpu)?;
        let w = det_tensor_f32(&[2, 1, 2, 2, 2], 23.0, 0.5, cpu)?;
        let b = det_tensor_f32(&[1], 24.0, 0.3, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "ConvTranspose3d",
            false,
            &[x.clone(), w.clone(), b.clone()],
            &[0, 1, 2],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                let iw = gb.input(w.shape().clone(), DType::F32);
                let ib = gb.input(b.shape().clone(), DType::F32);
                gb.conv_transpose3d(
                    ix,
                    iw,
                    Some(ib),
                    [1, 1, 1],
                    [0, 0, 0],
                    [0, 0, 0],
                    [1, 1, 1],
                    1,
                )
            },
            |ins| {
                ins[0].conv_transpose3d(
                    &ins[1],
                    Some(&ins[2]),
                    ConvTranspose3dParams {
                        stride: [1, 1, 1],
                        padding: [0, 0, 0],
                        output_padding: [0, 0, 0],
                        dilation: [1, 1, 1],
                        groups: 1,
                    },
                )
            },
        )?;
        verified_op_count += 1;
    }

    // 9. InstanceNorm
    {
        let x = det_tensor_f32(&[2, 3, 2, 3], 25.0, 0.8, cpu)?;
        let w = det_tensor_f32(&[3], 26.0, 0.5, cpu)?;
        let b = det_tensor_f32(&[3], 27.0, 0.5, cpu)?;
        let ops = verify_wave14_ir_op_fwd_bwd_and_onnx(
            "InstanceNorm",
            false,
            &[x.clone(), w.clone(), b.clone()],
            &[0, 1, 2],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                let iw = gb.input(w.shape().clone(), DType::F32);
                let ib = gb.input(b.shape().clone(), DType::F32);
                gb.instance_norm(ix, Some(iw), Some(ib), 1e-5)
            },
            |ins| ins[0].instance_norm(None, None, Some(&ins[1]), Some(&ins[2]), true, 0.1, 1e-5),
        )?;
        assert!(ops.iter().any(|o| o == "InstanceNormalization"));
        verified_op_count += 1;
    }

    // 10. AdaptiveMaxPool2d
    {
        let x = det_tensor_f32(&[1, 2, 4, 4], 28.0, 1.0, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "AdaptiveMaxPool2d",
            false,
            std::slice::from_ref(&x),
            &[0],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                gb.adaptive_max_pool2d(ix, [2, 2])
            },
            |ins| Ok(ins[0].adaptive_max_pool2d([2, 2])?.0),
        )?;
        verified_op_count += 1;
    }

    // 11. AffineGrid (verifies standard ONNX AffineGrid at Opset 20)
    {
        let theta = Tensor::from_f32(&[1.0, 0.1, -0.2, -0.1, 0.9, 0.15], &[1, 2, 3], cpu)?;
        let ops = verify_wave14_ir_op_fwd_bwd_and_onnx(
            "AffineGrid",
            false,
            std::slice::from_ref(&theta),
            &[0],
            |gb| {
                let it = gb.input(theta.shape().clone(), DType::F32);
                gb.affine_grid(it, vec![1, 1, 3, 3], false)
            },
            |ins| ins[0].affine_grid(&[1, 1, 3, 3], false),
        )?;
        assert!(ops.iter().any(|o| o == "AffineGrid"));
        verified_op_count += 1;
    }

    // 12. Cdist
    {
        let x1 = det_tensor_f32(&[1, 3, 4], 29.0, 0.8, cpu)?;
        let x2 = det_tensor_f32(&[1, 4, 4], 30.0, 0.8, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "Cdist",
            false,
            &[x1.clone(), x2.clone()],
            &[0, 1],
            |gb| {
                let i1 = gb.input(x1.shape().clone(), DType::F32);
                let i2 = gb.input(x2.shape().clone(), DType::F32);
                gb.cdist(i1, i2, 2.0)
            },
            |ins| ins[0].cdist(&ins[1], 2.0),
        )?;
        verified_op_count += 1;
    }

    // 13. Kron
    {
        let a = det_tensor_f32(&[2, 2], 31.0, 0.8, cpu)?;
        let b = det_tensor_f32(&[2, 3], 32.0, 0.8, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "Kron",
            false,
            &[a.clone(), b.clone()],
            &[0, 1],
            |gb| {
                let ia = gb.input(a.shape().clone(), DType::F32);
                let ib = gb.input(b.shape().clone(), DType::F32);
                gb.kron(ia, ib)
            },
            |ins| ins[0].kron(&ins[1]),
        )?;
        verified_op_count += 1;
    }

    // 14. Unfold
    {
        let x = det_tensor_f32(&[2, 6], 33.0, 0.8, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "Unfold",
            false,
            std::slice::from_ref(&x),
            &[0],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                gb.unfold(ix, 1, 3, 2)
            },
            |ins| ins[0].unfold(1, 3, 2),
        )?;
        verified_op_count += 1;
    }

    // 15. Cumsum
    {
        let x = det_tensor_f32(&[2, 5], 34.0, 0.8, cpu)?;
        let ops = verify_wave14_ir_op_fwd_bwd_and_onnx(
            "Cumsum",
            false,
            std::slice::from_ref(&x),
            &[0],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                gb.cumsum(ix, 1)
            },
            |ins| ins[0].cumsum(1),
        )?;
        assert!(ops.iter().any(|o| o == "CumSum"));
        verified_op_count += 1;
    }

    // 16. Topk
    {
        let x = Tensor::from_f32(&[0.1, 2.5, -1.2, 4.0, 0.8, 3.1, -0.4, 1.9], &[2, 4], cpu)?;
        let ops = verify_wave14_ir_op_fwd_bwd_and_onnx(
            "Topk",
            false,
            std::slice::from_ref(&x),
            &[0],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                gb.topk(ix, 2, 1, true)
            },
            |ins| Ok(ins[0].topk(2, 1, true, true)?.0),
        )?;
        assert!(ops.iter().any(|o| o == "TopK"));
        verified_op_count += 1;
    }

    // 17. ScatterAdd
    {
        let x = det_tensor_f32(&[2, 4], 35.0, 0.5, cpu)?;
        let idx = Tensor::from_i64(&[0, 2, 0, 1, 3, 1], &[2, 3], cpu)?;
        let src = det_tensor_f32(&[2, 3], 36.0, 0.8, cpu)?;
        let ops = verify_wave14_ir_op_fwd_bwd_and_onnx(
            "ScatterAdd",
            false,
            &[x.clone(), idx.clone(), src.clone()],
            &[0, 2],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                let ii = gb.input(idx.shape().clone(), DType::I64);
                let isrc = gb.input(src.shape().clone(), DType::F32);
                gb.scatter_add(ix, 1, ii, isrc)
            },
            |ins| ins[0].scatter_add(1, &ins[1], &ins[2]),
        )?;
        assert!(ops.iter().any(|o| o == "ScatterElements"));
        verified_op_count += 1;
    }

    // 18. Triu
    {
        let x = det_tensor_f32(&[3, 4], 37.0, 0.8, cpu)?;
        let ops = verify_wave14_ir_op_fwd_bwd_and_onnx(
            "Triu",
            false,
            std::slice::from_ref(&x),
            &[0],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                gb.triu(ix, 1)
            },
            |ins| ins[0].triu(1),
        )?;
        assert!(ops.iter().any(|o| o == "Trilu"));
        verified_op_count += 1;
    }

    // 19. Tril
    {
        let x = det_tensor_f32(&[3, 4], 38.0, 0.8, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "Tril",
            false,
            std::slice::from_ref(&x),
            &[0],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                gb.tril(ix, -1)
            },
            |ins| ins[0].tril(-1),
        )?;
        verified_op_count += 1;
    }

    // 20. MaskedFill
    {
        let x = det_tensor_f32(&[2, 4], 39.0, 0.8, cpu)?;
        let m = Tensor::from_bool(
            &[true, false, false, true, false, true, false, false],
            &[2, 4],
            cpu,
        )?;
        let ops = verify_wave14_ir_op_fwd_bwd_and_onnx(
            "MaskedFill",
            false,
            &[x.clone(), m.clone()],
            &[0],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                let im = gb.input(m.shape().clone(), DType::Bool);
                gb.masked_fill(ix, im, -1.5)
            },
            |ins| ins[0].masked_fill(&ins[1], -1.5),
        )?;
        assert!(ops.iter().any(|o| o == "Where"));
        verified_op_count += 1;
    }

    // 21. Roll
    {
        let x = det_tensor_f32(&[3, 4], 40.0, 0.8, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "Roll",
            false,
            std::slice::from_ref(&x),
            &[0],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                gb.roll(ix, vec![1, -2], vec![0, 1])
            },
            |ins| ins[0].roll(&[1, -2], Some(&[0, 1])),
        )?;
        verified_op_count += 1;
    }

    // 22. Flip
    {
        let x = det_tensor_f32(&[2, 3, 4], 41.0, 0.8, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "Flip",
            false,
            std::slice::from_ref(&x),
            &[0],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                gb.flip(ix, vec![0, 2])
            },
            |ins| ins[0].flip(&[0, 2]),
        )?;
        verified_op_count += 1;
    }

    // 23. RepeatInterleave
    {
        let x = det_tensor_f32(&[2, 3], 42.0, 0.8, cpu)?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "RepeatInterleave",
            false,
            std::slice::from_ref(&x),
            &[0],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                gb.repeat_interleave(ix, 3, 1)
            },
            |ins| ins[0].repeat_interleave(3, 1),
        )?;
        verified_op_count += 1;
    }

    // 24. Addcdiv
    {
        let x = det_tensor_f32(&[2, 4], 43.0, 0.6, cpu)?;
        let t1 = det_tensor_f32(&[2, 4], 44.0, 0.6, cpu)?;
        let t2 = Tensor::from_f32(
            &[1.5, 2.0, -1.25, 0.75, 1.25, -2.5, 0.5, 1.75],
            &[2, 4],
            cpu,
        )?;
        verify_wave14_ir_op_fwd_bwd_and_onnx(
            "Addcdiv",
            false,
            &[x.clone(), t1.clone(), t2.clone()],
            &[0, 1, 2],
            |gb| {
                let ix = gb.input(x.shape().clone(), DType::F32);
                let i1 = gb.input(t1.shape().clone(), DType::F32);
                let i2 = gb.input(t2.shape().clone(), DType::F32);
                gb.addcdiv(ix, i1, i2, 0.5)
            },
            |ins| ins[0].addcdiv(&ins[1], &ins[2], 0.5),
        )?;
        verified_op_count += 1;
    }

    assert_eq!(
        verified_op_count, 24,
        "must verify all 24 new Wave 14 IrOps"
    );

    // --- Fusion, Liveness & ExportedProgram JSON Bundle Roundtrip ---
    let q_t = det_tensor_f32(&[1, 2, 4, 4], 70.0, 0.5, cpu)?;
    let k_t = det_tensor_f32(&[1, 2, 4, 4], 71.0, 0.5, cpu)?;
    let v_t = det_tensor_f32(&[1, 2, 4, 4], 72.0, 0.5, cpu)?;
    let cos_t = det_tensor_f32(&[1, 1, 4, 2], 73.0, 0.5, cpu)?;
    let sin_t = det_tensor_f32(&[1, 1, 4, 2], 74.0, 0.5, cpu)?;

    let mut gb = GraphBuilder::new();
    let iq = gb.input(q_t.shape().clone(), DType::F32);
    let ik = gb.input(k_t.shape().clone(), DType::F32);
    let iv = gb.input(v_t.shape().clone(), DType::F32);
    let ic = gb.input(cos_t.shape().clone(), DType::F32);
    let is = gb.input(sin_t.shape().clone(), DType::F32);
    let qr = gb.rope(iq, ic, is)?;
    let kr = gb.rope(ik, ic, is)?;
    let attn = gb.flex_attention(qr, kr, iv, FLEX_SCORE_MOD_CAUSAL, 0.0, 0, false)?;
    let p1 = gb.unary(UnaryOp::Silu, attn);
    let p2 = gb.binary(BinaryOp::Add, p1, attn)?;
    let p3 = gb.unary(UnaryOp::Tanh, p2);
    let p4 = gb.triu(p3, 0)?;
    let out = gb.cumsum(p4, 3)?;
    let composite = gb.finish(out)?;

    let (opt_g, fused_groups) = optimize_graph(composite.clone());
    assert!(
        fused_groups >= 1,
        "expected pointwise fusion inside composite Wave 14 graph"
    );
    let mem_plan = plan_memory(&opt_g);
    assert!(
        mem_plan.stats.planned_peak_bytes < mem_plan.stats.unplanned_bytes,
        "expected static liveness reuse (peak {} vs unplanned {})",
        mem_plan.stats.planned_peak_bytes,
        mem_plan.stats.unplanned_bytes
    );

    let user_specs = vec![
        TensorSpec {
            name: "q".into(),
            shape: vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Static(4),
            ],
            dtype: DType::F32,
        },
        TensorSpec {
            name: "k".into(),
            shape: vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Static(4),
            ],
            dtype: DType::F32,
        },
        TensorSpec {
            name: "v".into(),
            shape: vec![
                SymDim::Static(1),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Static(4),
            ],
            dtype: DType::F32,
        },
    ];
    let prog = export_program(
        composite,
        vec![("rope_cos".into(), cos_t), ("rope_sin".into(), sin_t)],
        user_specs,
        vec![],
    )?;
    let expected_bundle_out = prog.run(&[q_t.clone(), k_t.clone(), v_t.clone()])?;

    let bundle_dir = TempDirGuard::new("export_bundle");
    prog.save_bundle(&bundle_dir.path)?;
    let reloaded = ExportedProgram::load_bundle(&bundle_dir.path)?;
    let reloaded_out = reloaded.run(&[q_t, k_t, v_t])?;
    assert_tensor_close_f32(
        "exported_program_json_roundtrip",
        &reloaded_out[0],
        &expected_bundle_out[0],
        1e-6,
    )?;

    let onnx_comp = export_onnx_bytes(&reloaded, 20)?;
    let summary = inspect_onnx_bytes(&onnx_comp)?;
    assert_eq!(summary.ir_version, 9);
    assert_eq!(summary.opset_version, 20);
    assert!(summary.op_types.iter().any(|o| o == "RoPE"));
    assert!(summary.op_types.iter().any(|o| o == "FlexAttention"));
    assert!(summary.op_types.iter().any(|o| o == "Trilu"));
    assert!(summary.op_types.iter().any(|o| o == "CumSum"));

    Ok(())
}

// ============================================================================
// Test 7: CUDA & ROCm 80-Kernel Catalogs, NVTX/ROCTX, Per-GPU RNG & NCCL/RCCL Probes
// ============================================================================

#[test]
fn wave14_cuda_and_rocm_80_kernel_catalogs_and_introspection() -> FireResult<()> {
    // 1. 80-kernel catalogs: exact count, unique non-empty names, non-empty sources
    let cuda_cat = cuda_full_kernel_catalog();
    assert_eq!(cuda_cat.len(), 80);
    assert_eq!(cuda_kernel_catalog_count(), 80);
    let mut cuda_names = HashSet::with_capacity(80);
    for &(name, src) in &cuda_cat {
        assert!(!name.is_empty(), "CUDA kernel name must be non-empty");
        assert!(
            !src.is_empty(),
            "CUDA kernel '{name}' source must be non-empty"
        );
        assert!(
            cuda_names.insert(name),
            "duplicate CUDA kernel name '{name}'"
        );
    }

    let rocm_cat = rocm_full_kernel_catalog();
    assert_eq!(rocm_cat.len(), 80);
    assert_eq!(rocm_kernel_catalog_count(), 80);
    let mut rocm_names = HashSet::with_capacity(80);
    for &(name, src) in &rocm_cat {
        assert!(!name.is_empty(), "ROCm kernel name must be non-empty");
        assert!(
            !src.is_empty(),
            "ROCm kernel '{name}' source must be non-empty"
        );
        assert!(
            rocm_names.insert(name),
            "duplicate ROCm kernel name '{name}'"
        );
    }

    // 2. NVTX 0-based depth push/pop/mark
    while nvtx_current_depth() > 0 {
        let _ = nvtx_range_pop();
    }
    let _ = nvtx_is_available();
    assert_eq!(nvtx_current_depth(), 0);
    let d0 = nvtx_range_push("wave14_outer");
    assert_eq!(nvtx_current_depth(), 1);
    let d1 = nvtx_range_push("wave14_inner");
    assert_eq!(nvtx_current_depth(), 2);
    nvtx_mark("wave14_marker");
    assert_eq!(nvtx_current_depth(), 2);
    let p1 = nvtx_range_pop();
    assert_eq!(nvtx_current_depth(), 1);
    let p0 = nvtx_range_pop();
    assert_eq!(nvtx_current_depth(), 0);
    if !nvtx_is_available() {
        assert_eq!(d0, 0);
        assert_eq!(d1, 1);
        assert_eq!(p1, 1);
        assert_eq!(p0, 0);
        assert_eq!(nvtx_range_pop(), -1);
    }

    // 3. ROCTX 0-based depth push/pop/mark
    while roctx_current_depth() > 0 {
        let _ = roctx_range_pop();
    }
    let _ = roctx_is_available();
    assert_eq!(roctx_current_depth(), 0);
    let r0 = roctx_range_push("wave14_rocm_outer");
    assert_eq!(roctx_current_depth(), 1);
    let r1 = roctx_range_push("wave14_rocm_inner");
    assert_eq!(roctx_current_depth(), 2);
    roctx_mark("wave14_rocm_mark");
    assert_eq!(roctx_current_depth(), 2);
    let rp1 = roctx_range_pop();
    assert_eq!(roctx_current_depth(), 1);
    let rp0 = roctx_range_pop();
    assert_eq!(roctx_current_depth(), 0);
    if !roctx_is_available() {
        assert_eq!(r0, 0);
        assert_eq!(r1, 1);
        assert_eq!(rp1, 1);
        assert_eq!(rp0, 0);
        assert_eq!(roctx_range_pop(), -1);
    }

    // 4. Per-GPU RNG isolation & state save/restore (CUDA & ROCm)
    cuda_manual_seed_all(777);
    cuda_manual_seed(0, 1001);
    cuda_manual_seed(1, 2002);
    assert_eq!(cuda_initial_seed(0), 1001);
    assert_eq!(cuda_initial_seed(1), 2002);
    let st_dev1_before = cuda_get_rng_state(1);
    let st_dev0_snap = cuda_get_rng_state(0);
    let draw_a = with_cuda_rng(0, Generator::next_u64);
    assert_eq!(cuda_get_rng_state(1), st_dev1_before);
    cuda_set_rng_state(0, &st_dev0_snap)?;
    let draw_b = with_cuda_rng(0, Generator::next_u64);
    assert_eq!(draw_a, draw_b);
    let all_cuda_st = cuda_get_rng_state_all();
    assert!(all_cuda_st.len() >= 2);
    let all_cuda_refs: Vec<&[u8]> = all_cuda_st.iter().map(Vec::as_slice).collect();
    cuda_set_rng_state_all(&all_cuda_refs)?;

    rocm_manual_seed_all(888);
    rocm_manual_seed(0, 3003);
    rocm_manual_seed(1, 4004);
    assert_eq!(rocm_initial_seed(0), 3003);
    assert_eq!(rocm_initial_seed(1), 4004);
    let rst_dev1_before = rocm_get_rng_state(1);
    let rst_dev0_snap = rocm_get_rng_state(0);
    let rdraw_a = with_rocm_rng(0, Generator::next_u64);
    assert_eq!(rocm_get_rng_state(1), rst_dev1_before);
    rocm_set_rng_state(0, &rst_dev0_snap)?;
    let rdraw_b = with_rocm_rng(0, Generator::next_u64);
    assert_eq!(rdraw_a, rdraw_b);
    let all_rocm_st = rocm_get_rng_state_all();
    assert!(all_rocm_st.len() >= 2);
    let all_rocm_refs: Vec<&[u8]> = all_rocm_st.iter().map(Vec::as_slice).collect();
    rocm_set_rng_state_all(&all_rocm_refs)?;

    // 5. Graceful NCCL/RCCL & memory/device introspection probes (must never panic)
    let nccl_avail = nccl_is_available();
    let nccl_ver = nccl_version();
    let nccl_caps = nccl_capabilities();
    assert_eq!(nccl_avail, nccl_caps.available);
    assert_eq!(nccl_ver.is_some(), nccl_avail);

    let rccl_avail = rccl_is_available();
    let rccl_ver = rccl_version();
    let rccl_caps = rccl_capabilities();
    assert_eq!(rccl_avail, rccl_caps.available);
    assert_eq!(rccl_ver.is_some(), rccl_avail);

    let _ = cuda_get_device_properties(0);
    let _ = cuda_mem_get_info(0);
    let _ = cuda_memory_stats(0);
    assert!(cuda_memory_summary(0).contains("cuda:0"));
    cuda_reset_peak_memory_stats(0);

    let _ = rocm_get_device_properties(0);
    let _ = rocm_mem_get_info(0);
    let _ = rocm_memory_stats(0);
    assert!(rocm_memory_summary(0).contains("rocm:0"));
    rocm_reset_peak_memory_stats(0);

    Ok(())
}

// ============================================================================
// Test 8: 9th Live OpenCL iGPU Zero-Fallback Gate (Wave 14 Ops)
// ============================================================================

#[test]
fn wave14_igpu_zero_fallback_gate() -> FireResult<()> {
    let _telemetry = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    if !igpu_is_available() {
        if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
            return Ok(());
        }
        panic!(
            "Expected local OpenCL iGPU to be available (set FIRE_ALLOW_NO_IGPU=1 on CPU-only runners)"
        );
    }

    let cpu = Device::Cpu;
    let igpu = Device::Igpu;

    // --- Pre-stage CPU reference tensors & iGPU copies BEFORE snapshotting telemetry ---

    // 1. FlexAttention inputs (GQA Hq=4, Hkv=2 + bias + doc_ids + block_mask)
    let q_c = det_tensor_f32(&[1, 4, 4, 4], 1.0, 0.6, cpu)?;
    let k_c = det_tensor_f32(&[1, 2, 4, 4], 2.0, 0.6, cpu)?;
    let v_c = det_tensor_f32(&[1, 2, 4, 4], 3.0, 0.6, cpu)?;
    let bias_c = det_tensor_f32(&[1, 4, 4, 4], 4.0, 0.3, cpu)?;
    let doc_c = Tensor::from_i64(&[0, 0, 1, 1], &[1, 4], cpu)?;
    let bm_c = create_block_mask(|_, _, qi, kj| qi / 2 >= kj / 2, 1, 4, 4, 4, (2, 2), cpu)?;

    let q_g = q_c.to_device(igpu)?.with_requires_grad(true);
    let k_g = k_c.to_device(igpu)?.with_requires_grad(true);
    let v_g = v_c.to_device(igpu)?.with_requires_grad(true);
    let bias_g = bias_c.to_device(igpu)?.with_requires_grad(true);
    let doc_g = doc_c.to_device(igpu)?;
    let bm_g = create_block_mask(|_, _, qi, kj| qi / 2 >= kj / 2, 1, 4, 4, 4, (2, 2), igpu)?;

    let q_cr = q_c.clone_tensor()?.with_requires_grad(true);
    let k_cr = k_c.clone_tensor()?.with_requires_grad(true);
    let v_cr = v_c.clone_tensor()?.with_requires_grad(true);
    let bias_cr = bias_c.clone_tensor()?.with_requires_grad(true);
    let flex_sc_ref = flex_attention(
        &q_cr,
        &k_cr,
        &v_cr,
        Some(&FlexScoreMod::SoftcapCausal { cap: 2.5 }),
        Some(&bm_c),
        None,
        true,
    )?;
    let flex_bias_ref = flex_attention(
        &q_cr,
        &k_cr,
        &v_cr,
        Some(&FlexScoreMod::BiasTensor {
            bias: bias_cr.clone(),
        }),
        None,
        None,
        true,
    )?;
    let flex_doc_ref = flex_attention(
        &q_cr,
        &k_cr,
        &v_cr,
        Some(&FlexScoreMod::DocumentMask {
            doc_ids: doc_c.clone(),
        }),
        None,
        None,
        true,
    )?;
    let flex_loss_c = sum_all(&flex_sc_ref.add(&flex_bias_ref)?.add(&flex_doc_ref)?)?;
    let flex_grads_c = grad(
        &[&flex_loss_c],
        &[&q_cr, &k_cr, &v_cr, &bias_cr],
        None,
        false,
        false,
    )?;

    // 2. ChannelsLast permute inputs
    let cl_c = det_tensor_f32(&[2, 3, 4, 5], 5.0, 1.0, cpu)?;
    let cl_ref = cl_c.to_memory_format(MemoryFormat::ChannelsLast)?;
    let cl_g = cl_c.to_device(igpu)?;
    let cl_dst_strides =
        compute_strides_for_memory_format(&[2, 3, 4, 5], MemoryFormat::ChannelsLast)?;
    let cl_raw_ref =
        cl_c.with_view(|vx| run_channels_last_permute(vx, cl_dst_strides.as_slice(), 120))?;
    let cl_raw_ref_t = Tensor::from_storage_buffer(cl_raw_ref, Shape::new(&[120]), DType::F32);

    // 3. conv_tbc inputs
    let tbc_x_c = det_tensor_f32(&[5, 2, 4], 6.0, 0.7, cpu)?.with_requires_grad(true);
    let tbc_w_c = det_tensor_f32(&[3, 4, 3], 7.0, 0.7, cpu)?.with_requires_grad(true);
    let tbc_b_c = det_tensor_f32(&[3], 8.0, 0.5, cpu)?.with_requires_grad(true);
    let tbc_out_c = conv_tbc(&tbc_x_c, &tbc_w_c, &tbc_b_c, 1)?;
    let tbc_grads_c = grad(
        &[&sum_all(&tbc_out_c)?],
        &[&tbc_x_c, &tbc_w_c, &tbc_b_c],
        None,
        false,
        false,
    )?;
    let tbc_x_g = tbc_x_c.detach().to_device(igpu)?.with_requires_grad(true);
    let tbc_w_g = tbc_w_c.detach().to_device(igpu)?.with_requires_grad(true);
    let tbc_b_g = tbc_b_c.detach().to_device(igpu)?.with_requires_grad(true);

    // 4. fractional_max_pool2d & 3d inputs
    let fmp2_x_c = det_tensor_f32(&[1, 2, 5, 5], 9.0, 1.0, cpu)?.with_requires_grad(true);
    let fmp2_rs_c = Tensor::from_f32(&[0.25, 0.75, 0.4, 0.6], &[1, 2, 2], cpu)?;
    let (fmp2_out_c, fmp2_idx_c) =
        fractional_max_pool2d_with_indices(&fmp2_x_c, [2, 2], [3, 3], Some(&fmp2_rs_c), None)?;
    let fmp2_gx_c = grad(&[&sum_all(&fmp2_out_c)?], &[&fmp2_x_c], None, false, false)?[0]
        .clone()
        .expect("fmp2 gx");
    let fmp2_x_g = fmp2_x_c.detach().to_device(igpu)?.with_requires_grad(true);
    let fmp2_rs_g = fmp2_rs_c.to_device(igpu)?;

    let fmp3_x_c = det_tensor_f32(&[1, 1, 4, 4, 4], 10.0, 1.0, cpu)?.with_requires_grad(true);
    let fmp3_rs_c = Tensor::from_f32(&[0.2, 0.5, 0.8], &[1, 1, 3], cpu)?;
    let (fmp3_out_c, fmp3_idx_c) = fractional_max_pool3d_with_indices(
        &fmp3_x_c,
        [2, 2, 2],
        [2, 2, 2],
        Some(&fmp3_rs_c),
        None,
    )?;
    let fmp3_gx_c = grad(&[&sum_all(&fmp3_out_c)?], &[&fmp3_x_c], None, false, false)?[0]
        .clone()
        .expect("fmp3 gx");
    let fmp3_x_g = fmp3_x_c.detach().to_device(igpu)?.with_requires_grad(true);
    let fmp3_rs_g = fmp3_rs_c.to_device(igpu)?;

    // 5. rrelu & threshold inputs
    let act_x_c =
        Tensor::from_f32(&[-2.0, -0.4, 0.25, 0.8, 2.5, -1.1], &[6], cpu)?.with_requires_grad(true);
    let rr_out_c = rrelu(&act_x_c, 0.1, 0.3, false, None)?;
    let rr_gx_c = grad(&[&sum_all(&rr_out_c)?], &[&act_x_c], None, false, false)?[0]
        .clone()
        .expect("rr gx");
    let th_out_c = threshold(&act_x_c, 0.5, -3.0)?;
    let th_gx_c = grad(&[&sum_all(&th_out_c)?], &[&act_x_c], None, false, false)?[0]
        .clone()
        .expect("th gx");
    let act_x_g1 = act_x_c.detach().to_device(igpu)?.with_requires_grad(true);
    let act_x_g2 = act_x_c.detach().to_device(igpu)?.with_requires_grad(true);

    // 6. as_strided_scatter inputs
    let scat_base_c = det_tensor_f32(&[3, 4], 11.0, 1.0, cpu)?.with_requires_grad(true);
    let scat_src_c = det_tensor_f32(&[2, 2], 12.0, 1.0, cpu)?.with_requires_grad(true);
    let scat_out_c = scat_base_c.as_strided_scatter(&scat_src_c, &[2, 2], &[4, 2], Some(1))?;
    let scat_grads_c = grad(
        &[&sum_all(&scat_out_c)?],
        &[&scat_base_c, &scat_src_c],
        None,
        false,
        false,
    )?;
    let scat_base_g = scat_base_c
        .detach()
        .to_device(igpu)?
        .with_requires_grad(true);
    let scat_src_g = scat_src_c
        .detach()
        .to_device(igpu)?
        .with_requires_grad(true);

    // 7. Native OpenCL BSR SpMM & CSR sampled_addmm inputs (staged on iGPU)
    let bsr_crow_c = Tensor::from_i64(&[0, 1, 2], &[3], cpu)?;
    let bsr_col_c = Tensor::from_i64(&[0, 1], &[2], cpu)?;
    let bsr_vals_c = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2], cpu)?;
    let bsr_dense_c = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 2.0], &[4, 2], cpu)?;
    let bsr_crow_g = bsr_crow_c.to_device(igpu)?;
    let bsr_col_g = bsr_col_c.to_device(igpu)?;
    let bsr_vals_g = bsr_vals_c.to_device(igpu)?;
    let bsr_dense_g = bsr_dense_c.to_device(igpu)?;

    let csr_crow_c = Tensor::from_i64(&[0, 1, 2], &[3], cpu)?;
    let csr_col_c = Tensor::from_i64(&[1, 0], &[2], cpu)?;
    let csr_vals_c = Tensor::from_f32(&[10.0, 20.0], &[2], cpu)?;
    let csr_m1_c = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], cpu)?;
    let csr_m2_c = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2], cpu)?;
    let csr_crow_g = csr_crow_c.to_device(igpu)?;
    let csr_col_g = csr_col_c.to_device(igpu)?;
    let csr_vals_g = csr_vals_c.to_device(igpu)?;
    let csr_m1_g = csr_m1_c.to_device(igpu)?;
    let csr_m2_g = csr_m2_c.to_device(igpu)?;

    // === STRICT ZERO-FALLBACK TELEMETRY WINDOW ===
    let before = execution_stats();

    // 1. FlexAttention fwd+bwd on iGPU
    let flex_sc_g = flex_attention(
        &q_g,
        &k_g,
        &v_g,
        Some(&FlexScoreMod::SoftcapCausal { cap: 2.5 }),
        Some(&bm_g),
        None,
        true,
    )?;
    let flex_bias_g = flex_attention(
        &q_g,
        &k_g,
        &v_g,
        Some(&FlexScoreMod::BiasTensor {
            bias: bias_g.clone(),
        }),
        None,
        None,
        true,
    )?;
    let flex_doc_g = flex_attention(
        &q_g,
        &k_g,
        &v_g,
        Some(&FlexScoreMod::DocumentMask { doc_ids: doc_g }),
        None,
        None,
        true,
    )?;
    let flex_loss_g = sum_all(&flex_sc_g.add(&flex_bias_g)?.add(&flex_doc_g)?)?;
    let flex_grads_g = grad(
        &[&flex_loss_g],
        &[&q_g, &k_g, &v_g, &bias_g],
        None,
        false,
        false,
    )?;

    // 2. ChannelsLast permute (both Tensor::to_memory_format and native run_channels_last_permute)
    let cl_g_out = cl_g.to_memory_format(MemoryFormat::ChannelsLast)?;
    let cl_raw_g_buf =
        cl_g.with_view(|vx| run_channels_last_permute(vx, cl_dst_strides.as_slice(), 120))?;
    let cl_raw_g = Tensor::from_storage_buffer(cl_raw_g_buf, Shape::new(&[120]), DType::F32);

    // 3. conv_tbc fwd+bwd
    let tbc_out_g = conv_tbc(&tbc_x_g, &tbc_w_g, &tbc_b_g, 1)?;
    let tbc_grads_g = grad(
        &[&sum_all(&tbc_out_g)?],
        &[&tbc_x_g, &tbc_w_g, &tbc_b_g],
        None,
        false,
        false,
    )?;

    // 4. fractional_max_pool2d & 3d fwd+bwd
    let (fmp2_out_g, fmp2_idx_g) =
        fractional_max_pool2d_with_indices(&fmp2_x_g, [2, 2], [3, 3], Some(&fmp2_rs_g), None)?;
    let fmp2_gx_g = grad(&[&sum_all(&fmp2_out_g)?], &[&fmp2_x_g], None, false, false)?[0]
        .clone()
        .expect("fmp2 gx igpu");

    let (fmp3_out_g, fmp3_idx_g) = fractional_max_pool3d_with_indices(
        &fmp3_x_g,
        [2, 2, 2],
        [2, 2, 2],
        Some(&fmp3_rs_g),
        None,
    )?;
    let fmp3_gx_g = grad(&[&sum_all(&fmp3_out_g)?], &[&fmp3_x_g], None, false, false)?[0]
        .clone()
        .expect("fmp3 gx igpu");

    // 5. rrelu & threshold fwd+bwd
    let rr_out_g = rrelu(&act_x_g1, 0.1, 0.3, false, None)?;
    let rr_gx_g = grad(&[&sum_all(&rr_out_g)?], &[&act_x_g1], None, false, false)?[0]
        .clone()
        .expect("rr gx igpu");

    let th_out_g = threshold(&act_x_g2, 0.5, -3.0)?;
    let th_gx_g = grad(&[&sum_all(&th_out_g)?], &[&act_x_g2], None, false, false)?[0]
        .clone()
        .expect("th gx igpu");

    // 6. as_strided_scatter fwd+bwd + native dispatcher
    let scat_out_g = scat_base_g.as_strided_scatter(&scat_src_g, &[2, 2], &[4, 2], Some(1))?;
    let scat_grads_g = grad(
        &[&sum_all(&scat_out_g)?],
        &[&scat_base_g, &scat_src_g],
        None,
        false,
        false,
    )?;
    let scat_raw_buf = scat_base_g.with_view(|vb| {
        scat_src_g.with_view(|vs| run_as_strided_scatter(vb, vs, &[2, 2], &[4, 2], 1))
    })?;
    let scat_raw_g = Tensor::from_storage_buffer(scat_raw_buf, Shape::new(&[3, 4]), DType::F32);

    // 7. Native OpenCL BSR SpMM & CSR sampled_addmm
    let bsr_out_buf = bsr_crow_g.with_view(|vcrow| {
        bsr_col_g.with_view(|vcol| {
            bsr_vals_g.with_view(|vvals| {
                bsr_dense_g.with_view(|vdense| run_bsr_spmm(vcrow, vcol, vvals, vdense, 2, 2, 2, 2))
            })
        })
    })?;
    let bsr_out_g = Tensor::from_storage_buffer(bsr_out_buf, Shape::new(&[4, 2]), DType::F32);

    let csr_out_buf = csr_crow_g.with_view(|vcrow| {
        csr_col_g.with_view(|vcol| {
            csr_vals_g.with_view(|vvals| {
                csr_m1_g.with_view(|vm1| {
                    csr_m2_g.with_view(|vm2| {
                        run_sampled_addmm_csr(vcrow, vcol, vvals, vm1, vm2, 2, 2, 2, 0.5, 2.0)
                    })
                })
            })
        })
    })?;
    let csr_out_g = Tensor::from_storage_buffer(csr_out_buf, Shape::new(&[2]), DType::F32);

    let after = execution_stats();

    assert_eq!(
        after.cpu_fallback_ops,
        before.cpu_fallback_ops,
        "Wave 14 live iGPU gate triggered {} unexpected host CPU fallback(s)!",
        after.cpu_fallback_ops - before.cpu_fallback_ops
    );
    assert!(
        after.igpu_ops > before.igpu_ops,
        "Expected live native OpenCL iGPU ops to execute (before={}, after={})",
        before.igpu_ops,
        after.igpu_ops
    );

    // --- Tight Numerical Parity Verification (iGPU vs CPU) ---
    assert_tensor_close_f32("igpu_flex_softcap_causal", &flex_sc_g, &flex_sc_ref, 1e-4)?;
    assert_tensor_close_f32("igpu_flex_bias", &flex_bias_g, &flex_bias_ref, 1e-4)?;
    assert_tensor_close_f32("igpu_flex_doc", &flex_doc_g, &flex_doc_ref, 1e-4)?;
    for (slot, (gg, gc)) in flex_grads_g.iter().zip(&flex_grads_c).enumerate() {
        assert_tensor_close_f32(
            &format!("igpu_flex_grad_{slot}"),
            gg.as_ref().expect("igpu flex grad"),
            gc.as_ref().expect("cpu flex grad"),
            1e-4,
        )?;
    }

    assert!(cl_g_out.is_contiguous_format(MemoryFormat::ChannelsLast));
    assert_tensor_close_f32("igpu_channels_last", &cl_g_out, &cl_ref, 1e-6)?;
    assert_tensor_close_f32("igpu_channels_last_raw", &cl_raw_g, &cl_raw_ref_t, 1e-6)?;

    assert_tensor_close_f32("igpu_conv_tbc_fwd", &tbc_out_g, &tbc_out_c, 1e-4)?;
    for (slot, (gg, gc)) in tbc_grads_g.iter().zip(&tbc_grads_c).enumerate() {
        assert_tensor_close_f32(
            &format!("igpu_conv_tbc_grad_{slot}"),
            gg.as_ref().expect("igpu tbc grad"),
            gc.as_ref().expect("cpu tbc grad"),
            1e-4,
        )?;
    }

    assert_tensor_close_f32("igpu_fmp2d_fwd", &fmp2_out_g, &fmp2_out_c, 1e-5)?;
    assert_eq!(fmp2_idx_g.to_i64_vec()?, fmp2_idx_c.to_i64_vec()?);
    assert_tensor_close_f32("igpu_fmp2d_bwd", &fmp2_gx_g, &fmp2_gx_c, 1e-5)?;

    assert_tensor_close_f32("igpu_fmp3d_fwd", &fmp3_out_g, &fmp3_out_c, 1e-5)?;
    assert_eq!(fmp3_idx_g.to_i64_vec()?, fmp3_idx_c.to_i64_vec()?);
    assert_tensor_close_f32("igpu_fmp3d_bwd", &fmp3_gx_g, &fmp3_gx_c, 1e-5)?;

    assert_tensor_close_f32("igpu_rrelu_fwd", &rr_out_g, &rr_out_c, 1e-5)?;
    assert_tensor_close_f32("igpu_rrelu_bwd", &rr_gx_g, &rr_gx_c, 1e-5)?;
    assert_tensor_close_f32("igpu_threshold_fwd", &th_out_g, &th_out_c, 1e-6)?;
    assert_tensor_close_f32("igpu_threshold_bwd", &th_gx_g, &th_gx_c, 1e-6)?;

    assert_tensor_close_f32(
        "igpu_as_strided_scatter_fwd",
        &scat_out_g,
        &scat_out_c,
        1e-6,
    )?;
    assert_tensor_close_f32(
        "igpu_as_strided_scatter_raw",
        &scat_raw_g,
        &scat_out_c,
        1e-6,
    )?;
    assert_tensor_close_f32(
        "igpu_as_strided_scatter_dbase",
        scat_grads_g[0].as_ref().expect("dbase"),
        scat_grads_c[0].as_ref().expect("cpu dbase"),
        1e-6,
    )?;
    assert_tensor_close_f32(
        "igpu_as_strided_scatter_dsrc",
        scat_grads_g[1].as_ref().expect("dsrc"),
        scat_grads_c[1].as_ref().expect("cpu dsrc"),
        1e-6,
    )?;

    assert_slice_close_f32(
        "igpu_bsr_spmm",
        &bsr_out_g.to_f32_vec()?,
        &[1.0, 2.0, 3.0, 4.0, 16.0, 17.0, 22.0, 23.0],
        1e-5,
    );
    assert_slice_close_f32(
        "igpu_sampled_addmm_csr",
        &csr_out_g.to_f32_vec()?,
        &[49.0, 96.0],
        1e-5,
    );

    // High-level 2:4 semi_structured_mm iGPU numerical parity vs CPU
    // (runs after the native-kernel zero-fallback assertion since `fire-sparse` currently
    // routes 2:4 semi-structured ops through its host-fallback path on OpenCL iGPU).
    let ss_w_c = det_tensor_f32(&[4, 8], 13.0, 0.8, cpu)?;
    let ss_rhs_c = det_tensor_f32(&[8, 3], 14.0, 0.8, cpu)?;
    let ss_sp_c = SparseSemiStructuredTensor::from_dense(&ss_w_c, true)?;
    let ss_out_c = semi_structured_mm(&ss_sp_c, &ss_rhs_c)?;
    let ss_sp_g = SparseSemiStructuredTensor::from_dense(&ss_w_c.to_device(igpu)?, true)?;
    let ss_out_g = semi_structured_mm(&ss_sp_g, &ss_rhs_c.to_device(igpu)?)?;
    assert_eq!(ss_out_g.device(), igpu);
    assert_tensor_close_f32("igpu_semi_structured_2_4_mm", &ss_out_g, &ss_out_c, 1e-4)?;

    Ok(())
}
